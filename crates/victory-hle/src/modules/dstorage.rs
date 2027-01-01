//! The console's DirectStorage (`XCRDAPI.dll`): a factory that opens files
//! and creates request queues and status arrays the title polls. Its
//! interfaces have grown since 2020 (new interface ids, new slots); the
//! slots here are the ones the title calls, read from its call
//! sites. Slots nobody has needed yet log their offset.
//!
//! Submitted requests of every queue run on one pool of workers, as the
//! console's hardware runs them: in parallel, started in queue order,
//! queues served by weighted round robin over their priorities (about 10x
//! per level, counted in bytes), with at most the staging buffer's worth of
//! compressed source in flight. Each request reads its source (a file or
//! memory), inflates zlib data and/or unpacks BCPack data, and writes the
//! destination (an address, or physical pages). Completion is what stays
//! in order: a status entry is written once every request enqueued before
//! it on its queue has finished, with the first failure (in queue order)
//! since the previous status entry, or success.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ffi::{CStr, c_char, c_void};
use std::os::windows::fs::FileExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

use victory_formats::bcpack::{self, Layout, Tables};
use victory_gpu::title_timeline::{self, Title};
use victory_mem::ceiling;
use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OVERLAPPED;

use super::xasync::{E_INVALIDARG, E_NOTIMPL, E_PENDING};
use super::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, add_ref, missing, put};
use crate::{HleModule, hle_export};

mod batch;
mod disk_cache;
mod inflate_cache;
mod io;
mod late;
mod latency;
mod lz4;
pub(crate) mod prof;
mod reuse;
mod w27b;
use prof::{Dest, Phase};

/// The factory interface the title asks for.
const FACTORY: Guid = Guid::new(
    0x6295_9d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)`: the source ends early.
const END_OF_FILE: HRESULT = 0x8007_0026_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`: a bad compressed stream.
const INVALID_DATA: HRESULT = 0x8007_000D_u32 as i32;

type Out = *mut *mut c_void;

static FACTORY_OBJECT: Object = Object::new("dstorage factory", &FACTORY_VTABLE);

pub extern "system" fn DStorageGetFactory(iid: *const Guid, out: Out) -> HRESULT {
    // SAFETY: the title passes a GUID (null tolerated).
    match unsafe { iid.as_ref() } {
        Some(&iid) if iid == FACTORY => {
            put(out, std::ptr::from_ref(&FACTORY_OBJECT).cast_mut().cast())
        }
        iid => {
            tracing::warn!(iid = ?iid.map(Guid::to_string), "DStorageGetFactory: unknown interface");
            E_NOINTERFACE
        }
    }
}

/// One of our objects with state: the runtime's object header (method
/// table first), a reference count, then `T`.
#[repr(C)]
struct Instance<T> {
    base: Object,
    refs: AtomicU32,
    state: T,
}

impl<T> Instance<T> {
    fn create(base: Object, state: T) -> *mut c_void {
        Box::into_raw(Box::new(Instance {
            base,
            refs: AtomicU32::new(1),
            state,
        }))
        .cast()
    }
}

extern "system" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    // SAFETY: an instance we created and the title still holds.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: as above.
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; created by `Instance::create`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

fn iid_text(iid: *const Guid) -> String {
    // SAFETY: the title passes a GUID (null tolerated).
    unsafe { iid.as_ref() }.map_or_else(|| "null".into(), Guid::to_string)
}

/// `HRESULT_FROM_WIN32` of a host error.
fn from_win32(error: &std::io::Error) -> HRESULT {
    error
        .raw_os_error()
        .map_or(E_INVALIDARG, |e| (0x8007_0000 | (e as u32 & 0xffff)) as i32)
}

// The factory.

type Factory = *const Object;

/// Opens `path` for reading; the file object owns the handle.
extern "system" fn open_file(_: Factory, path: *const u16, iid: *const Guid, out: Out) -> HRESULT {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    if path.is_null() {
        return E_INVALIDARG;
    }
    // Goes through `files`, so paths on our virtual drives work too.
    let handle = super::files::CreateFileW(
        path,
        GENERIC_READ,
        FILE_SHARE_READ,
        std::ptr::null(),
        OPEN_EXISTING,
        // Overlapped (unless `VICTORY_DSTORAGE_IO=0`): the workers' reads of one
        // file run at once (`io`).
        if io::on() { FILE_FLAG_OVERLAPPED } else { 0 },
        std::ptr::null_mut(),
    );
    // SAFETY: the title passes a NUL-terminated path.
    let name = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(path, len))
    };
    if handle as isize == -1 {
        let error = std::io::Error::last_os_error();
        tracing::warn!(path = name, %error, "dstorage: opening a file failed");
        return from_win32(&error);
    }
    let kept = name.clone();
    tracing::info!(path = name, iid = iid_text(iid), "dstorage: file opened");
    // SAFETY: a handle we just opened and nobody else owns.
    let file = unsafe { std::fs::File::from_raw_handle(handle) };
    // Reads of it issued ahead (`batch`) once the handle is on the port.
    let iocp = io::on() && batch::associate(file.as_raw_handle() as usize);
    // The engine's reads go through an unbuffered handle of the file when
    // it takes one (`batch::direct_on`); the workers' own stay on `file`.
    let direct = iocp
        .then(|| batch::direct_handle(file.as_raw_handle() as usize))
        .flatten()
        .filter(|d| batch::associate(d.as_raw_handle() as usize));
    static DIRECT_SAID: AtomicBool = AtomicBool::new(false);
    if iocp && !DIRECT_SAID.swap(true, Ordering::Relaxed) {
        tracing::info!(
            direct = direct.is_some(),
            "dstorage: reads issued ahead go through an unbuffered handle of the file (VICTORY_DSTORAGE_IO_DIRECT=0: the buffered one)"
        );
    }
    let disk_id = disk_cache::file_id(&name, &file);
    let file = Instance::create(
        Object::new("dstorage file", &FILE_VTABLE),
        File {
            file,
            overlapped: io::on(),
            iocp,
            direct,
            generation: next_file_generation(),
            disk_id,
        },
    );
    WALLS_FILES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((file as usize, kept));
    put(out, file)
}

/// `(capacity, name, iid, out)`.
extern "system" fn create_status_array(
    _: Factory,
    capacity: u32,
    name: *const c_char,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    tracing::info!(
        capacity,
        name = text(name),
        iid = iid_text(iid),
        "dstorage: status array"
    );
    let array = Instance::create(
        Object::new("dstorage status array", &STATUS_VTABLE),
        StatusArray::new(capacity as usize, ring_fifo()),
    );
    put(out, array)
}

/// The queue's description: as in 2020 (source type, capacity, priority,
/// name), plus a field the title sets to 1.
#[repr(C)]
struct QueueDesc {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
    unknown: u64,
}

extern "system" fn create_queue(
    _: Factory,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    // SAFETY: the title passes its description (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let name = text(desc.name);
    tracing::info!(
        source = desc.source_type,
        capacity = desc.capacity,
        priority = desc.priority,
        name,
        unknown = desc.unknown,
        iid = iid_text(iid),
        "dstorage: queue"
    );
    let Some(scheduler) = scheduler() else {
        return E_OUTOFMEMORY;
    };
    let mut lanes = scheduler.lock();
    let id = lanes.next_id;
    lanes.next_id += 1;
    let lane = Lane::new(desc.priority, desc.capacity);
    lanes.lanes.insert(id, lane);
    drop(lanes);
    put(
        out,
        Instance::create(Object::new("dstorage queue", &QUEUE_VTABLE), Queue { id }),
    )
}

/// The title asks for 32 MiB and stops if this fails.
extern "system" fn set_staging_buffer_size(_: Factory, size: u32) -> HRESULT {
    tracing::info!(size, "dstorage: staging buffer size");
    if let Some(scheduler) = scheduler() {
        scheduler.lock().staging = u64::from(size);
    }
    S_OK
}

fn text(name: *const c_char) -> String {
    if name.is_null() {
        return String::new();
    }
    // SAFETY: a NUL-terminated name from the title.
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

static FACTORY_VTABLE: Methods<16> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),            // 0x18 (2020: queue creation)
    open_file as *const (),               // 0x20
    create_status_array as *const (),     // 0x28
    missing::<6> as *const (),            // 0x30 (2020: CPU affinity)
    missing::<7> as *const (),            // 0x38 (2020: debug flags)
    set_staging_buffer_size as *const (), // 0x40
    missing::<9> as *const (),
    create_queue as *const (), // 0x50
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

// Files.

fn next_file_generation() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

struct File {
    file: std::fs::File,
    /// Opened with `FILE_FLAG_OVERLAPPED` (`io`): read with `io::read_at`
    /// only, never through `std` (which cannot wait for such a read).
    overlapped: bool,
    /// Associated with `batch`'s completion port: its requests' reads are
    /// issued ahead when they are submitted.
    iocp: bool,
    /// A second handle of the file, unbuffered, for those reads
    /// (`batch::direct_handle`); closed with the file.
    direct: Option<std::os::windows::io::OwnedHandle>,
    /// Unique per-open generation for [`inflate_cache`] invalidation on close.
    generation: u64,
    /// Stable cross-session file identifier for [`disk_cache`] (0 if uncacheable).
    disk_id: u64,
}

impl Drop for File {
    fn drop(&mut self) {
        inflate_cache::purge_generation(self.generation);
    }
}

/// A reference on our file object at `file`, for a read of it in flight
/// (`batch`): its handle stays open until the read ends.
fn file_hold(file: usize) {
    add_ref_instance(file as *const Instance<File>);
}

/// Lets go of [`file_hold`]'s reference.
fn file_release(file: usize) {
    release(file as *mut Instance<File>);
}

/// `VICTORY_DSTORAGE_BCPACK_CACHE` (on by default; `=0` off): caches decoded
/// BCPack file-source outputs in L1 (`inflate_cache`) and L2 (`disk_cache`)
/// using collision-free domain-separated keys so repeated texture chunks skip
/// NVMe read, zlib inflate, and BCPack decode.
#[inline]
fn bcpack_cache_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_DSTORAGE_BCPACK_CACHE")
            .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false" | "no"))
    })
}

static BCPACK_CACHE_HITS: AtomicU64 = AtomicU64::new(0);

/// Returns `(L1 inflate_cache key, L2 disk_cache key)` for a file-source
/// request eligible for decoded-output caching (zlib-only, or BCPack when
/// [`bcpack_cache_on`] and GPU BCPack is off).
#[inline]
fn cache_keys_for_request(
    file: &File,
    request: &Request,
) -> (Option<inflate_cache::Key>, Option<disk_cache::DiskKey>) {
    let options = request.options;
    if options & MEMORY_SOURCE != 0 {
        return (None, None);
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let has_zlib = options & ZLIB != 0;
    let eligible = if bc == 0 {
        has_zlib
    } else {
        bcpack_cache_on() && !gpu_bcpack()
    };
    if !eligible {
        return (None, None);
    }
    let tag = if bc == 0 {
        0
    } else {
        (bc << 1) | u8::from(has_zlib)
    };
    let l1 = inflate_cache::qualifies(request.source_size, request.destination_size).then_some(
        inflate_cache::Key {
            generation: file.generation,
            offset: request.offset,
            source_size: request.source_size,
            dest_size: request.destination_size,
            tag,
        },
    );
    let disk_id = disk_cache::domain_file_id(file.disk_id, bc, has_zlib, request.intermediate_size);
    let l2 = (disk_id != 0 && disk_cache::qualifies(request.source_size, request.destination_size))
        .then_some(disk_cache::DiskKey {
            file_id: disk_id,
            offset: request.offset,
            src_size: request.source_size,
            dst_size: request.destination_size,
        });
    (l1, l2)
}

/// The read `batch` issues ahead for request `seq` of lane `lane` (priority
/// `class`), just submitted, if it qualifies: from a file on the engine's
/// port, with options a worker reads its source for, and no larger than the
/// engine reads whole. Anything else is read by its worker, as before.
fn prefetch_want(
    engine: &batch::Engine,
    request: &Request,
    lane: u64,
    class: usize,
    seq: u64,
) -> Option<batch::Want> {
    let options = request.options;
    if options & MEMORY_SOURCE != 0
        || options & !(ZLIB | BCPACK | PAGE_DESTINATION | MEMORY_SOURCE) != 0
        || request.source.is_null()
        || request.destination.is_null()
        || request.source_size == 0
        || u64::from(request.source_size) > engine.config().span
        || (options & (ZLIB | BCPACK) == 0 && request.source_size > request.destination_size)
    {
        return None;
    }
    request.offset.checked_add(u64::from(request.source_size))?;
    // SAFETY: a file source names our file object, which the title holds
    // until the request completes.
    let file = &unsafe { &*request.source.cast::<Instance<File>>() }.state;
    let (l1, l2) = cache_keys_for_request(file, request);
    if l1.is_some_and(|k| inflate_cache::contains(&k)) {
        return None;
    }
    if l2.is_some_and(|k| disk_cache::contains(&k)) {
        return None;
    }
    if !file.iocp {
        return None;
    }
    Some(batch::Want {
        seq,
        lane,
        class,
        handle: file
            .direct
            .as_ref()
            .map_or(file.file.as_raw_handle(), |d| d.as_raw_handle()) as usize,
        direct: file.direct.is_some(),
        file: request.source as usize,
        offset: request.offset,
        len: request.source_size,
    })
}

static FILE_VTABLE: Methods<8> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<File> as *const (),
    release::<File> as *const (),
    missing::<3> as *const (),
    missing::<4> as *const (),
    missing::<5> as *const (),
    missing::<6> as *const (),
    missing::<7> as *const (),
]);

// Status arrays.

struct StatusArray {
    entries: Box<[AtomicI32]>,
    /// Per-entry monotonic turn for [`ring_fifo`]: odd when enqueued, even
    /// once the title polls it and observes `E_PENDING` ([`Lanes::asked_for`]).
    /// Empty when [`ring_fifo`] is off.
    asked: Box<[AtomicU64]>,
}

impl StatusArray {
    fn new(capacity: usize, track_asked: bool) -> Self {
        StatusArray {
            entries: (0..capacity).map(|_| AtomicI32::new(S_OK)).collect(),
            asked: (0..if track_asked { capacity } else { 0 })
                .map(|_| AtomicU64::new(0))
                .collect(),
        }
    }

    fn turn() -> u64 {
        static TURN: AtomicU64 = AtomicU64::new(2);
        TURN.fetch_add(2, Ordering::Relaxed)
    }

    fn enqueued(&self, index: usize) -> bool {
        let Some(entry) = self.entries.get(index) else {
            return false;
        };
        if let Some(asked) = self.asked.get(index) {
            asked.store(Self::turn() | 1, Ordering::Release);
        }
        entry.store(E_PENDING, Ordering::Release);
        true
    }

    fn note_asked(&self, index: usize, seen: u64) {
        if seen & 1 != 0
            && let Some(asked) = self.asked.get(index)
        {
            let _ = asked.compare_exchange(seen, Self::turn(), Ordering::AcqRel, Ordering::Relaxed);
        }
    }

    fn result(&self, index: usize) -> HRESULT {
        let Some(entry) = self.entries.get(index) else {
            return E_INVALIDARG;
        };
        let seen = self.asked.get(index).map(|a| a.load(Ordering::Acquire));
        let result = entry.load(Ordering::Acquire);
        if result == E_PENDING
            && let Some(seen) = seen
        {
            self.note_asked(index, seen);
        }
        result
    }

    fn asked_at(&self, index: usize) -> Option<u64> {
        let v = self.asked.get(index)?.load(Ordering::Acquire);
        (v != 0 && v & 1 == 0).then_some(v)
    }
}

type Array = *mut Instance<StatusArray>;

/// The result of the requests before entry `index`: pending, the first
/// failure, or success.
extern "system" fn status_result(this: Array, index: u32) -> HRESULT {
    // SAFETY: an array we created and the title still holds.
    unsafe { &*this }.state.result(index as usize)
}

/// The title polls this (entry 0, a `Sleep(1)` loop) and never
/// reads the result itself. An entry not complete yet flushes the GPU
/// BCPack batcher's waiting requests ([`title_waits`]).
extern "system" fn is_complete(this: Array, index: u32) -> bool {
    let done = status_result(this, index) != E_PENDING;
    if !done {
        title_timeline::poll(Title::DstorageWait);
        title_waits();
    }
    done
}

static STATUS_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<StatusArray> as *const (),
    release::<StatusArray> as *const (),
    is_complete as *const (),   // 0x18
    status_result as *const (), // 0x20
]);

// Queues.

/// A queue object: its lane in the scheduler.
struct Queue {
    id: u64,
}

impl Drop for Queue {
    fn drop(&mut self) {
        close_lane(self.id);
    }
}

type QueueRef = *const Instance<Queue>;

/// Every queue's requests, run by a pool of workers.
struct Scheduler {
    lanes: Mutex<Lanes>,
    /// Requests to start, or staging space freed.
    work: Condvar,
    /// A request finished (for full queues and `close`).
    finished: Condvar,
}

/// Priority weights per class (low, normal, high and real-time), as the
/// console's: about 10x per level, counted against request sizes.
const PRIORITY_CLASSES: usize = 4;
const COST: [u64; PRIORITY_CLASSES] = [1000, 100, 10, 1];
/// The class of the real-time queues: one for each of the 16 slots of the
/// title's streaming ring, which it empties in the order it filled them, and
/// one for package reads it waits for.
const REALTIME: usize = 3;
/// Maximum real-time reads in a row that may jump ahead of the oldest ring
/// slot because the title is actively polling their status entry
/// ([`Lanes::asked_for`]).
const MAX_ASKED_FOR: usize = 3;
/// Maximum smaller requests allowed to bypass a staging-blocked leader before
/// pausing bypasses so in-flight staging drains.
const MAX_HOL_BYPASS: usize = 4;
/// The console's default staging buffer.
const STAGING: u64 = 32 << 20;

/// `VICTORY_DSTORAGE_RING_FIFO` (on by default; `=0` off): schedules real-time
/// queues (`priority == 2`) in submission order (`seq`) instead of round-robin
/// by bytes started (`lane.clock`), while letting status entries the title has
/// polled jump ahead (up to [`MAX_ASKED_FOR`] in a row). Prevents the title's
/// 16-slot streaming ring from stalling behind slot 0 while slots 1..15 finish
/// first, and aligns `Lanes::start` with `io_batch`'s `seq` prefetch order.
/// After VODKA (`e06be48`), LarpCity (`#3791`) and `DKSus17/Suspect`
/// (`a7c7a11`), all GPL-3.0-or-later.
fn ring_fifo() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_DSTORAGE_RING_FIFO").map_or(true, |v| v.trim() != "0")
    })
}

#[derive(Clone, Copy)]
struct BlockedWinner {
    lane: u64,
    seq: u64,
    bypasses: usize,
}

struct Lanes {
    lanes: HashMap<u64, Lane>,
    next_id: u64,
    /// Submission order over all queues.
    next_seq: u64,
    /// Bytes of staging held by running requests, and the limit.
    staged: u64,
    staging: u64,
    /// A start waited for staging space since the last finish.
    starved: bool,
    /// Weighted round robin: each class's virtual time (bytes × cost), and
    /// the time of the last start; within a class, the lane clock of the
    /// last start.
    clock: [u64; PRIORITY_CLASSES],
    now: u64,
    lane_now: [u64; PRIORITY_CLASSES],
    /// [`ring_fifo`] state: whether real-time queues drain FIFO by `seq`, and
    /// how many polled-ahead reads ran consecutively.
    ring_fifo: bool,
    ahead: usize,
    blocked: Option<BlockedWinner>,
    /// Since the last debug summary: requests, bytes written, time spent
    /// running them.
    done: (u64, u64, std::time::Duration),
    refused: u64,
    /// BCPack bytes written and time spent on them.
    bcpack: (u64, std::time::Duration),
    since: Option<std::time::Instant>,
    /// Since the last 10 s info line: requests, bytes written, and when it
    /// started.
    info: (u64, u64, Option<std::time::Instant>),
    /// Workers started.
    workers: usize,
    /// `VICTORY_VK_GPU_BCPACK`: requests whose batch the card has done,
    /// for the next free worker to unpack and complete (before it starts
    /// another read).
    gpu_done: VecDeque<GpuDecode>,
    /// Wave 18B: workers between a start and their relock after the read
    /// (counted whatever the switch; [`active_max`] reads it).
    active: usize,
    /// Starts a worker left to the running ones at [`active_max`] (since
    /// the last 10 s line).
    capped: u64,
    /// Wakes a submit left out because the bound had no room for them
    /// ([`Scheduler::wake`], since the last 10 s line).
    wakes_saved: u64,
}

/// `VICTORY_DSTORAGE_WAKE_TRIM` (on unless `0`): a submit wakes no more
/// workers than [`active_max`] leaves room for. Woken past the bound, a
/// worker only took the lanes' lock to count itself capped and wait again,
/// contending with the workers that run (the `lock_waits` of Wave 27B's
/// line); the running ones take the rest of the reads as they finish.
fn wake_trim() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_DSTORAGE_WAKE_TRIM").map_or(true, |v| v.trim() != "0")
    })
}

/// What finished reads wrote through views of our own and has not been told
/// yet, kept as each request left it: merged only when told
/// ([`Gathered::merged`], outside the lanes' lock), so a finish holds the
/// lock for a push rather than a merge of page maps.
#[derive(Default)]
struct Gathered {
    parts: Vec<super::xmem::Written>,
    /// Requests (or windows) in it.
    adds: u64,
}

impl Gathered {
    fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    fn push(&mut self, written: super::xmem::Written) {
        if !written.is_empty() {
            self.adds += written.counts().0;
            self.parts.push(written);
        }
    }

    /// Moves all of `other` behind what this holds.
    fn append(&mut self, other: &mut Gathered) {
        self.adds += std::mem::take(&mut other.adds);
        self.parts.append(&mut other.parts);
    }

    /// One `Written`, in order (call without the lanes' lock).
    fn merged(self) -> super::xmem::Written {
        let mut all = super::xmem::Written::default();
        for written in self.parts {
            all.merge(written);
        }
        all
    }
}

/// Wave 18B (`victory_gpu::w18b_opt`, lap-flippable): at most
/// `VICTORY_DSTORAGE_ACTIVE_MAX` workers (default 4; `0`: no bound) read and
/// decode at once; `None` with the switch off. Run 2072 (house-fast): 12
/// workers below normal priority burst to ~3 workers of wall time a 10 s
/// (zlib 1.23, BCPack 0.87, notices 0.72; most of it preempted), on a
/// processor the title's render threads already keep ~90% busy: the bursts
/// share cores with them through SMT whatever the priority. A worker past
/// the bound waits; the running ones take the next reads as they finish, so
/// requests still go in the scheduler's order. A worker unpacking a card
/// decode (`gpu_done`) is not bounded.
fn active_max() -> Option<usize> {
    static MAX: OnceLock<usize> = OnceLock::new();
    let max = *MAX.get_or_init(|| {
        // `VICTORY_DSTORAGE_ACTIVE_MAX`, else from the host's topology: 4 on
        // a 6-core CPU (`victory_mem::cpu`).
        victory_gpu::init_cpu_topology();
        victory_mem::cpu::threads(victory_mem::cpu::Pool::DstorageActiveMax)
    });
    (max > 0 && victory_gpu::w18b_opt()).then_some(max)
}

/// zero-popin (`VICTORY_DSTORAGE_IO_UNBOUND`, on unless `0`; a boot-time
/// switch): a worker waiting for a file read (its own `io::read_at`, or a
/// read issued ahead still in flight, `batch::Engine::take`) is not counted
/// against [`active_max`] meanwhile, and another worker is woken to decode
/// in its place. Run 2436 (vice-city-drive, Wave D exe): ~55% of reads
/// were not issued ahead (`missed` ~13.9k of 25k a 10 s), so the workers
/// read them themselves and ~1.45 of the 4 decode slots sat blocked on the
/// disk (`read_ms` 14.5 s a 10 s) while `capped` turned ~2,200 starts away;
/// the title's mip asks took 160-360 ms mean to complete in the drive (p90
/// up to 1 s). The bound is about the processor (decodes on cores the title
/// keeps busy); a blocked read uses none.
///
/// Measured (12-19, same-session pairs, bench-compare): in-route mip asks
/// complete in 108 ms mean against 155 (vice-city-drive 2447 vs 2453), lap
/// p99 -22..-29 ms there, city-drive within noise (p99 -7); p50 +0.6..+1.8
/// ms on every lap (under the 3 ms floor), with more draws on screen.
fn io_unbound() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_DSTORAGE_IO_UNBOUND").map_or(true, |v| v.trim() != "0")
    })
}

/// Workers inside a file-read wait ([`io_wait`]).
static IO_WAITING: AtomicUsize = AtomicUsize::new(0);
/// The scheduler once its workers run (for [`io_wait`]'s wake; never starts
/// them).
static RUNNING: OnceLock<&'static Scheduler> = OnceLock::new();

/// Held across a wait for a file read ([`io_unbound`]).
pub(super) struct IoWait(());

impl Drop for IoWait {
    fn drop(&mut self) {
        IO_WAITING.fetch_sub(1, Ordering::Relaxed);
    }
}

/// The caller is about to wait for a file read: it leaves the decode bound
/// until the guard drops, and one waiting worker is woken if a read is
/// queued. Never call it holding the batch engine's lock (the scheduler's
/// lock is taken here, and the scheduler takes the engine's under its own).
pub(super) fn io_wait() -> Option<IoWait> {
    if !io_unbound() || active_max().is_none() {
        return None;
    }
    IO_WAITING.fetch_add(1, Ordering::Relaxed);
    IO_WAITS.fetch_add(1, Ordering::Relaxed);
    if let Some(s) = RUNNING.get() {
        // Under the lock, so a worker that just found itself bounded is
        // either already waiting (and woken) or sees the new count.
        let lanes = s.lock();
        let queued = lanes.lanes.values().any(|l| !l.reads.is_empty());
        drop(lanes);
        if queued {
            s.work.notify_one();
        }
    }
    Some(IoWait(()))
}

/// Waits [`io_wait`] counted, since the last line.
static IO_WAITS: AtomicU64 = AtomicU64::new(0);

/// Running workers that count against [`active_max`].
fn decoding(active: usize) -> usize {
    active.saturating_sub(IO_WAITING.load(Ordering::Relaxed))
}

/// A queue's requests in the scheduler.
struct Lane {
    class: usize,
    capacity: usize,
    /// Bytes started, for round robin among the lanes of a class.
    clock: u64,
    /// Enqueued, not yet submitted.
    unsubmitted: Vec<Command>,
    /// Left out when the queue submitted itself, until the title's Submit:
    /// reads into physical pages and the status entries behind them.
    held: Vec<Command>,
    /// Submitted, by sequence number: reads not started, status entries
    /// not written, reads running, and failures not yet reported.
    reads: VecDeque<(u64, Request)>,
    /// When each of `reads` was submitted, in the same order (`latency`).
    read_at: VecDeque<std::time::Instant>,
    statuses: VecDeque<(u64, Status)>,
    running: BTreeSet<u64>,
    failures: BTreeMap<u64, HRESULT>,
    closed: bool,
    /// `VICTORY_VK_DS_BATCH_NOTIFY`: what finished reads wrote through
    /// views of our own, not yet told, and since when.
    written: Gathered,
    written_since: Option<std::time::Instant>,
    /// Ready to go, in this order ([`Scheduler::settle`]): the writes told,
    /// then the status entries written (in queue order), by one thread at
    /// a time (`flushing`), outside the lanes' lock.
    ready_written: Gathered,
    ready_statuses: Vec<(Status, HRESULT)>,
    flushing: bool,
}

// SAFETY: requests point into title memory and our own objects, which stay
// valid until the title has seen them complete; status arrays count their
// references atomically.
unsafe impl Send for Lane {}

/// A read a worker runs.
struct Job {
    lane: u64,
    seq: u64,
    request: Request,
    staging: u64,
    /// Its lane's priority class, and when the title submitted it
    /// (`latency`).
    class: usize,
    submitted: std::time::Instant,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Job {}

/// The scheduler, with its workers started on first use; `None` if not
/// even one worker could start.
fn scheduler() -> Option<&'static Scheduler> {
    static SCHEDULER: OnceLock<Option<Scheduler>> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let scheduler = SCHEDULER
        .get_or_init(|| {
            Some(Scheduler {
                lanes: Mutex::new(Lanes {
                    lanes: HashMap::new(),
                    next_id: 0,
                    next_seq: 0,
                    staged: 0,
                    staging: STAGING,
                    starved: false,
                    clock: [0; PRIORITY_CLASSES],
                    now: 0,
                    lane_now: [0; PRIORITY_CLASSES],
                    ring_fifo: ring_fifo(),
                    ahead: 0,
                    blocked: None,
                    done: Default::default(),
                    refused: 0,
                    bcpack: Default::default(),
                    since: None,
                    info: Default::default(),
                    workers: 0,
                    gpu_done: VecDeque::new(),
                    active: 0,
                    capped: 0,
                    wakes_saved: 0,
                }),
                work: Condvar::new(),
                finished: Condvar::new(),
            })
        })
        .as_ref()?;
    STARTED.call_once(|| {
        // `VICTORY_DSTORAGE_WORKERS=n`: n workers (1-64) instead of the
        // topology formula (capped to 4..=6 on <=12-LP CPUs to prevent
        // 6-core oversubscription, `bg_lps` 4..=16 on 8c+; `victory_mem::cpu`).
        victory_gpu::init_cpu_topology();
        let workers = victory_mem::cpu::threads(victory_mem::cpu::Pool::DstorageWorkers);
        let started = (0..workers)
            .filter(|i| {
                std::thread::Builder::new()
                    .name(format!("dstorage {i}"))
                    .spawn(|| work(scheduler))
                    .is_ok()
            })
            .count();
        tracing::info!(workers = started, "dstorage: workers");
        // Some more for reads that have waited too long.
        late::start(scheduler);
        // Logs the inflate engine once, at start.
        inflate_fast();
        WORKERS.store(started, Ordering::Relaxed);
        scheduler.lock().workers = started;
        let _ = RUNNING.set(scheduler);
    });
    Some(scheduler)
}

/// The lanes' lock, its holder at the ceiling (`victory_mem::ceiling`;
/// `VICTORY_DSTORAGE_CEILING`, on; `=0` off).
///
/// The workers run below normal, under the title's job threads, which keep every
/// processor of a 6-core PC busy, and each takes this lock four times or more a
/// read. The title's streaming takes it for each request it enqueues and at
/// each Submit. A worker that lost its processor with the lock held stopped all
/// of them, the late workers too, until the job threads left it one.
///
/// A worker that waits for work keeps the ceiling while it sleeps: it wakes
/// with the lock, and goes back to its own priority as it lets go.
struct Held<'a> {
    /// Let go first, then the priority.
    held: MutexGuard<'a, Lanes>,
    _up: Option<ceiling::Ceiling>,
}

impl<'a> Held<'a> {
    fn raise() -> Option<ceiling::Ceiling> {
        static ON: OnceLock<bool> = OnceLock::new();
        let on = *ON.get_or_init(|| {
            std::env::var("VICTORY_DSTORAGE_CEILING").map_or(true, |v| v.trim() != "0")
        });
        on.then(ceiling::raise)
    }

    /// Lets the lock go until `cv` is notified.
    fn wait(self, cv: &Condvar) -> Held<'a> {
        let Held { held, _up } = self;
        Held {
            held: cv.wait(held).unwrap_or_else(|e| e.into_inner()),
            _up,
        }
    }
}

impl std::ops::Deref for Held<'_> {
    type Target = Lanes;
    fn deref(&self) -> &Lanes {
        &self.held
    }
}

impl std::ops::DerefMut for Held<'_> {
    fn deref_mut(&mut self) -> &mut Lanes {
        &mut self.held
    }
}

impl Scheduler {
    fn lock(&self) -> Held<'_> {
        let up = Held::raise();
        // Wave 27B's line: a worker's wait for the lanes' lock, when it had
        // to wait (tried first: an uncontended take costs no clock read).
        match self.lanes.try_lock() {
            Ok(held) => return Held { held, _up: up },
            Err(std::sync::TryLockError::Poisoned(e)) => {
                return Held {
                    held: e.into_inner(),
                    _up: up,
                };
            }
            Err(std::sync::TryLockError::WouldBlock) => {}
        }
        let _title = (!prof::on_worker()).then(|| title_timeline::span(Title::DstorageWait));
        let started = std::time::Instant::now();
        let held = self.lanes.lock().unwrap_or_else(|e| e.into_inner());
        if prof::on_worker() {
            w27b::add(w27b::C::LockNs, started.elapsed().as_nanos() as u64);
            w27b::add(w27b::C::LockWaits, 1);
        }
        Held { held, _up: up }
    }

    /// Moves queue `id`'s enqueued commands to the workers and wakes them,
    /// after the lanes' lock is let go. Unless `VICTORY_DSTORAGE_IO=0`, one
    /// worker a read (after upstream PR #2427): a worker looks for a read
    /// under the lock before it waits, a worker that finishes starts the
    /// next itself, and a start refused for staging sets `starved`, which
    /// wakes them all at the next finish. Otherwise all of them, as before.
    fn submit_and_wake(&self, mut lanes: Held<'_>, id: u64) {
        let reads = lanes.submit(id);
        let lanes = self.settle(lanes, id);
        self.wake(lanes, reads);
    }

    /// The completion of a request a worker took ([`Lanes::start`]): its
    /// result, and with `VICTORY_VK_DS_BATCH_NOTIFY` what it wrote through
    /// views of our own, gathered (told before any status entry behind it
    /// is written). Callable from any thread: the seam for a decode that
    /// finishes elsewhere (a GPU BCPack decode would leave its request
    /// running and call this from its fence's completion, with its own
    /// writes). Returns the lanes' lock.
    fn complete(
        &self,
        job: &Job,
        result: Result<(), HRESULT>,
        written: super::xmem::Written,
        started: std::time::Instant,
    ) -> Held<'_> {
        // The engine hooks' streamed textures (`victory_gpu::mips_hooks`):
        // a read into a layer's region has landed, before the status entry
        // behind it is written.
        if job.request.options & PAGE_DESTINATION == 0 {
            victory_gpu::mips_hooks::landed(
                job.request.destination as usize,
                job.request.destination_size as usize,
                result.is_ok(),
            );
        }
        latency::done(job.class, job.submitted);
        let mut lanes = self.lock();
        let orphan = lanes.finish(job, result, written);
        if !orphan.is_empty() {
            drop(lanes);
            tell_batch(orphan);
            lanes = self.lock();
        }
        lanes.count(job, started);
        if std::mem::take(&mut lanes.starved) {
            self.work.notify_all();
        }
        let lanes = self.settle(lanes, job.lane);
        self.finished.notify_all();
        lanes
    }

    /// Tells what lane `id` has ready and then writes its ready status
    /// entries, outside the lock (the GPU side's notices take its own
    /// locks), until nothing is ready; one thread a lane at a time, so its
    /// status entries go in queue order, each after every write before it
    /// was told. Another thread's flush in progress picks up what this one
    /// readied. Takes and returns the lock.
    fn settle<'a>(&'a self, mut lanes: Held<'a>, id: u64) -> Held<'a> {
        loop {
            let Some(lane) = lanes.lanes.get_mut(&id) else {
                return lanes;
            };
            if lane.flushing || (lane.ready_written.is_empty() && lane.ready_statuses.is_empty()) {
                return lanes;
            }
            lane.flushing = true;
            let written = std::mem::take(&mut lane.ready_written);
            let statuses = std::mem::take(&mut lane.ready_statuses);
            drop(lanes);
            late::boost_for_settle();
            tell_batch(written.merged());
            BATCH[3].fetch_add(statuses.len() as u64, Ordering::Relaxed);
            for (status, hr) in &statuses {
                status.entry().store(*hr, Ordering::Release);
            }
            drop(statuses);
            lanes = self.lock();
            if let Some(lane) = lanes.lanes.get_mut(&id) {
                lane.flushing = false;
            }
            self.finished.notify_all();
        }
    }

    /// Wakes workers for `reads` reads just submitted (all of them when
    /// reads run one at a time, or there are as many reads as workers),
    /// letting the lock go first.
    fn wake(&self, mut lanes: Held<'_>, reads: usize) {
        let workers = lanes.workers;
        // With `VICTORY_DSTORAGE_WAKE_TRIM`, no more than the bound leaves
        // room for.
        let room = match active_max() {
            Some(max) if wake_trim() => max.saturating_sub(decoding(lanes.active)),
            _ => workers,
        };
        let wakes = reads.min(room);
        lanes.wakes_saved += (reads.min(workers) - wakes.min(workers)) as u64;
        drop(lanes);
        if !io::on() || (reads >= workers && room >= workers) {
            self.work.notify_all();
        } else {
            (0..wakes).for_each(|_| self.work.notify_one());
        }
    }
}

/// The walls trace (`VICTORY_WALLS_TRACE`): 0 or unset: off; 1: a line for
/// every read request that fails, with its file; 2: for every request (the
/// list of a launch's reads, by file and offset, is what a launch with the
/// first room's walls and one without are compared by).
fn walls_trace() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_WALLS_TRACE")
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .unwrap_or(0)
    })
}

/// The files opened, by the address of our file object, with their paths
/// (for the walls trace: a request names its file by that address).
static WALLS_FILES: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::new());

/// The walls trace's line for a request that is done.
fn walls_request(request: &Request, result: &Result<(), HRESULT>, started: std::time::Instant) {
    let level = walls_trace();
    if level == 0 || (level == 1 && result.is_ok()) {
        return;
    }
    let file = if request.options & MEMORY_SOURCE != 0 {
        "memory".to_string()
    } else {
        let files = WALLS_FILES.lock().unwrap_or_else(|e| e.into_inner());
        let source = request.source as usize;
        files
            .iter()
            .find(|f| f.0 == source)
            .map_or_else(|| "?".to_string(), |f| f.1.clone())
    };
    let hr = match result {
        Ok(()) => 0,
        Err(hr) => *hr as u32,
    };
    tracing::info!(
        file,
        offset = request.offset,
        source_size = request.source_size,
        destination_size = request.destination_size,
        to_pages = request.options & PAGE_DESTINATION != 0,
        options = format_args!("{:#x}", request.options),
        ms = started.elapsed().as_millis() as u64,
        ok = result.is_ok(),
        hr = format_args!("{hr:#010x}"),
        "walls trace: a read request is done"
    );
}

/// `VICTORY_DSTORAGE_PRIORITY` (on by default; `=0` off): the workers run
/// at `THREAD_PRIORITY_BELOW_NORMAL`. WPR at canal-pan (run 1750): the
/// workers' BCPack and inflate took ~11.4k samples, about a core, the
/// largest self function of the process was `bcpack::decode_lanes`, and at
/// normal priority a streaming burst competes with the title's render
/// workers and our submit chain on equal terms. Below normal they take the
/// processors the title leaves idle (Windows' starvation boost still runs a
/// ready worker that has waited about 4 s). Applied once, at the worker's
/// start: a boot-time switch.
///
/// `=2`: `THREAD_PRIORITY_HIGHEST`, the title's own threads' level (10).
/// WPR 12-19 (4K city drive, 6 s of a lap): the eleven workers ran
/// 10-42 ms a second each and were ready, waiting for a processor,
/// 52-143 ms: ~230 ms a second of work behind ~1,230 ms of waiting, with
/// every processor taken by threads at 9 and 10. Normal priority (8) is
/// still under those and changed nothing (run of the same day).
pub(super) fn worker_base_level() -> i32 {
    static LEVEL: OnceLock<i32> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        match std::env::var("VICTORY_DSTORAGE_PRIORITY")
            .as_deref()
            .map(str::trim)
        {
            Ok("0") => 0,
            Ok("2") => 2,
            _ => -1,
        }
    })
}

fn below_normal() {
    let level = worker_base_level();
    if level == 0 {
        return;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
        // SAFETY: a plain call on our own thread's pseudo-handle.
        unsafe { SetThreadPriority(GetCurrentThread(), level) };
    }
}

/// A worker: runs the next read of the most deserving queue.
fn work(scheduler: &'static Scheduler) {
    // `VICTORY_DISK_CORES=slow`: the workers leave the fast cores to the
    // title's threads (`victory_gpu::framelog::keep_on_slow_cores`; off by
    // default until it is measured).
    #[cfg(windows)]
    {
        static SLOW: OnceLock<bool> = OnceLock::new();
        if *SLOW.get_or_init(|| std::env::var_os("VICTORY_DISK_CORES").is_some_and(|v| v == "slow"))
        {
            victory_gpu::framelog::keep_on_slow_cores("dstorage worker");
        }
    }
    below_normal();
    late::register_normal_worker();
    prof::worker();
    let mut lanes = scheduler.lock();
    loop {
        // A request the card has done the lane stage of: unpacked and
        // completed first (it holds staging, and its queue waits on it).
        if let Some(decode) = lanes.gpu_done.pop_front() {
            drop(lanes);
            let cpu = prof::thread_cpu();
            if batch_notify() {
                GATHER.set(Some(super::xmem::Written::default()));
            }
            let result = decode.unpack();
            let written = GATHER.take().unwrap_or_default();
            prof::add_cpu(cpu, prof::thread_cpu());
            walls_request(&decode.job.request, &result, decode.started);
            lanes = scheduler.complete(&decode.job, result, written, decode.started);
            continue;
        }
        // Wave 18B: past the bound, the running workers take the reads.
        let bounded = active_max().is_some_and(|max| decoding(lanes.active) >= max);
        if bounded {
            lanes.capped += 1;
        }
        let Some(job) = (if bounded { None } else { lanes.start() }) else {
            lanes = lanes.wait(&scheduler.work);
            continue;
        };
        lanes = run(scheduler, lanes, job);
    }
}

/// Runs a started read on this worker, to its end or until the card's batcher
/// has it: outside the lanes' lock, counted in `active`. Takes and returns the
/// lock.
fn run<'a>(scheduler: &'a Scheduler, mut lanes: Held<'a>, job: Job) -> Held<'a> {
    lanes.active += 1;
    drop(lanes);
    let _job_guard = late::NormalJobGuard::start(job.submitted);
    let started = std::time::Instant::now();
    let cpu = prof::thread_cpu();
    if batch_notify() {
        GATHER.set(Some(super::xmem::Written::default()));
    }
    // Its read may have been issued ahead (`batch`): taken where the
    // request reads its source; dropped after if it was not.
    if job.request.options & MEMORY_SOURCE == 0 {
        batch::claim(job.seq, job.request.offset, job.request.source as usize);
    }
    RUNNING_READS.fetch_add(1, Ordering::Relaxed);
    let result = execute(&job.request);
    RUNNING_READS.fetch_sub(1, Ordering::Relaxed);
    batch::unclaim();
    let written = GATHER.take().unwrap_or_default();
    // `VICTORY_VK_GPU_BCPACK`: read (and inflated), its lane stage
    // handed to the card's next batch; the request stays running.
    let result = match result {
        Ok(Some(deferred)) => match gpu_batcher() {
            Some(batcher) => {
                prof::add_cpu(cpu, prof::thread_cpu());
                batcher.push(GpuDecode {
                    job,
                    started,
                    deferred,
                    card: Card::Nothing,
                    early: false,
                });
                let mut lanes = scheduler.lock();
                lanes.active -= 1;
                return lanes;
            }
            // No batcher thread: decoded here after all.
            None => deferred.decode_on_cpu(&job.request),
        },
        Ok(None) => Ok(()),
        Err(hr) => Err(hr),
    };
    prof::add_cpu(cpu, prof::thread_cpu());
    walls_request(&job.request, &result, started);
    let mut lanes = scheduler.complete(&job, result, written, started);
    lanes.active -= 1;
    lanes
}

/// `VICTORY_VK_DS_BATCH_NOTIFY=1` (default 0): a request's writes through
/// views of our own (physical-page destinations, and plain ones written
/// through a view, `VICTORY_VK_DS_PLAIN_VIEW`) are not told the GPU side
/// one request at a time but gathered on their queue, merged, and told
/// once, strictly before the next status entry behind them is written (or
/// when the queue has nothing left running, or after 50 ms or 1024
/// requests). A texture streamed in many 64 KiB requests is then told
/// whole, once, not once a request while the rest of it is still coming.
fn batch_notify() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // Always on (Stage 0 cleanup, runs 2072..2089).
        tracing::info!("dstorage: page writes told in batches, before their status entries");
        true
    })
}

/// Always on since the Stage 0 cleanup (runs 2072..2089): a plain destination (a title
/// address) that lies wholly in one view of physical pages is written
/// through a view of our own, as physical-page destinations are, instead
/// of at the title's address (where the GPU side's guards fault on it),
/// and told as they are.
fn plain_view() -> bool {
    true
}

/// `VICTORY_VK_GPU_BCPACK=1` (default 0; B2 Phase 2a): under the vk
/// backend, BCPack's lane stage (the rANS lanes, 70-80% of a CPU decode) of
/// requests that fit runs on the card, many requests a dispatch. A worker
/// reads (and inflates) the request and hands it to the batcher thread
/// ([`gpu_batcher`]), which sends a batch at [`GPU_FLUSH`] requests or once
/// its oldest has waited [`GPU_AGE`]; the next free worker unpacks the
/// card's records into the destination (`bcpack::unpack_records`, the
/// other 20-30%) and completes the request ([`Scheduler::complete`]). A
/// request the card refuses or finds corrupt is decoded on the CPU, as
/// before, and so is one that arrives while the workers are not backed up
/// (`gpu_busy_enough`). With [`gpu_unpack`], the card unpacks too and the
/// worker only copies the blocks in.
fn gpu_bcpack() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_GPU_BCPACK").is_ok_and(|v| v.trim() == "1"))
}

/// `VICTORY_VK_GPU_BCPACK_UNPACK=1` (default 0; B2 Phase 2b): with
/// `VICTORY_VK_GPU_BCPACK`, the card unpacks the records too (beside the
/// lanes, in the same workgroups) and hands back the BC blocks, which the
/// worker copies into the destination: no `bcpack::unpack_records` on the
/// CPU. A 32-request batch of 64 KiB takes ~7.5-8 ms on the card that way,
/// ~4.7-5.7 ms for the records alone (RTX 5070 Ti), the workers then
/// unpacking in parallel; off until an A/B says which wins.
#[cfg(not(test))]
fn gpu_unpack() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_VK_GPU_BCPACK_UNPACK").is_ok_and(|v| v.trim() == "1");
        if on && gpu_bcpack() {
            tracing::info!("dstorage: the card unpacks BCPack's records too (BC blocks back)");
        }
        on
    })
}

/// Workers started (0 until they are).
static WORKERS: AtomicUsize = AtomicUsize::new(0);
/// Workers running a read (`execute`), the one asking included.
static RUNNING_READS: AtomicUsize = AtomicUsize::new(0);

/// `VICTORY_VK_GPU_BCPACK_BUSY=n` (default: half the workers, rounded up):
/// a request goes to the card only while at least `n` other reads are
/// running; `0`: always. The card's lane stage pays a batch's wait and a
/// whole dispatch (milliseconds) where the CPU decodes a 64 KiB request in
/// well under one, so it only pays while the workers are backed up (runs
/// 1605/1606: `house static`, ~10 GPU requests a second, regressed 39.0 ->
/// 47.7 ms; `lot fast`, saturated, gained 2.1 ms).
#[cfg(not(test))]
fn gpu_busy_enough() -> bool {
    static AT: OnceLock<Option<usize>> = OnceLock::new();
    let at = AT
        .get_or_init(|| {
            let at = std::env::var("VICTORY_VK_GPU_BCPACK_BUSY")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok());
            tracing::info!(
                busy = ?at,
                "dstorage: GPU BCPack while this many other reads run (None: half the workers)"
            );
            at
        })
        .unwrap_or_else(|| WORKERS.load(Ordering::Relaxed).div_ceil(2).max(1));
    RUNNING_READS.load(Ordering::Relaxed) > at
}

/// A batch is sent at this many requests ...
const GPU_FLUSH: usize = 32;

/// ... or once its oldest request has waited this long
/// (`VICTORY_VK_GPU_BCPACK_AGE_US`, default 1500 µs; v1 sent at 300 µs,
/// about 8 requests a batch, one batch in flight: with v2's lanes several
/// batches are on the card at once, so a fuller batch holds no lane up) ...
fn gpu_age() -> std::time::Duration {
    static AGE: OnceLock<std::time::Duration> = OnceLock::new();
    *AGE.get_or_init(|| {
        let us = std::env::var("VICTORY_VK_GPU_BCPACK_AGE_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|us| (1..=100_000).contains(us))
            .unwrap_or(1500);
        std::time::Duration::from_micros(us)
    })
}

/// ... or once its streams fill 3/4 of a lane's input ...
fn gpu_bytes_cap() -> usize {
    match victory_gpu::bcpack_gpu_lane_input_bytes() {
        0 => usize::MAX,
        n => n / 4 * 3,
    }
}

/// ... or at once while the title waits on a status entry
/// (`VICTORY_VK_GPU_BCPACK_URGENT`, default 1): it polls `is_complete` on
/// an entry not yet written ([`title_waits`]).
fn gpu_urgent_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_GPU_BCPACK_URGENT").map_or(true, |v| v.trim() != "0")
    })
}

/// Requests waiting for the batcher's next batch.
static GPU_WAITING: AtomicUsize = AtomicUsize::new(0);
/// The title waited on a status entry since the batcher last looked.
static GPU_URGENT: AtomicBool = AtomicBool::new(false);

/// The title polled a status entry that is not complete: while requests
/// wait for a batch, the batcher sends at once (once per wait).
fn title_waits() {
    if GPU_WAITING.load(Ordering::Relaxed) == 0
        || !gpu_urgent_on()
        || GPU_URGENT.swap(true, Ordering::AcqRel)
    {
        return;
    }
    if let Some(Some(b)) = GPU_BATCHER.get() {
        b.more.notify_one();
    }
}

/// GPU BCPack v2, since the last 10 s line: batches sent full, at their
/// age, at the bytes cap, and urgently; ns from send to done (summed) and
/// batches done; requests completed early (`VICTORY_VK_DS_EARLY`), early
/// offers refused, raw reads completed early (`VICTORY_VK_DS_RAW_VRAM`);
/// `VICTORY_VK_GPU_BCPACK_CHECK`: batches checked, streams that differed,
/// bytes compared; the completer's backlog at its deepest.
static GPU_V2: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

fn v2(i: usize, n: u64) {
    GPU_V2[i].fetch_add(n, Ordering::Relaxed);
}

/// The 10 s line's v2 figures (see [`GPU_V2`]); resets them.
fn gpu_v2_line() -> String {
    let g: Vec<u64> = GPU_V2
        .iter()
        .map(|n| n.swap(0, Ordering::Relaxed))
        .collect();
    let mut line = format!(
        " gpu_v2_sent_full={} gpu_v2_sent_age={} gpu_v2_sent_bytes={} gpu_v2_sent_urgent={} gpu_v2_done_ms={:.2} gpu_v2_backlog_most={}",
        g[0],
        g[1],
        g[2],
        g[3],
        g[4] as f64 / 1e6 / g[5].max(1) as f64,
        g[12]
    );
    if g[6] + g[7] + g[11] != 0 {
        line += &format!(
            " ds_early={} ds_early_refused={} ds_raw_early={}",
            g[6], g[11], g[7]
        );
    }
    if gpu_check_every() != 0 {
        line += &format!(
            " bcpack_check_batches={} bcpack_check_mismatches={} bcpack_check_mb={:.1}",
            g[8],
            g[9],
            g[10] as f64 / 1e6
        );
    }
    line + &victory_gpu::bcpack_census_save()
}

/// `VICTORY_VK_GPU_BCPACK_CHECK=n` (default 0, off): every n-th batch the
/// card made is decoded on the CPU too and compared byte for byte (the
/// line's `bcpack_check_*`; the gate is 0 mismatches).
fn gpu_check_every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_GPU_BCPACK_CHECK")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0)
    })
}

/// A BCPack request read (and inflated) for the card: its stream and the
/// blocks of its destination.
struct Deferred {
    bc: u8,
    src: Vec<u8>,
    blocks: usize,
    tables: &'static Tables,
}

impl Deferred {
    /// The whole decode on this thread, into the destination.
    fn decode_on_cpu(&self, request: &Request) -> Result<(), HRESULT> {
        self.write_to_destination(request, &Card::Nothing)
    }

    /// Into the request's destination: copies the card's blocks, unpacks
    /// its records, or decodes the stream whole without either.
    fn write_to_destination(&self, request: &Request, card: &Card) -> Result<(), HRESULT> {
        let size = request.destination_size as usize;
        let mut copied = false;
        into_destination(request, size, |out| {
            let n = out.len();
            prof::timed(prof::decode_phase(true), n, || match card {
                Card::Blocks(blocks, _) if blocks.len() == n => {
                    out.copy_from_slice(blocks);
                    copied = true;
                    Ok(())
                }
                Card::Records(records) => {
                    bcpack::unpack_records(self.bc, records, out, self.tables)
                }
                _ => bcpack::decode(self.bc, &self.src, out, self.tables),
            })
            .map(|()| n)
            .map_err(|e| request_failed(request, INVALID_DATA, &e.to_string()))
        })?;
        // `VICTORY_VK_GPU_BCPACK_DIRECT`: the blocks are in title memory;
        // the card's copy is offered to the texture upload that follows
        // (victory-vk `produced`), once the write is told.
        if let Card::Blocks(blocks, slot) = card {
            offer(request, blocks.len(), copied, *slot);
        }
        if request.options & PAGE_DESTINATION == 0 && !request.destination.is_null() {
            victory_gpu::bcpack_census_note_write(request.destination as usize, size, self.bc);
        }
        Ok(())
    }

    /// `VICTORY_VK_GPU_BCPACK_CHECK`: the card's result against the CPU's
    /// decode; `Some(bytes compared)` if it matches, `None` if it differs
    /// (nothing to compare: `Some(0)`).
    fn check(&self, card: &Card) -> Option<usize> {
        match card {
            Card::Blocks(blocks, _) => {
                let mut want = vec![0u8; blocks.len()];
                if bcpack::decode(self.bc, &self.src, &mut want, self.tables).is_err() {
                    return Some(0);
                }
                (want == *blocks).then_some(blocks.len())
            }
            Card::Records(records) => {
                let layout = Layout::of(self.bc)?;
                let mut want = vec![0u8; records.len()];
                if bcpack::decode_lanes(&layout, &self.src, self.blocks, &mut want, self.tables)
                    .is_err()
                {
                    return Some(0);
                }
                (want == *records).then_some(records.len())
            }
            Card::Nothing => Some(0),
        }
    }
}

/// Where a card-decoded request's blocks may be offered to the texture
/// uploads ([`victory_gpu::bcpack_produced`]).
#[derive(Debug, PartialEq, Eq)]
enum OfferAt {
    /// A plain destination: its title address.
    Plain(usize),
    /// Physical pages: the byte offset in the first page and the page
    /// numbers the destination spans (copied out of the title's list).
    Pages(usize, Vec<usize>),
}

/// [`OfferAt`] for a request whose `len` bytes of blocks were `copied` into
/// its destination, or why not.
fn offer_at(request: &Request, len: usize, copied: bool) -> Result<OfferAt, prof::OfferSkip> {
    use prof::OfferSkip as Skip;
    if !copied || len == 0 || len != request.destination_size as usize {
        return Err(Skip::Partial);
    }
    if request.destination.is_null() {
        return Err(Skip::NoVa);
    }
    if request.options & PAGE_DESTINATION == 0 {
        return Ok(OfferAt::Plain(request.destination as usize));
    }
    let offset = (request.page_offset & 0xffff) as usize;
    // SAFETY: the title passes a page number per 64 KiB of destination
    // (as `into_destination` reads it), valid until the request completes.
    let pages = unsafe {
        std::slice::from_raw_parts(
            request.destination.cast::<usize>(),
            (offset + len).div_ceil(PAGE),
        )
    };
    Ok(OfferAt::Pages(offset, pages.to_vec()))
}

/// Offers a card-decoded request's blocks (`len` bytes, `slot` in the
/// slab) at every title span showing its destination, counting why not.
/// After the request's write is told: at once if it was (the plain and
/// page paths tell before they return), or at the end of its batched
/// notification (`VICTORY_VK_DS_BATCH_NOTIFY`, which would otherwise
/// drop the entry as a newer write of the same bytes).
fn offer(request: &Request, len: usize, copied: bool, slot: Option<victory_gpu::BcpackSlot>) {
    let Some(slot) = slot else {
        prof::gpu_offer_skip(prof::OfferSkip::NoSlot);
        return;
    };
    let at = match offer_at(request, len, copied) {
        Ok(at) => at,
        Err(why) => {
            prof::gpu_offer_skip(why);
            return;
        }
    };
    let make = move || match at {
        OfferAt::Plain(va) => {
            if !slot.aligned_for(va) {
                prof::gpu_offer_skip(prof::OfferSkip::Unaligned);
                return;
            }
            prof::gpu_produced(victory_gpu::bcpack_produced(va, len, slot));
        }
        OfferAt::Pages(offset, pages) => {
            let spans = super::xmem::shown_spans(&pages, offset, len);
            if spans.is_empty() {
                prof::gpu_offer_skip(prof::OfferSkip::NoVa);
                return;
            }
            let (mut kept, mut tried) = (false, false);
            for (va, at, bytes) in spans {
                let Some(sub) = slot.sub(at, bytes) else {
                    continue;
                };
                if !sub.aligned_for(va) {
                    continue;
                }
                tried = true;
                kept |= victory_gpu::bcpack_produced(va, bytes, sub);
            }
            if !tried {
                prof::gpu_offer_skip(prof::OfferSkip::Unaligned);
                return;
            }
            prof::gpu_produced(kept);
            if kept {
                prof::gpu_produced_pages();
            }
        }
    };
    let deferred = GATHER.with_borrow_mut(|g| match g.as_mut() {
        Some(w) => {
            w.after_notify(Box::new(make));
            None
        }
        None => Some(make),
    });
    match deferred {
        Some(make) => make(),
        None => prof::gpu_offer_deferred(),
    }
}

/// What the card made of a request.
enum Card {
    /// Nothing (refused, corrupt, or the card is gone): decoded whole on
    /// the CPU.
    Nothing,
    /// Its lane records: unpacked on the CPU (`bcpack::unpack_records`).
    Records(Vec<u8>),
    /// Its BC blocks ([`gpu_unpack`]): copied into the destination; with
    /// their slot in the card's slab (`VICTORY_VK_GPU_BCPACK_DIRECT`),
    /// offered to the texture uploads once written.
    Blocks(Vec<u8>, Option<victory_gpu::BcpackSlot>),
}

/// A request the card decodes: running, held by the batcher until its
/// batch is sent, then by the completer until it is done, then in
/// [`Lanes::gpu_done`]. `early`: completed at its batch's send
/// (`VICTORY_VK_DS_EARLY`): nothing more to do.
struct GpuDecode {
    job: Job,
    started: std::time::Instant,
    deferred: Deferred,
    card: Card,
    early: bool,
}

impl GpuDecode {
    /// Into the destination (on a worker).
    fn unpack(&self) -> Result<(), HRESULT> {
        if matches!(self.card, Card::Nothing) {
            prof::gpu_cpu_decode();
        }
        self.deferred
            .write_to_destination(&self.job.request, &self.card)
    }
}

/// The batcher's queue: requests waiting for the next batch.
struct GpuBatcher {
    waiting: Mutex<Vec<(GpuDecode, std::time::Instant)>>,
    more: Condvar,
}

impl GpuBatcher {
    fn push(&self, decode: GpuDecode) {
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        waiting.push((decode, std::time::Instant::now()));
        GPU_WAITING.fetch_add(1, Ordering::Relaxed);
        if waiting.len() == 1 || waiting.len() >= GPU_FLUSH {
            self.more.notify_one();
        }
    }
}

static GPU_BATCHER: OnceLock<Option<GpuBatcher>> = OnceLock::new();

/// The batcher, its thread started on first use; `None` if it could not
/// start (the CPU decodes).
fn gpu_batcher() -> Option<&'static GpuBatcher> {
    GPU_BATCHER
        .get_or_init(|| {
            let started = std::thread::Builder::new()
                .name("dstorage gpu".into())
                .spawn(|| {
                    // Waits for this initialisation to end (`get_or_init`).
                    if let (Some(batcher), Some(scheduler)) = (gpu_batcher(), scheduler()) {
                        run_batches(batcher, scheduler);
                    }
                });
            match started {
                Ok(_) => {
                    #[cfg(not(test))]
                    victory_gpu::bcpack_set_title_writer(early_title_write);
                    Some(GpuBatcher {
                        waiting: Mutex::new(Vec::new()),
                        more: Condvar::new(),
                    })
                }
                Err(e) => {
                    tracing::warn!("dstorage: no GPU BCPack batcher ({e}); the CPU decodes");
                    None
                }
            }
        })
        .as_ref()
}

/// A batch on its way: its requests, what the card was given, and when.
struct Sent {
    batch: Vec<GpuDecode>,
    sent: GpuSent,
    at: std::time::Instant,
}

/// What [`gpu_send`] did with a batch.
enum GpuSent {
    /// On the card's lanes (blocks or records): [`gpu_finish`] waits.
    #[cfg(not(test))]
    Card(victory_gpu::BcpackInFlight, bool),
    /// Done already (`None`: the card is not available; tests: the CPU's
    /// stand-in).
    Done(Option<Vec<Card>>),
}

/// The batcher thread (GPU BCPack v2): gathers a batch (at [`GPU_FLUSH`]
/// requests, [`gpu_age`], [`gpu_bytes_cap`], or [`title_waits`]), sends it
/// to the card's lanes, which blocks only while every lane is busy, and
/// hands it to the completer thread, "dstorage gpu done", which waits for
/// the card in send order and hands the requests to the workers.
fn run_batches(batcher: &GpuBatcher, scheduler: &'static Scheduler) {
    let (tx, rx) = std::sync::mpsc::channel::<Sent>();
    let backlog = std::sync::Arc::new(AtomicUsize::new(0));
    let done_backlog = backlog.clone();
    let completer = std::thread::Builder::new()
        .name("dstorage gpu done".into())
        .spawn(move || {
            for s in rx {
                done_backlog.fetch_sub(1, Ordering::Relaxed);
                complete_batch(s, scheduler);
            }
        });
    // Without a completer thread, each batch is finished here.
    let tx = match completer {
        Ok(_) => Some(tx),
        Err(e) => {
            tracing::warn!(
                "dstorage: no GPU BCPack completer thread ({e}); batches finish one at a time"
            );
            None
        }
    };
    loop {
        let mut waiting = batcher.waiting.lock().unwrap_or_else(|e| e.into_inner());
        while waiting.is_empty() {
            waiting = batcher
                .more
                .wait(waiting)
                .unwrap_or_else(|e| e.into_inner());
        }
        let (age, cap) = (gpu_age(), gpu_bytes_cap());
        let why = loop {
            if waiting.len() >= GPU_FLUSH {
                break 0;
            }
            let bytes: usize = waiting.iter().map(|(d, _)| d.deferred.src.len()).sum();
            if bytes >= cap {
                break 2;
            }
            if GPU_URGENT.swap(false, Ordering::AcqRel) {
                break 3;
            }
            let left = age.saturating_sub(waiting[0].1.elapsed());
            if left.is_zero() {
                break 1;
            }
            waiting = batcher
                .more
                .wait_timeout(waiting, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        };
        v2(why, 1);
        let n = waiting.len().min(GPU_FLUSH);
        let mut batch: Vec<GpuDecode> = waiting.drain(..n).map(|(d, _)| d).collect();
        GPU_WAITING.fetch_sub(n, Ordering::Relaxed);
        drop(waiting);
        let streams: Vec<victory_gpu::BcpackStream> = batch
            .iter()
            .map(|d| victory_gpu::BcpackStream {
                bc: d.deferred.bc,
                src: &d.deferred.src,
                blocks: d.deferred.blocks,
            })
            .collect();
        let tables = batch[0].deferred.tables;
        let at = std::time::Instant::now();
        // A panic in the card's path must not strand the batch's requests
        // (they would never complete): they go to the CPU instead.
        let sent =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| gpu_send(tables, &streams)))
                .unwrap_or_else(|_| {
                    tracing::warn!(
                        requests = streams.len(),
                        "dstorage: the GPU BCPack batch panicked; the CPU decodes it"
                    );
                    GpuSent::Done(None)
                });
        drop(streams);
        early_complete(&mut batch, &sent, scheduler);
        let s = Sent { batch, sent, at };
        match &tx {
            Some(tx) => {
                let depth = backlog.fetch_add(1, Ordering::Relaxed) + 1;
                GPU_V2[12].fetch_max(depth as u64, Ordering::Relaxed);
                if let Err(e) = tx.send(s) {
                    backlog.fetch_sub(1, Ordering::Relaxed);
                    complete_batch(e.0, scheduler);
                }
            }
            None => complete_batch(s, scheduler),
        }
    }
}

/// The completer's part (in send order): waits for the card, puts what it
/// made beside each request, and hands the requests to the workers.
fn complete_batch(s: Sent, scheduler: &'static Scheduler) {
    let Sent {
        mut batch,
        sent,
        at,
    } = s;
    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| gpu_finish(sent)))
        .unwrap_or_else(|_| {
            tracing::warn!(
                requests = batch.len(),
                "dstorage: finishing a GPU BCPack batch panicked; the CPU decodes it"
            );
            None
        });
    let took = at.elapsed();
    let bytes: u64 = batch
        .iter()
        .map(|d| u64::from(d.job.request.destination_size))
        .sum();
    prof::gpu_batch(batch.len(), bytes, took);
    v2(4, took.as_nanos() as u64);
    v2(5, 1);
    if let Some(made) = made {
        for (d, c) in batch.iter_mut().zip(made) {
            d.card = c;
        }
    }
    gpu_check(&batch);
    // Completed at the send already: nothing more (title memory is not
    // written; the slab holds the bytes).
    batch.retain(|d| !d.early);
    // One worker a request, not all of them (a worker that finishes
    // looks at `gpu_done` before it waits).
    let n = batch.len();
    if n == 0 {
        return;
    }
    let mut lanes = scheduler.lock();
    lanes.gpu_done.extend(batch);
    let workers = lanes.workers;
    drop(lanes);
    if n >= workers {
        scheduler.work.notify_all();
    } else {
        (0..n).for_each(|_| scheduler.work.notify_one());
    }
}

/// `VICTORY_VK_GPU_BCPACK_CHECK`: every n-th batch compared with the CPU.
fn gpu_check(batch: &[GpuDecode]) {
    let every = gpu_check_every();
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if every == 0 || !SEEN.fetch_add(1, Ordering::Relaxed).is_multiple_of(every) {
        return;
    }
    v2(8, 1);
    for d in batch {
        match d.deferred.check(&d.card) {
            Some(bytes) => v2(10, bytes as u64),
            None => {
                v2(9, 1);
                tracing::warn!(
                    bc = d.deferred.bc,
                    destination_size = d.job.request.destination_size,
                    "bcpack check: the card's result differs from the CPU's"
                );
            }
        }
    }
}

/// Whether the card takes a request's lane stage (`VICTORY_VK_GPU_BCPACK`
/// on, the vk backend's decoder made, the stream fits a batch).
#[cfg(not(test))]
fn gpu_takes(request: &Request, tables: &'static Tables, bc: u8, src_len: usize) -> bool {
    gpu_bcpack()
        && gpu_busy_enough()
        && victory_gpu::bcpack_gpu_takes(tables, bc, src_len, request.destination_size as usize)
}

/// Tests have no card: requests tagged [`tests::GPU_TAG`] go through the
/// batcher, the card's work done on the CPU ([`gpu_send`]).
#[cfg(test)]
fn gpu_takes(request: &Request, _: &'static Tables, _: u8, _: usize) -> bool {
    request.tag == tests::GPU_TAG
}

/// A batch to the card's lanes: blocks ([`gpu_unpack`]) or records.
#[cfg(not(test))]
fn gpu_send(tables: &'static Tables, streams: &[victory_gpu::BcpackStream]) -> GpuSent {
    let blocks = gpu_unpack();
    match victory_gpu::bcpack_gpu_submit(tables, streams, blocks) {
        Some(f) => GpuSent::Card(f, blocks),
        None => GpuSent::Done(None),
    }
}

/// The card's work, on the CPU: even streams' blocks, odd streams' records
/// (both paths of [`Deferred::into_destination`]; a stream that fails:
/// [`Card::Nothing`], as the card reports a corrupt one).
#[cfg(test)]
fn gpu_send(tables: &'static Tables, streams: &[victory_gpu::BcpackStream]) -> GpuSent {
    let made = |(i, s): (usize, &victory_gpu::BcpackStream)| {
        let layout = Layout::of(s.bc)?;
        if i % 2 == 0 {
            let mut blocks = vec![0u8; s.blocks * layout.block];
            bcpack::decode(s.bc, s.src, &mut blocks, tables).ok()?;
            Some(Card::Blocks(blocks, None))
        } else {
            let mut records = vec![0u8; s.blocks * layout.stride()];
            bcpack::decode_lanes(&layout, s.src, s.blocks, &mut records, tables).ok()?;
            Some(Card::Records(records))
        }
    };
    GpuSent::Done(Some(
        streams
            .iter()
            .enumerate()
            .map(|x| made(x).unwrap_or(Card::Nothing))
            .collect(),
    ))
}

/// What the card made of a batch, once done (`None`: not available).
fn gpu_finish(sent: GpuSent) -> Option<Vec<Card>> {
    match sent {
        #[cfg(not(test))]
        GpuSent::Card(f, blocks) => Some(
            f.finish()
                .into_iter()
                .map(|m| match m {
                    None => Card::Nothing,
                    Some((b, slot)) if blocks => Card::Blocks(b, slot),
                    Some((r, _)) => Card::Records(r),
                })
                .collect(),
        ),
        GpuSent::Done(made) => made,
    }
}

/// The title address of a request's destination if it may complete early
/// with `len` bytes the card holds (`VICTORY_VK_DS_EARLY`, conditions (b)
/// of T2.5 part 3): a plain destination, all of it, in whole 64 KiB guard
/// units.
fn early_target(request: &Request, len: usize) -> Option<usize> {
    let va = request.destination as usize;
    (request.options & PAGE_DESTINATION == 0
        && va != 0
        && len != 0
        && len == request.destination_size as usize
        && va.is_multiple_of(PAGE)
        && len.is_multiple_of(PAGE))
    .then_some(va)
}

/// `VICTORY_VK_DS_EARLY=1` (default 0; T2.5 part 3; live only with
/// `VICTORY_VK_GPU_BCPACK_DIRECT` and the guards' fault path calling
/// victory-vk's `produced::cpu_touch`, see `produced`): a request of a
/// batch of blocks completes as soon as the batch is sent, if its
/// destination is an [`early_target`] of a shape the census allowlist
/// names. Its title memory is not written: the GPU side is told the bytes
/// change (the textures re-upload, from the slab, after the decoder's
/// batch) and the slab holds them until something needs title memory.
fn early_complete(batch: &mut [GpuDecode], sent: &GpuSent, scheduler: &'static Scheduler) {
    #[cfg(not(test))]
    {
        let GpuSent::Card(f, true) = sent else {
            return;
        };
        if !victory_gpu::bcpack_gpu_early() {
            return;
        }
        for (d, slot) in batch.iter_mut().zip(f.slots()) {
            let Some(slot) = slot else {
                continue;
            };
            let Some(va) = early_target(&d.job.request, slot.len()) else {
                continue;
            };
            if !slot.aligned_for(va) {
                continue;
            }
            victory_gpu::title_memory_written(va, slot.len());
            if !victory_gpu::bcpack_produced_early(va, slot.len(), slot, d.deferred.bc) {
                v2(11, 1);
                continue;
            }
            d.early = true;
            v2(6, 1);
            walls_request(&d.job.request, &Ok(()), d.started);
            drop(scheduler.complete(&d.job, Ok(()), Default::default(), d.started));
        }
    }
    #[cfg(test)]
    let _ = (batch, sent, scheduler);
}

/// An early destination's bytes into title memory (its copy-back, from
/// victory-gpu's materialiser), as [`into_destination`] writes a plain
/// destination.
#[cfg(not(test))]
fn early_title_write(va: usize, bytes: &[u8]) -> bool {
    let writing = victory_mem::final_class::with_source(
        victory_mem::final_class::Source::DirectStorage,
        || victory_gpu::kernel_will_write(va, bytes.len()),
    );
    // SAFETY: an early destination is a plain title range a request
    // covered whole; the title holds it while it holds the texture there
    // (a write or a remap there copied it back or dropped it first).
    unsafe { victory_mem::fast_copy::copy_fast_avx2(va as *mut u8, bytes.as_ptr(), bytes.len()) };
    victory_gpu::title_memory_written(va, bytes.len());
    drop(writing);
    true
}

/// `VICTORY_VK_DS_RAW_VRAM=1` (default 0; T2.5 part 4; live only with
/// early completion): an uncompressed read into an [`early_target`] goes
/// into the decoder's slab instead of title memory, and completes early.
/// `Ok(true)` if the request was done here (early, or written as before
/// after the card would not take it), `Ok(false)` if it does not qualify.
#[cfg(not(test))]
fn raw_early(request: &Request, buffers: &mut io::Buffers) -> Result<bool, HRESULT> {
    let size = request.source_size as usize;
    if !victory_gpu::bcpack_gpu_raw_vram() || request.options & MEMORY_SOURCE != 0 {
        return Ok(false);
    }
    let Some(va) = early_target(request, size) else {
        return Ok(false);
    };
    let data = io::reused_prefix(&mut buffers.source, size);
    read_into(request, data)?;
    if let Some(f) = victory_gpu::bcpack_gpu_raw_submit(data) {
        let slot = f.slots().first().copied().flatten();
        let back = f.finish();
        if let (Some(slot), Some(Some(_))) = (slot, back.first()) {
            victory_gpu::title_memory_written(va, size);
            if victory_gpu::bcpack_produced_early(va, size, slot, 0) {
                v2(7, 1);
                return Ok(true);
            }
            v2(11, 1);
        }
    }
    into_destination(request, size, |out| {
        prof::timed(Phase::Copy, size, || {
            victory_mem::fast_copy::copy_slice_avx2(out, data)
        });
        Ok(size)
    })?;
    Ok(true)
}

thread_local! {
    /// On a worker with `VICTORY_VK_DS_BATCH_NOTIFY`, while it runs a
    /// request: what the request wrote through views of our own.
    static GATHER: std::cell::RefCell<Option<super::xmem::Written>> =
        const { std::cell::RefCell::new(None) };
}

/// Since the start (`VICTORY_VK_DS_BATCH_NOTIFY`): batches told, requests
/// in them, merged ranges told, status entries written after them.
static BATCH: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Bytes `[offset, offset + len)` of `pages` were written through a view of
/// ours: told now, or gathered for the request's completion.
fn pages_done(pages: &[usize], offset: usize, len: usize) {
    let gathered = GATHER.with_borrow_mut(|g| {
        g.as_mut()
            .map(|w| w.add_pages(pages, offset, len))
            .is_some()
    });
    if !gathered {
        super::xmem::pages_written(pages, offset, len);
    }
}

/// As [`pages_done`], for writes already looked up.
fn written_done(written: super::xmem::Written) {
    let rest = GATHER.with_borrow_mut(|g| match g.as_mut() {
        Some(w) => {
            w.merge(written);
            None
        }
        None => Some(written),
    });
    if let Some(written) = rest {
        written.notify();
    }
}

/// Tells a batch ([`Scheduler::settle`], [`close_lane`]).
fn tell_batch(written: super::xmem::Written) {
    if written.is_empty() {
        return;
    }
    let (adds, ranges) = written.counts();
    BATCH[0].fetch_add(1, Ordering::Relaxed);
    BATCH[1].fetch_add(adds, Ordering::Relaxed);
    BATCH[2].fetch_add(ranges as u64, Ordering::Relaxed);
    prof::timed(Phase::BatchNotify, 0, || written.notify());
}

impl Lanes {
    /// Counts a finished request; every 5 s a debug line sums them up.
    fn count(&mut self, job: &Job, started: std::time::Instant) {
        let (requests, bytes, busy) = &mut self.done;
        *requests += 1;
        *bytes += u64::from(job.request.destination_size);
        *busy += started.elapsed();
        #[cfg(windows)]
        {
            use victory_gpu::framelog::{T, add};
            add(T::DiskReads, 1);
            add(T::DiskBytes, u64::from(job.request.destination_size));
            add(T::DiskUs, started.elapsed().as_micros() as u64);
        }
        if job.request.options & BCPACK != 0 {
            self.bcpack.0 += u64::from(job.request.destination_size);
            self.bcpack.1 += started.elapsed();
        }
        w27b::request(job.request.options, u64::from(job.request.destination_size));
        // Every 10 s, at info: where the workers' time went (zlib against
        // BCPack against reads against the GPU side's notices) and where
        // the bytes went, in core-equivalents and MB.
        self.info.0 += 1;
        self.info.1 += u64::from(job.request.destination_size);
        let info_since = *self.info.2.get_or_insert(started);
        let info_elapsed = info_since.elapsed();
        if info_elapsed.as_secs() >= 10 {
            let batch = if batch_notify() {
                let b: Vec<u64> = BATCH.iter().map(|b| b.load(Ordering::Relaxed)).collect();
                format!(
                    " batch: flushes={} reqs={} ranges={} statuses={}",
                    b[0], b[1], b[2], b[3]
                )
            } else {
                String::new()
            };
            let gpu = if gpu_bcpack() {
                prof::gpu_line() + &gpu_v2_line()
            } else {
                String::new()
            };
            // libdeflate's streams it refused and short ones, since start.
            let inflate = if inflate_fast() {
                format!(
                    " libdeflate: retried={} short={} large_stages={} grown={}",
                    INFLATE_RETRIED.load(Ordering::Relaxed),
                    INFLATE_SHORT.load(Ordering::Relaxed),
                    STAGE_LARGE.swap(0, Ordering::Relaxed),
                    STAGE_POOL_GROWN.swap(0, Ordering::Relaxed)
                )
            } else {
                String::new()
            };
            // Wave 18B: the bound now (0: none) and the starts it left to
            // the running workers.
            let bound = format!(
                " active_max={} capped={} wake_trim={} wakes_saved={} io_unbound={} io_waits={} ring_fifo={} late={} bcpack_cache_hits={}{}{}",
                active_max().unwrap_or(0),
                std::mem::take(&mut self.capped),
                u8::from(wake_trim()),
                std::mem::take(&mut self.wakes_saved),
                u8::from(io_unbound()),
                IO_WAITS.swap(0, Ordering::Relaxed),
                u8::from(self.ring_fifo),
                late::taken(),
                BCPACK_CACHE_HITS.swap(0, Ordering::Relaxed),
                inflate_cache::line(),
                disk_cache::line()
            );
            tracing::info!(
                "dstorage: last {:.1} s reqs={} mb={:.0} {}{}{}{}{}{}",
                info_elapsed.as_secs_f64(),
                self.info.0,
                self.info.1 as f64 / 1e6,
                prof::info_line(info_elapsed),
                inflate,
                batch,
                gpu,
                bound,
                prof::prearm_line()
            );
            // Wave 27B's line, over the same 10 s.
            static W27B_FRAMES: AtomicU64 = AtomicU64::new(0);
            let now = victory_gpu::queue::frames_presented();
            let frames = now.saturating_sub(W27B_FRAMES.swap(now, Ordering::Relaxed));
            tracing::info!(
                "{}",
                w27b::line(info_elapsed, frames, victory_gpu::w27b_ds_opt())
            );
            // The reads issued ahead (`batch`), over the same 10 s.
            tracing::info!("{}", batch::line(info_elapsed));
            // zero-popin: Submit to start and to done, by class.
            tracing::info!("{}", latency::line());
            tracing::info!("{}", reuse::line());
            self.info = Default::default();
        }
        let since = *self.since.get_or_insert(started);
        let elapsed = since.elapsed();
        if elapsed.as_secs() >= 5 {
            let waiting: usize = self.lanes.values().map(|l| l.reads.len()).sum();
            let reading = READING.swap(0, Ordering::Relaxed) as f64 / 1e9;
            tracing::debug!(
                requests = *requests,
                mb_per_s = format_args!("{:.1}", *bytes as f64 / elapsed.as_secs_f64() / 1e6),
                busy_workers = format_args!("{:.2}", busy.as_secs_f64() / elapsed.as_secs_f64()),
                reading_workers = format_args!("{:.2}", reading / elapsed.as_secs_f64()),
                staging_waits = std::mem::take(&mut self.refused),
                bcpack_mb = self.bcpack.0 / 1_000_000,
                bcpack_workers =
                    format_args!("{:.2}", self.bcpack.1.as_secs_f64() / elapsed.as_secs_f64()),
                waiting,
                "dstorage: last {:.1} s",
                elapsed.as_secs_f64()
            );
            // Where the busy time went (`prof`): workers in each phase.
            tracing::debug!(
                "dstorage: phases{}{}",
                prof::summary(elapsed, *busy),
                prof::per_frame(*requests, *bytes)
            );
            self.done = Default::default();
            self.bcpack = Default::default();
            self.since = None;
        }
    }

    /// The real-time lane other than `oldest` whose pending status entry the
    /// title is actively polling (earliest poll first), provided its next read
    /// fits in staging and precedes that status entry.
    fn asked_for(&self, oldest: u64, fits: impl Fn(u64) -> bool) -> Option<u64> {
        self.lanes
            .iter()
            .filter_map(|(&id, l)| {
                let &(seq, ref request) = l.reads.front()?;
                let &(until, ref status) = l.statuses.front()?;
                let waits = l.class == REALTIME
                    && id != oldest
                    && seq < until
                    && fits(staging_bytes(request));
                waits.then(|| status.asked().map(|t| (t, id))).flatten()
            })
            .min()
            .map(|(_, id)| id)
    }

    /// Starts the next read of the class with the least virtual time, from
    /// its lane that has started the fewest bytes (for real-time lanes under
    /// [`ring_fifo`], the oldest submitted read, or up to [`MAX_ASKED_FOR`]
    /// times in a row a read the title is actively polling), if the staging
    /// buffer has room for it (or nothing else holds any). Up to
    /// [`MAX_HOL_BYPASS`] smaller reads may bypass a staging-blocked leader.
    fn start(&mut self) -> Option<Job> {
        if let Some(blocked) = self.blocked {
            let still_front = self
                .lanes
                .get(&blocked.lane)
                .and_then(|l| l.reads.front())
                .is_some_and(|(seq, _)| *seq == blocked.seq);
            if !still_front {
                self.blocked = None;
            }
        }

        let clock = self.clock;
        let staged = self.staged;
        let staging = self.staging;
        let ring_fifo = self.ring_fifo;
        let key = |l: &Lane, seq: u64| {
            let started = if ring_fifo && l.class == REALTIME {
                0
            } else {
                l.clock
            };
            (clock[l.class], l.class, started, seq)
        };
        let fits = |bytes: u64| {
            let needs_room = bytes > 0 || !io::on();
            !needs_room || staged == 0 || staged.saturating_add(bytes) <= staging
        };

        let (_, winner_id, winner_seq, winner_staging) = self
            .lanes
            .iter()
            .filter_map(|(&id, l)| {
                let &(seq, ref req) = l.reads.front()?;
                Some((key(l, seq), id, seq, staging_bytes(req)))
            })
            .min_by_key(|&(k, ..)| k)?;

        let id = if fits(winner_staging) {
            let waited = self.blocked.take_if(|b| b.seq == winner_seq).is_some();
            if ring_fifo && self.lanes.get(&winner_id)?.class == REALTIME {
                let first = (!waited && self.ahead < MAX_ASKED_FOR)
                    .then(|| self.asked_for(winner_id, fits))
                    .flatten();
                self.ahead = if first.is_some() { self.ahead + 1 } else { 0 };
                first.unwrap_or(winner_id)
            } else {
                winner_id
            }
        } else {
            let bypasses = self.blocked.map_or(0, |b| b.bypasses);
            if self.blocked.is_none_or(|b| b.seq != winner_seq) {
                self.blocked = Some(BlockedWinner {
                    lane: winner_id,
                    seq: winner_seq,
                    bypasses,
                });
            }
            if bypasses >= MAX_HOL_BYPASS {
                self.starved = true;
                self.refused += 1;
                return None;
            }
            let Some(bypass_id) = self
                .lanes
                .iter()
                .filter_map(|(&id, l)| {
                    let &(seq, ref req) = l.reads.front()?;
                    fits(staging_bytes(req)).then_some((key(l, seq), id))
                })
                .min_by_key(|&(k, _)| k)
                .map(|(_, id)| id)
            else {
                self.starved = true;
                self.refused += 1;
                return None;
            };
            if let Some(blocked) = &mut self.blocked {
                blocked.bypasses += 1;
            }
            bypass_id
        };

        let lane = self.lanes.get_mut(&id)?;
        let class = lane.class;
        let (seq, request) = lane.reads.pop_front()?;
        let staging = staging_bytes(&request);
        let now = std::time::Instant::now();
        let submitted = lane.read_at.pop_front().unwrap_or(now);
        latency::started(class, submitted, now);
        lane.running.insert(seq);
        self.staged += staging;
        let size = u64::from(request.destination_size.max(request.source_size)).max(1);
        self.now = self.clock[class];
        self.clock[class] += size * COST[class];
        self.lane_now[class] = lane.clock;
        lane.clock += size;
        Some(Job {
            lane: id,
            seq,
            request,
            staging,
            class,
            submitted,
        })
    }

    /// A request is done; `written` is what it wrote through views of our
    /// own and has not told (`VICTORY_VK_DS_BATCH_NOTIFY`), which the lane
    /// tells before the next status entry behind it. Leaves anything
    /// readied for [`Scheduler::settle`]. Returns writes it could not leave
    /// on a lane, for the caller to tell after letting the lock go.
    #[must_use]
    fn finish(
        &mut self,
        job: &Job,
        result: Result<(), HRESULT>,
        written: super::xmem::Written,
    ) -> super::xmem::Written {
        self.staged -= job.staging;
        if let Some(lane) = self.lanes.get_mut(&job.lane) {
            lane.running.remove(&job.seq);
            if let Err(hr) = result {
                lane.failures.insert(job.seq, hr);
            }
            if !written.is_empty() {
                if lane.written.is_empty() {
                    lane.written_since = Some(std::time::Instant::now());
                }
                lane.written.push(written);
            }
            lane.flush();
            return Default::default();
        }
        // Not reachable (a lane is removed only once nothing runs on it),
        // but never lost: told by the caller.
        written
    }

    /// Moves a queue's enqueued commands to the workers (the title's
    /// Submit); returns how many of them are reads.
    fn submit(&mut self, id: u64) -> usize {
        self.submit_as(id, true)
    }

    /// As [`Lanes::submit`]; `explicit` false when a half-full queue submits
    /// itself, which leaves reads into physical pages for the title's
    /// Submit: their page lists point into the title's page table, which
    /// the title fills for the batch in its own submit path, right before
    /// Submit (`sub_1400e88f0`), so until then they name no page or a page
    /// that now holds something else. A status entry behind a held read
    /// waits with it. Returns how many reads went to the workers.
    fn submit_as(&mut self, id: u64, explicit: bool) -> usize {
        let Some(class) = self.lanes.get(&id).map(|l| l.class) else {
            return 0;
        };
        // A class that had nothing waiting starts from now, not from the
        // credit it left behind.
        if !self
            .lanes
            .values()
            .any(|l| l.class == class && !l.reads.is_empty())
        {
            self.clock[class] = self.clock[class].max(self.now);
        }
        let Some(lane) = self.lanes.get_mut(&id) else {
            return 0;
        };
        if lane.reads.is_empty() {
            lane.clock = lane.clock.max(self.lane_now[class]);
        }
        let mut reads = 0;
        // Reads `batch` issues ahead, handed over before any worker can
        // start them (still under the lanes' lock).
        let engine = batch::engine();
        let mut wants = Vec::new();
        let mut commands = if explicit {
            std::mem::take(&mut lane.held)
        } else {
            Vec::new()
        };
        // zero-popin: when the reads went to the workers (`latency`).
        let submitted = std::time::Instant::now();
        commands.append(&mut lane.unsubmitted);
        for command in commands {
            let hold = !explicit
                && match &command {
                    Command::Read(r) => r.options & PAGE_DESTINATION != 0,
                    Command::Status(_) => !lane.held.is_empty(),
                };
            if hold {
                lane.held.push(command);
                continue;
            }
            let seq = self.next_seq;
            self.next_seq += 1;
            match command {
                Command::Read(request) => {
                    if let Some(engine) = engine
                        && let Some(want) = prefetch_want(engine, &request, id, class, seq)
                    {
                        wants.push(want);
                    }
                    lane.reads.push_back((seq, request));
                    lane.read_at.push_back(submitted);
                    reads += 1;
                }
                Command::Status(status) => lane.statuses.push_back((seq, status)),
            }
        }
        lane.flush();
        if let Some(engine) = engine
            && !wants.is_empty()
        {
            engine.want(wants);
        }
        if reads > 0 {
            latency::queued(self.lanes.values().map(|l| l.reads.len()).sum());
        }
        reads
    }
}

impl Lane {
    fn new(priority: i8, capacity: u16) -> Lane {
        Lane {
            class: priority.clamp(-1, 2).wrapping_add(1) as usize,
            capacity: usize::from(capacity),
            clock: 0,
            unsubmitted: Vec::new(),
            held: Vec::new(),
            reads: VecDeque::new(),
            read_at: VecDeque::new(),
            statuses: VecDeque::new(),
            running: BTreeSet::new(),
            failures: BTreeMap::new(),
            closed: false,
            written: Default::default(),
            written_since: None,
            ready_written: Default::default(),
            ready_statuses: Vec::new(),
            flushing: false,
        }
    }

    /// Requests and status entries held, submitted or not (a status entry
    /// ready but not yet written counts until it is).
    fn entries(&self) -> usize {
        self.unsubmitted.len()
            + self.held.len()
            + self.reads.len()
            + self.statuses.len()
            + self.running.len()
            + self.ready_statuses.len()
    }

    /// Writes the status entries whose earlier reads have all finished;
    /// with `VICTORY_VK_DS_BATCH_NOTIFY`, readies them instead, behind every
    /// write gathered so far ([`Scheduler::settle`] tells those, then writes
    /// them). Gathered writes are readied too when nothing on the queue
    /// runs or waits to (no status entry may come to tell them), or they
    /// are 50 ms old, or 1024 requests' worth.
    fn flush(&mut self) {
        self.flush_statuses();
        if !self.written.is_empty() {
            let idle = self.reads.is_empty() && self.running.is_empty();
            let old = self
                .written_since
                .is_some_and(|t| t.elapsed() >= std::time::Duration::from_millis(50));
            if idle || old || self.written.adds >= 1024 {
                self.ready_written.append(&mut self.written);
                self.written_since = None;
            }
        }
    }

    fn flush_statuses(&mut self) {
        while let Some(&(seq, _)) = self.statuses.front() {
            let waiting = self.reads.front().map(|r| r.0);
            if waiting
                .into_iter()
                .chain(self.running.first().copied())
                .any(|s| s < seq)
            {
                return;
            }
            let Some((_, status)) = self.statuses.pop_front() else {
                return;
            };
            let later = self.failures.split_off(&seq);
            let first = std::mem::replace(&mut self.failures, later)
                .into_values()
                .next();
            let hr = first.unwrap_or(S_OK);
            if batch_notify() {
                // Every read before it has finished and left its writes in
                // `written`: they are told first.
                if !self.written.is_empty() {
                    self.ready_written.append(&mut self.written);
                    self.written_since = None;
                }
                self.ready_statuses.push((status, hr));
            } else {
                status.entry().store(hr, Ordering::Release);
            }
        }
    }
}

/// Staging bytes a request holds while it runs: what it buffers between
/// the file and the destination. Raw reads go straight to their
/// destination, memory sources need none (as on the console).
fn staging_bytes(request: &Request) -> u64 {
    let buffered = request.options & (ZLIB | BCPACK | PAGE_DESTINATION) != 0;
    if buffered && request.options & MEMORY_SOURCE == 0 {
        u64::from(request.source_size)
    } else {
        0
    }
}

/// Ends a queue: what was not started is dropped, and this waits for the
/// reads already running (they write title memory).
fn close_lane(id: u64) {
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return;
    };
    lane.closed = true;
    // Reads dropped unrun: a layer region's bytes will not come.
    for request in lane
        .unsubmitted
        .iter()
        .chain(lane.held.iter())
        .filter_map(|c| match c {
            Command::Read(r) => Some(r),
            _ => None,
        })
        // (Not the reads running: they end through `complete`.)
        .chain(
            lane.reads
                .iter()
                .filter(|(seq, _)| !lane.running.contains(seq))
                .map(|(_, r)| r),
        )
        .filter(|r| r.options & PAGE_DESTINATION == 0)
    {
        victory_gpu::mips_hooks::landed(
            request.destination as usize,
            request.destination_size as usize,
            false,
        );
    }
    lane.unsubmitted.clear();
    lane.held.clear();
    lane.reads.clear();
    lane.read_at.clear();
    lane.statuses.clear(); // releases their arrays
    // Reads issued ahead for what will never start (`batch`): dropped (one
    // in flight lets its buffer and file go when it ends).
    if let Some(engine) = batch::engine() {
        let running = &lane.running;
        engine.forget(id, |seq| running.contains(&seq));
    }
    while lanes
        .lanes
        .get(&id)
        .is_some_and(|l| !l.running.is_empty() || l.flushing)
    {
        lanes = lanes.wait(&scheduler.finished);
    }
    // What finished reads wrote is told, and status entries already
    // readied are written, as they would have been without batching.
    let lane = lanes.lanes.remove(&id);
    scheduler.finished.notify_all();
    drop(lanes);
    if let Some(mut lane) = lane {
        let mut written = std::mem::take(&mut lane.ready_written);
        written.append(&mut lane.written);
        tell_batch(written.merged());
        for (status, hr) in std::mem::take(&mut lane.ready_statuses) {
            status.entry().store(hr, Ordering::Release);
        }
    }
}

/// A read request as the title builds it, 0x48 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    options: u64,
    /// An address, or with `PAGE_DESTINATION` an array of 64 KiB page
    /// numbers.
    destination: *mut c_void,
    /// With `PAGE_DESTINATION`, the low 16 bits are where in the first page
    /// the destination starts.
    page_offset: u64,
    destination_size: u32,
    /// Our file object, or with `MEMORY_SOURCE` an address.
    source: *const c_void,
    offset: u64,
    source_size: u32,
    /// Compressed size between two decompression stages; unused here.
    intermediate_size: u32,
    /// Matched by cancellation; the title leaves it 0.
    tag: u64,
    name: *const c_char,
}

// Request options.
/// Inflate zlib (RFC 1950) data.
const ZLIB: u64 = 1;
/// Bits 1-4: decode BCPack data of this BC format number (0: none).
const BCPACK: u64 = 0xf << 1;
const PAGE_DESTINATION: u64 = 1 << 21;
const MEMORY_SOURCE: u64 = 1 << 22;
// Bits 5-20 select a further transform, bit 23 a source in physical pages;
// The title's packages need neither, so requests with them fail.

const PAGE: usize = 64 * 1024;

enum Command {
    Read(Request),
    Status(Status),
}

/// A status entry to write, holding a reference on its array.
struct Status {
    array: Array,
    index: u32,
}

impl Drop for Status {
    fn drop(&mut self) {
        release(self.array);
    }
}

impl Status {
    fn entry(&self) -> &AtomicI32 {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        &unsafe { &*self.array }.state.entries[self.index as usize]
    }

    fn asked(&self) -> Option<u64> {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        unsafe { &*self.array }.state.asked_at(self.index as usize)
    }
}

extern "system" fn enqueue_request(this: QueueRef, request: *const Request) {
    // SAFETY: the title passes its request (null tolerated).
    let Some(&request) = (unsafe { request.as_ref() }) else {
        return;
    };
    prof::ENQUEUED.fetch_add(1, Ordering::Relaxed);
    queue(this, Command::Read(request));
}

extern "system" fn enqueue_status(this: QueueRef, array: Array, index: u32) {
    // SAFETY: the title passes an array we created (null tolerated).
    let Some(state) = (unsafe { array.as_ref() }).map(|a| &a.state) else {
        return;
    };
    if !state.enqueued(index as usize) {
        tracing::warn!(index, "dstorage: status entry out of range");
        return;
    }
    add_ref_instance(array);
    queue(this, Command::Status(Status { array, index }));
}

/// Adds a command to the queue; blocks while the queue is full, and
/// submits on its own once half of it is enqueued, as the console does.
fn queue(this: QueueRef, command: Command) {
    // SAFETY: a queue we created and the title still holds.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    loop {
        let Some(lane) = lanes.lanes.get(&id).filter(|l| !l.closed) else {
            return; // closed: dropped (a status releases its array)
        };
        // One slot stays free, as the console's count of empty slots says.
        if lane.entries() + 1 < lane.capacity.max(2) {
            break;
        }
        // Full with reads held for a Submit the title cannot make while it
        // waits here: they go now, page lists as they are.
        if !lane.held.is_empty() {
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    "dstorage: a full queue's reads into physical pages start before the title's Submit"
                );
            }
            lanes.submit(id);
            scheduler.work.notify_all();
            lanes = scheduler.settle(lanes, id);
        }
        let _title = title_timeline::span(Title::DstorageWait);
        lanes = lanes.wait(&scheduler.finished);
    }
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return;
    };
    lane.unsubmitted.push(command);
    if lane.unsubmitted.len() >= (lane.capacity / 2).max(1) {
        let capacity = lane.capacity;
        let reads = lanes.submit_as(id, false);
        let held = lanes.lanes.get(&id).map_or(0, |l| l.held.len());
        let lanes = scheduler.settle(lanes, id);
        scheduler.wake(lanes, reads);
        let n = AUTO_SUBMITS.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(
                n,
                capacity,
                held,
                "dstorage: a queue half full submitted itself; reads into physical pages wait for the title's Submit"
            );
        }
    }
}

extern "system" fn submit(this: QueueRef) {
    // SAFETY: as above.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let lanes = scheduler.lock();
    let pending = lanes
        .lanes
        .get(&id)
        .map_or(0, |l| l.unsubmitted.len() + l.held.len());
    tracing::debug!(commands = pending, "dstorage: submit");
    scheduler.submit_and_wake(lanes, id);
}

/// Ends the queue whatever its reference count: what was not started never
/// completes, and this returns once the reads already running have
/// finished. The title calls this, not `Release`.
extern "system" fn close(this: QueueRef) {
    // SAFETY: as above.
    close_lane(unsafe { &*this }.state.id);
}

/// Reads, inflates and/or unpacks, and writes one request; or, for the
/// card (`VICTORY_VK_GPU_BCPACK`), reads and inflates it and returns its
/// stream, the request not done.
fn execute(request: &Request) -> Result<Option<Deferred>, HRESULT> {
    io::with_buffers(|buffers| execute_in(request, buffers))
}

/// Logs a request that failed (`why`), returning `hr`.
fn request_failed(request: &Request, hr: HRESULT, why: &str) -> HRESULT {
    tracing::warn!(
        options = format_args!("{:#x}", request.options),
        offset = request.offset,
        source_size = request.source_size,
        destination_size = request.destination_size,
        intermediate_size = request.intermediate_size,
        tag = request.tag,
        name = text(request.name),
        hr = format_args!("{:#010x}", hr as u32),
        "dstorage: request failed: {why}"
    );
    hr
}

/// [`execute`], in `buffers` (kept by the worker, or new).
fn execute_in(request: &Request, buffers: &mut io::Buffers) -> Result<Option<Deferred>, HRESULT> {
    let options = request.options;
    let fail = |hr: HRESULT, why: &str| request_failed(request, hr, why);
    if options & !(ZLIB | BCPACK | PAGE_DESTINATION | MEMORY_SOURCE) != 0 {
        return Err(fail(E_NOTIMPL, "unsupported options"));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG, "no source or destination"));
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let size = request.destination_size as usize;
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return Err(fail(E_INVALIDARG, "source larger than destination"));
        }
        let size = request.source_size as usize;
        // `VICTORY_VK_DS_RAW_VRAM` (off unless early completion is live):
        // into the decoder's slab, not title memory.
        #[cfg(not(test))]
        if raw_early(request, buffers).map_err(|hr| fail(hr, "reading to the card"))? {
            return Ok(None);
        }
        // A file read into a title address is the kernel's write, and the
        // kernel does not fault into the GPU side's guards: a page guarded
        // when it writes makes the read fail with
        // ERROR_INVALID_USER_BUFFER, and the title stops at the failed
        // request (runs amd-C and amd-C2, seconds after the world's first
        // frame, with the D3D12 host's guards, which could close again
        // after `kernel_will_write`). It is read beside and copied in: our
        // copy faults into the guard like the title's own writes.
        // (Not into a view of our own, which no guard closes: the kernel
        // writes there as it does for physical pages.)
        let bounce = options & (PAGE_DESTINATION | MEMORY_SOURCE) == 0;
        into_destination(request, size, |out| {
            if !bounce || in_place() {
                return read_into(request, out).map(|()| size);
            }
            // (Bytes read ahead are copied in from their read's buffer.)
            let mut held = None;
            let data = read_source(request, &mut buffers.source, &mut held)?;
            prof::timed(Phase::Copy, size, || {
                victory_mem::fast_copy::copy_slice_avx2(out, data)
            });
            Ok(size)
        })
        .map_err(|hr| fail(hr, "copying"))?;
        // `VICTORY_DS_READ_CENSUS`: a raw read is shape (0, bytes).
        if bounce {
            victory_gpu::bcpack_census_note_write(request.destination as usize, size, 0);
        }
        return Ok(None);
    }
    // Fast paths: file-source zlib-only (and BCPack when `bcpack_cache_on`)
    // hits in L1 RAM (`inflate_cache`) or L2 LZ4 on-disk (`disk_cache`) skip
    // the unbuffered NVMe read and decompression.
    let (cache_key, disk_key) = if options & MEMORY_SOURCE == 0 {
        // SAFETY: a file source names our file object, held until completion.
        let file = &unsafe { &*request.source.cast::<Instance<File>>() }.state;
        cache_keys_for_request(file, request)
    } else {
        (None, None)
    };
    if let Some(key) = cache_key
        && let Some(cached) = inflate_cache::get(&key)
    {
        if bc != 0 {
            BCPACK_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
        }
        reuse::note(
            request.source as usize,
            request.offset,
            request.source_size,
            size as u64,
        );
        let n = cached.len().min(size);
        into_destination(request, size, |out| {
            prof::timed(Phase::Copy, n, || {
                victory_mem::fast_copy::copy_slice_avx2(&mut out[..n], &cached[..n])
            });
            if bc == 0 {
                super::prompts::at_read(&mut out[..n]);
            }
            Ok(n)
        })
        .map_err(|hr| fail(hr, "copying cached inflate"))?;
        if options & PAGE_DESTINATION == 0 {
            victory_gpu::bcpack_census_note_write(request.destination as usize, size, bc);
        }
        return Ok(None);
    }
    if let Some(dkey) = disk_key {
        let zero_copy = {
            static ON: OnceLock<bool> = OnceLock::new();
            *ON.get_or_init(|| {
                std::env::var("VICTORY_DSTORAGE_ZERO_COPY_DISK_CACHE")
                    .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"))
            })
        };
        if zero_copy && let Some(ticket) = disk_cache::lookup(&dkey) {
            // Decompress directly into the destination slice (avoids both the
            // DISK_STAGE double-copy and a second shard RwLock lookup).
            let got = std::cell::Cell::new(false);
            let res = into_destination(request, size, |out| {
                if !disk_cache::get_into_ticket(ticket, &mut out[..size]) {
                    return Err(E_INVALIDARG);
                }
                got.set(true);
                if bc != 0 {
                    BCPACK_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
                }
                reuse::note(
                    request.source as usize,
                    request.offset,
                    request.source_size,
                    size as u64,
                );
                if let Some(l1_key) = cache_key {
                    inflate_cache::insert(l1_key, &out[..size]);
                }
                if bc == 0 {
                    super::prompts::at_read(&mut out[..size]);
                }
                Ok(size)
            });
            if got.get() {
                res.map_err(|hr| fail(hr, "copying disk-cached inflate"))?;
                if options & PAGE_DESTINATION == 0 {
                    victory_gpu::bcpack_census_note_write(request.destination as usize, size, bc);
                }
                return Ok(None);
            }
            // Rare eviction race between `lookup` and `get_into_ticket`: fall
            // through cleanly to the normal read + decode path.
        } else if !zero_copy {
            thread_local! {
                static DISK_STAGE: std::cell::RefCell<Vec<u8>> =
                    const { std::cell::RefCell::new(Vec::new()) };
            }
            let hit = DISK_STAGE.with_borrow_mut(|stage| -> Result<bool, HRESULT> {
                if stage.len() < size {
                    stage.resize(size, 0);
                }
                if !disk_cache::get_into(&dkey, &mut stage[..size]) {
                    return Ok(false);
                }
                if bc != 0 {
                    BCPACK_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
                }
                reuse::note(
                    request.source as usize,
                    request.offset,
                    request.source_size,
                    size as u64,
                );
                if let Some(l1_key) = cache_key {
                    inflate_cache::insert(l1_key, &stage[..size]);
                }
                into_destination(request, size, |out| {
                    prof::timed(Phase::Copy, size, || {
                        victory_mem::fast_copy::copy_slice_avx2(&mut out[..size], &stage[..size])
                    });
                    if bc == 0 {
                        super::prompts::at_read(&mut out[..size]);
                    }
                    Ok(size)
                })
                .map_err(|hr| fail(hr, "copying disk-cached inflate"))?;
                if options & PAGE_DESTINATION == 0 {
                    victory_gpu::bcpack_census_note_write(request.destination as usize, size, bc);
                }
                if stage.capacity() > STAGE_KEPT_BYTES {
                    *stage = Vec::new();
                }
                Ok(true)
            })?;
            if hit {
                return Ok(None);
            }
        }
    }
    let tables = if bc != 0 {
        Some(bcpack_tables()?)
    } else {
        None
    };
    let mut held = None;
    let source = read_source(request, &mut buffers.source, &mut held)
        .map_err(|hr| fail(hr, "reading the source"))?;
    if options & MEMORY_SOURCE == 0 {
        reuse::note(
            request.source as usize,
            request.offset,
            request.source_size,
            size as u64,
        );
    }
    // The console's order: zlib first, then BCPack.
    let source = if bc != 0 && options & ZLIB != 0 {
        let packed = io::reused_prefix(
            &mut buffers.intermediate,
            request.intermediate_size as usize,
        );
        let n = inflate(source, packed).map_err(|hr| fail(hr, "zlib"))?;
        &packed[..n]
    } else {
        source
    };
    // The card's lane stage (`VICTORY_VK_GPU_BCPACK`): the stream goes to
    // the batcher with its request.
    if let Some(tables) = tables
        && let Some(Ok(blocks)) = Layout::of(bc).map(|l| l.blocks(size))
        && gpu_takes(request, tables, bc, source.len())
        && gpu_batcher().is_some()
    {
        return Ok(Some(Deferred {
            bc,
            src: source.to_vec(),
            blocks,
            tables,
        }));
    }
    into_destination(request, size, |out| match tables {
        Some(tables) => {
            let n = out.len();
            if cache_key.is_none() && disk_key.is_none() {
                prof::timed(prof::decode_phase(true), n, || {
                    bcpack::decode(bc, source, out, tables)
                })
                .map(|()| n)
                .map_err(|e| fail(INVALID_DATA, &e.to_string()))
            } else if in_place() {
                prof::timed(prof::decode_phase(true), n, || {
                    bcpack::decode(bc, source, out, tables)
                })
                .map(|()| {
                    if let Some(key) = cache_key {
                        inflate_cache::insert(key, &out[..n]);
                    }
                    if let Some(dkey) = disk_key {
                        disk_cache::enqueue(dkey, &out[..n]);
                    }
                    n
                })
                .map_err(|e| fail(INVALID_DATA, &e.to_string()))
            } else {
                // Stage in WB thread-local scratch so we never read back from
                // potentially write-combined title memory when populating caches.
                thread_local! {
                    static BCPACK_STAGE: std::cell::RefCell<Vec<u8>> =
                        const { std::cell::RefCell::new(Vec::new()) };
                }
                BCPACK_STAGE.with_borrow_mut(|scratch| {
                    if scratch.len() < n {
                        scratch.resize(n, 0);
                    }
                    let res = prof::timed(prof::decode_phase(true), n, || {
                        bcpack::decode(bc, source, &mut scratch[..n], tables)
                    })
                    .map(|()| {
                        if let Some(key) = cache_key {
                            inflate_cache::insert(key, &scratch[..n]);
                        }
                        if let Some(dkey) = disk_key {
                            disk_cache::enqueue(dkey, &scratch[..n]);
                        }
                        victory_mem::fast_copy::copy_slice_avx2(&mut out[..n], &scratch[..n]);
                        n
                    })
                    .map_err(|e| fail(INVALID_DATA, &e.to_string()));
                    if scratch.capacity() > STAGE_KEPT_BYTES {
                        *scratch = Vec::new();
                    }
                    res
                })
            }
        }
        None => {
            let n = inflate_to_destination_cached(source, out, cache_key, disk_key)
                .map_err(|hr| fail(hr, "zlib"))?;
            // A zlib-only read of a file may be the title's button prompt
            // movie (`VICTORY_PROMPTS`): `prompts::at_read` looks at what
            // was inflated. Here, not in `inflate_to_destination`: the bytes
            // are in `out` whether they were staged or inflated in place
            // (`in_place`), and `into_destination` has yet to write a
            // buffer's pages, tell the GPU side and complete the request.
            if options & (ZLIB | BCPACK | MEMORY_SOURCE) == ZLIB {
                super::prompts::at_read(&mut out[..n]);
            }
            Ok(n)
        }
    })?;
    if options & PAGE_DESTINATION == 0 {
        victory_gpu::bcpack_census_note_write(request.destination as usize, size, bc);
    }
    tracing::trace!(
        options = format_args!("{options:#x}"),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(None)
}

/// Inflates a zlib stream into `out`, returning the bytes written. A stream
/// that ends short of `out` passes: the title's chunks fill it exactly, and
/// nothing says that is required. Bytes after the stream's trailer are
/// ignored.
///
/// The engine is libdeflate unless `VICTORY_INFLATE` says otherwise
/// ([`inflate_fast`]). libdeflate takes the whole stream at once (1.5-1.8x
/// zlib-rs's MB/s on one thread, `inflate_engines_speed`); a stream it refuses is decoded
/// again by zlib-rs, so every error, and every stream only zlib-rs takes,
/// ends as it did before. One difference stays: on a stream that ends short
/// of `out`, libdeflate may have written up to 47 bytes of scratch past the
/// returned length (its fast loop copies whole words), where zlib-rs leaves
/// them alone (not into a destination: [`inflate_to_destination`] copies
/// only the returned length). Such streams are counted and logged once.
fn inflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    let (phase, bytes) = (prof::decode_phase(false), out.len());
    let started = std::time::Instant::now();
    let result = inflate_engine(source, out);
    prof::add(phase, started.elapsed(), bytes);
    result
}

/// Destinations up to this size keep their worker's staging buffer
/// ([`inflate_to_destination`]); larger ones stage through a buffer of
/// their own.
const STAGE_KEPT_BYTES: usize = 1 << 20;

/// [`inflate`] for a request's destination, which may be title memory the
/// card's memory backs (write-combined across the bus, `VICTORY_VK_RING_VRAM`,
/// class C): every read of it is a trip across the bus, and an inflate reads
/// its own output for each back-reference (libdeflate also reads it all
/// once more for the Adler-32). Run 1791: the first ~4,000 requests at boot
/// spent 11 workers for 20 s in inflate (zlib-rs 6.6 workers, 10 s, already
/// ~4 MB per core-second). So the stream is inflated into this worker's
/// cached buffer and copied out in one pass of stores
/// (`VICTORY_INFLATE_STAGE`, on by default; `=0` inflates in place).
///
/// Only the returned length is copied, so bytes past a short stream stay
/// as they were. A stream that fails is inflated again in place, so a
/// failure leaves the destination as an in-place inflate does.
///
/// A destination that is known to be the processor's own memory is inflated
/// in place ([`in_place`]).
#[cfg(test)]
fn inflate_to_destination(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    inflate_to_destination_cached(source, out, None, None)
}

fn inflate_to_destination_cached(
    source: &[u8],
    out: &mut [u8],
    cache_key: Option<inflate_cache::Key>,
    disk_key: Option<disk_cache::DiskKey>,
) -> Result<usize, HRESULT> {
    if !inflate_stage() || (in_place() && INFLATE_SHORT.load(Ordering::Relaxed) == 0) {
        let n = inflate(source, out)?;
        if let Some(key) = cache_key {
            inflate_cache::insert(key, &out[..n]);
        }
        if let Some(dkey) = disk_key {
            disk_cache::enqueue(dkey, &out[..n]);
        }
        return Ok(n);
    }
    thread_local! {
        static STAGE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let (phase, bytes) = (prof::decode_phase(false), out.len());
    let started = std::time::Instant::now();
    let mut stage_in = |scratch: &mut [u8]| {
        inflate_engine(source, scratch).inspect(|&n| {
            if let Some(key) = cache_key {
                inflate_cache::insert(key, &scratch[..n]);
            }
            if let Some(dkey) = disk_key {
                disk_cache::enqueue(dkey, &scratch[..n]);
            }
            victory_mem::fast_copy::copy_slice_avx2(&mut out[..n], &scratch[..n]);
        })
    };
    let staged = if bytes <= STAGE_KEPT_BYTES {
        STAGE.with_borrow_mut(|scratch| {
            if scratch.len() < bytes {
                scratch.resize(bytes, 0);
            }
            stage_in(&mut scratch[..bytes])
        })
    } else if large_stage_pooled(bytes) {
        // Wave 20B: a kept buffer instead of a zeroed allocation (fresh
        // pages, each faulted in and zeroed by the kernel) per request.
        let mut scratch = STAGE_POOL
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_default();
        if scratch.len() < bytes {
            STAGE_POOL_GROWN.fetch_add(1, Ordering::Relaxed);
            scratch.resize(bytes, 0);
        }
        let staged = stage_in(&mut scratch[..bytes]);
        let mut pool = STAGE_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < STAGE_POOL_BUFFERS {
            pool.push(scratch);
        }
        staged
    } else {
        stage_in(&mut vec![0u8; bytes])
    };
    prof::add(phase, started.elapsed(), bytes);
    staged.or_else(|_| inflate(source, out))
}

/// `VICTORY_DSTORAGE_IN_PLACE` (on; `=0`: as before): a request whose bytes go
/// through our own view of a section, or into a buffer of ours that is written
/// to the pages after, is inflated (or read) straight there, not beside first
/// and copied. Both are plain cached memory of this process that no guard ever
/// closes: a section is backed by the paging file, never by the card
/// (`xmem::Section`), so neither reason to stage holds. A title address outside
/// every view is staged still: it may be the card's memory.
///
/// A stream that ends short may have scratch of libdeflate's past its end
/// ([`inflate`]), inside the request's own destination. The title's streams
/// fill theirs exactly; from the first one that did not on, all are staged.
fn in_place() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    prof::writes_to_ours()
        && *ON.get_or_init(|| {
            std::env::var("VICTORY_DSTORAGE_IN_PLACE").map_or(true, |v| v.trim() != "0")
        })
}

/// Wave 20B (`VICTORY_W20B_BGCPU_OPT`): staging buffers for destinations
/// over [`STAGE_KEPT_BYTES`] and up to this size, kept between requests,
/// at most [`STAGE_POOL_BUFFERS`] of them (~64 MB at most).
const STAGE_POOL_MAX_BYTES: usize = 16 << 20;
const STAGE_POOL_BUFFERS: usize = 4;
static STAGE_POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
/// Large stagings that had to grow a buffer (a zeroed allocation's cost).
static STAGE_POOL_GROWN: AtomicU64 = AtomicU64::new(0);
/// Large stagings, pooled or not.
static STAGE_LARGE: AtomicU64 = AtomicU64::new(0);

/// A staging over [`STAGE_KEPT_BYTES`] (counted): whether it takes a
/// pooled buffer.
fn large_stage_pooled(bytes: usize) -> bool {
    STAGE_LARGE.fetch_add(1, Ordering::Relaxed);
    bytes <= STAGE_POOL_MAX_BYTES && victory_gpu::w20b_bgcpu_opt()
}

/// `VICTORY_INFLATE_STAGE` ([`inflate_to_destination`]): on unless `0`.
fn inflate_stage() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_INFLATE_STAGE").map_or(true, |v| v.trim() != "0");
        tracing::info!(
            on,
            "dstorage: inflate through a cached buffer (VICTORY_INFLATE_STAGE)"
        );
        on
    })
}

/// The engine [`inflate`] runs, untimed.
fn inflate_engine(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    if inflate_fast() {
        match inflate_libdeflate(source, out) {
            Ok(n) => {
                if n < out.len() {
                    inflate_note_short(n, out.len());
                }
                Ok(n)
            }
            Err(error) => {
                let n = INFLATE_RETRIED.fetch_add(1, Ordering::Relaxed);
                let result = inflate_zlib(source, out);
                if n == 0 {
                    tracing::debug!(
                        ?error,
                        ?result,
                        "dstorage: libdeflate refused a stream; zlib-rs retried it"
                    );
                }
                result
            }
        }
    } else {
        inflate_zlib(source, out)
    }
}

/// Streams libdeflate refused, each then decoded by zlib-rs.
static INFLATE_RETRIED: AtomicU64 = AtomicU64::new(0);
/// Streams libdeflate decoded that ended short of their destination.
static INFLATE_SHORT: AtomicU64 = AtomicU64::new(0);

fn inflate_note_short(n: usize, len: usize) {
    if INFLATE_SHORT.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::info!(
            n,
            len,
            "dstorage: a zlib stream ended short of its destination (libdeflate)"
        );
    }
}

/// Whether DirectStorage inflates with libdeflate (`VICTORY_INFLATE` unset,
/// empty or `fast`, the default) or with zlib-rs (`VICTORY_INFLATE=zlib`, or
/// any other value). Read once; the first call logs the engine.
fn inflate_fast() -> bool {
    static FAST: OnceLock<bool> = OnceLock::new();
    *FAST.get_or_init(|| {
        let fast = inflate_fast_from(std::env::var("VICTORY_INFLATE").ok().as_deref());
        tracing::info!(
            engine = if fast { "libdeflate" } else { "zlib-rs" },
            "dstorage: inflate engine (VICTORY_INFLATE=fast|zlib)"
        );
        fast
    })
}

/// [`inflate_fast`]'s reading of `VICTORY_INFLATE`.
fn inflate_fast_from(value: Option<&str>) -> bool {
    value.is_none_or(|v| {
        let v = v.trim();
        v.is_empty() || v.eq_ignore_ascii_case("fast")
    })
}

/// libdeflate's one-shot zlib inflate, with a decompressor per thread.
fn inflate_libdeflate(
    source: &[u8],
    out: &mut [u8],
) -> Result<usize, libdeflater::DecompressionError> {
    thread_local! {
        static DECOMPRESSOR: std::cell::RefCell<libdeflater::Decompressor> =
            std::cell::RefCell::new(libdeflater::Decompressor::new());
    }
    DECOMPRESSOR.with_borrow_mut(|d| d.zlib_decompress(source, out))
}

/// zlib-rs's streaming inflate (`VICTORY_INFLATE=zlib`, and the retry when
/// libdeflate refuses a stream).
fn inflate_zlib(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    thread_local! {
        static INFLATE: std::cell::RefCell<zlib_rs::Inflate> =
            std::cell::RefCell::new(zlib_rs::Inflate::new(true, 15));
    }
    INFLATE.with_borrow_mut(|state| {
        state.reset(true);
        // `Inflate::decompress` cannot distinguish a valid empty stream from
        // an insufficient buffer when `avail_out == 0`, so use a 1-byte scratch
        // destination and verify `written <= out_len` afterward.
        let out_len = out.len();
        let mut scratch = [0u8; 1];
        let dest = if out_len == 0 { &mut scratch[..] } else { out };
        let (mut in_pos, mut out_pos) = (0usize, 0usize);
        let status = loop {
            match state.decompress(
                &source[in_pos..],
                &mut dest[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            ) {
                Ok(zlib_rs::Status::StreamEnd) => break Ok(zlib_rs::Status::StreamEnd),
                Ok(zlib_rs::Status::Ok) => {
                    let next_in = state.total_in() as usize;
                    let next_out = state.total_out() as usize;
                    if next_in == in_pos && next_out == out_pos {
                        break Ok(zlib_rs::Status::BufError);
                    }
                    in_pos = next_in;
                    out_pos = next_out;
                }
                other => break other,
            }
        };
        let written = state.total_out() as usize;
        match status {
            Ok(zlib_rs::Status::StreamEnd) if written <= out_len => Ok(written),
            other => {
                tracing::debug!(?other, "dstorage: zlib stream");
                Err(INVALID_DATA)
            }
        }
    })
}

/// The BCPack format's constant tables, parsed once for the process. If
/// they do not parse every BCPack request fails: one warning, then debug.
fn bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);
    match TABLES.get_or_init(load_bcpack_tables) {
        Ok(tables) => Ok(tables),
        Err(why) if !WARNED.swap(true, Ordering::Relaxed) => {
            tracing::warn!("dstorage: BCPack requests fail: {why} (more at debug)");
            Err(E_NOTIMPL)
        }
        Err(_) => {
            tracing::debug!("dstorage: BCPack request failed: no tables");
            Err(E_NOTIMPL)
        }
    }
}

/// The tables VIctory ships with.
#[cfg(not(test))]
fn load_bcpack_tables() -> Result<Tables, String> {
    Tables::builtin().map_err(|e| format!("the built-in BCPack tables: {e}"))
}

/// Tests decode streams made against tables of their own, from this folder.
#[cfg(test)]
static BCPACK_DIR: OnceLock<std::path::PathBuf> = OnceLock::new();

#[cfg(test)]
fn use_bcpack_tables(dir: std::path::PathBuf) {
    let _ = BCPACK_DIR.set(dir);
}

#[cfg(test)]
fn load_bcpack_tables() -> Result<Tables, String> {
    let dir = BCPACK_DIR
        .get()
        .ok_or("no folder set for the test tables")?;
    let bytes = std::fs::read(dir.join("tables.bin")).map_err(|e| e.to_string())?;
    Tables::parse(&bytes).map_err(|e| e.to_string())
}

/// A request's source: borrowed from memory, borrowed from the read `batch`
/// issued ahead for it (kept in `held`), or read from the file into
/// `buffer` (what a read ahead brought short of the whole copied in first).
fn read_source<'a>(
    request: &Request,
    buffer: &'a mut Vec<u8>,
    held: &'a mut Option<batch::Got>,
) -> Result<&'a [u8], HRESULT> {
    let size = request.source_size as usize;
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `size` bytes until completion.
        return Ok(unsafe { std::slice::from_raw_parts(request.source.cast(), size) });
    }
    let started = std::time::Instant::now();
    let Some(got) = batch::take_for(request.offset, request.source as usize) else {
        let bytes = io::reused_prefix(buffer, size);
        read_file(request, bytes, 0, started)?;
        return Ok(bytes);
    };
    if got.len() == size {
        read_noted(started, size, size);
        return Ok(held.insert(got).bytes());
    }
    let bytes = io::reused_prefix(buffer, size);
    let n = got.len().min(size);
    victory_mem::fast_copy::copy_slice_avx2(&mut bytes[..n], &got.bytes()[..n]);
    drop(got);
    read_file(request, bytes, n, started)?;
    Ok(bytes)
}

/// Nanoseconds workers spent reading files, for the debug summary.
static READING: AtomicU64 = AtomicU64::new(0);

/// Fills `out` (the source size) from the request's file or memory.
fn read_into(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `out.len()` bytes until completion.
        prof::timed(Phase::Read, out.len(), || {
            victory_mem::fast_copy::copy_slice_avx2(out, unsafe {
                std::slice::from_raw_parts(request.source.cast(), out.len())
            })
        });
        return Ok(());
    }
    let started = std::time::Instant::now();
    // What `batch` read ahead for it, copied in.
    let mut done = 0;
    if let Some(got) = batch::take_for(request.offset, request.source as usize) {
        done = got.len().min(out.len());
        victory_mem::fast_copy::copy_slice_avx2(&mut out[..done], &got.bytes()[..done]);
    }
    read_file(request, out, done, started)
}

/// A file read's figures: `bytes` asked for, `read` of them read, since
/// `started` (the wait for a read issued ahead included).
fn read_noted(started: std::time::Instant, bytes: usize, read: usize) {
    READING.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    prof::add(Phase::Read, started.elapsed(), bytes);
    w27b::add(w27b::C::ReadBytes, read as u64);
    // The stats overlay's `IO` (one relaxed add).
    victory_gpu::io_meter::note_read(read as u64);
}

/// Fills `out` from the request's file, its first `done` bytes already
/// there: the end of the file before `out` is full fails the request.
fn read_file(
    request: &Request,
    out: &mut [u8],
    mut done: usize,
    started: std::time::Instant,
) -> Result<(), HRESULT> {
    // SAFETY: a file object we created; the title keeps it open.
    let file = &unsafe { &*request.source.cast::<Instance<File>>() }.state;
    let result = loop {
        if done == out.len() {
            break Ok(());
        }
        // An offset past the end of the address space is past the file's
        // end (after upstream PR #2553).
        let Some(at) = request.offset.checked_add(done as u64) else {
            break Err(END_OF_FILE);
        };
        let read = if let Some(direct) = &file.direct {
            io::read_at_direct(direct.as_raw_handle(), at, &mut out[done..])
        } else if file.overlapped {
            io::read_at(file.file.as_raw_handle(), at, &mut out[done..])
        } else {
            file.file
                .seek_read(&mut out[done..], at)
                .map_err(|error| from_win32(&error))
        };
        match read {
            Ok(0) => break Err(END_OF_FILE),
            Ok(n) => done += n,
            Err(hr) => break Err(hr),
        }
    };
    read_noted(started, out.len(), done);
    result
}

/// Runs `fill` on the destination's first `len` bytes; `fill` returns how
/// many it produced. GPU-visible destinations are host memory like the
/// rest (GPU address = CPU address), so an address is written in place;
/// physical pages are too when they are consecutive pages of one
/// allocation, and otherwise go through a buffer.
fn into_destination(
    request: &Request,
    len: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    if request.options & PAGE_DESTINATION == 0 {
        prof::kind(0, len);
        let at = request.destination as usize;
        // `VICTORY_VK_DS_PLAIN_VIEW` + Wave H13a: memory covered whole by one
        // or more physical-page views is written through our permanent section
        // aliases (zero-copy when contiguous, scratch-buffered scatter when
        // non-contiguous), eliminating `kernel_will_write` + `arm` `VirtualProtect`s.
        if plain_view()
            && let Some(target) = super::xmem::address_target(at, len)
        {
            prof::plain_in_view(len);
            match target {
                super::xmem::AddressTarget::Contiguous(mut window, written) => {
                    let filled = prof::writing_to(Dest::Pages, || fill(window.bytes())).map(drop);
                    drop(window);
                    prof::timed(Phase::PageNotify, 0, || written_done(written));
                    return filled;
                }
                super::xmem::AddressTarget::Scattered(scattered, written) => {
                    thread_local! {
                        static PLAIN_SCATTER: std::cell::RefCell<Vec<u8>> =
                            const { std::cell::RefCell::new(Vec::new()) };
                    }
                    let mut kept = PLAIN_SCATTER.take();
                    let data = io::reused_prefix(&mut kept, len);
                    let filled = prof::writing_to(Dest::Buffer, || fill(data));
                    let result = match filled {
                        Ok(n) => {
                            let ok = prof::timed(Phase::Copy, n, || scattered.write(&data[..n]));
                            if ok { Ok(()) } else { Err(E_INVALIDARG) }
                        }
                        Err(hr) => Err(hr),
                    };
                    if kept.len() <= io::KEPT_BUFFER_BYTES {
                        PLAIN_SCATTER.set(kept);
                    } else {
                        io::give(kept);
                    }
                    prof::timed(Phase::PageNotify, 0, || written_done(written));
                    return result;
                }
            }
        }
        // Otherwise, for the 10 s summary, one in eight is looked up (the
        // page table's lock is the title's mapping calls' too).
        static SAMPLE: AtomicU32 = AtomicU32::new(0);
        if !plain_view()
            && SAMPLE.fetch_add(1, Ordering::Relaxed) % 8 == 0
            && super::xmem::in_view(at)
        {
            prof::plain_in_view(len * 8);
        }
        // Opens the memory engine's guards there and tells it the bytes
        // change once `writing` is dropped. `fill` writes from user mode (a
        // file read is read beside first, see `execute`), so a page guarded
        // meanwhile faults into the guard instead of failing the write.
        let writing = prof::timed(Phase::PlainOpen, 0, || {
            victory_mem::final_class::with_source(
                victory_mem::final_class::Source::DirectStorage,
                || victory_gpu::kernel_will_write(request.destination as usize, len),
            )
        });
        // SAFETY: the title's destination holds `destination_size` bytes, at
        // least `len`, and nothing else writes it until completion.
        let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
        let filled = prof::writing_to(Dest::Plain, || fill(out)).map(drop);
        // Said again now that the bytes are there: what the card was given
        // for this range while the read was under way is not them.
        prof::timed(Phase::PlainDone, 0, || {
            victory_gpu::title_memory_written(request.destination as usize, len);
            drop(writing);
        });
        return filled;
    }
    let offset = (request.page_offset & 0xffff) as usize;
    // SAFETY: the title passes a page number per 64 KiB of destination,
    // which holds at least `len` bytes from `offset`.
    let pages = unsafe {
        std::slice::from_raw_parts(
            request.destination.cast::<usize>(),
            (offset + len).div_ceil(PAGE),
        )
    };
    // Consecutive pages of one allocation (the usual case): written in
    // place through one view.
    if let Some((mut window, written)) = super::xmem::page_window(pages, offset, len) {
        prof::kind(1, len);
        let filled = prof::writing_to(Dest::Pages, || fill(window.bytes())).map(drop);
        drop(window);
        // The title maps pages where the card reads them and has them
        // filled afterwards: the GPU side's copies of those addresses
        // learn of the bytes only from this (upstream c75fdba, fork PR
        // #571). After a decode that failed part way too: what it wrote
        // is there.
        prof::timed(Phase::PageNotify, 0, || match written {
            Some(written) => written_done(written),
            None => pages_done(pages, offset, len),
        });
        return filled;
    }
    prof::kind(2, len);
    // This worker's scatter buffer (kept up to `io::KEPT_BUFFER_BYTES`).
    thread_local! {
        static SCATTER: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let mut kept = SCATTER.take();
    let result = scatter(pages, offset, len, io::reused_prefix(&mut kept, len), fill);
    if kept.len() <= io::KEPT_BUFFER_BYTES {
        SCATTER.set(kept);
    } else {
        // Wave 27B: back to the shared pool (freed with the switch off).
        io::give(kept);
    }
    result
}

/// [`into_destination`] into pages that are not one window: filled in
/// `data` (`len` bytes), then written to them.
fn scatter(
    pages: &[usize],
    offset: usize,
    len: usize,
    data: &mut [u8],
    fill: impl FnOnce(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    let n = prof::writing_to(Dest::Buffer, || fill(data))?;
    // A page the title has just made, or a view the host refuses for a
    // moment, comes right a little later: the write is tried again before
    // the request fails (`VICTORY_DSTORAGE_RETRIES`, 12 tries, about 0.9 s
    // in all; 0: not tried again, as before). Runs 175-178 lost 12 to 446
    // reads a launch here, all in one second of the loading; the one build
    // that tried again (run 165) lost none of 13.
    static RETRIES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let retries = *RETRIES.get_or_init(|| {
        std::env::var("VICTORY_DSTORAGE_RETRIES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(12)
    });
    // Since the start: writes that succeeded on a later try, and writes
    // given up.
    static RETRIED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    let mut written = super::xmem::write_physical(pages, offset, &data[..n]);
    let mut tries = 0u32;
    while !written && tries < retries {
        prof::timed(Phase::RetrySleep, 0, || {
            std::thread::sleep(std::time::Duration::from_millis(
                (2u64 << tries.min(6)).min(128),
            ))
        });
        tries += 1;
        written = super::xmem::write_physical(pages, offset, &data[..n]);
    }
    if written {
        if tries > 0 {
            let on_a_retry = RETRIED[0].fetch_add(1, Ordering::Relaxed) + 1;
            tracing::info!(
                offset,
                len,
                tries,
                on_a_retry,
                given_up = RETRIED[1].load(Ordering::Relaxed),
                "dstorage: a destination's physical pages written after a retry"
            );
        }
        // As above, after the write that succeeded.
        prof::timed(Phase::PageNotify, 0, || pages_done(pages, offset, n));
        Ok(())
    } else {
        let given_up = RETRIED[1].fetch_add(1, Ordering::Relaxed) + 1;
        tracing::warn!(
            known = super::xmem::pages_known(pages, offset, len),
            tries,
            given_up,
            on_a_retry = RETRIED[0].load(Ordering::Relaxed),
            "dstorage: retries used up (VICTORY_DSTORAGE_RETRIES)"
        );
        // Said aloud: the title never reads a request's result
        // (it only polls for completion), so a destination left unwritten
        // is a model or texture that silently holds whatever its pages
        // held before.
        tracing::warn!(
            offset,
            len,
            pages = pages.len(),
            "dstorage: a destination's physical pages could not be written (unknown page or a host failure); its request fails"
        );
        Err(E_INVALIDARG)
    }
}

/// Queues that submitted themselves, half full (diagnostics).
static AUTO_SUBMITS: AtomicU32 = AtomicU32::new(0);

/// Slots by the 2020 order, which the argument shapes at
/// the title's call sites match (0x18, 0x20, 0x30 and 0x40 are called).
static QUEUE_VTABLE: Methods<12> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<Queue> as *const (),
    release::<Queue> as *const (),
    enqueue_request as *const (), // 0x18
    enqueue_status as *const (),  // 0x20
    missing::<5> as *const (),    // 0x28 (2020: fence signal)
    submit as *const (),          // 0x30
    missing::<7> as *const (),    // 0x38 (2020: cancel by tag)
    close as *const (),           // 0x40
    missing::<9> as *const (),    // 0x48 (2020: error event)
    missing::<10> as *const (),   // 0x50 (2020: error record)
    missing::<11> as *const (),   // 0x58 (2020: queue info)
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dstorage",
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

#[cfg(test)]
mod tests {
    use std::os::windows::ffi::OsStrExt;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::modules::xgameruntime::method;

    fn call<F: Copy>(object: *mut c_void, slot: usize) -> F {
        // SAFETY: every object here starts with the runtime header.
        method(unsafe { &*object.cast::<Object>() }, slot)
    }

    fn factory() -> *mut c_void {
        let mut factory = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&FACTORY, &mut factory), S_OK);
        factory
    }

    fn open(path: &std::path::Path) -> *mut c_void {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let open: extern "system" fn(*mut c_void, *const u16, *const Guid, Out) -> HRESULT =
            call(factory(), 0x20);
        let mut file = std::ptr::null_mut();
        assert_eq!(
            open(factory(), wide.as_ptr(), std::ptr::null(), &mut file),
            S_OK
        );
        file
    }

    fn status_array(capacity: u32) -> *mut c_void {
        let create: extern "system" fn(
            *mut c_void,
            u32,
            *const c_char,
            *const Guid,
            Out,
        ) -> HRESULT = call(factory(), 0x28);
        let mut array = std::ptr::null_mut();
        let name = c"test".as_ptr();
        assert_eq!(
            create(factory(), capacity, name, std::ptr::null(), &mut array),
            S_OK
        );
        array
    }

    fn new_queue(source_type: u64) -> *mut c_void {
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type,
            capacity: 0x80,
            priority: 0,
            name: c"test".as_ptr(),
            unknown: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        queue
    }

    fn request(
        options: u64,
        destination: *mut c_void,
        destination_size: usize,
        source: *const c_void,
        offset: u64,
        source_size: usize,
    ) -> Request {
        Request {
            options,
            destination,
            page_offset: 0,
            destination_size: destination_size as u32,
            source,
            offset,
            source_size: source_size as u32,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn enqueue(queue: *mut c_void, request: &Request) {
        let f: extern "system" fn(*mut c_void, *const Request) = call(queue, 0x18);
        f(queue, request);
    }

    fn enqueue_status(queue: *mut c_void, array: *mut c_void, index: u32) {
        let f: extern "system" fn(*mut c_void, *mut c_void, u32) = call(queue, 0x20);
        f(queue, array, index);
    }

    fn void(object: *mut c_void, slot: usize) {
        let f: extern "system" fn(*mut c_void) = call(object, slot);
        f(object);
    }

    fn result(array: *mut c_void, index: u32) -> HRESULT {
        let f: extern "system" fn(*mut c_void, u32) -> HRESULT = call(array, 0x20);
        f(array, index)
    }

    /// Polls as the title does, then returns the entry's result.
    fn wait(array: *mut c_void, index: u32) -> HRESULT {
        let done: extern "system" fn(*mut c_void, u32) -> bool = call(array, 0x18);
        let start = Instant::now();
        while !done(array, index) {
            assert!(start.elapsed() < Duration::from_secs(10), "never completed");
            std::thread::sleep(Duration::from_millis(1));
        }
        result(array, index)
    }

    fn file_with(bytes: &[u8]) -> (tempfile::TempDir, *mut c_void) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        std::fs::write(&path, bytes).unwrap();
        let file = open(&path);
        (dir, file)
    }

    fn pattern(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 7 + i / 251) as u8).collect()
    }

    #[test]
    fn request_layout_is_the_titles() {
        assert_eq!(size_of::<Request>(), 0x48);
        assert_eq!(std::mem::offset_of!(Request, destination_size), 0x18);
        assert_eq!(std::mem::offset_of!(Request, source), 0x20);
        assert_eq!(std::mem::offset_of!(Request, source_size), 0x30);
        assert_eq!(std::mem::offset_of!(Request, name), 0x40);
        assert_eq!(std::mem::offset_of!(QueueDesc, unknown), 0x18);
    }

    fn compress_zlib(plain: &[u8]) -> Vec<u8> {
        let mut buf = vec![0u8; zlib_rs::compress_bound(plain.len())];
        let (packed, rc) = zlib_rs::compress_slice(&mut buf, plain, zlib_rs::DeflateConfig::new(6));
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        packed.to_vec()
    }

    #[test]
    fn raw_and_zlib_reads_from_a_file() {
        let plain = pattern(300_000);
        let packed = compress_zlib(&plain);
        let mut contents = plain.clone();
        contents.extend_from_slice(&packed);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));

        let mut raw = vec![0u8; 1000];
        let mut inflated = vec![0u8; plain.len()];
        let at = |b: &mut Vec<u8>| b.as_mut_ptr().cast();
        enqueue(queue, &request(0, at(&mut raw), 1000, file, 5000, 1000));
        let offset = plain.len() as u64;
        let zlib = request(
            ZLIB,
            at(&mut inflated),
            plain.len(),
            file,
            offset,
            packed.len(),
        );
        enqueue(queue, &zlib);
        enqueue_status(queue, array, 0);
        assert_eq!(result(array, 0), E_PENDING, "pending until done");
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(raw, plain[5000..6000]);
        assert_eq!(inflated, plain);
        void(queue, 0x40);
    }

    /// Wave 18B: with more reads than the bound on how many workers run at
    /// once (`active_max`, on by default), the running workers take every
    /// read and the status lands after all of them; every worker is let go.
    #[test]
    fn many_reads_complete_with_the_workers_bounded() {
        let plain = pattern(200_000);
        let packed = compress_zlib(&plain);
        let (_dir, file) = file_with(&packed);
        let (queue, array) = (new_queue(0), status_array(1));
        const N: usize = 40;
        let mut outs: Vec<Vec<u8>> = (0..N).map(|_| vec![0u8; plain.len()]).collect();
        for out in &mut outs {
            let r = request(
                ZLIB,
                out.as_mut_ptr().cast(),
                plain.len(),
                file,
                0,
                packed.len(),
            );
            enqueue(queue, &r);
        }
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert!(outs.iter().all(|o| *o == plain));
        if let Some(s) = scheduler() {
            let lanes = s.lock();
            assert!(lanes.active <= lanes.workers);
            if let Some(max) = active_max() {
                // As many again for late reads (`late`).
                assert!(lanes.active <= 2 * max);
            }
        }
        void(queue, 0x40);
    }

    #[test]
    fn memory_sources_inflate_too() {
        let plain = pattern(70_000);
        let packed = compress_zlib(&plain);
        let (queue, array) = (new_queue(1), status_array(1));
        let mut out = vec![0u8; plain.len()];
        let options = ZLIB | MEMORY_SOURCE;
        let r = request(
            options,
            out.as_mut_ptr().cast(),
            out.len(),
            packed.as_ptr().cast(),
            0,
            packed.len(),
        );
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, plain);
    }

    #[test]
    fn statuses_complete_in_order_with_the_first_failure() {
        let contents = pattern(4096);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(3));
        // Requests in flight together run in any order, so none of them
        // shares a destination (failed ones leave theirs undefined).
        let mut buffers = [[0u8; 16]; 5];
        let [failed, failed_too, out, other, bcpack] =
            buffers.each_mut().map(|b| b.as_mut_ptr().cast());

        // Segment 0: a read past the end, then a bad stream; the first wins.
        enqueue(queue, &request(0, failed, 16, file, 4090, 16));
        enqueue(queue, &request(ZLIB, failed_too, 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        // Segment 1: two reads.
        enqueue(queue, &request(0, other, 16, file, 0, 16));
        enqueue(queue, &request(0, out, 16, file, 100, 16));
        enqueue_status(queue, array, 1);
        void(queue, 0x30);
        // Segment 2: a BCPack request (BC7) whose stream is empty fails.
        with_test_tables();
        enqueue(queue, &request(7 << 1, bcpack, 16, file, 0, 0));
        enqueue_status(queue, array, 2);
        void(queue, 0x30);

        assert_eq!(wait(array, 2), INVALID_DATA);
        assert_eq!(result(array, 0), END_OF_FILE);
        assert_eq!(result(array, 1), S_OK);
        assert_eq!(buffers[2], contents[100..116]);
        assert_eq!(buffers[3], contents[..16]);
    }

    #[test]
    fn half_a_queue_submits_itself() {
        let (_dir, file) = file_with(&pattern(64));
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type: 0,
            capacity: 4,
            priority: 1,
            name: c"small".as_ptr(),
            unknown: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        let array = status_array(1);
        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 8, 16));
        enqueue_status(queue, array, 0); // the second of four: no submit needed
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, pattern(64)[8..24]);
    }

    /// Lanes without workers: what `start` picks, and when statuses land.
    fn lanes(staging: u64) -> Lanes {
        Lanes {
            lanes: HashMap::new(),
            next_id: 0,
            next_seq: 0,
            staged: 0,
            staging,
            starved: false,
            clock: [0; PRIORITY_CLASSES],
            now: 0,
            lane_now: [0; PRIORITY_CLASSES],
            ring_fifo: false,
            ahead: 0,
            blocked: None,
            done: Default::default(),
            refused: 0,
            bcpack: Default::default(),
            since: None,
            info: Default::default(),
            workers: 4,
            gpu_done: VecDeque::new(),
            active: 0,
            capped: 0,
            wakes_saved: 0,
        }
    }

    /// `Lanes::finish` with nothing written, then (with
    /// `VICTORY_VK_DS_BATCH_NOTIFY`) the readied status entries written, as
    /// `Scheduler::settle` would.
    fn finish_now(lanes: &mut Lanes, job: &Job, result: Result<(), HRESULT>) {
        let orphan = lanes.finish(job, result, Default::default());
        assert!(orphan.is_empty());
        for lane in lanes.lanes.values_mut() {
            for (status, hr) in std::mem::take(&mut lane.ready_statuses) {
                status.entry().store(hr, Ordering::Release);
            }
        }
    }

    /// Ranges merge in a page: overlapping and touching ones become one,
    /// apart ones stay apart, in order.
    #[test]
    fn written_ranges_merge() {
        let mut r = Vec::new();
        for (lo, hi) in [(100, 200), (300, 400), (200, 250), (390, 500), (0, 10)] {
            super::super::xmem::merge_range(&mut r, lo, hi);
        }
        assert_eq!(r, vec![(0, 10), (100, 250), (300, 500)]);
        super::super::xmem::merge_range(&mut r, 5, 320);
        assert_eq!(r, vec![(0, 500)]);
    }

    /// With `VICTORY_VK_DS_BATCH_NOTIFY`, a status entry is readied (not
    /// written) and every write before it is readied ahead of it; writes
    /// after the last status entry are readied once nothing runs.
    #[test]
    fn batched_statuses_wait_behind_their_writes() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let lane = l.lanes.get_mut(&0).unwrap();
        // Hand-made: a status ready after its reads, as `flush` sees it.
        let array = status_array(1).cast::<Instance<StatusArray>>();
        add_ref_instance(array);
        // SAFETY: an array we created.
        let entries = unsafe { &(*array).state.entries };
        entries[0].store(E_PENDING, Ordering::Release);
        lane.statuses.push_back((5, Status { array, index: 0 }));
        lane.running.insert(3);
        lane.flush();
        // A read before it still runs: nothing is ready.
        assert!(lane.ready_statuses.is_empty() && lane.ready_written.is_empty());
        lane.running.clear();
        if batch_notify() {
            lane.flush();
            assert_eq!(lane.ready_statuses.len(), 1);
            assert_eq!(result(array.cast(), 0), E_PENDING);
        } else {
            lane.flush();
            assert!(lane.ready_statuses.is_empty());
            assert_eq!(result(array.cast(), 0), S_OK);
        }
    }

    fn read(lanes: &mut Lanes, id: u64, options: u64, size: u32) {
        let mut r = request(options, std::ptr::null_mut(), 0, std::ptr::null(), 0, 0);
        (r.destination_size, r.source_size) = (size, size);
        let lane = lanes.lanes.get_mut(&id).unwrap();
        lane.unsubmitted.push(Command::Read(r));
    }

    #[test]
    fn priorities_share_by_bytes_about_tenfold() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 4096)); // normal
        l.lanes.insert(1, Lane::new(1, 4096)); // high
        l.lanes.insert(2, Lane::new(2, 4096)); // real-time
        for _ in 0..400 {
            for id in 0..3 {
                read(&mut l, id, 0, 4096);
            }
        }
        (0..3).for_each(|id| {
            l.submit(id);
        });
        let mut started = [0u32; 3];
        for _ in 0..333 {
            let job = l.start().unwrap();
            started[job.lane as usize] += 1;
            finish_now(&mut l, &job, Ok(()));
        }
        // Each priority level gets ~10x the bytes of the one below:
        // realtime (~300), high (~30), normal (~3).
        assert_eq!(started[2], 300, "{started:?}");
        assert_eq!(started[1], 30, "{started:?}");
        assert_eq!(started[0], 3, "{started:?}");
    }

    #[test]
    fn ring_fifo_drains_oldest_realtime_lane_first_and_honors_polled_status() {
        let mut l = lanes(STAGING);
        l.ring_fifo = true;
        l.lanes.insert(0, Lane::new(2, 64));
        l.lanes.insert(1, Lane::new(2, 64));
        l.lanes.insert(2, Lane::new(2, 64));

        // Slot 0 submitted first (4 reads), then slot 1 (2 reads).
        for _ in 0..4 {
            read(&mut l, 0, 0, 4096);
        }
        l.submit(0);
        for _ in 0..2 {
            read(&mut l, 1, 0, 4096);
        }
        l.submit(1);

        // Slot 2 submitted last, with a status entry the title polls.
        let array = Instance::create(
            Object::new("dstorage status array", &STATUS_VTABLE),
            StatusArray::new(1, true),
        )
        .cast::<Instance<StatusArray>>();
        for _ in 0..4 {
            read(&mut l, 2, 0, 4096);
        }
        add_ref_instance(array);
        l.lanes
            .get_mut(&2)
            .unwrap()
            .unsubmitted
            .push(Command::Status(Status { array, index: 0 }));
        // SAFETY: an array we created.
        assert!(unsafe { &(*array).state }.enqueued(0));
        l.submit(2);

        // Before slot 2 is polled, slot 0 (oldest) runs first.
        let j0 = l.start().unwrap();
        assert_eq!(j0.lane, 0);
        finish_now(&mut l, &j0, Ok(()));

        // Title polls slot 2's status entry -> sees E_PENDING, marks it asked.
        assert_eq!(result(array.cast(), 0), E_PENDING);

        // Up to MAX_ASKED_FOR reads from slot 2 jump ahead, then slot 0 gets a turn.
        let mut order = Vec::new();
        for _ in 0..5 {
            let job = l.start().unwrap();
            order.push(job.lane);
            finish_now(&mut l, &job, Ok(()));
        }
        assert_eq!(order, vec![2, 2, 2, 0, 2]);
        // Remaining reads drain slot 0 before slot 1.
        let mut tail = Vec::new();
        while let Some(job) = l.start() {
            tail.push(job.lane);
            finish_now(&mut l, &job, Ok(()));
        }
        assert_eq!(tail, vec![0, 0, 1, 1]);
    }

    #[test]
    fn staging_hol_bypass_lets_smaller_reads_proceed() {
        let mut l = lanes(100);
        l.ring_fifo = true;
        l.lanes.insert(0, Lane::new(2, 64));
        l.lanes.insert(1, Lane::new(2, 64));
        read(&mut l, 0, ZLIB, 70);
        read(&mut l, 0, ZLIB, 70); // blocked behind first 70
        l.submit(0);
        for _ in 0..6 {
            read(&mut l, 1, ZLIB, 20);
        }
        l.submit(1);

        let first = l.start().unwrap();
        assert_eq!(first.lane, 0);
        // Remaining staging = 30: one 20-byte read from lane 1 can bypass.
        let bypass = l.start().unwrap();
        assert_eq!(bypass.lane, 1);
        finish_now(&mut l, &bypass, Ok(()));
        // Up to MAX_HOL_BYPASS (4) bypasses total before pausing for leader.
        for _ in 1..MAX_HOL_BYPASS {
            let b = l.start().unwrap();
            assert_eq!(b.lane, 1);
            finish_now(&mut l, &b, Ok(()));
        }
        assert!(l.start().is_none(), "paused after MAX_HOL_BYPASS");
        finish_now(&mut l, &first, Ok(()));
        let leader = l.start().unwrap();
        assert_eq!(leader.lane, 0);
    }

    #[test]
    fn inflate_cache_serves_repeated_file_zlib_reads() {
        let plain = pattern(4096);
        let packed = compress_zlib(&plain);
        let (_dir, file) = file_with(&packed);
        let (queue, array) = (new_queue(2), status_array(2));
        let mut out1 = vec![0u8; plain.len()];
        let mut out2 = vec![0u8; plain.len()];
        let r1 = request(
            ZLIB,
            out1.as_mut_ptr().cast(),
            plain.len(),
            file,
            0,
            packed.len(),
        );
        let r2 = request(
            ZLIB,
            out2.as_mut_ptr().cast(),
            plain.len(),
            file,
            0,
            packed.len(),
        );
        enqueue(queue, &r1);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out1, plain);

        // Second identical request should hit inflate_cache and produce exact bytes.
        enqueue(queue, &r2);
        enqueue_status(queue, array, 1);
        void(queue, 0x30);
        assert_eq!(wait(array, 1), S_OK);
        assert_eq!(out2, plain);
    }

    #[test]
    fn staging_bounds_compressed_bytes_in_flight() {
        let mut l = lanes(100);
        l.lanes.insert(0, Lane::new(0, 64));
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, 0, 1000); // raw: straight to its destination
        l.submit(0);
        let first = l.start().unwrap();
        assert!(l.start().is_none(), "60 + 60 > 100");
        finish_now(&mut l, &first, Ok(()));
        let second = l.start().unwrap();
        let raw = l.start().unwrap();
        assert_eq!((second.staging, raw.staging), (60, 0));
        // Alone, a request larger than the buffer still runs.
        read(&mut l, 0, ZLIB, 500);
        l.submit(0);
        assert!(l.start().is_none());
        finish_now(&mut l, &second, Ok(()));
        assert!(l.start().is_some());
    }

    #[test]
    fn a_status_waits_for_every_earlier_read() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(2).cast::<Instance<StatusArray>>();
        let status = |index| {
            add_ref_instance(array);
            Command::Status(Status { array, index })
        };
        read(&mut l, 0, 0, 16);
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(0));
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(1));
        // SAFETY: an array we created.
        for entry in unsafe { &(*array).state.entries }.iter() {
            entry.store(E_PENDING, Ordering::Release);
        }
        l.submit(0);
        let jobs: Vec<Job> = (0..3).map(|_| l.start().unwrap()).collect();
        // The last read and the first finish; the second then fails.
        finish_now(&mut l, &jobs[2], Ok(()));
        finish_now(&mut l, &jobs[0], Ok(()));
        let results = || (result(array.cast(), 0), result(array.cast(), 1));
        assert_eq!(results(), (E_PENDING, E_PENDING));
        finish_now(&mut l, &jobs[1], Err(INVALID_DATA));
        assert_eq!(results(), (INVALID_DATA, S_OK));
    }

    #[test]
    fn zlib_then_bcpack() {
        with_test_tables();
        let packed = compress_zlib(&BC4_STREAM);
        let (_dir, file) = file_with(&packed);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        let options = ZLIB | 4 << 1;
        let mut r = request(options, out.as_mut_ptr().cast(), 16, file, 0, packed.len());
        r.intermediate_size = BC4_STREAM.len() as u32;
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    /// Wave 27B: requests whose buffers are over 1 MiB (raw reads read
    /// beside, zlib sources, zlib intermediates for BCPack), at odd offsets
    /// and sizes and up to the file's end, many at once and in rounds so the
    /// shared pool hands buffers of one size to requests of another (holding
    /// what the last left): every byte is what the file and the streams say,
    /// a read past the end fails alone, and nothing past a destination is
    /// written.
    #[test]
    fn w27b_large_requests_are_bit_exact_at_odd_offsets_and_the_end() {
        with_test_tables();
        const MB: usize = 1 << 20;
        let raw = pattern(5 * MB + 13);
        let plain = mixed(3 * MB + 5, 27);
        let noisy: Vec<u8> = {
            let mut rng = Lcg(2027);
            (0..(MB + MB / 2 + 3)).map(|_| rng.next() as u8).collect()
        };
        let packed = compress_zlib(&plain);
        let packed_noisy = compress_zlib(&noisy);
        assert!(packed_noisy.len() > MB, "a zlib source over 1 MiB");
        let bc4 = compress_zlib(&BC4_STREAM);
        let mut contents = raw.clone();
        let at_plain = contents.len() as u64;
        contents.extend_from_slice(&packed);
        let at_noisy = contents.len() as u64;
        contents.extend_from_slice(&packed_noisy);
        let at_bc4 = contents.len() as u64;
        contents.extend_from_slice(&bc4);
        let total = contents.len();
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(2));

        // (destination, expected bytes); each destination has 64 guard
        // bytes after it that must stay as they were.
        const GUARD: usize = 64;
        let mut outs: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        let mut planned: Vec<(u64, usize, u64, usize, u32)> = Vec::new();
        for round in 0..3usize {
            let odd = 7 + round * 4093;
            // Raw, unaligned, over 1 MiB.
            planned.push((
                0,
                MB + MB / 2 + 3 + round,
                odd as u64,
                MB + MB / 2 + 3 + round,
                0,
            ));
            outs.push((Vec::new(), raw[odd..odd + MB + MB / 2 + 3 + round].to_vec()));
            // Raw, ending exactly at the raw region's end and at the file's.
            planned.push((0, 2 * MB, (raw.len() - 2 * MB) as u64, 2 * MB, 0));
            outs.push((Vec::new(), raw[raw.len() - 2 * MB..].to_vec()));
            let tail = 2 * MB + round;
            planned.push((0, tail, (total - tail) as u64, tail, 0));
            outs.push((Vec::new(), contents[total - tail..].to_vec()));
            // zlib into 3 MiB + 5, and a source over 1 MiB.
            planned.push((ZLIB, plain.len(), at_plain, packed.len(), 0));
            outs.push((Vec::new(), plain.clone()));
            planned.push((ZLIB, noisy.len(), at_noisy, packed_noisy.len(), 0));
            outs.push((Vec::new(), noisy.clone()));
            // zlib then BCPack through a 2 MiB intermediate.
            planned.push((
                ZLIB | 4 << 1,
                16,
                at_bc4,
                bc4.len(),
                (2 * MB + round) as u32,
            ));
            outs.push((Vec::new(), bc4_blocks().to_vec()));
        }
        for (dest, want) in &mut outs {
            *dest = vec![0xa5; want.len() + GUARD];
        }
        for ((options, dst_len, offset, src_len, inter), (dest, _)) in
            planned.iter().zip(outs.iter_mut())
        {
            let mut r = request(
                *options,
                dest.as_mut_ptr().cast(),
                *dst_len,
                file,
                *offset,
                *src_len,
            );
            r.intermediate_size = *inter;
            enqueue(queue, &r);
        }
        enqueue_status(queue, array, 0);
        // A read past the end fails on its own, after the others.
        let mut past = vec![0u8; 2 * MB];
        enqueue(
            queue,
            &request(
                0,
                past.as_mut_ptr().cast(),
                2 * MB,
                file,
                (total - MB) as u64,
                2 * MB,
            ),
        );
        enqueue_status(queue, array, 1);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(wait(array, 1), END_OF_FILE);
        for (i, (dest, want)) in outs.iter().enumerate() {
            assert!(dest[..want.len()] == want[..], "request {i}: bytes differ");
            assert!(
                dest[want.len()..].iter().all(|&b| b == 0xa5),
                "request {i}: written past its destination"
            );
        }
        void(queue, 0x40);
    }

    /// BCPack tables we made (uniform models; BC4 index pairs: low 3 bits,
    /// next 3 bits), in a folder kept for the test process.
    fn with_test_tables() {
        static DIR: OnceLock<()> = OnceLock::new();
        DIR.get_or_init(|| {
            let mut t = Vec::new();
            for m in 0..128 {
                let g = m / 16;
                for b in 0..9 {
                    let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
                    t.extend_from_slice(&f.to_le_bytes());
                }
            }
            t.extend([0; 256 + 64 + 256]);
            t.extend((0..64u8).map(|v| (v & 7) | (v >> 3) << 4));
            t.resize(bcpack::TABLES_SIZE, 0);
            let dir = tempfile::tempdir().unwrap().keep();
            std::fs::write(dir.join("tables.bin"), t).unwrap();
            use_bcpack_tables(dir);
        });
    }

    /// Two BC4 blocks from the format's test encoder: endpoints 10, -3 with
    /// indices p -> p & 7, then the same block plus 1 everywhere.
    const BC4_STREAM: [u8; 88] = [
        0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 4, 4, 4, 4, 1, 1, 1, 1, 0x10, 0x10, 0x10, 0x10, 2, 1,
        0, 0, 0, 0, 0, 0, 0, 0, 0x14, 5, 0x20, 0x68, 0xb0, 0xf8, 3, 3, 2, 2, 0x24, 0x24, 0x24,
        0x24, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 0x10, 0x10, 0x10, 0x10, 0, 0, 0, 0,
        0x20, 0x68, 0xb0, 0xf8, 0x24, 0x24, 0x24, 0x24, 0, 0, 0, 0, 0, 0, 0, 0,
    ];

    /// What `BC4_STREAM` unpacks to.
    fn bc4_blocks() -> [u8; 16] {
        let code = [0u64, 2, 3, 4, 5, 6, 7, 1];
        let block = |e0: u64, e1: u64, add: usize| {
            let bits = (0..16).fold(0, |a, p| a | code[(p + add) & 7] << (16 + 3 * p));
            (e0 | e1 << 8 | bits).to_le_bytes()
        };
        let mut out = [0; 16];
        out[..8].copy_from_slice(&block(138, 125, 0));
        out[8..].copy_from_slice(&block(139, 126, 1));
        out
    }

    /// `VICTORY_VK_GPU_BCPACK_DIRECT`: where a request's blocks are offered
    /// to the texture uploads, and why not.
    #[test]
    fn card_blocks_are_offered_at_plain_and_page_destinations() {
        use prof::OfferSkip as Skip;
        let mut dest = vec![0u8; 256];
        let at = dest.as_mut_ptr();
        let plain = request(BCPACK, at.cast(), 256, std::ptr::null(), 0, 64);
        assert_eq!(offer_at(&plain, 256, true), Ok(OfferAt::Plain(at as usize)));
        // Short of the destination, empty, or not copied in.
        assert_eq!(offer_at(&plain, 128, true), Err(Skip::Partial));
        assert_eq!(offer_at(&plain, 0, true), Err(Skip::Partial));
        assert_eq!(offer_at(&plain, 256, false), Err(Skip::Partial));
        let none = request(BCPACK, std::ptr::null_mut(), 256, std::ptr::null(), 0, 64);
        assert_eq!(offer_at(&none, 256, true), Err(Skip::NoVa));
        // Physical pages: the page numbers it spans, from its offset.
        let mut list = [7usize, 9, 11];
        let mut pages = request(
            BCPACK | PAGE_DESTINATION,
            list.as_mut_ptr().cast(),
            PAGE + 0x100,
            std::ptr::null(),
            0,
            64,
        );
        pages.page_offset = 0xff00;
        assert_eq!(
            offer_at(&pages, PAGE + 0x100, true),
            Ok(OfferAt::Pages(0xff00, vec![7, 9]))
        );
        // No slot (the direct path off): counted, nothing offered.
        offer(&plain, 256, true, None);
    }

    #[test]
    fn bcpack_requests_unpack_into_the_destination() {
        with_test_tables();
        let mut contents = pattern(100);
        contents.extend_from_slice(&BC4_STREAM);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(
            queue,
            &request(4 << 1, out.as_mut_ptr().cast(), 16, file, 100, 88),
        );
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    /// Requests with this tag go through the GPU batcher (its work on the
    /// CPU in tests, [`gpu_decode`]).
    pub(super) const GPU_TAG: u64 = 0x6770_7562_6370_6b21;

    /// Many BCPack requests (more than a batch) through the batcher, from
    /// memory and from a file, through zlib too: every destination is the
    /// CPU's, and the queue's status entry waits for all of them.
    #[test]
    fn gpu_bcpack_requests_complete_through_the_batcher() {
        with_test_tables();
        let mut contents = pattern(100);
        contents.extend_from_slice(&BC4_STREAM);
        let (_dir, file) = file_with(&contents);
        let packed = compress_zlib(&BC4_STREAM);
        let (queue, array) = (new_queue(1), status_array(1));
        let n = GPU_FLUSH + 9;
        let mut outs = vec![[0u8; 16]; n];
        for (i, out) in outs.iter_mut().enumerate() {
            let mut r = match i % 3 {
                0 => request(
                    4 << 1 | MEMORY_SOURCE,
                    out.as_mut_ptr().cast(),
                    16,
                    BC4_STREAM.as_ptr().cast(),
                    0,
                    BC4_STREAM.len(),
                ),
                1 => request(4 << 1, out.as_mut_ptr().cast(), 16, file, 100, 88),
                _ => {
                    let mut r = request(
                        ZLIB | 4 << 1 | MEMORY_SOURCE,
                        out.as_mut_ptr().cast(),
                        16,
                        packed.as_ptr().cast(),
                        0,
                        packed.len(),
                    );
                    r.intermediate_size = BC4_STREAM.len() as u32;
                    r
                }
            };
            r.tag = GPU_TAG;
            enqueue(queue, &r);
        }
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        for out in &outs {
            assert_eq!(*out, bc4_blocks());
        }
        void(queue, 0x40);
    }

    /// A stream the card finds corrupt is decoded on the CPU, which fails
    /// the request as before; the requests beside it in its batch succeed.
    #[test]
    fn a_corrupt_gpu_bcpack_stream_fails_its_request_only() {
        with_test_tables();
        let (queue, array) = (new_queue(1), status_array(2));
        let mut good = [0u8; 16];
        let mut bad = [0u8; 16];
        let mut r = request(
            4 << 1 | MEMORY_SOURCE,
            good.as_mut_ptr().cast(),
            16,
            BC4_STREAM.as_ptr().cast(),
            0,
            BC4_STREAM.len(),
        );
        r.tag = GPU_TAG;
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        // Cut short: the lanes run out of bytes.
        let mut r = request(
            4 << 1 | MEMORY_SOURCE,
            bad.as_mut_ptr().cast(),
            16,
            BC4_STREAM.as_ptr().cast(),
            0,
            40,
        );
        r.tag = GPU_TAG;
        enqueue(queue, &r);
        enqueue_status(queue, array, 1);
        void(queue, 0x30);
        assert_eq!(wait(array, 1), INVALID_DATA);
        assert_eq!(result(array, 0), S_OK);
        assert_eq!(good, bc4_blocks());
    }

    /// GPU BCPack v2: requests far past a batch, from several threads at
    /// once, through the batcher and the completer: every destination is
    /// the CPU's, and each queue's status entry waits for all of its own.
    #[test]
    fn gpu_bcpack_requests_from_many_queues_complete_through_v2() {
        with_test_tables();
        let threads: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(|| {
                    let (queue, array) = (new_queue(1), status_array(1));
                    let n = 3 * GPU_FLUSH + 5;
                    let mut outs = vec![[0u8; 16]; n];
                    for out in &mut outs {
                        let mut r = request(
                            4 << 1 | MEMORY_SOURCE,
                            out.as_mut_ptr().cast(),
                            16,
                            BC4_STREAM.as_ptr().cast(),
                            0,
                            BC4_STREAM.len(),
                        );
                        r.tag = GPU_TAG;
                        enqueue(queue, &r);
                    }
                    enqueue_status(queue, array, 0);
                    void(queue, 0x30);
                    assert_eq!(wait(array, 0), S_OK);
                    assert!(outs.iter().all(|o| *o == bc4_blocks()));
                    void(queue, 0x40);
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
    }

    /// Early completion's destinations (`VICTORY_VK_DS_EARLY`, condition
    /// (b)): plain, all of it, whole 64 KiB units.
    #[test]
    fn early_targets_are_whole_plain_units() {
        let at = |dest: usize, size: usize, options: u64, len: usize| {
            let r = request(options, dest as *mut c_void, size, std::ptr::null(), 0, 0);
            early_target(&r, len)
        };
        let va = 0x7_0000_0000usize;
        assert_eq!(at(va, 0x2_0000, 7 << 1, 0x2_0000), Some(va));
        // Not all of it, not whole units, not aligned, pages, null.
        assert_eq!(at(va, 0x2_0000, 7 << 1, 0x1_0000), None);
        assert_eq!(at(va, 0x1_8000, 7 << 1, 0x1_8000), None);
        assert_eq!(at(va + 0x1000, 0x1_0000, 7 << 1, 0x1_0000), None);
        assert_eq!(at(va, 0x1_0000, 7 << 1 | PAGE_DESTINATION, 0x1_0000), None);
        assert_eq!(at(0, 0x1_0000, 7 << 1, 0x1_0000), None);
    }

    /// The batcher's urgency: a poll of an entry not complete flags the
    /// batcher only while requests wait for it.
    #[test]
    fn a_title_wait_flags_the_batcher_only_with_requests_waiting() {
        // Other tests may have requests waiting: only the empty case is
        // certain here.
        if GPU_WAITING.load(Ordering::Relaxed) == 0 {
            let before = GPU_URGENT.load(Ordering::Relaxed);
            title_waits();
            assert_eq!(GPU_URGENT.load(Ordering::Relaxed), before);
        }
    }

    #[test]
    fn a_closed_queue_completes_nothing() {
        let (_dir, file) = file_with(&pattern(64));
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        void(queue, 0x40);
        void(queue, 0x30);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(result(array, 0), E_PENDING);
        assert_eq!(out, [0; 16]);
    }

    /// Our file object's state.
    fn file_state(file: *mut c_void) -> &'static mut File {
        // SAFETY: a file object `open` made, alive while the test holds it.
        unsafe { &mut (*file.cast::<Instance<File>>()).state }
    }

    fn queue_id(queue: *mut c_void) -> u64 {
        // SAFETY: a queue object `new_queue` made.
        unsafe { (*queue.cast::<Instance<Queue>>()).state.id }
    }

    /// Many small raw and zlib reads of one file at adjacent offsets (read
    /// ahead, merged), memory sources between them, and status entries
    /// between those: every byte lands, every status entry in order. With
    /// `ahead` false, the file is not on the port: each worker reads its own
    /// request, as with `VICTORY_DSTORAGE_IO_BATCH=0`.
    fn mixed_queue(ahead: bool) {
        let plain = pattern(64 * 1024);
        let packed = compress_zlib(&plain);
        let mut contents = pattern(400_000);
        let zlib_at = contents.len();
        contents.extend_from_slice(&packed);
        contents.extend_from_slice(&packed);
        let (_dir, file) = file_with(&contents);
        if !ahead {
            file_state(file).iocp = false;
        }
        assert_eq!(file_state(file).iocp, ahead && batch::on());
        let (queue, array) = (new_queue(0), status_array(4));
        const RAW: usize = 48;
        let mut raws: Vec<Vec<u8>> = (0..RAW).map(|_| vec![0u8; 4000]).collect();
        let mut zlibs: Vec<Vec<u8>> = (0..2).map(|_| vec![0u8; plain.len()]).collect();
        let mut mems: Vec<Vec<u8>> = (0..3).map(|_| vec![0u8; plain.len()]).collect();
        let wanted = batch::engine().map(|e| e.stats.wanted.load(Ordering::Relaxed));
        for (i, out) in raws.iter_mut().enumerate() {
            // 4,000 bytes every 4,096: small gaps, out of order by halves.
            let k = (i * 25) % RAW;
            let r = request(
                0,
                out.as_mut_ptr().cast(),
                4000,
                file,
                (k * 4096) as u64,
                4000,
            );
            enqueue(queue, &r);
            if i % 16 == 15 {
                enqueue_status(queue, array, (i / 16) as u32);
            }
            if i % 20 == 0 {
                let m = &mut mems[i / 20];
                let r = request(
                    ZLIB | MEMORY_SOURCE,
                    m.as_mut_ptr().cast(),
                    plain.len(),
                    packed.as_ptr().cast(),
                    0,
                    packed.len(),
                );
                enqueue(queue, &r);
            }
        }
        for (j, out) in zlibs.iter_mut().enumerate() {
            let at = (zlib_at + j * packed.len()) as u64;
            let r = request(
                ZLIB,
                out.as_mut_ptr().cast(),
                plain.len(),
                file,
                at,
                packed.len(),
            );
            enqueue(queue, &r);
        }
        enqueue_status(queue, array, 3);
        void(queue, 0x30);
        assert_eq!(wait(array, 3), S_OK);
        for index in 0..3 {
            assert_eq!(result(array, index), S_OK);
        }
        for (i, out) in raws.iter().enumerate() {
            let k = ((i * 25) % RAW) * 4096;
            assert_eq!(out[..], contents[k..k + 4000], "raw {i}");
        }
        assert!(zlibs.iter().chain(&mems).all(|o| *o == plain));
        if let (Some(e), Some(before)) = (batch::engine(), wanted) {
            let now = e.stats.wanted.load(Ordering::Relaxed);
            if ahead {
                assert!(now >= before + (RAW + 2) as u64, "{before} -> {now}");
            }
        }
        if let Some(e) = batch::engine() {
            assert_eq!(e.entries_of(queue_id(queue)), 0, "every read taken");
        }
        void(queue, 0x40);
    }

    #[test]
    fn io_batch_reads_ahead_and_statuses_land_in_order() {
        mixed_queue(true);
    }

    #[test]
    fn io_batch_off_for_a_file_reads_as_before() {
        mixed_queue(false);
    }

    /// Which requests are read ahead: file sources on the port, within the
    /// engine's span, with options a worker reads for; not memory sources,
    /// unknown options, raw ones larger than their destination, or a file
    /// off the port.
    #[test]
    fn io_batch_reads_ahead_only_what_a_worker_would_read() {
        let Some(engine) = batch::engine() else {
            return;
        };
        let (_dir, file) = file_with(&pattern(64));
        let mut out = [0u8; 16];
        let dst = out.as_mut_ptr().cast();
        let want = |r: &Request| prefetch_want(engine, r, 0, 1, 0).is_some();
        assert!(want(&request(0, dst, 16, file, 8, 16)));
        assert!(want(&request(ZLIB, dst, 16, file, 8, 64)));
        assert!(
            !want(&request(0, dst, 16, file, 8, 17)),
            "larger than its destination"
        );
        assert!(
            !want(&request(1 << 5, dst, 16, file, 8, 16)),
            "unknown option"
        );
        assert!(!want(&request(MEMORY_SOURCE, dst, 16, file, 8, 16)));
        assert!(!want(&request(0, dst, 16, file, 8, 0)), "empty");
        assert!(
            !want(&request(0, dst, 16, file, u64::MAX - 4, 16)),
            "past the end"
        );
        let span = engine.config().span as usize;
        assert!(
            !want(&request(ZLIB, dst, 16, file, 0, span + 1)),
            "past the span"
        );
        let w = prefetch_want(engine, &request(0, dst, 16, file, 8, 16), 3, 2, 77).unwrap();
        assert_eq!((w.seq, w.lane, w.class, w.offset, w.len), (77, 3, 2, 8, 16));
        file_state(file).iocp = false;
        assert!(!want(&request(0, dst, 16, file, 8, 16)), "off the port");
    }

    /// A queue closed with reads issued ahead and not started: closing
    /// returns, nothing completes, and the reads are dropped.
    #[test]
    fn io_batch_a_closed_queue_drops_its_reads_ahead() {
        let contents = pattern(1 << 20);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));
        let id = queue_id(queue);
        let mut outs: Vec<Vec<u8>> = (0..100).map(|_| vec![0u8; 8192]).collect();
        for (i, out) in outs.iter_mut().enumerate() {
            let r = request(
                0,
                out.as_mut_ptr().cast(),
                8192,
                file,
                (i * 8192) as u64,
                8192,
            );
            enqueue(queue, &r);
        }
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        void(queue, 0x40);
        if let Some(e) = batch::engine() {
            assert_eq!(e.entries_of(id), 0);
        }
        // What ran before the close landed whole; the rest is untouched.
        for (i, out) in outs.iter().enumerate() {
            assert!(
                *out == contents[i * 8192..][..8192] || out.iter().all(|&b| b == 0),
                "read {i} landed in part"
            );
        }
    }

    #[test]
    fn physical_page_destinations() {
        use crate::modules::xmem;
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()),
            1
        );
        // Where the title would see them: a reservation of 64 KiB pages.
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(
            xmem::XMemMapPhysicalPages(mapped, 2, pages.as_ptr()),
            mapped
        );

        let plain = pattern(100);
        let (queue, array) = (new_queue(1), status_array(1));
        let mut r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            pages.as_mut_ptr().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        r.page_offset = (PAGE - 40) as u64; // across the page boundary
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        // SAFETY: both pages are mapped read-write.
        let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>().add(PAGE - 40), 100) };
        assert_eq!(seen, plain);
    }
    #[test]
    fn a_queue_that_submits_itself_holds_reads_into_pages() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(1).cast::<Instance<StatusArray>>();
        read(&mut l, 0, PAGE_DESTINATION, 16);
        read(&mut l, 0, 0, 16);
        add_ref_instance(array);
        l.lanes
            .get_mut(&0)
            .unwrap()
            .unsubmitted
            .push(Command::Status(Status { array, index: 0 }));
        l.submit_as(0, false);
        // Only the plain read starts; the status waits behind the held one.
        let plain = l.start().unwrap();
        assert_eq!(plain.request.options, 0);
        assert!(l.start().is_none());
        finish_now(&mut l, &plain, Ok(()));
        assert_eq!(l.lanes[&0].held.len(), 2);
        l.submit(0);
        let paged = l.start().unwrap();
        assert_eq!(paged.request.options, PAGE_DESTINATION);
        assert!(l.lanes[&0].held.is_empty());
        assert!(!l.lanes[&0].statuses.is_empty());
        finish_now(&mut l, &paged, Ok(()));
        assert!(l.lanes[&0].statuses.is_empty());
    }

    #[test]
    fn a_page_list_the_title_changes_before_its_submit() {
        use crate::modules::xmem;
        let (mut given, mut pages) = (2usize, [0usize; 2]);
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(
            xmem::XMemMapPhysicalPages(mapped, 2, pages.as_ptr()),
            mapped
        );
        // The title's page table: still the page's previous owner when the
        // request is enqueued, the right page by its Submit.
        let mut list = [pages[0]];
        let plain = pattern(4096);
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type: 0,
            capacity: 4,
            priority: 1,
            name: c"pages".as_ptr(),
            unknown: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        let array = status_array(1);
        let r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            list.as_mut_ptr().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        enqueue(queue, &r);
        let mut out = [0u8; 16];
        enqueue(
            queue,
            &request(
                MEMORY_SOURCE,
                out.as_mut_ptr().cast(),
                16,
                plain.as_ptr().cast(),
                0,
                16,
            ),
        );
        // Half of four: the queue submitted itself. Time for a read started
        // then to land in the old page.
        std::thread::sleep(std::time::Duration::from_millis(50));
        // SAFETY: the list outlives the request, which reads it when it runs.
        unsafe { std::ptr::write_volatile(list.as_mut_ptr(), pages[1]) };
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, plain[..16]);
        // SAFETY: both pages are mapped read-write.
        let (first, second) = unsafe {
            (
                std::slice::from_raw_parts(mapped.cast::<u8>(), plain.len()),
                std::slice::from_raw_parts(mapped.cast::<u8>().add(PAGE), plain.len()),
            )
        };
        assert_eq!(second, plain);
        assert!(first.iter().all(|&b| b == 0), "the old page was written");
    }

    #[test]
    fn zlib_into_pages_in_place_and_across_allocations() {
        use crate::modules::xmem;
        let allocate = |n: usize| {
            let (mut pages, mut given) = (vec![0usize; n], n);
            assert_eq!(
                xmem::XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
                1
            );
            pages
        };
        let (a, b) = (allocate(3), allocate(1));
        let plain = pattern(2 * PAGE + 100);
        let packed = compress_zlib(&plain);
        // One allocation's pages in order (one window), then pages of two
        // (through a buffer), both from 50 bytes into the first.
        let mut destinations = [a.clone(), vec![a[0], a[1], b[0]]];
        let (queue, array) = (new_queue(1), status_array(1));
        for pages in &mut destinations {
            let mut r = request(
                ZLIB | PAGE_DESTINATION | MEMORY_SOURCE,
                pages.as_mut_ptr().cast(),
                plain.len(),
                packed.as_ptr().cast(),
                0,
                packed.len(),
            );
            r.page_offset = 50;
            enqueue(queue, &r);
        }
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        for pages in &destinations {
            let mapped = xmem::XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                0x2000 | 0x2040_0000, // reserve, 64 KiB pages
                0,
                0x04,
            );
            assert!(!mapped.is_null());
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 3, pages.as_ptr()),
                mapped
            );
            // SAFETY: all three pages are mapped read-write.
            let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), 3 * PAGE) };
            assert!(seen[..50].iter().all(|&b| b == 0));
            assert_eq!(seen[50..50 + plain.len()], plain);
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 3, std::ptr::null()),
                mapped
            );
        }
        assert_eq!(xmem::XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(xmem::XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    /// The prompt movie is replaced (`prompts::at_read`) wherever the title has
    /// it inflated: in place, into a page window, a title address inside a
    /// view, and the buffer for pages of two allocations; staged, into any
    /// other address. The title sees its own bytes in none of them once the
    /// read is done, and nothing beside them changes.
    #[test]
    fn the_prompt_movie_is_replaced_in_place_and_staged() {
        use crate::modules::{prompts, xmem};
        let movie = prompts::tests::prompt_movie();
        let want = victory_game::prompt_glyphs::rebuild(&movie).unwrap();
        assert_eq!(want.len(), movie.len());
        assert_ne!(want, movie);
        let packed = compress_zlib(&movie);
        let (_dir, file) = file_with(&packed);
        let allocate = |n: usize| {
            let (mut pages, mut given) = (vec![0usize; n], n);
            assert_eq!(
                xmem::XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
                1
            );
            pages
        };
        let map = |pages: &[usize]| {
            let mapped = xmem::XMemVirtualAlloc(
                std::ptr::null_mut(),
                pages.len() * PAGE,
                0x2000 | 0x2040_0000, // reserve, 64 KiB pages
                0,
                0x04,
            );
            assert!(!mapped.is_null());
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, pages.len(), pages.as_ptr()),
                mapped
            );
            mapped
        };
        let (mut window, view, a, b) = (allocate(2), allocate(2), allocate(1), allocate(1));
        let mut split = vec![a[0], b[0]];
        let view_at = map(&view);
        // Across the pages' border.
        let at = PAGE - 100;
        let n = movie.len();
        let mut plain = vec![0u8; n + 64];
        let mut from_memory = vec![0u8; n];
        let (queue, array) = (new_queue(0), status_array(2));
        for pages in [&mut window, &mut split] {
            let to = pages.as_mut_ptr().cast();
            let mut r = request(ZLIB | PAGE_DESTINATION, to, n, file, 0, packed.len());
            r.page_offset = at as u64;
            enqueue(queue, &r);
        }
        for to in [
            view_at.wrapping_byte_add(at),
            plain.as_mut_ptr().cast::<c_void>(),
        ] {
            enqueue(queue, &request(ZLIB, to, n, file, 0, packed.len()));
        }
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        // Not a read of a file: left alone.
        let memory = new_queue(1);
        let to = from_memory.as_mut_ptr().cast();
        let from = packed.as_ptr().cast();
        let r = request(ZLIB | MEMORY_SOURCE, to, n, from, 0, packed.len());
        enqueue(memory, &r);
        enqueue_status(memory, array, 1);
        void(memory, 0x30);
        assert_eq!(wait(array, 1), S_OK);
        assert!(from_memory == movie, "a memory source");

        assert!(plain[..n] == want[..], "staged");
        assert!(plain[n..].iter().all(|&b| b == 0));
        let (window_at, split_at) = (map(&window), map(&split));
        for (what, mapped) in [
            ("a page window", window_at),
            ("an address in a view", view_at),
            ("pages of two allocations", split_at),
        ] {
            // SAFETY: both pages are mapped read-write.
            let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), 2 * PAGE) };
            assert!(seen[at..at + n] == want[..], "{what}");
            assert!(seen[..at].iter().all(|&b| b == 0), "{what}: before");
            assert!(seen[at + n..].iter().all(|&b| b == 0), "{what}: after");
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 2, std::ptr::null()),
                mapped
            );
        }
        for pages in [&window, &view, &a, &b] {
            assert_eq!(xmem::XMemFreePhysicalPages(pages.len(), pages.as_ptr()), 1);
        }
    }

    #[test]
    fn zlib_inflate_handles_short_exact_empty_and_bad_streams() {
        let plain = pattern(65_537);
        let packed = compress_zlib(&plain);

        // Exact fit.
        let mut exact = vec![0u8; plain.len()];
        assert_eq!(inflate(&packed, &mut exact), Ok(plain.len()));
        assert_eq!(exact, plain);

        // Short stream into a larger buffer passes and returns bytes written;
        // guard bytes outside the slice passed to `inflate` stay untouched.
        let mut larger = vec![0xAA; plain.len() + 64];
        assert_eq!(
            inflate(&packed, &mut larger[..plain.len() + 32]),
            Ok(plain.len())
        );
        assert_eq!(&larger[..plain.len()], &plain[..]);
        assert!(larger[plain.len() + 32..].iter().all(|&b| b == 0xAA));

        // Empty valid stream passes for empty or non-empty destinations.
        let empty = compress_zlib(&[]);
        assert_eq!(inflate(&empty, &mut []), Ok(0));
        let mut scratch = [0x55u8; 4];
        assert_eq!(inflate(&empty, &mut scratch), Ok(0));

        // Oversized stream (destination too small, including empty) fails.
        let mut small = vec![0u8; plain.len() - 1];
        assert_eq!(inflate(&packed, &mut small), Err(INVALID_DATA));
        assert_eq!(inflate(&packed, &mut []), Err(INVALID_DATA));

        // Truncated stream (missing trailer or payload bytes) fails.
        let mut out = vec![0u8; plain.len()];
        assert_eq!(
            inflate(&packed[..packed.len() - 1], &mut out),
            Err(INVALID_DATA)
        );
        assert_eq!(
            inflate(&packed[..packed.len() / 2], &mut out),
            Err(INVALID_DATA)
        );
        assert_eq!(inflate(&[], &mut out), Err(INVALID_DATA));

        // Corrupt Adler-32 trailer fails.
        let mut bad_adler = packed.clone();
        *bad_adler.last_mut().unwrap() ^= 1;
        assert_eq!(inflate(&bad_adler, &mut out), Err(INVALID_DATA));

        // Corrupt header/payload fails, and subsequent valid inflate on the
        // same thread still succeeds (verifies thread-local state reset).
        let mut bad_body = packed.clone();
        bad_body[2] ^= 0xFF;
        assert_eq!(inflate(&bad_body, &mut out), Err(INVALID_DATA));
        assert_eq!(inflate(&packed, &mut out), Ok(plain.len()));
        assert_eq!(out, plain);
    }

    fn compress_zlib_level(plain: &[u8], level: i32) -> Vec<u8> {
        let mut buf = vec![0u8; zlib_rs::compress_bound(plain.len())];
        let (packed, rc) =
            zlib_rs::compress_slice(&mut buf, plain, zlib_rs::DeflateConfig::new(level));
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        packed.to_vec()
    }

    /// A small LCG: the same bytes on every run.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() as usize) % n.max(1)
        }
    }

    /// Bytes like a mixed asset: runs, repeats of earlier text, a small
    /// alphabet and some noise; zlib packs them about 2-4x.
    fn mixed(n: usize, seed: u64) -> Vec<u8> {
        let mut rng = Lcg(seed);
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            match rng.below(4) {
                0 => {
                    let b = rng.next() as u8;
                    out.extend(std::iter::repeat_n(b, 1 + rng.below(40)));
                }
                1 if out.len() > 64 => {
                    let back = 1 + rng.below(out.len().min(32_768));
                    let at = out.len() - back;
                    for i in 0..(3 + rng.below(200)) {
                        out.push(out[at + i % back]);
                    }
                }
                2 => {
                    for _ in 0..rng.below(64) {
                        out.push(b"etaoin shrdlu"[rng.below(13)]);
                    }
                }
                _ => {
                    for _ in 0..rng.below(16) {
                        out.push(rng.next() as u8);
                    }
                }
            }
        }
        out.truncate(n);
        out
    }

    /// What one engine made of a stream: its result and the bytes it wrote.
    fn run_engine(
        engine: fn(&[u8], &mut [u8]) -> Result<usize, HRESULT>,
        source: &[u8],
        len: usize,
    ) -> (Result<usize, HRESULT>, Vec<u8>) {
        let mut out = vec![0xC3u8; len];
        let result = engine(source, &mut out);
        let n = result.unwrap_or(0);
        out.truncate(n);
        (result, out)
    }

    fn libdeflate_only(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
        inflate_libdeflate(source, out).map_err(|_| INVALID_DATA)
    }

    /// Compares libdeflate alone, zlib-rs alone and `inflate` (libdeflate,
    /// then zlib-rs on a refusal) on one stream and destination length.
    /// `inflate` must match zlib-rs exactly; returns whether libdeflate
    /// alone took a stream zlib-rs refuses (counted by the callers).
    fn engines_agree(source: &[u8], len: usize, what: &str) -> bool {
        let zlib = run_engine(inflate_zlib, source, len);
        let fast = run_engine(libdeflate_only, source, len);
        let both = run_engine(inflate, source, len);
        // Through the staging buffer: the same result, and on success the
        // whole destination as zlib-rs leaves it (bytes past a short stream
        // untouched).
        let mut staged = vec![0xC3u8; len];
        let staged_result = inflate_to_destination(source, &mut staged);
        assert_eq!(staged_result, zlib.0, "{what}: staged result vs zlib-rs");
        if let Ok(n) = staged_result {
            assert!(staged[..n] == zlib.1[..], "{what}: staged bytes");
            assert!(
                staged[n..].iter().all(|&b| b == 0xC3),
                "{what}: staged tail"
            );
        }
        if let Ok(n) = fast.0 {
            // A stream libdeflate takes, zlib-rs takes the same way.
            if zlib.0.is_ok() {
                assert_eq!(zlib.0, Ok(n), "{what}: lengths");
                assert!(zlib.1 == fast.1, "{what}: bytes differ");
            }
        }
        assert_eq!(both.0, zlib.0, "{what}: inflate result vs zlib-rs");
        assert!(both.1 == zlib.1, "{what}: inflate bytes vs zlib-rs");
        fast.0.is_ok() && zlib.0.is_err()
    }

    #[test]
    fn inflate_engine_switch_reads_fast_and_zlib() {
        assert!(inflate_fast_from(None));
        assert!(inflate_fast_from(Some("")));
        assert!(inflate_fast_from(Some("fast")));
        assert!(inflate_fast_from(Some(" FAST ")));
        assert!(!inflate_fast_from(Some("zlib")));
        assert!(!inflate_fast_from(Some("0")));
        assert!(!inflate_fast_from(Some("libdeflate")));
    }

    #[test]
    fn inflate_engines_agree_on_edge_cases() {
        let mut lenient = 0;
        let mut corpora: Vec<(String, Vec<u8>)> = vec![
            ("empty".into(), Vec::new()),
            ("one".into(), vec![42]),
            ("pattern".into(), pattern(65_537)),
            ("mixed".into(), mixed(300_000, 1)),
            ("zeros".into(), vec![0; 1 << 20]),
        ];
        let mut rng = Lcg(7);
        corpora.push((
            "noise".into(),
            (0..100_000).map(|_| rng.next() as u8).collect(),
        ));
        for (name, plain) in &corpora {
            // Level 0 is stored blocks only; 1 and 9 many Huffman blocks.
            for level in [0, 1, 6, 9] {
                let packed = compress_zlib_level(plain, level);
                let what = format!("{name} level {level}");
                let n = plain.len();
                // Exact, oversized, one short, empty destination.
                for len in [n, n + 1, n + 4096, n.saturating_sub(1), 0] {
                    lenient += engines_agree(&packed, len, &format!("{what} len {len}")) as usize;
                }
                let mut out = vec![0u8; n];
                assert_eq!(inflate(&packed, &mut out), Ok(n), "{what}");
                assert!(out == *plain, "{what}: bytes");
                // Trailing bytes after the Adler-32 trailer are ignored.
                for tail in [&[0u8][..], &[0xFF; 7][..], &packed[..packed.len().min(100)]] {
                    let mut with_tail = packed.clone();
                    with_tail.extend_from_slice(tail);
                    lenient += engines_agree(&with_tail, n, &format!("{what} tail")) as usize;
                    assert_eq!(inflate(&with_tail, &mut out), Ok(n), "{what} tail");
                }
                // Truncated anywhere.
                let cuts: Vec<usize> = if packed.len() <= 64 {
                    (0..packed.len()).collect()
                } else {
                    (0..64)
                        .map(|_| rng.below(packed.len()))
                        .chain([1, 2, 6, packed.len() - 1])
                        .collect()
                };
                for cut in cuts {
                    lenient +=
                        engines_agree(&packed[..cut], n, &format!("{what} cut {cut}")) as usize;
                    assert_eq!(
                        inflate(&packed[..cut], &mut out),
                        Err(INVALID_DATA),
                        "{what} cut {cut}"
                    );
                }
            }
        }
        // Headers: preset dictionary, a 64 KiB window, a bad check, not deflate.
        let packed = compress_zlib(&pattern(1000));
        for header in [[0x78, 0xBB], [0x88, 0x1C], [0x78, 0x9D], [0x79, 0x9C]] {
            let mut bad = packed.clone();
            bad[..2].copy_from_slice(&header);
            lenient += engines_agree(&bad, 1000, &format!("header {header:02x?}")) as usize;
        }
        // Small windows in the header (CINFO 0..7) on a stream that reaches
        // back 32 KiB.
        let plain = mixed(100_000, 3);
        let packed = compress_zlib_level(&plain, 9);
        for cinfo in 0..8u16 {
            let mut hdr = (cinfo << 12) | (8 << 8) | (2 << 6);
            hdr += (31 - hdr % 31) % 31;
            let mut bad = packed.clone();
            bad[..2].copy_from_slice(&hdr.to_be_bytes());
            lenient += engines_agree(&bad, plain.len(), &format!("cinfo {cinfo}")) as usize;
        }
        assert_eq!(lenient, 0, "streams libdeflate took and zlib-rs refused");
    }

    #[test]
    fn inflate_to_destination_stages_small_and_large_requests() {
        // Kept buffer, then one past it (its own buffer), then small again.
        for n in [65_536, STAGE_KEPT_BYTES + 4097, 1000] {
            let plain = mixed(n, n as u64);
            let packed = compress_zlib(&plain);
            let mut out = vec![0x5Au8; n + 100];
            assert_eq!(inflate_to_destination(&packed, &mut out), Ok(n));
            assert!(out[..n] == plain[..]);
            assert!(
                out[n..].iter().all(|&b| b == 0x5A),
                "tail past a short stream"
            );
            assert_eq!(
                inflate_to_destination(&packed, &mut out[..n - 1]),
                Err(INVALID_DATA)
            );
        }
    }

    /// In place only while a destination of ours is filled, with the bytes
    /// the staged way gives; a title address is staged.
    #[test]
    fn inflate_in_place_is_for_memory_of_ours_only() {
        assert!(!in_place(), "no destination");
        let plain = mixed(200_000, 3);
        let packed = compress_zlib(&plain);
        for dest in [Dest::Buffer, Dest::Pages, Dest::Plain] {
            let ours = !matches!(dest, Dest::Plain);
            let mut out = vec![0x5Au8; plain.len()];
            let n = prof::writing_to(dest, || {
                assert_eq!(in_place(), ours);
                inflate_to_destination(&packed, &mut out)
            });
            assert_eq!(n, Ok(plain.len()));
            assert!(out == plain);
            let bad = prof::writing_to(dest, || inflate_to_destination(&packed[..99], &mut out));
            assert_eq!(bad, Err(INVALID_DATA));
        }
        assert!(!in_place(), "over again");
    }

    /// A raw file read into pages mapped at a title address, and into pages of
    /// two allocations: read straight into our view, or into the buffer.
    #[test]
    fn raw_reads_land_in_views_in_place() {
        use crate::modules::xmem;
        let (mut a, mut b, mut n, mut m) = ([0usize; 2], [0usize; 1], 2, 1);
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut n, a.as_mut_ptr()),
            1
        );
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut m, b.as_mut_ptr()),
            1
        );
        let pages = [a[0], a[1], b[0]];
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert_eq!(
            xmem::XMemMapPhysicalPages(mapped, 3, pages.as_ptr()),
            mapped
        );
        let bytes = pattern(3 * PAGE);
        let (_dir, file) = file_with(&bytes);
        let (queue, array) = (new_queue(0), status_array(1));
        // One page and a bit of one allocation, then across the two.
        for (at, len) in [(7, PAGE + 100), (PAGE + 200, 2 * PAGE - 300)] {
            let to = mapped.wrapping_byte_add(at);
            enqueue(queue, &request(0, to, len, file, at as u64, len));
        }
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        // SAFETY: three pages mapped read-write.
        let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), 3 * PAGE) };
        for (k, (&got, &want)) in seen.iter().zip(&bytes).enumerate() {
            let read = (7..PAGE + 107).contains(&k) || (PAGE + 200..3 * PAGE - 100).contains(&k);
            assert_eq!(got, if read { want } else { 0 }, "byte {k}");
        }
        assert_eq!(
            xmem::XMemMapPhysicalPages(mapped, 3, std::ptr::null()),
            mapped
        );
        assert_eq!(xmem::XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// `serial_in_place_speed -- --ignored --nocapture`: inflate into cold
    /// destinations beside first against in place, on 1 and 4 threads.
    #[test]
    #[ignore]
    fn serial_in_place_speed() {
        const TOTAL: usize = 64 << 20;
        for chunk in [64 << 10, 256 << 10] {
            let packs: Vec<Vec<u8>> = (0..64)
                .map(|k| compress_zlib_level(&mixed(chunk, k), 6))
                .collect();
            for threads in [1usize, 4] {
                let mut took = [Vec::new(), Vec::new()];
                for round in 0..40 {
                    let dest = [Dest::Plain, Dest::Pages][round % 2];
                    let mut out = vec![1u8; TOTAL];
                    let t = std::time::Instant::now();
                    std::thread::scope(|s| {
                        for part in out.chunks_mut(TOTAL / threads) {
                            let packs = &packs;
                            s.spawn(move || {
                                for (k, to) in part.chunks_mut(chunk).enumerate() {
                                    let p = &packs[k % packs.len()];
                                    let n =
                                        prof::writing_to(dest, || inflate_to_destination(p, to));
                                    assert_eq!(n, Ok(chunk));
                                }
                            });
                        }
                    });
                    let ms = t.elapsed().as_secs_f64() * 1e3 * threads as f64;
                    took[round % 2].push(ms / (TOTAL as f64 / 1e6));
                }
                took.iter_mut().for_each(|t| t.sort_by(f64::total_cmp));
                let best = [took[0][0], took[1][0]];
                let mid = [took[0][10], took[1][10]];
                eprintln!(
                    "chunk {:>3} KiB, {threads} threads: thread-ms a MB, best and median: staged {:.3} {:.3}, in place {:.3} {:.3} (x{:.2} x{:.2})",
                    chunk >> 10,
                    best[0],
                    mid[0],
                    best[1],
                    mid[1],
                    best[0] / best[1],
                    mid[0] / mid[1]
                );
            }
        }
    }

    #[test]
    fn inflate_engines_agree_on_corrupt_streams() {
        let mut rng = Lcg(11);
        let mut lenient = 0;
        let mut checked = 0;
        for (seed, level) in [(1u64, 1), (2, 6), (3, 9), (4, 0)] {
            let plain = mixed(2_000 + 3_000 * seed as usize, seed);
            let packed = compress_zlib_level(&plain, level);
            let len = plain.len() + 64;
            // Every byte, flipped one bit and wholly.
            for at in 0..packed.len() {
                for x in [1u8 << (at % 8), 0xFF] {
                    let mut bad = packed.clone();
                    bad[at] ^= x;
                    lenient += engines_agree(&bad, len, &format!("flip {at}^{x:#x}")) as usize;
                    checked += 1;
                }
            }
            // Random multi-byte damage, with random destination lengths.
            for i in 0..2_000 {
                let mut bad = packed.clone();
                for _ in 0..1 + rng.below(4) {
                    let at = rng.below(bad.len());
                    bad[at] = rng.next() as u8;
                }
                let dest = rng.below(len + 1);
                lenient += engines_agree(&bad, dest, &format!("damage {i}")) as usize;
                checked += 1;
            }
        }
        // Wholly random streams behind a valid header.
        for i in 0..5_000 {
            let mut bad = vec![0x78, 0x9C];
            bad.extend((0..rng.below(600)).map(|_| rng.next() as u8));
            lenient += engines_agree(&bad, 4096, &format!("random {i}")) as usize;
            checked += 1;
        }
        eprintln!("corrupt streams checked: {checked}, libdeflate-only accepts: {lenient}");
        // `inflate` matched zlib-rs on every one (asserted per stream).
    }

    /// `cargo test -p victory-hle inflate_engines_speed -- --ignored --nocapture`:
    /// MB/s of output for libdeflate and zlib-rs on one thread, on the test
    /// exe's own bytes, mixed asset-like bytes and a regular pattern, packed in
    /// 64 KiB and 1 MiB chunks at zlib levels 6 and 9.
    #[test]
    #[ignore]
    fn inflate_engines_speed() {
        let exe = std::fs::read(std::env::current_exe().unwrap()).unwrap();
        let exe = exe[..exe.len().min(16 << 20)].to_vec();
        let corpora = [
            ("exe", exe),
            ("mixed", mixed(16 << 20, 5)),
            ("pattern", pattern(16 << 20)),
        ];
        for (name, plain) in &corpora {
            for chunk in [64 << 10, 1 << 20] {
                for level in [6, 9] {
                    let packs: Vec<(Vec<u8>, usize)> = plain
                        .chunks(chunk)
                        .map(|c| (compress_zlib_level(c, level), c.len()))
                        .collect();
                    let packed: usize = packs.iter().map(|p| p.0.len()).sum();
                    let mut out = vec![0u8; chunk];
                    let mut speed = |engine: fn(&[u8], &mut [u8]) -> Result<usize, HRESULT>| {
                        let mut best = f64::MAX;
                        for _ in 0..5 {
                            let t = std::time::Instant::now();
                            for (p, n) in &packs {
                                assert_eq!(engine(p, &mut out[..*n]), Ok(*n));
                            }
                            best = best.min(t.elapsed().as_secs_f64());
                        }
                        plain.len() as f64 / 1e6 / best
                    };
                    let zlib = speed(inflate_zlib);
                    let fast = speed(libdeflate_only);
                    let staged = speed(inflate_to_destination);
                    eprintln!(
                        "{name:>8} chunk {:>4} KiB level {level}: ratio {:.2}  zlib-rs {zlib:7.0} MB/s  libdeflate {fast:7.0} MB/s  x{:.2}  staged {staged:7.0} MB/s",
                        chunk >> 10,
                        plain.len() as f64 / packed as f64,
                        fast / zlib
                    );
                }
            }
        }
    }
}
