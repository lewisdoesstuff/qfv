//! DirectStorage file reads issued ahead of the workers, many at once, by one
//! I/O thread (`VICTORY_DSTORAGE_IO_BATCH`, on by default; `=0`: off, as
//! before: each worker reads its own request when it starts it).
//!
//! Before, a worker read its request's source with one overlapped `ReadFile`
//! and waited for it, so the disk saw at most as many reads as workers ran
//! (`active_max`, 4 on a 6-core CPU): at `city-drive` ~2,500 reads a second
//! of ~34 KB averaged 53-73 ms from ask to completion, with 0.5 s stalls at
//! streaming boundaries, and raising the workers to 6-8 bought queue depth
//! with lock contention and CPU (`lock_ms` 125 -> 400 ms/10 s).
//!
//! Now a request's read starts when the title submits it: the scheduler
//! hands every submitted file read that qualifies ([`Engine::want`]) to this
//! module's thread, which keeps up to `VICTORY_DSTORAGE_IO_QD` (default 12)
//! overlapped reads in flight on an I/O completion port and harvests their
//! completions in batches (`GetQueuedCompletionStatusEx`). Pending reads of
//! one file whose ranges lie within [`Config::gap`] of each other (default
//! 32 KiB) are read as one span of at most [`Config::span`] (default 1 MiB;
//! `VICTORY_DSTORAGE_IO_COALESCE=0`: one read a request). A worker that
//! starts the request takes its bytes ([`Engine::take`]): at once if the
//! read is done, after a wait if it is in flight, and if it was not issued
//! yet the worker reads it itself, as before. So the decode workers stay at
//! `active_max` while the disk sees the queue depth it needs.
//!
//! Why a completion port and not `IoRing`: `IoRing` needs Windows 11 22H2
//! (probed at run time, with this as the fallback anyway), takes the same
//! buffered path through the cache manager for these handles, and buys
//! fewer system calls a read, which at ~2,500 reads a second is not what
//! limits us; the completion port works on every Windows 10/11, on the
//! handles as they are opened (`FILE_FLAG_OVERLAPPED`, no alignment rules).
//!
//! Invariants:
//! - an operation's `OVERLAPPED` and buffer are owned by a leaked box from
//!   `ReadFile` until its completion packet is harvested (stopping cancels
//!   every live one with `CancelIoEx` and waits for all their packets);
//! - a packet whose `OVERLAPPED` is not a live operation of ours is ignored
//!   (the workers' own reads, `io::read_at`, tag their event so the port
//!   never sees them);
//! - bytes held by reads in flight or done and not yet taken are bounded
//!   (`VICTORY_DSTORAGE_IO_MB`, default 192 MiB), and idle buffers are pooled
//!   up to [`IDLE_MAX_BYTES`];
//! - a worker never waits for a read that was not issued, so nothing here
//!   can hold a request back; a read short of the request (end of file, an
//!   error, a cancel) leaves the rest to the worker's own read, which ends
//!   as it always did (`END_OF_FILE`, the host's error);
//! - statuses and completion order are the scheduler's, unchanged.

use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize,
    Ordering::{Relaxed, SeqCst},
};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_IO_PENDING, GetLastError, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Storage::FileSystem::ReadFile;
use windows_sys::Win32::System::IO::{
    CancelIoEx, CreateIoCompletionPort, GetQueuedCompletionStatusEx, OVERLAPPED, OVERLAPPED_0,
    OVERLAPPED_0_0, OVERLAPPED_ENTRY, PostQueuedCompletionStatus,
};

/// The switch (`VICTORY_DSTORAGE_IO_BATCH`, on unless `0`); needs the
/// overlapped files of `io::on`.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::io::on() && env_flag("VICTORY_DSTORAGE_IO_BATCH"))
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| v.trim() != "0")
}

fn env_num(name: &str, default: u64, range: std::ops::RangeInclusive<u64>) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|n| range.contains(n))
        .unwrap_or(default)
}

/// The engine's bounds.
#[derive(Clone, Copy, Debug)]
pub(super) struct Config {
    /// Reads in flight at most (`VICTORY_DSTORAGE_IO_QD`, 1-256).
    pub(super) qd: usize,
    /// Bytes of buffers held by reads in flight or done and not yet taken
    /// (`VICTORY_DSTORAGE_IO_MB`, 4-512). One read alone
    /// may pass it.
    pub(super) cap: usize,
    /// Pending reads of one file are merged (`VICTORY_DSTORAGE_IO_COALESCE`,
    /// on unless `0`) ...
    pub(super) coalesce: bool,
    /// ... when at most this far apart (`VICTORY_DSTORAGE_IO_GAP_KB`, 0-1024,
    /// default 32 KiB) ...
    pub(super) gap: u64,
    /// ... into one read of at most this many bytes
    /// (`VICTORY_DSTORAGE_IO_SPAN_KB`, 64-16384, default 1 MiB). Requests
    /// larger than this are read by their worker, as before.
    pub(super) span: u64,
}

impl Config {
    fn from_env() -> Config {
        // When the prefetch queue runs out of space the workers must do
        // their own file reads. Keep more requests ahead of the decoders
        // during a drive. Explicit bounds still take precedence.
        let ahead = env_flag("VICTORY_DSTORAGE_READ_AHEAD");
        // 12-19 (4K city drive, the same exe): at 48 MiB and depth 16 the
        // byte cap stopped the reader 66,195 times in a run and the workers
        // read 124,711 requests themselves (2.5 of them busy reading); at
        // 192 MiB and depth 12: 1,523 and 74,691 (1.8), and a mip change
        // took 164 ms from asked to shown for 191. The depth stays low: a
        // deeper queue than ~12 lost more than it gained (12-18).
        let cap = (env_num(
            "VICTORY_DSTORAGE_IO_MB",
            if ahead { 192 } else { 12 },
            4..=512,
        ) as usize)
            << 20;
        let span = env_num("VICTORY_DSTORAGE_IO_SPAN_KB", 1024, 64..=16384) << 10;
        Config {
            qd: env_num(
                "VICTORY_DSTORAGE_IO_QD",
                if ahead { 12 } else { 8 },
                1..=256,
            ) as usize,
            cap,
            coalesce: env_flag("VICTORY_DSTORAGE_IO_COALESCE"),
            gap: env_num("VICTORY_DSTORAGE_IO_GAP_KB", 32, 0..=1024) << 10,
            span: span.min(cap as u64),
        }
    }
}

/// `VICTORY_DSTORAGE_IO_DIRECT` (on unless `0`): the engine reads a file
/// through a second handle of it opened `FILE_FLAG_NO_BUFFERING`
/// ([`direct_handle`]).
///
/// **Why.** A buffered handle's overlapped `ReadFile` is not asynchronous
/// when the bytes are not in the system file cache: the cache manager pages
/// them in on the calling thread. So the engine's one thread read one span
/// at a time whatever its depth: 12-19 (4K city drive) ~1,000 reads a second
/// at a mean depth of 2.7 of 12, with nothing left of the byte cap in the
/// way, while a 48 KiB read of the same file takes 0.39 ms on the drive
/// (2,550 a second at depth 1); the workers got ahead of it and read
/// ~75,000 requests a run themselves, and a request waited ~240 ms. An
/// unbuffered read is queued to the drive and its packet comes later: the
/// depth is real. The bytes no longer pass through the file cache (the
/// workers' own reads still do).
///
/// An unbuffered read's offset, length and buffer are multiples of
/// [`SECTOR`]: the span is widened to them and its requests take their part
/// ([`Aligned`]).
pub(super) fn direct_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_flag("VICTORY_DSTORAGE_IO_DIRECT"))
}

/// What unbuffered reads are aligned to: a multiple of every drive's sector
/// (512 or 4096 bytes).
const SECTOR: usize = 4096;

/// A span of `len` bytes at `lo` widened to [`SECTOR`]s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Aligned {
    /// The read's offset in the file.
    at: u64,
    /// The span's first byte in the read.
    head: usize,
    /// The read's length.
    read: usize,
}

impl Aligned {
    fn of(lo: u64, len: usize) -> Aligned {
        let at = lo & !(SECTOR as u64 - 1);
        let head = (lo - at) as usize;
        Aligned {
            at,
            head,
            read: (head + len).next_multiple_of(SECTOR),
        }
    }

    /// Bytes of buffer the read needs: itself and room to start it at a
    /// [`SECTOR`] of the buffer's memory.
    fn room(&self) -> usize {
        self.read + SECTOR
    }
}

/// Bytes of buffer a read of `len` bytes at `lo` needs.
fn room_of(direct: bool, lo: u64, len: usize) -> usize {
    if direct {
        Aligned::of(lo, len).room()
    } else {
        len
    }
}

/// A second handle of the open file `handle` for unbuffered overlapped
/// reads, or none ([`direct_on`] off, or the file takes no such open).
pub(super) fn direct_handle(handle: usize) -> Option<std::os::windows::io::OwnedHandle> {
    use std::os::windows::io::FromRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED, FILE_SHARE_READ, ReOpenFile,
    };
    const GENERIC_READ: u32 = 0x8000_0000;
    if !direct_on() {
        return None;
    }
    // SAFETY: an open file handle; the new handle is ours.
    let h = unsafe {
        ReOpenFile(
            handle as HANDLE,
            GENERIC_READ,
            FILE_SHARE_READ,
            FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING,
        )
    };
    if h.is_null() || h == INVALID_HANDLE_VALUE {
        return None;
    }
    // SAFETY: a handle we just opened and nobody else owns.
    Some(unsafe { std::os::windows::io::OwnedHandle::from_raw_handle(h) })
}

/// Pending reads looked at for merging with the next one.
const WINDOW: usize = 64;
/// Buffers come in powers of two from this size ...
const GRAIN: usize = 64 << 10;
/// ... and idle ones are kept up to this many bytes in all.
pub(super) const IDLE_MAX_BYTES: usize = 4 << 20;
/// Completion packets harvested by one wait at most.
const HARVEST: usize = 64;

/// Completion keys: a read of a file associated with the port, a wake (new
/// reads, or buffer room), and the stop.
const FILE_KEY: usize = 1;
const WAKE_KEY: usize = 2;
const STOP_KEY: usize = 3;

/// The completion port, closed when the last holder lets it go.
struct Port(HANDLE);

// SAFETY: a kernel handle, usable from any thread.
unsafe impl Send for Port {}
// SAFETY: as above.
unsafe impl Sync for Port {}

impl Drop for Port {
    fn drop(&mut self) {
        // SAFETY: a port we created and nobody else closes.
        unsafe { CloseHandle(self.0) };
    }
}

impl Port {
    fn post(&self, key: usize) {
        // SAFETY: our open port; no OVERLAPPED.
        unsafe { PostQueuedCompletionStatus(self.0, 0, key, std::ptr::null()) };
    }
}

/// Buffers by size class, and the bytes held by reads.
struct Pool {
    port: Arc<Port>,
    idle: Mutex<Vec<Vec<Vec<u8>>>>,
    idle_bytes: AtomicUsize,
    /// Bytes of buffers of reads in flight, or done and not yet let go.
    held: AtomicUsize,
    /// The engine waits for held bytes to drop (wakes it when they do).
    blocked: AtomicBool,
}

impl Pool {
    fn class_of(len: usize) -> (usize, usize) {
        let size = len.max(GRAIN).next_power_of_two();
        (size.trailing_zeros() as usize, size)
    }

    /// Counts a buffer of `size` bytes (a class's size) held, before it is
    /// taken ([`Pool::buffer`]); [`Pool::give`] lets it go.
    fn reserve(&self, size: usize) {
        self.held.fetch_add(size, SeqCst);
    }

    /// An idle buffer of `size` bytes (a class's size), or a new one.
    fn buffer(&self, size: usize) -> Vec<u8> {
        let (class, size) = Pool::class_of(size);
        let kept = self
            .idle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(class)
            .and_then(Vec::pop);
        match kept {
            Some(b) => {
                self.idle_bytes.fetch_sub(b.len(), Relaxed);
                b
            }
            None => vec![0; size],
        }
    }

    /// `buffer` back (kept while idle buffers stay under [`IDLE_MAX_BYTES`]);
    /// its bytes no longer held.
    fn give(&self, buffer: Vec<u8>) {
        let len = buffer.len();
        if len != 0 {
            if self.idle_bytes.load(Relaxed) + len <= IDLE_MAX_BYTES {
                let (class, _) = Pool::class_of(len);
                let mut idle = self.idle.lock().unwrap_or_else(|e| e.into_inner());
                if idle.len() <= class {
                    idle.resize_with(class + 1, Vec::new);
                }
                idle[class].push(buffer);
                self.idle_bytes.fetch_add(len, Relaxed);
            }
            self.held.fetch_sub(len, SeqCst);
        }
        // After the bytes drop: an engine that saw them before this sees
        // the flag here (both sequentially consistent).
        if self.blocked.swap(false, SeqCst) {
            self.port.post(WAKE_KEY);
        }
    }
}

/// A read's buffer once it is done, shared by the requests it served.
struct Held {
    data: Vec<u8>,
    pool: Arc<Pool>,
}

impl Drop for Held {
    fn drop(&mut self) {
        self.pool.give(std::mem::take(&mut self.data));
    }
}

/// A request's bytes from a read: `len` of them, fewer than it asked for
/// when the read ended short (the end of the file, an error, a cancel).
pub(super) struct Got {
    /// The read's buffer (none when nothing came for this request).
    held: Option<Arc<Held>>,
    start: usize,
    len: usize,
}

impl Got {
    pub(super) fn bytes(&self) -> &[u8] {
        match &self.held {
            Some(held) => &held.data[self.start..self.start + self.len],
            None => &[],
        }
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }
}

/// A request's read to issue.
#[derive(Clone, Copy, Debug)]
pub(super) struct Want {
    /// The scheduler's sequence number (unique over every queue).
    pub(super) seq: u64,
    pub(super) lane: u64,
    /// The lane's priority class (2 first).
    pub(super) class: usize,
    pub(super) handle: usize,
    /// `handle` is an unbuffered one ([`direct_handle`]).
    pub(super) direct: bool,
    /// Our file object, held while a read of it is in flight (0: none).
    pub(super) file: usize,
    pub(super) offset: u64,
    pub(super) len: u32,
}

enum Slot {
    Pending,
    InFlight,
    Done(Got),
}

struct Entry {
    lane: u64,
    slot: Slot,
}

/// One `ReadFile` in flight: the `OVERLAPPED` first, so a packet's pointer
/// is the operation's.
#[repr(C)]
struct Op {
    overlapped: OVERLAPPED,
    /// The buffer (a class's size: what [`Pool::reserve`] counted for it),
    /// and the bytes read into it.
    data: Vec<u8>,
    /// Bytes of buffer it needs ([`room_of`]).
    len: usize,
    /// Bytes to read ...
    read: usize,
    /// ... of which the first `head` are before the span (an unbuffered
    /// read's widening), into the buffer from `pad` on.
    head: usize,
    pad: usize,
    direct: bool,
    handle: usize,
    file: usize,
    /// Requests served: sequence number, where in the span, bytes.
    members: Vec<(u64, usize, usize)>,
}

#[derive(Default)]
struct State {
    entries: HashMap<u64, Entry>,
    /// By priority class; may hold reads taken or forgotten since (skipped).
    pending: [VecDeque<Want>; 3],
    /// Operations in flight, by address.
    live: HashSet<usize>,
    stopping: bool,
    /// The engine sleeps in its wait for packets (a new read must wake it).
    sleeping: bool,
    /// Workers waiting for a read in flight.
    waiters: usize,
    /// For the mean queue depth: since when the depth is what it is.
    depth_since: Option<Instant>,
}

/// Counters, cumulative (the 10 s line shows the difference).
#[derive(Default)]
pub(super) struct Stats {
    pub(super) wanted: AtomicU64,
    pub(super) reads: AtomicU64,
    pub(super) coalesced_reads: AtomicU64,
    pub(super) coalesced_reqs: AtomicU64,
    pub(super) read_bytes: AtomicU64,
    pub(super) gap_bytes: AtomicU64,
    pub(super) qd_peak: AtomicU64,
    pub(super) qd_area_ns: AtomicU64,
    pub(super) held_peak: AtomicU64,
    pub(super) iocp_waits: AtomicU64,
    pub(super) packets: AtomicU64,
    pub(super) hits: AtomicU64,
    pub(super) waited: AtomicU64,
    pub(super) wait_ns: AtomicU64,
    pub(super) missed: AtomicU64,
    pub(super) partial: AtomicU64,
    pub(super) errors: AtomicU64,
    pub(super) cap_blocks: AtomicU64,
    pub(super) stray: AtomicU64,
    pub(super) cpu_ns: AtomicU64,
}

fn max_to(a: &AtomicU64, n: u64) {
    a.fetch_max(n, Relaxed);
}

/// The read-ahead engine: a completion port, its thread, and the reads.
pub(super) struct Engine {
    cfg: Config,
    pool: Arc<Pool>,
    state: Mutex<State>,
    done: Condvar,
    pub(super) stats: Stats,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Engine {
    /// A new engine with its thread running; `None` if the port or the
    /// thread could not be made.
    pub(super) fn start(cfg: Config) -> Option<Arc<Engine>> {
        // SAFETY: a new port, no file.
        let port =
            unsafe { CreateIoCompletionPort(INVALID_HANDLE_VALUE, std::ptr::null_mut(), 0, 1) };
        if port.is_null() {
            return None;
        }
        let port = Arc::new(Port(port));
        let engine = Arc::new(Engine {
            cfg,
            pool: Arc::new(Pool {
                port,
                idle: Mutex::new(Vec::new()),
                idle_bytes: AtomicUsize::new(0),
                held: AtomicUsize::new(0),
                blocked: AtomicBool::new(false),
            }),
            state: Mutex::new(State::default()),
            done: Condvar::new(),
            stats: Stats::default(),
            thread: Mutex::new(None),
        });
        let run = Arc::clone(&engine);
        let thread = std::thread::Builder::new()
            .name("dstorage io".into())
            .spawn(move || run.run())
            .ok()?;
        *engine.thread.lock().unwrap_or_else(|e| e.into_inner()) = Some(thread);
        Some(engine)
    }

    pub(super) fn config(&self) -> Config {
        self.cfg
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Associates an overlapped file `handle` with the port; reads of it may
    /// then be [`Engine::want`]ed. Done once per handle, at its opening.
    pub(super) fn associate(&self, handle: usize) -> bool {
        // SAFETY: an open handle and our open port.
        let port =
            unsafe { CreateIoCompletionPort(handle as HANDLE, self.pool.port.0, FILE_KEY, 0) };
        !port.is_null()
    }

    /// Reads to issue (the title submitted their requests). Called under
    /// the scheduler's lock, before any worker can start them.
    pub(super) fn want(&self, wants: impl IntoIterator<Item = Want>) {
        let mut st = self.lock();
        let mut n = 0;
        for w in wants {
            st.entries.insert(
                w.seq,
                Entry {
                    lane: w.lane,
                    slot: Slot::Pending,
                },
            );
            st.pending[w.class.min(2)].push_back(w);
            n += 1;
        }
        self.stats.wanted.fetch_add(n, Relaxed);
        if n != 0 && std::mem::take(&mut st.sleeping) {
            self.pool.port.post(WAKE_KEY);
        }
    }

    /// Request `seq`'s bytes, for the worker that starts it: waits for a
    /// read in flight; `None` if it was never wanted or not issued yet (the
    /// worker reads it itself; the pending read is dropped).
    pub(super) fn take(&self, seq: u64) -> Option<Got> {
        let mut st = self.lock();
        let mut waited: Option<Instant> = None;
        // zero-popin: the wait leaves the decode bound (`super::io_wait`).
        let mut _io_wait: Option<super::IoWait> = None;
        loop {
            match st.entries.get(&seq).map(|e| &e.slot) {
                None => return None,
                Some(Slot::Pending) => {
                    st.entries.remove(&seq);
                    self.stats.missed.fetch_add(1, Relaxed);
                    return None;
                }
                Some(Slot::InFlight) => {
                    if waited.is_none() {
                        // The scheduler's lock is taken there: not under ours.
                        drop(st);
                        _io_wait = super::io_wait();
                        st = self.lock();
                        waited = Some(Instant::now());
                        continue;
                    }
                    st.waiters += 1;
                    st = self.done.wait(st).unwrap_or_else(|e| e.into_inner());
                    st.waiters -= 1;
                }
                Some(Slot::Done(_)) => {
                    let Some(Entry {
                        slot: Slot::Done(got),
                        ..
                    }) = st.entries.remove(&seq)
                    else {
                        return None;
                    };
                    drop(st);
                    match waited {
                        Some(t) => {
                            self.stats.waited.fetch_add(1, Relaxed);
                            self.stats
                                .wait_ns
                                .fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
                        }
                        None => {
                            self.stats.hits.fetch_add(1, Relaxed);
                        }
                    }
                    return Some(got);
                }
            }
        }
    }

    /// Drops request `seq`'s read, whatever its state, without waiting (a
    /// read in flight lets its buffer go when it ends).
    pub(super) fn discard(&self, seq: u64) {
        let gone = self.lock().entries.remove(&seq);
        drop(gone);
    }

    /// Drops the reads of `lane` except those `keep` names (its queue was
    /// closed: they will never be started).
    pub(super) fn forget(&self, lane: u64, keep: impl Fn(u64) -> bool) {
        let mut st = self.lock();
        let gone: Vec<Entry> = {
            let seqs: Vec<u64> = st
                .entries
                .iter()
                .filter(|(seq, e)| e.lane == lane && !keep(**seq))
                .map(|(seq, _)| *seq)
                .collect();
            seqs.iter().filter_map(|s| st.entries.remove(s)).collect()
        };
        drop(st);
        drop(gone);
    }

    /// Reads waiting, in flight or done and not taken (tests).
    #[cfg(test)]
    pub(super) fn entries(&self) -> usize {
        self.lock().entries.len()
    }

    /// Reads of `lane` still here (tests).
    #[cfg(test)]
    pub(super) fn entries_of(&self, lane: u64) -> usize {
        self.lock()
            .entries
            .values()
            .filter(|e| e.lane == lane)
            .count()
    }

    /// Waits until every read wanted has been issued (tests).
    #[cfg(test)]
    pub(super) fn settle(&self) {
        let t = Instant::now();
        while self
            .lock()
            .entries
            .values()
            .any(|e| matches!(e.slot, Slot::Pending))
        {
            assert!(t.elapsed() < Duration::from_secs(10), "reads never issued");
            std::thread::yield_now();
        }
    }

    /// Stops the thread: cancels every read in flight, waits for all of
    /// their packets (their buffers are freed only then), and joins it.
    /// (The process's engine runs as long as the process: tests stop theirs.)
    #[cfg(test)]
    pub(super) fn stop(&self) {
        self.pool.port.post(STOP_KEY);
        let thread = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(thread) = thread {
            let _ = thread.join();
        }
    }

    /// The thread: issues what it can, then harvests packets.
    fn run(&self) {
        // The title's threads' level (`THREAD_PRIORITY_HIGHEST`, 10): this
        // thread only starts reads and hands their bytes on (0.1-0.3 s of
        // processor time in 10 s), and every worker waiting for a read in
        // flight waits for it. At normal priority (8), under processors
        // full of threads at 9 and 10 (WPR 12-19), it was the one thing a
        // read's completion waited for: run 12-19 with the workers at 10 had
        // requests wait up to 12 s behind it. `VICTORY_DSTORAGE_IO_PRIORITY=0`:
        // normal, as before.
        if env_flag("VICTORY_DSTORAGE_IO_PRIORITY") {
            use windows_sys::Win32::System::Threading::{
                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
            };
            // SAFETY: a plain call on our own thread's pseudo-handle.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
        }
        let mut packets = [OVERLAPPED_ENTRY::default(); HARVEST];
        let mut cpu = super::prof::thread_cpu();
        loop {
            // Reads are planned under the lock and started outside it (a
            // `ReadFile` of cached bytes copies them before it returns); the
            // thread sleeps only after a look under the lock found nothing to
            // start, so a read wanted after that look wakes it.
            let ops = {
                let mut st = self.lock();
                let ops = self.issue(&mut st);
                if ops.is_empty() {
                    if st.stopping && st.live.is_empty() {
                        return;
                    }
                    st.sleeping = true;
                }
                ops
            };
            if !ops.is_empty() {
                self.launch(ops);
                continue;
            }
            let mut n = 0u32;
            // SAFETY: our open port and `HARVEST` entries to fill.
            let ok = unsafe {
                GetQueuedCompletionStatusEx(
                    self.pool.port.0,
                    packets.as_mut_ptr(),
                    HARVEST as u32,
                    &mut n,
                    u32::MAX,
                    0,
                )
            } != 0;
            self.stats.iocp_waits.fetch_add(1, Relaxed);
            let mut st = self.lock();
            st.sleeping = false;
            if !ok {
                drop(st);
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            let mut files = Vec::new();
            let mut woke = false;
            for p in &packets[..n as usize] {
                match p.lpCompletionKey {
                    WAKE_KEY => {}
                    STOP_KEY => {
                        st.stopping = true;
                        for &op in &st.live {
                            // SAFETY: a live operation's handle and OVERLAPPED;
                            // the packet still comes.
                            unsafe {
                                CancelIoEx(
                                    (*(op as *const Op)).handle as HANDLE,
                                    op as *const OVERLAPPED,
                                )
                            };
                        }
                    }
                    _ => {
                        let at = p.lpOverlapped as usize;
                        if !st.live.remove(&at) {
                            self.stats.stray.fetch_add(1, Relaxed);
                            continue;
                        }
                        self.stats.packets.fetch_add(1, Relaxed);
                        // SAFETY: a live operation's box (leaked at issue), whose
                        // read has ended: nothing writes it any more.
                        let op = unsafe { Box::from_raw(at as *mut Op) };
                        // `Internal` holds the read's NTSTATUS.
                        let status = op.overlapped.Internal as u32 as i32;
                        let bytes = if status < 0 {
                            self.stats.errors.fetch_add(1, Relaxed);
                            0
                        } else {
                            p.dwNumberOfBytesTransferred as usize
                        };
                        self.depth(&mut st, -1);
                        woke |= self.finish(&mut st, *op, bytes, &mut files);
                    }
                }
            }
            if woke {
                self.done.notify_all();
            }
            drop(st);
            for file in files {
                super::file_release(file);
            }
            let now = super::prof::thread_cpu();
            let used = now[0].saturating_sub(cpu[0]) + now[1].saturating_sub(cpu[1]);
            self.stats.cpu_ns.fetch_add(used, Relaxed);
            cpu = now;
        }
    }

    /// The queue depth moves by `by`; for the mean, the time at the old one.
    fn depth(&self, st: &mut State, by: isize) {
        let now = Instant::now();
        let depth = st.live.len() as isize - by;
        if let Some(since) = st.depth_since {
            let ns = now.saturating_duration_since(since).as_nanos() as u64;
            self.stats
                .qd_area_ns
                .fetch_add(ns * depth.max(0) as u64, Relaxed);
        }
        st.depth_since = Some(now);
        max_to(&self.stats.qd_peak, st.live.len() as u64);
    }

    /// The next read still wanted, highest class first.
    fn next(st: &mut State) -> Option<(usize, Want)> {
        for class in (0..3).rev() {
            while let Some(w) = st.pending[class].pop_front() {
                if matches!(
                    st.entries.get(&w.seq),
                    Some(Entry {
                        slot: Slot::Pending,
                        ..
                    })
                ) {
                    return Some((class, w));
                }
            }
        }
        None
    }

    /// Plans reads while there is depth and room: each in flight from here
    /// on (for the workers, the depth and the bound), for [`Engine::launch`].
    fn issue(&self, st: &mut State) -> Vec<*mut Op> {
        let mut ops = Vec::new();
        while !st.stopping && st.live.len() < self.cfg.qd {
            let Some((class, first)) = Engine::next(st) else {
                return ops;
            };
            let mut group = vec![first];
            if self.cfg.coalesce {
                let entries = &st.entries;
                let queue = &mut st.pending[class];
                let near: Vec<usize> = queue
                    .iter()
                    .take(WINDOW)
                    .enumerate()
                    .filter(|(_, w)| {
                        w.handle == first.handle
                            && matches!(
                                entries.get(&w.seq),
                                Some(Entry {
                                    slot: Slot::Pending,
                                    ..
                                })
                            )
                    })
                    .map(|(i, _)| i)
                    .collect();
                let ranges: Vec<(u64, u64)> = near
                    .iter()
                    .map(|&i| (queue[i].offset, u64::from(queue[i].len)))
                    .collect();
                let mut picked: Vec<usize> = plan(
                    (first.offset, u64::from(first.len)),
                    &ranges,
                    self.cfg.gap,
                    self.cfg.span,
                )
                .into_iter()
                .map(|k| near[k])
                .collect();
                picked.sort_unstable_by(|a, b| b.cmp(a));
                group.extend(picked.into_iter().filter_map(|i| queue.remove(i)));
            }
            let lo = group.iter().map(|w| w.offset).min().unwrap_or(0);
            let hi = group
                .iter()
                .map(|w| w.offset + u64::from(w.len))
                .max()
                .unwrap_or(0);
            let len = (hi - lo) as usize;
            let room = room_of(first.direct, lo, len);
            let held = self.pool.held.load(SeqCst);
            if held != 0 && held + Pool::class_of(room).1 > self.cfg.cap {
                // No room: back in front, in order, until a buffer is let go.
                group.sort_unstable_by_key(|w| std::cmp::Reverse(w.seq));
                for w in group {
                    st.pending[class].push_front(w);
                }
                self.pool.blocked.store(true, SeqCst);
                self.stats.cap_blocks.fetch_add(1, Relaxed);
                // A buffer let go before the flag was up did not wake us:
                // look again.
                if self.pool.held.load(SeqCst) >= held {
                    return ops;
                }
                continue;
            }
            ops.push(self.plan_op(st, group, lo, len));
        }
        ops
    }

    /// One read of `len` bytes at `lo` for `group` (one file): its buffer
    /// counted held, its requests in flight, the operation live.
    fn plan_op(&self, st: &mut State, group: Vec<Want>, lo: u64, len: usize) -> *mut Op {
        let first = group[0];
        let room = room_of(first.direct, lo, len);
        let aligned = if first.direct {
            Aligned::of(lo, len)
        } else {
            Aligned {
                at: lo,
                head: 0,
                read: len,
            }
        };
        self.pool.reserve(Pool::class_of(room).1);
        max_to(&self.stats.held_peak, self.pool.held.load(Relaxed) as u64);
        let members: Vec<(u64, usize, usize)> = group
            .iter()
            .map(|w| (w.seq, (w.offset - lo) as usize, w.len as usize))
            .collect();
        for &(seq, ..) in &members {
            if let Some(e) = st.entries.get_mut(&seq) {
                e.slot = Slot::InFlight;
            }
        }
        self.stats.reads.fetch_add(1, Relaxed);
        self.stats.read_bytes.fetch_add(len as u64, Relaxed);
        if members.len() > 1 {
            self.stats.coalesced_reads.fetch_add(1, Relaxed);
            self.stats
                .coalesced_reqs
                .fetch_add(members.len() as u64, Relaxed);
            let mut ranges: Vec<(u64, u64)> = group
                .iter()
                .map(|w| (w.offset, w.offset + u64::from(w.len)))
                .collect();
            let gap = len as u64 - union_len(&mut ranges);
            self.stats.gap_bytes.fetch_add(gap, Relaxed);
        }
        if first.file != 0 {
            super::file_hold(first.file);
        }
        let op = Box::into_raw(Box::new(Op {
            overlapped: OVERLAPPED {
                Anonymous: OVERLAPPED_0 {
                    Anonymous: OVERLAPPED_0_0 {
                        Offset: aligned.at as u32,
                        OffsetHigh: (aligned.at >> 32) as u32,
                    },
                },
                ..Default::default()
            },
            data: Vec::new(),
            len: room,
            read: aligned.read,
            head: aligned.head,
            pad: 0,
            direct: first.direct,
            handle: first.handle,
            file: first.file,
            members,
        }));
        st.live.insert(op as usize);
        self.depth(st, 1);
        op
    }

    /// Starts planned reads, outside the lock: each gets its buffer and its
    /// `ReadFile`. One that fails to start (no packet comes) is done at once,
    /// with nothing read. Only this thread harvests packets, so a read that
    /// completes at once (its packet still queued) is harvested later.
    fn launch(&self, ops: Vec<*mut Op>) {
        let mut failed = Vec::new();
        for op in ops {
            // SAFETY: a live operation planned by this thread, its read not
            // started: nothing else touches it until its packet comes, and
            // from the `ReadFile` on we leave its buffer and OVERLAPPED alone.
            let started = unsafe {
                (*op).data = self.pool.buffer(Pool::class_of((*op).len).1);
                if (*op).direct {
                    // An unbuffered read lands at a sector of the memory;
                    // the buffer has a sector to spare ([`Aligned::room`]).
                    (*op).pad = (*op).data.as_ptr().align_offset(SECTOR);
                }
                ReadFile(
                    (*op).handle as HANDLE,
                    (*op).data.as_mut_ptr().add((*op).pad),
                    (*op).read as u32,
                    std::ptr::null_mut(),
                    &raw mut (*op).overlapped,
                ) != 0
                    || GetLastError() == ERROR_IO_PENDING
            };
            if !started {
                failed.push(op);
            }
        }
        if failed.is_empty() {
            return;
        }
        let mut st = self.lock();
        let mut files = Vec::new();
        let mut woke = false;
        for op in failed {
            st.live.remove(&(op as usize));
            self.depth(&mut st, -1);
            self.stats.errors.fetch_add(1, Relaxed);
            // SAFETY: the box leaked when planned; no read started on it.
            let op = unsafe { Box::from_raw(op) };
            woke |= self.finish(&mut st, *op, 0, &mut files);
        }
        if woke {
            self.done.notify_all();
        }
        drop(st);
        for file in files {
            super::file_release(file);
        }
    }

    /// A read ended with `bytes`: its requests get their parts. Returns
    /// whether a worker waits.
    fn finish(&self, st: &mut State, mut op: Op, bytes: usize, files: &mut Vec<usize>) -> bool {
        if op.file != 0 {
            files.push(op.file);
        }
        let held = Arc::new(Held {
            data: std::mem::take(&mut op.data),
            pool: Arc::clone(&self.pool),
        });
        for &(seq, at, len) in &op.members {
            let Some(e) = st.entries.get_mut(&seq) else {
                continue;
            };
            if !matches!(e.slot, Slot::InFlight) {
                continue;
            }
            let got = bytes.saturating_sub(op.head + at).min(len);
            if got < len {
                self.stats.partial.fetch_add(1, Relaxed);
            }
            e.slot = Slot::Done(Got {
                held: (got != 0).then(|| Arc::clone(&held)),
                start: op.pad + op.head + at,
                len: got,
            });
        }
        st.waiters != 0
    }

    /// The 10 s line's figures since the last one.
    pub(super) fn line(&self, elapsed: Duration, last: &mut [u64; 18]) -> String {
        let s = &self.stats;
        let now = [
            &s.wanted,
            &s.reads,
            &s.coalesced_reads,
            &s.coalesced_reqs,
            &s.read_bytes,
            &s.gap_bytes,
            &s.qd_area_ns,
            &s.iocp_waits,
            &s.packets,
            &s.hits,
            &s.waited,
            &s.wait_ns,
            &s.missed,
            &s.partial,
            &s.errors,
            &s.cap_blocks,
            &s.stray,
            &s.cpu_ns,
        ]
        .map(|a| a.load(Relaxed));
        let d: Vec<u64> = now
            .iter()
            .zip(last.iter())
            .map(|(n, l)| n.wrapping_sub(*l))
            .collect();
        *last = now;
        // Peaks are since the last line (from what is there now).
        let qd_peak = s.qd_peak.swap(self.lock().live.len() as u64, Relaxed);
        let held_peak = s
            .held_peak
            .swap(self.pool.held.load(Relaxed) as u64, Relaxed);
        let mb = |b: u64| b as f64 / 1e6;
        format!(
            "vk dstorage io_batch (10 s): on=1 qd={} coalesce={} qd_peak={} qd_mean={:.2} raw_reqs={} reads={} \
             coalesced_reads={} coalesced_reqs={} coalesced_gap_mb={:.1} read_mb={:.0} in_flight_mb_peak={:.1} \
             iocp_waits={} packets={} hits={} waited={} wait_ms={:.1} missed={} partial={} errors={} cap_blocks={} \
             stray={} pump_cpu_ms={:.1}",
            self.cfg.qd,
            u8::from(self.cfg.coalesce),
            qd_peak,
            d[6] as f64 / elapsed.as_nanos().max(1) as f64,
            d[0],
            d[1],
            d[2],
            d[3],
            mb(d[5]),
            mb(d[4]),
            mb(held_peak),
            d[7],
            d[8],
            d[9],
            d[10],
            d[11] as f64 / 1e6,
            d[12],
            d[13],
            d[14],
            d[15],
            d[16],
            d[17] as f64 / 1e6,
        )
    }
}

/// Which of `near` (offset, length) join a read of `first`: each lies within
/// `gap` bytes of the read as it grows (overlapping or touching counts), and
/// the read stays within `span` bytes. Indices into `near`, in the order
/// they joined.
pub(super) fn plan(first: (u64, u64), near: &[(u64, u64)], gap: u64, span: u64) -> Vec<usize> {
    let (mut lo, mut hi) = (first.0, first.0.saturating_add(first.1));
    let mut taken = vec![false; near.len()];
    let mut out = Vec::new();
    loop {
        let mut grew = false;
        for (i, &(at, len)) in near.iter().enumerate() {
            if taken[i] || len == 0 {
                continue;
            }
            let end = at.saturating_add(len);
            if at > hi.saturating_add(gap) || end.saturating_add(gap) < lo {
                continue;
            }
            let (l, h) = (lo.min(at), hi.max(end));
            if h - l > span {
                continue;
            }
            (lo, hi) = (l, h);
            taken[i] = true;
            out.push(i);
            grew = true;
        }
        if !grew {
            return out;
        }
    }
}

/// Bytes covered by `ranges` (`[start, end)`), overlaps counted once.
fn union_len(ranges: &mut [(u64, u64)]) -> u64 {
    ranges.sort_unstable();
    let mut total = 0;
    let mut reach = 0;
    for &(lo, hi) in ranges.iter() {
        let lo = lo.max(reach);
        if hi > lo {
            total += hi - lo;
            reach = hi;
        }
    }
    total
}

/// The process's engine, started with the first file opened while [`on`].
pub(super) fn engine() -> Option<&'static Engine> {
    static ENGINE: OnceLock<Option<Arc<Engine>>> = OnceLock::new();
    ENGINE
        .get_or_init(|| {
            if !on() {
                return None;
            }
            let cfg = Config::from_env();
            let engine = Engine::start(cfg);
            tracing::info!(
                started = engine.is_some(),
                ?cfg,
                "dstorage: file reads issued ahead on a completion port (VICTORY_DSTORAGE_IO_BATCH)"
            );
            engine
        })
        .as_deref()
}

/// [`Engine::associate`] for the process's engine; `false` without one.
pub(super) fn associate(handle: usize) -> bool {
    engine().is_some_and(|e| e.associate(handle))
}

/// The 10 s line (`on=0` without the engine).
pub(super) fn line(elapsed: Duration) -> String {
    static LAST: Mutex<[u64; 18]> = Mutex::new([0; 18]);
    match engine() {
        Some(e) => e.line(elapsed, &mut LAST.lock().unwrap_or_else(|e| e.into_inner())),
        None => "vk dstorage io_batch (10 s): on=0".into(),
    }
}

thread_local! {
    /// The request a worker runs, whose read it may take: its sequence
    /// number, file offset and file object.
    static CLAIM: Cell<Option<(u64, u64, usize)>> = const { Cell::new(None) };
}

/// A worker starts request `seq` (reading `offset` of `file`).
pub(super) fn claim(seq: u64, offset: u64, file: usize) {
    CLAIM.set(engine().map(|_| (seq, offset, file)));
}

/// The claimed request's bytes, if its read was issued (waits for it if in
/// flight); once per claim.
pub(super) fn take_for(offset: u64, file: usize) -> Option<Got> {
    let (seq, at, f) = CLAIM.get()?;
    if (at, f) != (offset, file) {
        return None;
    }
    CLAIM.set(None);
    engine()?.take(seq)
}

/// The worker is done with its request: a read it did not take is dropped.
pub(super) fn unclaim() {
    if let Some((seq, ..)) = CLAIM.take()
        && let Some(e) = engine()
    {
        e.discard(seq);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::windows::io::AsRawHandle;

    fn cfg(qd: usize, coalesce: bool) -> Config {
        Config {
            qd,
            cap: 32 << 20,
            coalesce,
            gap: 32 << 10,
            span: 1 << 20,
        }
    }

    /// Stops the engine when dropped (a failing test too).
    struct Stopping(Arc<Engine>);

    impl Drop for Stopping {
        fn drop(&mut self) {
            self.0.stop();
        }
    }

    fn overlapped_file(bytes: &[u8]) -> (tempfile::TempDir, std::fs::File) {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OVERLAPPED;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        std::fs::write(&path, bytes).unwrap();
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_OVERLAPPED)
            .open(&path)
            .unwrap();
        (dir, file)
    }

    fn pattern(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 31 + i / 509) as u8).collect()
    }

    fn want(seq: u64, handle: usize, offset: u64, len: u32) -> Want {
        Want {
            seq,
            lane: 7,
            class: 1,
            handle,
            direct: false,
            file: 0,
            offset,
            len,
        }
    }

    /// A span widened to sectors holds it, starts at a sector and is whole
    /// sectors long; an aligned span is not widened.
    #[test]
    fn aligned_spans_cover_their_bytes_in_whole_sectors() {
        assert_eq!(
            Aligned::of(0, 4096),
            Aligned {
                at: 0,
                head: 0,
                read: 4096
            }
        );
        assert_eq!(
            Aligned::of(8192, 1),
            Aligned {
                at: 8192,
                head: 0,
                read: 4096
            }
        );
        assert_eq!(
            Aligned::of(5000, 4096),
            Aligned {
                at: 4096,
                head: 904,
                read: 8192
            }
        );
        let a = Aligned::of((7 << 32) + 4095, 2);
        assert_eq!((a.at, a.head, a.read), (7 << 32, 4095, 8192));
        assert_eq!(a.room(), 8192 + SECTOR);
        assert_eq!(room_of(false, 5000, 4096), 4096);
        assert_eq!(room_of(true, 5000, 4096), 8192 + SECTOR);
    }

    /// Reads through an unbuffered handle of the file land exactly as the
    /// buffered ones do: unaligned offsets and lengths, merged spans, and a
    /// read past the end of the file ends short.
    #[test]
    fn unbuffered_reads_land_exactly() {
        let bytes = pattern((1 << 20) + 1234);
        let (_d, f) = overlapped_file(&bytes);
        let direct = direct_handle(f.as_raw_handle() as usize).expect("an unbuffered handle");
        let h = direct.as_raw_handle() as usize;
        let engine = Stopping(Engine::start(cfg(8, true)).unwrap());
        assert!(engine.0.associate(h));
        let mut wants: Vec<Want> = (0..20u64)
            .map(|k| want(k, h, (k * 7 % 20) * 5000 + 13, 4097))
            .collect();
        wants.extend((0..10u64).map(|k| want(100 + k, h, 300_001 + k * 70_000, 3000)));
        // The file's last bytes, and a read that runs 1,000 past its end.
        wants.push(want(200, h, (1 << 20) + 1000, 234));
        wants.push(want(201, h, (1 << 20) + 234, 2000));
        for w in &mut wants {
            w.direct = true;
        }
        engine.0.want(wants.clone());
        engine.0.settle();
        for w in &wants {
            let got = engine.0.take(w.seq).expect("issued");
            let at = w.offset as usize;
            let end = (at + w.len as usize).min(bytes.len());
            assert_eq!(got.bytes(), &bytes[at..end], "seq {}", w.seq);
        }
        let s = &engine.0.stats;
        assert_eq!(s.errors.load(Relaxed), 0);
        assert_eq!(s.partial.load(Relaxed), 1, "the read past the end");
        assert!(s.coalesced_reads.load(Relaxed) >= 1);
        assert_eq!(engine.0.entries(), 0);
        assert_eq!(engine.0.pool.held.load(Relaxed), 0, "every buffer let go");
    }

    #[test]
    fn plan_merges_adjacent_and_near_reads_only() {
        const K: u64 = 1024;
        // Adjacent, a small gap, and one too far.
        let near = [(10 * K, 10 * K), (52 * K, 4 * K), (200 * K, 4 * K)];
        assert_eq!(plan((0, 10 * K), &near, 32 * K, 1 << 20), vec![0, 1]);
        // No gap allowed: only the touching one.
        assert_eq!(plan((0, 10 * K), &near, 0, 1 << 20), vec![0]);
        // Out of order: reads before the first join too, and a chain grows
        // through reads that join later.
        let near = [
            (300 * K, 8 * K),
            (100 * K, 8 * K),
            (120 * K, 8 * K),
            (80 * K, 8 * K),
        ];
        let mut got = plan((110 * K, 8 * K), &near, 16 * K, 1 << 20);
        got.sort_unstable();
        assert_eq!(got, vec![1, 2, 3]);
    }

    #[test]
    fn plan_keeps_the_span_and_merges_overlaps() {
        const K: u64 = 1024;
        // Each step would pass 64 KiB after the second: split there.
        let near: Vec<(u64, u64)> = (1..10).map(|i| (i * 20 * K, 20 * K)).collect();
        let got = plan((0, 20 * K), &near, 0, 64 * K);
        assert_eq!(got, vec![0, 1]);
        // Overlapping and identical ranges merge into one read.
        let near = [(0, 4096), (2048, 4096), (0, 4096)];
        assert_eq!(plan((0, 4096), &near, 0, 1 << 20).len(), 3);
        // A read that alone fills the span takes nothing more.
        assert!(plan((0, 64 * K), &[(64 * K, 1)], 0, 64 * K).is_empty());
        // Empty ones are never merged.
        assert!(plan((0, 10), &[(10, 0)], 0, 100).is_empty());
    }

    #[test]
    fn union_counts_overlaps_once() {
        let mut r = [(10, 20), (0, 5), (15, 30), (40, 41)];
        assert_eq!(union_len(&mut r), 5 + 20 + 1);
    }

    /// Many reads of one file at once: exact bytes, the depth past one,
    /// near ones read together, a different file apart.
    #[test]
    fn reads_run_at_depth_coalesce_and_land_exactly() {
        let bytes = pattern(1 << 20);
        let (_d1, f1) = overlapped_file(&bytes);
        let other = pattern(100_000)
            .iter()
            .map(|b| b ^ 0x5a)
            .collect::<Vec<u8>>();
        let (_d2, f2) = overlapped_file(&other);
        let engine = Stopping(Engine::start(cfg(32, true)).unwrap());
        let (h1, h2) = (f1.as_raw_handle() as usize, f2.as_raw_handle() as usize);
        assert!(engine.0.associate(h1) && engine.0.associate(h2));
        // 20 reads 5,000 bytes apart (4 KiB each: 904-byte gaps), shuffled;
        // 10 far apart (one read each); 2 of the other file, adjacent to
        // reads of the first at the same offsets.
        let mut wants: Vec<Want> = (0..20u64)
            .map(|k| want(k, h1, (k * 7 % 20) * 5000, 4096))
            .collect();
        wants.extend((0..10u64).map(|k| want(100 + k, h1, 300_000 + k * 70_000, 3000)));
        wants.push(want(200, h2, 0, 4096));
        wants.push(want(201, h2, 5000, 4096));
        engine.0.want(wants.clone());
        engine.0.settle();
        for w in &wants {
            let got = engine.0.take(w.seq).expect("issued");
            let src = if w.handle == h1 { &bytes } else { &other };
            let at = w.offset as usize;
            assert_eq!(got.bytes(), &src[at..at + w.len as usize], "seq {}", w.seq);
        }
        let s = &engine.0.stats;
        // One read for the 20, 10 alone, one for the other file's two.
        assert_eq!(s.reads.load(Relaxed), 12);
        assert_eq!(s.coalesced_reads.load(Relaxed), 2);
        assert_eq!(s.coalesced_reqs.load(Relaxed), 22);
        assert!(s.qd_peak.load(Relaxed) > 1, "{}", s.qd_peak.load(Relaxed));
        assert_eq!(engine.0.entries(), 0);
        assert_eq!(engine.0.pool.held.load(Relaxed), 0, "every buffer let go");
    }

    /// The depth bound holds, and without coalescing every request is a read.
    #[test]
    fn depth_is_bounded_and_coalescing_can_be_off() {
        let bytes = pattern(256 << 10);
        let (_d, f) = overlapped_file(&bytes);
        let engine = Stopping(Engine::start(cfg(3, false)).unwrap());
        let h = f.as_raw_handle() as usize;
        assert!(engine.0.associate(h));
        let wants: Vec<Want> = (0..40u64).map(|k| want(k, h, k * 4096, 4096)).collect();
        engine.0.want(wants.clone());
        // Nothing taken: the engine still issues all of them, 3 at a time.
        engine.0.settle();
        for w in wants.iter().rev() {
            let got = engine.0.take(w.seq).unwrap();
            let at = w.offset as usize;
            assert_eq!(got.bytes(), &bytes[at..at + 4096]);
        }
        let s = &engine.0.stats;
        assert_eq!(s.reads.load(Relaxed), 40);
        assert_eq!(s.coalesced_reads.load(Relaxed), 0);
        assert!(s.qd_peak.load(Relaxed) <= 3);
    }

    /// The end of the file: a read past it gets nothing, one across it what
    /// is there; a handle that cannot be read fails its read only.
    #[test]
    fn short_reads_and_errors_end_with_what_came() {
        let (_d, f) = overlapped_file(b"0123456789");
        let engine = Stopping(Engine::start(cfg(8, false)).unwrap());
        let h = f.as_raw_handle() as usize;
        assert!(engine.0.associate(h));
        // A handle without read access (attributes only).
        use std::os::windows::fs::OpenOptionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("noread.bin");
        std::fs::write(&path, b"abcdef").unwrap();
        let no_read = std::fs::OpenOptions::new()
            .access_mode(0x80) // FILE_READ_ATTRIBUTES
            .custom_flags(windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OVERLAPPED)
            .open(&path)
            .unwrap();
        let bad = no_read.as_raw_handle() as usize;
        assert!(engine.0.associate(bad));
        engine.0.want([
            want(1, h, 4, 16),
            want(2, h, 10, 16),
            want(3, h, 100, 16),
            want(4, bad, 0, 6),
        ]);
        engine.0.settle();
        let got = engine.0.take(1).unwrap();
        assert_eq!(got.bytes(), b"456789");
        assert_eq!(engine.0.take(2).unwrap().len(), 0);
        assert_eq!(engine.0.take(3).unwrap().len(), 0);
        assert_eq!(engine.0.take(4).unwrap().len(), 0);
        assert!(engine.0.stats.errors.load(Relaxed) >= 1);
        assert_eq!(engine.0.stats.partial.load(Relaxed), 4);
    }

    /// A read never issued is the worker's: taking it drops it, and the
    /// engine skips it; discarded and forgotten reads let their buffers go.
    #[test]
    fn untaken_reads_are_dropped_and_their_buffers_freed() {
        let bytes = pattern(64 << 10);
        let (_d, f) = overlapped_file(&bytes);
        let engine = Stopping(Engine::start(cfg(4, true)).unwrap());
        let h = f.as_raw_handle() as usize;
        assert!(engine.0.associate(h));
        // Never wanted.
        assert!(engine.0.take(999).is_none());
        let mut wants: Vec<Want> = (0..8u64).map(|k| want(k, h, k * 8192, 4096)).collect();
        for w in &mut wants[4..] {
            w.lane = 9;
        }
        engine.0.want(wants);
        engine.0.settle();
        engine.0.discard(0);
        engine.0.forget(9, |seq| seq == 5);
        assert!(engine.0.take(5).is_some(), "kept");
        for seq in 1..4 {
            assert!(engine.0.take(seq).is_some());
        }
        assert_eq!(engine.0.entries(), 0);
        // The read of 0 may still be in flight: its buffer goes at its end.
        let t = Instant::now();
        while engine.0.pool.held.load(Relaxed) != 0 {
            assert!(t.elapsed() < Duration::from_secs(5));
            std::thread::yield_now();
        }
    }

    /// Bytes held are bounded: with a cap of one buffer, many reads still
    /// all land, each one after the last was let go.
    #[test]
    fn held_bytes_are_capped() {
        let bytes = pattern(1 << 20);
        let (_d, f) = overlapped_file(&bytes);
        let mut c = cfg(16, false);
        c.cap = GRAIN;
        c.span = GRAIN as u64;
        let engine = Stopping(Engine::start(c).unwrap());
        let h = f.as_raw_handle() as usize;
        assert!(engine.0.associate(h));
        let wants: Vec<Want> = (0..12u64).map(|k| want(k, h, k * 65536, 60_000)).collect();
        engine.0.want(wants.clone());
        let reads = || engine.0.stats.reads.load(Relaxed);
        for (k, w) in wants.iter().enumerate() {
            // Read k is issued once read k-1's buffer was let go ...
            let t = Instant::now();
            while reads() <= k as u64 {
                assert!(
                    t.elapsed() < Duration::from_secs(5),
                    "read {k} never issued"
                );
                std::thread::yield_now();
            }
            let got = engine.0.take(w.seq).expect("issued");
            let at = w.offset as usize;
            assert_eq!(got.bytes(), &bytes[at..at + 60_000]);
            // ... and read k+1 waits while read k's buffer is held.
            std::thread::sleep(Duration::from_millis(10));
            assert_eq!(reads(), k as u64 + 1);
            assert!(engine.0.stats.held_peak.load(Relaxed) <= GRAIN as u64);
            drop(got);
        }
        assert!(engine.0.stats.cap_blocks.load(Relaxed) >= 11);
    }

    unsafe extern "system" {
        fn CreateNamedPipeW(
            name: *const u16,
            open_mode: u32,
            pipe_mode: u32,
            instances: u32,
            out_size: u32,
            in_size: u32,
            timeout: u32,
            security: *const std::ffi::c_void,
        ) -> HANDLE;
    }

    /// A pipe: reads of it stay in flight until its other end writes.
    fn pipe() -> (std::fs::File, std::fs::File) {
        use std::os::windows::ffi::OsStrExt;
        use std::os::windows::io::FromRawHandle;
        let name = format!(
            r"\\.\pipe\victory-dstorage-batch-{}-{:?}",
            std::process::id(),
            Instant::now()
        );
        let wide: Vec<u16> = std::ffi::OsStr::new(&name)
            .encode_wide()
            .chain([0])
            .collect();
        // PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED; byte mode.
        // SAFETY: a NUL-terminated name, no security attributes.
        let server = unsafe {
            CreateNamedPipeW(
                wide.as_ptr(),
                3 | 0x4000_0000,
                0,
                1,
                4096,
                4096,
                0,
                std::ptr::null(),
            )
        };
        assert!(server != INVALID_HANDLE_VALUE);
        // SAFETY: a handle we just made.
        let server = unsafe { std::fs::File::from_raw_handle(server) };
        let client = std::fs::OpenOptions::new().write(true).open(&name).unwrap();
        (server, client)
    }

    /// A worker waits for a read in flight and gets it once it lands.
    #[test]
    fn a_worker_waits_for_a_read_in_flight() {
        use std::io::Write;
        let (server, mut client) = pipe();
        let engine = Stopping(Engine::start(cfg(4, false)).unwrap());
        let h = server.as_raw_handle() as usize;
        assert!(engine.0.associate(h));
        engine.0.want([want(1, h, 0, 5)]);
        engine.0.settle();
        let e = Arc::clone(&engine.0);
        let waiter = std::thread::spawn(move || e.take(1).map(|g| g.bytes().to_vec()));
        std::thread::sleep(Duration::from_millis(50));
        assert!(!waiter.is_finished(), "in flight until written");
        client.write_all(b"hello").unwrap();
        assert_eq!(waiter.join().unwrap().as_deref(), Some(&b"hello"[..]));
        assert_eq!(engine.0.stats.waited.load(Relaxed), 1);
    }

    /// Stopping with reads in flight cancels them and waits for every one
    /// to end before their buffers go; a worker waiting on one gets nothing.
    #[test]
    fn stop_cancels_reads_in_flight_and_drains_them() {
        let (server, _client) = pipe();
        let engine = Engine::start(cfg(8, false)).unwrap();
        let h = server.as_raw_handle() as usize;
        assert!(engine.associate(h));
        engine.want((0..4u64).map(|k| want(k, h, 0, 64)));
        let t = Instant::now();
        while engine.lock().live.len() < 4 {
            assert!(t.elapsed() < Duration::from_secs(5));
            std::thread::yield_now();
        }
        let e = Arc::clone(&engine);
        let waiter = std::thread::spawn(move || e.take(0).map(|g| g.len()));
        std::thread::sleep(Duration::from_millis(20));
        engine.stop();
        assert!(engine.lock().live.is_empty(), "every read ended");
        assert_eq!(waiter.join().unwrap(), Some(0), "cancelled: nothing read");
        assert_eq!(engine.pool.held.load(Relaxed), 0);
        assert_eq!(engine.stats.errors.load(Relaxed), 4);
    }

    /// The workers' own reads of a handle the port knows (`io::read_at`, its
    /// event tagged) never reach the port.
    #[test]
    fn a_workers_own_read_of_an_associated_file_stays_its_own() {
        let bytes = pattern(100_000);
        let (_d, f) = overlapped_file(&bytes);
        let engine = Stopping(Engine::start(cfg(4, true)).unwrap());
        let h = f.as_raw_handle();
        assert!(engine.0.associate(h as usize));
        for k in 0..50u64 {
            let mut out = vec![0; 1000];
            let n = super::super::io::read_at(h, k * 1000, &mut out).unwrap();
            assert_eq!(&out[..n], &bytes[k as usize * 1000..][..n]);
        }
        // A wake makes the engine look at its port once more.
        engine.0.pool.port.post(WAKE_KEY);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(engine.0.stats.stray.load(Relaxed), 0);
    }
}
