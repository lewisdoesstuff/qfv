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
//! 64 KiB) are read as one span of at most [`Config::span`] (default 256 KiB;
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
//!   up to [`IDLE_KEPT_BYTES`] while reads run ([`read_pool`]) and
//!   [`IDLE_MAX_BYTES`] once they stop;
//! - a worker never waits for a read that was not issued, so nothing here
//!   can hold a request back; a read short of the request (end of file, an
//!   error, a cancel) leaves the rest to the worker's own read, which ends
//!   as it always did (`END_OF_FILE`, the host's error);
//! - statuses and completion order are the scheduler's, unchanged.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::mem::MaybeUninit;
use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize,
    Ordering::{Relaxed, SeqCst},
};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::thread::Thread;
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_IO_PENDING, GetLastError, HANDLE, INVALID_HANDLE_VALUE, WAIT_TIMEOUT,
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
    /// default 64 KiB) ...
    pub(super) gap: u64,
    /// ... into one read of at most this many bytes
    /// (`VICTORY_DSTORAGE_IO_SPAN_KB`, 64-16384, default 1 MiB). Requests
    /// larger than this are read by their worker, as before.
    pub(super) span: u64,
    /// [`read_pool`].
    pool: bool,
    /// [`wake_own`].
    wake_own: bool,
    /// [`wait_pending`].
    wait_pending: bool,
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
        let span = env_num("VICTORY_DSTORAGE_IO_SPAN_KB", 256, 64..=16384) << 10;
        Config {
            qd: env_num(
                "VICTORY_DSTORAGE_IO_QD",
                if ahead { 12 } else { 8 },
                1..=256,
            ) as usize,
            cap,
            coalesce: env_flag("VICTORY_DSTORAGE_IO_COALESCE"),
            gap: env_num("VICTORY_DSTORAGE_IO_GAP_KB", 64, 0..=1024) << 10,
            span: span.min(cap as u64),
            pool: read_pool(),
            wake_own: wake_own(),
            wait_pending: wait_pending(),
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
/// The smallest buffer ([`Pool::size_of`]).
const GRAIN: usize = 64 << 10;
/// Idle buffers kept once the reads have stopped ([`Pool::trim`]), and always
/// with [`read_pool`] off.
pub(super) const IDLE_MAX_BYTES: usize = 4 << 20;
/// Idle buffers kept while reads run, with [`read_pool`].
pub(super) const IDLE_KEPT_BYTES: usize = 32 << 20;
/// No packet for this long: the reads have stopped.
const QUIET_MS: u32 = 2000;

/// `VICTORY_DSTORAGE_READ_POOL` (on; `=0`: as before): buffer sizes in
/// quarter steps between powers of two, [`IDLE_KEPT_BYTES`] of idle ones kept
/// while reads run, and a read takes the smallest idle one that holds it and
/// is at most twice its size ([`Pool::buffer`]).
///
/// **Why.** A full span (1 MiB) read unbuffered needs a sector or two more
/// than 1 MiB, which made it a 2 MiB buffer: half of it never used, zeroed all
/// the same, and counted against the byte cap, which so stopped the reader at
/// half the bytes it allows (the workers then read for themselves). And of 12
/// reads in flight and the ones waiting for a worker only two such buffers
/// were kept, so nearly every span took fresh pages from the system, zeroed,
/// and gave them back.
///
/// With an idle buffer taken for its exact size only, the kept ones did not
/// help either (run 2946: 2,703 made in 10 s): reads have some 25 sizes, so the
/// idle bytes were spread over all of them, and once they were at their bound
/// with sizes no read asked for any more, every buffer let go was freed and the
/// next read made a new one. So any idle one that fits is taken, and a buffer
/// let go takes the place of the ones idle longest.
///
/// **Memory.** Held and idle bytes together never pass what they could before,
/// the cap and [`IDLE_MAX_BYTES`]: idle buffers go first
/// ([`Pool::buffer`]).
fn read_pool() -> bool {
    env_flag("VICTORY_DSTORAGE_READ_POOL")
}

/// `VICTORY_DSTORAGE_IO_WAKE` (on; `=0`: as before, every waiting worker):
/// a read that ends wakes the workers that wait for it only. The others looked
/// at their own entry under the engine's lock, one after another, and slept
/// again.
fn wake_own() -> bool {
    env_flag("VICTORY_DSTORAGE_IO_WAKE")
}

/// `VICTORY_DSTORAGE_IO_WAIT_PENDING` (on unless `0`): when a worker asks for
/// a request whose read is still `Slot::Pending` in `io_batch`, it promotes
/// the read to the urgent queue and waits for `io_batch` to issue it through
/// the unbuffered handle instead of stealing it and issuing a buffered
/// `ReadFile` on the worker thread. Mixing unbuffered `io_batch` reads with
/// concurrent buffered worker reads on the same archive collapsed SSD
/// throughput by ~10× (771 → 72 MB/s on `levels.rpf`) and caused 3–5.5 s
/// streaming freezes.
fn wait_pending() -> bool {
    env_flag("VICTORY_DSTORAGE_IO_WAIT_PENDING")
}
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

/// A read's memory. Not zeroed when made and not between reads: only what a
/// read wrote is ever looked at ([`Got::bytes`]).
type Mem = Box<[MaybeUninit<u8>]>;

/// Idle buffers by their size: the longest idle first, each with when it was
/// let go ([`Idle::turn`]).
#[derive(Default)]
struct Idle {
    by_size: BTreeMap<usize, VecDeque<(u64, Mem)>>,
    turn: u64,
}

impl Idle {
    /// The smallest buffer of `sizes`, the last one let go.
    fn take(&mut self, sizes: std::ops::RangeInclusive<usize>) -> Option<Mem> {
        let (&size, buffers) = self.by_size.range_mut(sizes).next()?;
        let taken = buffers.pop_back();
        if buffers.is_empty() {
            self.by_size.remove(&size);
        }
        taken.map(|(_, b)| b)
    }

    fn put(&mut self, buffer: Mem) {
        self.turn += 1;
        self.by_size
            .entry(buffer.len())
            .or_default()
            .push_back((self.turn, buffer));
    }

    /// The buffer idle longest.
    fn oldest(&mut self) -> Option<Mem> {
        let size = *self
            .by_size
            .iter()
            .min_by_key(|(_, b)| b.front().map_or(u64::MAX, |b| b.0))?
            .0;
        let buffers = self.by_size.get_mut(&size)?;
        let taken = buffers.pop_front();
        if buffers.is_empty() {
            self.by_size.remove(&size);
        }
        taken.map(|(_, b)| b)
    }

    /// The largest buffer.
    fn largest(&mut self) -> Option<Mem> {
        let size = *self.by_size.last_key_value()?.0;
        self.take(size..=size)
    }
}

/// Buffers by size, and the bytes held by reads.
struct Pool {
    port: Arc<Port>,
    idle: Mutex<Idle>,
    idle_bytes: AtomicUsize,
    /// Bytes of buffers of reads in flight, or done and not yet let go.
    held: AtomicUsize,
    /// The engine waits for held bytes to drop (wakes it when they do).
    blocked: AtomicBool,
    /// [`Config::cap`].
    cap: usize,
    /// [`read_pool`].
    kept: bool,
    /// Buffers made because no idle one would do, and their bytes.
    made: AtomicU64,
    made_bytes: AtomicU64,
}

impl Pool {
    fn new(port: Arc<Port>, cap: usize, kept: bool) -> Pool {
        Pool {
            port,
            idle: Mutex::default(),
            idle_bytes: AtomicUsize::new(0),
            held: AtomicUsize::new(0),
            blocked: AtomicBool::new(false),
            cap,
            kept,
            made: AtomicU64::new(0),
            made_bytes: AtomicU64::new(0),
        }
    }

    /// The size of the buffer made for a read of `len` bytes: [`GRAIN`] at
    /// least, then with `kept` in quarter steps between powers of two (at most
    /// a quarter more than asked), else powers of two.
    fn size_of(&self, len: usize) -> usize {
        let len = len.max(GRAIN);
        let next = len.next_power_of_two();
        if self.kept && len > GRAIN {
            len.next_multiple_of(next / 8)
        } else {
            next
        }
    }

    /// Counts a buffer of `size` bytes ([`Pool::size_of`]) held, before it is
    /// taken ([`Pool::buffer`]); [`Pool::give`] lets it go.
    fn reserve(&self, size: usize) {
        self.held.fetch_add(size, SeqCst);
    }

    fn idle(&self) -> MutexGuard<'_, Idle> {
        self.idle.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// An idle buffer for `size` bytes ([`Pool::size_of`], counted held
    /// already), or a new one. With `kept` the smallest idle one of up to twice
    /// the size does: what it has more moves from the idle bytes to the held
    /// ones. Before one is made, idle ones go until all buffers together are
    /// within the cap and [`IDLE_MAX_BYTES`].
    fn buffer(&self, size: usize) -> Mem {
        let most = if self.kept { size * 2 } else { size };
        let kept = {
            let mut idle = self.idle();
            let kept = idle.take(size..=most);
            if let Some(b) = &kept {
                self.idle_bytes.fetch_sub(b.len(), SeqCst);
                self.held.fetch_add(b.len() - size, SeqCst);
            }
            kept
        };
        kept.unwrap_or_else(|| {
            self.made.fetch_add(1, Relaxed);
            self.made_bytes.fetch_add(size as u64, Relaxed);
            let room = (self.cap + IDLE_MAX_BYTES).saturating_sub(self.held.load(SeqCst));
            self.trim(room);
            Box::new_uninit_slice(size)
        })
    }

    /// Frees idle buffers, the largest first, until `most` bytes are left.
    fn trim(&self, most: usize) {
        if self.idle_bytes.load(Relaxed) <= most {
            return;
        }
        let mut gone = Vec::new();
        {
            let mut idle = self.idle();
            while self.idle_bytes.load(Relaxed) > most
                && let Some(b) = idle.largest()
            {
                self.idle_bytes.fetch_sub(b.len(), SeqCst);
                gone.push(b);
            }
        }
        // (Freed after the lock.)
        drop(gone);
    }

    /// Whether more is there than [`Pool::trim`] leaves once reads stop.
    fn trims_later(&self) -> bool {
        self.kept && self.held.load(SeqCst) + self.idle_bytes.load(SeqCst) > IDLE_MAX_BYTES
    }

    /// `buffer` back, its bytes no longer held; kept while the idle ones stay
    /// within their bound (with `kept`, the ones idle longest go for it).
    fn give(&self, buffer: Mem) {
        let len = buffer.len();
        if len != 0 {
            let most = if self.kept {
                // (`held` counts this buffer still.)
                (self.cap + IDLE_MAX_BYTES + len)
                    .saturating_sub(self.held.load(SeqCst))
                    .min(IDLE_KEPT_BYTES)
            } else {
                IDLE_MAX_BYTES
            };
            let mut gone = Vec::new();
            {
                let mut idle = self.idle();
                while self.kept
                    && len <= most
                    && self.idle_bytes.load(Relaxed) + len > most
                    && let Some(b) = idle.oldest()
                {
                    self.idle_bytes.fetch_sub(b.len(), SeqCst);
                    gone.push(b);
                }
                if self.idle_bytes.load(Relaxed) + len <= most {
                    idle.put(buffer);
                    self.idle_bytes.fetch_add(len, SeqCst);
                } else {
                    gone.push(buffer);
                }
            }
            self.held.fetch_sub(len, SeqCst);
            // (Freed after the lock.)
            drop(gone);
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
    data: Mem,
    /// The bytes the read wrote: nothing else of `data` may be looked at.
    read: std::ops::Range<usize>,
    pool: Arc<Pool>,
}

impl Held {
    /// `len` bytes from `start` on, as far as the read wrote them.
    fn bytes(&self, start: usize, len: usize) -> &[u8] {
        assert!(self.read.start <= start && len <= self.read.end.saturating_sub(start));
        let part = &self.data[start..start + len];
        // SAFETY: within what the ended read wrote (checked above), so
        // initialised; nothing writes the buffer while it is held.
        unsafe { std::slice::from_raw_parts(part.as_ptr().cast(), len) }
    }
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
            Some(held) => held.bytes(self.start, self.len),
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
    Pending(Want),
    InFlight,
    Done(Got),
}

struct Entry {
    lane: u64,
    slot: Slot,
    /// The worker that sleeps until the read ends ([`Engine::take`]).
    waiter: Option<Thread>,
    /// Already pushed to [`State::urgent`].
    urgent: bool,
}

impl Drop for Entry {
    /// An entry that goes with a worker still waiting (it finds none then).
    fn drop(&mut self) {
        if let Some(waiter) = self.waiter.take() {
            waiter.unpark();
        }
    }
}

/// One `ReadFile` in flight: the `OVERLAPPED` first, so a packet's pointer
/// is the operation's.
#[repr(C)]
struct Op {
    overlapped: OVERLAPPED,
    /// The buffer (its size is what the pool counts held for it),
    /// and the bytes read into it.
    data: Mem,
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
    /// Reads a worker is already waiting for (`take` met `Slot::Pending`):
    /// issued before `pending` and allowed past `cap` so a waited read never
    /// deadlocks behind `Slot::Done` buffers of other lanes.
    urgent: VecDeque<Want>,
    /// By priority class; may hold reads taken or forgotten since (skipped).
    pending: [VecDeque<Want>; 3],
    /// Operations in flight, by address.
    live: HashSet<usize>,
    stopping: bool,
    /// The engine sleeps in its wait for packets (a new read must wake it).
    sleeping: bool,
    /// For the mean queue depth: since when the depth is what it is.
    depth_since: Option<Instant>,
}

/// What the engine's thread plans and ends reads with, kept between them.
#[derive(Default)]
struct Plans {
    /// Reads planned and not started yet.
    ops: Vec<*mut Op>,
    /// Operations that have ended, for the next ones (with their `members`).
    #[allow(clippy::vec_box)] // The box is what a read in flight holds.
    spare: Vec<Box<Op>>,
    group: Vec<Want>,
    /// Where in the queue the reads near the first are, and their ranges.
    near: Vec<usize>,
    ranges: Vec<(u64, u64)>,
    taken: Vec<bool>,
    picked: Vec<usize>,
    /// Files to let go and workers to wake, once the lock is.
    files: Vec<usize>,
    woken: Vec<Thread>,
}

impl Plans {
    /// Keeps `op`'s memory (its buffer has gone to its requests).
    fn keep(&mut self, mut op: Box<Op>, most: usize) {
        op.members.clear();
        if self.spare.len() < most {
            self.spare.push(op);
        }
    }

    /// The lock is let go: wakes the workers and lets the files go.
    fn settle(&mut self) {
        self.woken.drain(..).for_each(|t| t.unpark());
        self.files.drain(..).for_each(super::file_release);
    }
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
    pub(super) waited_pending: AtomicU64,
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
            pool: Arc::new(Pool::new(port, cfg.cap, cfg.pool)),
            state: Mutex::new(State::default()),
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
                    slot: Slot::Pending(w),
                    waiter: None,
                    urgent: false,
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
                Some(Slot::Pending(w)) => {
                    if !self.cfg.wait_pending || st.stopping {
                        st.entries.remove(&seq);
                        self.stats.missed.fetch_add(1, Relaxed);
                        return None;
                    }
                    let w = *w;
                    if waited.is_none() {
                        // The scheduler's lock is taken there: not under ours.
                        drop(st);
                        _io_wait = super::io_wait();
                        st = self.lock();
                        waited = Some(Instant::now());
                        continue;
                    }
                    if let Some(e) = st.entries.get_mut(&seq) {
                        e.waiter = Some(std::thread::current());
                        if !e.urgent {
                            e.urgent = true;
                            st.urgent.push_back(w);
                            self.stats.waited_pending.fetch_add(1, Relaxed);
                        }
                    }
                    let wake =
                        std::mem::take(&mut st.sleeping) || self.pool.blocked.swap(false, SeqCst);
                    drop(st);
                    if wake {
                        self.pool.port.post(WAKE_KEY);
                    }
                    std::thread::park();
                    st = self.lock();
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
                    if let Some(e) = st.entries.get_mut(&seq) {
                        e.waiter = Some(std::thread::current());
                    }
                    drop(st);
                    // Whoever ends the read, or drops its entry, takes the
                    // waiter under the lock and unparks it after: an unpark
                    // before this call is kept for it.
                    std::thread::park();
                    st = self.lock();
                }
                Some(Slot::Done(_)) => {
                    let entry = st.entries.remove(&seq);
                    drop(st);
                    let Slot::Done(got) = std::mem::replace(&mut entry?.slot, Slot::InFlight)
                    else {
                        return None;
                    };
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
            .any(|e| matches!(e.slot, Slot::Pending(_)))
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
        let mut plans = Plans::default();
        let mut cpu = super::prof::thread_cpu();
        loop {
            // Reads are planned under the lock and started outside it (a
            // `ReadFile` of cached bytes copies them before it returns); the
            // thread sleeps only after a look under the lock found nothing to
            // start, so a read wanted after that look wakes it.
            {
                let mut st = self.lock();
                self.issue(&mut st, &mut plans);
                if plans.ops.is_empty() {
                    if st.stopping && st.live.is_empty() {
                        return;
                    }
                    st.sleeping = true;
                }
            }
            if !plans.ops.is_empty() {
                self.launch(&mut plans);
                continue;
            }
            let mut n = 0u32;
            let trims = self.pool.trims_later();
            // SAFETY: our open port and `HARVEST` entries to fill.
            let ok = unsafe {
                GetQueuedCompletionStatusEx(
                    self.pool.port.0,
                    packets.as_mut_ptr(),
                    HARVEST as u32,
                    &mut n,
                    if trims { QUIET_MS } else { u32::MAX },
                    0,
                )
            } != 0;
            // SAFETY: a plain call, right after the one that failed.
            let quiet = !ok && unsafe { GetLastError() } == WAIT_TIMEOUT;
            self.stats.iocp_waits.fetch_add(1, Relaxed);
            let mut st = self.lock();
            st.sleeping = false;
            if !ok {
                drop(st);
                if quiet {
                    self.pool.trim(IDLE_MAX_BYTES);
                } else {
                    std::thread::sleep(Duration::from_millis(1));
                }
                continue;
            }
            for p in &packets[..n as usize] {
                match p.lpCompletionKey {
                    WAKE_KEY => {}
                    STOP_KEY => {
                        st.stopping = true;
                        st.urgent.clear();
                        for q in &mut st.pending {
                            q.clear();
                        }
                        let pending_seqs: Vec<u64> = st
                            .entries
                            .iter()
                            .filter_map(|(&seq, e)| {
                                matches!(e.slot, Slot::Pending(_)).then_some(seq)
                            })
                            .collect();
                        for seq in pending_seqs {
                            if let Some(mut e) = st.entries.remove(&seq) {
                                plans.woken.extend(e.waiter.take());
                            }
                        }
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
                        let mut op = unsafe { Box::from_raw(at as *mut Op) };
                        // `Internal` holds the read's NTSTATUS.
                        let status = op.overlapped.Internal as u32 as i32;
                        let bytes = if status < 0 {
                            self.stats.errors.fetch_add(1, Relaxed);
                            0
                        } else {
                            p.dwNumberOfBytesTransferred as usize
                        };
                        self.depth(&mut st, -1);
                        self.finish(&mut st, &mut op, bytes, &mut plans);
                        plans.keep(op, self.cfg.qd);
                    }
                }
            }
            drop(st);
            plans.settle();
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

    /// The next read still wanted: urgent (worker-waited) first, then highest
    /// class first. Returns `(class, want, urgent)`.
    fn next(st: &mut State) -> Option<(usize, Want, bool)> {
        while let Some(w) = st.urgent.pop_front() {
            if matches!(
                st.entries.get(&w.seq),
                Some(Entry {
                    slot: Slot::Pending(_),
                    ..
                })
            ) {
                return Some((w.class.min(2), w, true));
            }
        }
        for class in (0..3).rev() {
            while let Some(w) = st.pending[class].pop_front() {
                if matches!(
                    st.entries.get(&w.seq),
                    Some(Entry {
                        slot: Slot::Pending(_),
                        ..
                    })
                ) {
                    return Some((class, w, false));
                }
            }
        }
        None
    }

    /// Plans reads while there is depth and room: each in flight from here
    /// on (for the workers, the depth and the bound), into `plans.ops` for
    /// [`Engine::launch`].
    fn issue(&self, st: &mut State, plans: &mut Plans) {
        while !st.stopping && st.live.len() < self.cfg.qd {
            let Some((class, first, urgent)) = Engine::next(st) else {
                return;
            };
            let over_cap = self.pool.held.load(SeqCst) >= self.cfg.cap;
            plans.group.clear();
            plans.group.push(first);
            if self.cfg.coalesce && !(urgent && over_cap) {
                let entries = &st.entries;
                let queue = &mut st.pending[class];
                plans.near.clear();
                plans.ranges.clear();
                for (i, w) in queue.iter().take(WINDOW).enumerate() {
                    if w.handle == first.handle
                        && matches!(
                            entries.get(&w.seq),
                            Some(Entry {
                                slot: Slot::Pending(_),
                                ..
                            })
                        )
                    {
                        plans.near.push(i);
                        plans.ranges.push((w.offset, u64::from(w.len)));
                    }
                }
                plan(
                    (first.offset, u64::from(first.len)),
                    &plans.ranges,
                    self.cfg.gap,
                    self.cfg.span,
                    &mut plans.taken,
                    &mut plans.picked,
                );
                for k in &mut plans.picked {
                    *k = plans.near[*k];
                }
                plans.picked.sort_unstable_by(|a, b| b.cmp(a));
                (plans.group).extend(plans.picked.iter().filter_map(|&i| queue.remove(i)));
            }
            let group = &mut plans.group;
            let lo = group.iter().map(|w| w.offset).min().unwrap_or(0);
            let hi = group
                .iter()
                .map(|w| w.offset + u64::from(w.len))
                .max()
                .unwrap_or(0);
            let len = (hi - lo) as usize;
            let room = room_of(first.direct, lo, len);
            let held = self.pool.held.load(SeqCst);
            if !urgent && held != 0 && held + self.pool.size_of(room) > self.cfg.cap {
                // No room: back in front, in order, until a buffer is let go.
                group.sort_unstable_by_key(|w| std::cmp::Reverse(w.seq));
                for w in group.drain(..) {
                    st.pending[class].push_front(w);
                }
                self.pool.blocked.store(true, SeqCst);
                self.stats.cap_blocks.fetch_add(1, Relaxed);
                // A buffer let go before the flag was up did not wake us:
                // look again.
                if self.pool.held.load(SeqCst) >= held {
                    return;
                }
                continue;
            }
            self.plan_op(st, plans, lo, len);
        }
    }

    /// One read of `len` bytes at `lo` for `plans.group` (one file): its buffer
    /// counted held, its requests in flight, the operation live.
    fn plan_op(&self, st: &mut State, plans: &mut Plans, lo: u64, len: usize) {
        let group = &plans.group;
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
        self.pool.reserve(self.pool.size_of(room));
        max_to(&self.stats.held_peak, self.pool.held.load(Relaxed) as u64);
        let kept = plans.spare.pop();
        let (kept, mut members) = match kept {
            Some(mut op) => {
                let members = std::mem::take(&mut op.members);
                (Some(op), members)
            }
            None => (None, Vec::new()),
        };
        members.extend((group.iter()).map(|w| (w.seq, (w.offset - lo) as usize, w.len as usize)));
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
            plans.ranges.clear();
            (plans.ranges).extend(
                group
                    .iter()
                    .map(|w| (w.offset, w.offset + u64::from(w.len))),
            );
            let gap = len as u64 - union_len(&mut plans.ranges);
            self.stats.gap_bytes.fetch_add(gap, Relaxed);
        }
        if first.file != 0 {
            super::file_hold(first.file);
        }
        let op = Op {
            overlapped: OVERLAPPED {
                Anonymous: OVERLAPPED_0 {
                    Anonymous: OVERLAPPED_0_0 {
                        Offset: aligned.at as u32,
                        OffsetHigh: (aligned.at >> 32) as u32,
                    },
                },
                ..Default::default()
            },
            data: Mem::default(),
            len: room,
            read: aligned.read,
            head: aligned.head,
            pad: 0,
            direct: first.direct,
            handle: first.handle,
            file: first.file,
            members,
        };
        let op = Box::into_raw(match kept {
            Some(mut kept) => {
                *kept = op;
                kept
            }
            None => Box::new(op),
        });
        st.live.insert(op as usize);
        self.depth(st, 1);
        plans.ops.push(op);
    }

    /// Starts planned reads, outside the lock: each gets its buffer and its
    /// `ReadFile`. One that fails to start (no packet comes) is done at once,
    /// with nothing read. Only this thread harvests packets, so a read that
    /// completes at once (its packet still queued) is harvested later.
    fn launch(&self, plans: &mut Plans) {
        let mut failed = Vec::new();
        for op in plans.ops.drain(..) {
            // SAFETY: a live operation planned by this thread, its read not
            // started: nothing else touches it until its packet comes, and
            // from the `ReadFile` on we leave its buffer and OVERLAPPED alone.
            let started = unsafe {
                (*op).data = self.pool.buffer(self.pool.size_of((*op).len));
                if (*op).direct {
                    // An unbuffered read lands at a sector of the memory;
                    // the buffer has a sector to spare ([`Aligned::room`]).
                    (*op).pad = (*op).data.as_ptr().align_offset(SECTOR);
                }
                ReadFile(
                    (*op).handle as HANDLE,
                    (*op).data.as_mut_ptr().add((*op).pad).cast(),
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
        for op in failed {
            st.live.remove(&(op as usize));
            self.depth(&mut st, -1);
            self.stats.errors.fetch_add(1, Relaxed);
            // SAFETY: the box leaked when planned; no read started on it.
            let mut op = unsafe { Box::from_raw(op) };
            self.finish(&mut st, &mut op, 0, plans);
            plans.keep(op, self.cfg.qd);
        }
        drop(st);
        plans.settle();
    }

    /// A read ended with `bytes`: its requests get their parts. The workers to
    /// wake once the lock is let go join `plans.woken`.
    fn finish(&self, st: &mut State, op: &mut Op, bytes: usize, plans: &mut Plans) {
        let Plans { files, woken, .. } = plans;
        if op.file != 0 {
            files.push(op.file);
        }
        let data = std::mem::take(&mut op.data);
        // (No more than was asked for, whatever a packet says.)
        let end = (op.pad + bytes.min(op.read)).min(data.len());
        let held = Arc::new(Held {
            read: op.pad..end,
            data,
            pool: Arc::clone(&self.pool),
        });
        for &(seq, at, len) in &op.members {
            let Some(e) = st.entries.get_mut(&seq) else {
                continue;
            };
            if !matches!(e.slot, Slot::InFlight) {
                continue;
            }
            let got = bytes.min(op.read).saturating_sub(op.head + at).min(len);
            if got < len {
                self.stats.partial.fetch_add(1, Relaxed);
            }
            e.slot = Slot::Done(Got {
                held: (got != 0).then(|| Arc::clone(&held)),
                start: op.pad + op.head + at,
                len: got,
            });
            woken.extend(e.waiter.take());
        }
        if !self.cfg.wake_own {
            woken.extend(st.entries.values_mut().filter_map(|e| e.waiter.take()));
        }
    }

    /// The 10 s line's figures since the last one.
    pub(super) fn line(&self, elapsed: Duration, last: &mut [u64; 21]) -> String {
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
            &self.pool.made,
            &self.pool.made_bytes,
            &s.waited_pending,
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
             iocp_waits={} packets={} hits={} waited={} waited_pending={} wait_ms={:.1} missed={} partial={} errors={} cap_blocks={} \
             stray={} pump_cpu_ms={:.1} buffers_made={} made_mb={:.1} idle_mb={:.1}",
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
            d[20],
            d[11] as f64 / 1e6,
            d[12],
            d[13],
            d[14],
            d[15],
            d[16],
            d[17] as f64 / 1e6,
            d[18],
            mb(d[19]),
            mb(self.pool.idle_bytes.load(Relaxed) as u64),
        )
    }
}

/// Which of `near` (offset, length) join a read of `first`: each lies within
/// `gap` bytes of the read as it grows (overlapping or touching counts), and
/// the read stays within `span` bytes. Indices into `near`, in the order
/// they joined, are left in `out` (`taken`: its working memory).
fn plan(
    first: (u64, u64),
    near: &[(u64, u64)],
    gap: u64,
    span: u64,
    taken: &mut Vec<bool>,
    out: &mut Vec<usize>,
) {
    let (mut lo, mut hi) = (first.0, first.0.saturating_add(first.1));
    taken.clear();
    taken.resize(near.len(), false);
    out.clear();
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
            return;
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
    static LAST: Mutex<[u64; 21]> = Mutex::new([0; 21]);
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

    /// [`super::plan`]'s answer (over memory that was used before).
    fn plan(first: (u64, u64), near: &[(u64, u64)], gap: u64, span: u64) -> Vec<usize> {
        let (mut taken, mut out) = (vec![true; 9], vec![5; 9]);
        super::plan(first, near, gap, span, &mut taken, &mut out);
        out
    }

    fn cfg(qd: usize, coalesce: bool) -> Config {
        Config {
            qd,
            cap: 32 << 20,
            coalesce,
            gap: 32 << 10,
            span: 1 << 20,
            pool: true,
            wake_own: true,
            wait_pending: true,
        }
    }

    /// Sizes: enough, at most a quarter more, and a buffer's own size again
    /// (it goes back under it). Off: powers of two.
    #[test]
    fn buffer_sizes_are_in_quarter_steps() {
        let mut pool = Pool::new(Arc::new(Port(std::ptr::null_mut())), 8 << 20, true);
        for len in (1..5 << 20)
            .step_by(4093)
            .chain([GRAIN, GRAIN + 1, 1 << 20])
        {
            let size = pool.size_of(len);
            assert!(size >= len && size <= (len + len / 4).max(GRAIN), "{len}");
            assert_eq!(pool.size_of(size), size, "{len}");
        }
        assert_eq!(pool.size_of((1 << 20) + 8192), 5 << 18, "a full span");
        // Held and idle never pass the cap and `IDLE_MAX_BYTES` together, and
        // a trim leaves what it says.
        let mut rng = 1u64;
        let mut held: Vec<Mem> = Vec::new();
        for _ in 0..4000 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let size = pool.size_of((rng >> 40) as usize % (3 << 20));
            if pool.held.load(Relaxed) + size <= pool.cap && rng >> 63 == 0 {
                pool.reserve(size);
                let b = pool.buffer(size);
                assert!(b.len() >= size && b.len() <= 2 * size);
                held.push(b);
            } else if !held.is_empty() {
                pool.give(held.swap_remove((rng >> 33) as usize % held.len()));
            }
            let (h, i) = (pool.held.load(Relaxed), pool.idle_bytes.load(Relaxed));
            assert_eq!(h, held.iter().map(|b| b.len()).sum::<usize>());
            assert!(h + i <= pool.cap + IDLE_MAX_BYTES, "{h} held, {i} idle");
        }
        held.into_iter().for_each(|b| pool.give(b));
        assert!(pool.idle_bytes.load(Relaxed) > IDLE_MAX_BYTES);
        pool.trim(IDLE_MAX_BYTES);
        assert!(pool.idle_bytes.load(Relaxed) <= IDLE_MAX_BYTES);
        let real: usize = (pool.idle().by_size.values().flatten())
            .map(|(_, b)| b.len())
            .sum();
        assert_eq!(real, pool.idle_bytes.load(Relaxed));
        pool.kept = false;
        assert_eq!(pool.size_of((1 << 20) + 8192), 2 << 20);
        assert_eq!(pool.size_of(5), GRAIN);
    }

    /// After a load (whole spans, more bytes than are kept) a drive asks for
    /// small sizes: their buffers take the idle spans' place, and soon none is
    /// made. (Taken by exact size and let go when the idle ones were at their
    /// bound, 3,785 of the 10,000 were: what run 2946 showed.)
    #[test]
    fn a_new_mix_of_sizes_is_soon_served_by_idle_buffers() {
        let pool = Pool::new(Arc::new(Port(std::ptr::null_mut())), 192 << 20, true);
        let take = |len: usize| {
            let size = pool.size_of(len);
            pool.reserve(size);
            pool.buffer(size)
        };
        let load: Vec<_> = (0..64).map(|_| take((1 << 20) + 8192)).collect();
        load.into_iter().for_each(|b| pool.give(b));
        let made = |pool: &Pool| pool.made.load(Relaxed);
        let before = made(&pool);
        let mut rng = 9u64;
        let mut live = VecDeque::new();
        for _ in 0..10_000 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            live.push_back(take(
                (4096 + (rng >> 40) as usize % 8192) << ((rng >> 33) % 6),
            ));
            if live.len() > 24 {
                pool.give(live.pop_front().unwrap());
            }
        }
        let made = made(&pool) - before;
        eprintln!("10,000 mixed reads after a load: {made} buffers made");
        assert!(made < 200, "{made}");
    }

    /// Many workers wait for reads that end one by one: each gets its own
    /// bytes, whichever way they are woken; one whose entry goes gets none.
    #[test]
    fn every_waiting_worker_is_woken_for_its_own_read() {
        use std::io::Write;
        for own in [true, false] {
            let mut c = cfg(16, false);
            c.wake_own = own;
            let engine = Stopping(Engine::start(c).unwrap());
            let mut pipes: Vec<_> = (0..12).map(|_| pipe()).collect();
            for (k, (server, _)) in pipes.iter().enumerate() {
                let h = server.as_raw_handle() as usize;
                assert!(engine.0.associate(h));
                engine.0.want([want(k as u64, h, 0, 4)]);
            }
            engine.0.settle();
            let workers: Vec<_> = (0..12u64)
                .map(|k| {
                    let e = Arc::clone(&engine.0);
                    std::thread::spawn(move || e.take(k).map(|g| g.bytes().to_vec()))
                })
                .collect();
            std::thread::sleep(Duration::from_millis(50));
            engine.0.discard(11);
            for (k, (_, client)) in pipes.iter_mut().enumerate().rev() {
                client.write_all(&[k as u8; 4]).unwrap();
            }
            for (k, w) in workers.into_iter().enumerate() {
                let got = w.join().unwrap();
                assert_eq!(got, (k != 11).then(|| vec![k as u8; 4]), "own {own}, {k}");
            }
        }
    }

    /// Idle buffers past [`IDLE_MAX_BYTES`] go once the reads have stopped.
    #[test]
    fn idle_buffers_go_when_the_reads_stop() {
        let bytes = pattern(12 << 20);
        let (_d, f) = overlapped_file(&bytes);
        let engine = Stopping(Engine::start(cfg(12, false)).unwrap());
        let h = f.as_raw_handle() as usize;
        assert!(engine.0.associate(h));
        engine
            .0
            .want((0..12u64).map(|k| want(k, h, k << 20, 1 << 20)));
        engine.0.settle();
        let got: Vec<_> = (0..12).map(|k| engine.0.take(k).unwrap()).collect();
        drop(got);
        assert!(engine.0.pool.idle_bytes.load(Relaxed) > IDLE_MAX_BYTES);
        let t = Instant::now();
        while engine.0.pool.idle_bytes.load(Relaxed) > IDLE_MAX_BYTES {
            assert!(t.elapsed() < Duration::from_secs(20), "kept for good");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// `serial_read_pool_speed -- --ignored --nocapture`: processor time (all
    /// threads) to read full spans unbuffered and hand them to 4 workers, with
    /// [`read_pool`] and without, in turn.
    #[test]
    #[ignore]
    fn serial_read_pool_speed() {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
        fn cpu_ms() -> f64 {
            let mut t = [FILETIME::default(); 4];
            let [c, e, k, u] = &mut t;
            // SAFETY: our process and four FILETIMEs.
            unsafe { GetProcessTimes(GetCurrentProcess(), c, e, k, u) };
            let f = |f: &FILETIME| {
                ((u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime)) as f64 / 1e4
            };
            f(&t[2]) + f(&t[3])
        }
        const MB: u64 = 64;
        let (_d, f) = overlapped_file(&pattern((MB << 20) as usize));
        let direct = direct_handle(f.as_raw_handle() as usize).expect("unbuffered");
        let h = direct.as_raw_handle() as usize;
        let mut sums = [[0f64; 4]; 2];
        const ROUNDS: usize = 5;
        for round in 0..2 * ROUNDS {
            let on = round % 2;
            let mut c = cfg(12, true);
            (c.cap, c.pool) = (192 << 20, on == 1);
            let engine = Engine::start(c).unwrap();
            // (A handle has one port for good: a fresh one each round.)
            let again = direct_handle(h).expect("unbuffered");
            let h = again.as_raw_handle() as usize;
            assert!(engine.associate(h));
            let (t, cpu) = (Instant::now(), cpu_ms());
            // Bursts of 32 spans, taken once all are issued (a worker that
            // comes before reads for itself).
            for burst in 0..2 * MB / 32 {
                let seq = |k: u64, i: u64| (burst * 32 + k) * 16 + i;
                let at = |k: u64, i: u64| (((burst * 32 + k) % MB) << 20) + (i << 16);
                engine.want(
                    (0..32)
                        .flat_map(|k| (0..16).map(move |i| (k, i)))
                        .map(|(k, i)| Want {
                            direct: true,
                            ..want(seq(k, i), h, at(k, i), 1 << 16)
                        }),
                );
                while (engine.lock().entries.values()).any(|e| matches!(e.slot, Slot::Pending(_))) {
                    std::thread::sleep(Duration::from_micros(500));
                }
                std::thread::scope(|s| {
                    for w in 0..4u64 {
                        let engine = &engine;
                        s.spawn(move || {
                            for k in (w..32).step_by(4) {
                                for i in 0..16 {
                                    let got = engine.take(seq(k, i)).expect("issued");
                                    assert_eq!(got.len(), 1 << 16);
                                }
                            }
                        });
                    }
                });
            }
            let s = &mut sums[on];
            s[0] += t.elapsed().as_secs_f64() * 1e3;
            s[1] += cpu_ms() - cpu;
            s[2] += engine.pool.made.load(Relaxed) as f64;
            s[3] += engine.stats.read_bytes.load(Relaxed) as f64 / 1e6;
            engine.stop();
        }
        for (name, s) in ["off", "on"].iter().zip(sums) {
            eprintln!(
                "read pool {name:>3}: {:.0} MB read, {:.0} ms wall, {:.0} ms cpu ({:.1} us a MB), {:.0} buffers made",
                s[3],
                s[0],
                s[1],
                s[1] * 1e3 / s[3],
                s[2]
            );
        }
    }

    /// `serial_read_pool_mixed_speed -- --ignored --nocapture`: the same with
    /// requests as a drive's: a load first (long runs, whole spans), then mixed
    /// sizes of 4 to 128 KiB in short runs, asked for a frame at a time with a
    /// burst now and then, and 4 workers that read for themselves what was not
    /// issued yet.
    #[test]
    #[ignore]
    fn serial_read_pool_mixed_speed() {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
        fn cpu_ms() -> f64 {
            let mut t = [FILETIME::default(); 4];
            let [c, e, k, u] = &mut t;
            // SAFETY: our process and four FILETIMEs.
            unsafe { GetProcessTimes(GetCurrentProcess(), c, e, k, u) };
            let f = |f: &FILETIME| {
                ((u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime)) as f64 / 1e4
            };
            f(&t[2]) + f(&t[3])
        }
        const FILE: u64 = 96 << 20;
        const FRAMES: usize = 600;
        const LOAD: usize = 40;
        const ROUNDS: usize = 3;
        let (_d, f) = overlapped_file(&pattern(FILE as usize));
        // Frames of requests, the same every round.
        let mut rng = 7u64;
        let mut next = |n: u64| {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 33) % n
        };
        let mut at = 0u64;
        let frames: Vec<Vec<(u64, u32)>> = (0..FRAMES)
            .map(|k| {
                let load = k < LOAD;
                let n = if k % 40 == 39 { 200 } else { 10 + next(40) };
                (0..n)
                    .map(|_| {
                        let len = (4096 + next(4096)) << if load { 5 + next(2) } else { next(5) };
                        if next(if load { 20 } else { 3 }) == 0 || at + len > FILE {
                            at = next(FILE - len);
                        }
                        let r = (at, len as u32);
                        at += len;
                        r
                    })
                    .collect()
            })
            .collect();
        let mut sums = [[0f64; 6]; 2];
        for round in 0..2 * ROUNDS {
            let on = round % 2;
            let mut c = cfg(12, true);
            (c.cap, c.pool) = (192 << 20, on == 1);
            let engine = Engine::start(c).unwrap();
            let direct = direct_handle(f.as_raw_handle() as usize).expect("unbuffered");
            let h = direct.as_raw_handle() as usize;
            assert!(engine.associate(h));
            let own = f.as_raw_handle() as usize;
            let (t, cpu) = (Instant::now(), cpu_ms());
            let (tx, rx) = std::sync::mpsc::channel::<(u64, u64, u32)>();
            let rx = Mutex::new(rx);
            std::thread::scope(|s| {
                for _ in 0..4 {
                    s.spawn(|| {
                        let mut mine = Vec::new();
                        let mut sum = 0u64;
                        loop {
                            let job = rx.lock().unwrap().recv();
                            let Ok((seq, at, len)) = job else { break };
                            let got = engine.take(seq);
                            let bytes = match &got {
                                Some(g) => g.bytes(),
                                None => {
                                    mine.resize(len as usize, 0);
                                    super::super::io::read_at(own as _, at, &mut mine).unwrap();
                                    &mine[..]
                                }
                            };
                            assert_eq!(bytes.len(), len as usize);
                            // (As a decode: every byte looked at.)
                            for b in bytes.as_chunks::<8>().0 {
                                sum = sum.rotate_left(5) ^ u64::from_le_bytes(*b);
                            }
                        }
                        std::hint::black_box(sum);
                    });
                }
                let mut seq = 0;
                for frame in &frames {
                    let from = seq;
                    engine.want(frame.iter().enumerate().map(|(i, &(at, len))| Want {
                        direct: true,
                        ..want(from + i as u64, h, at, len)
                    }));
                    for &(at, len) in frame {
                        tx.send((seq, at, len)).unwrap();
                        seq += 1;
                    }
                    std::thread::sleep(Duration::from_millis(3));
                }
                drop(tx);
            });
            let s = &mut sums[on];
            s[0] += t.elapsed().as_secs_f64() * 1e3;
            s[1] += cpu_ms() - cpu;
            s[2] += engine.pool.made.load(Relaxed) as f64;
            s[3] += engine.stats.read_bytes.load(Relaxed) as f64 / 1e6;
            s[4] += engine.stats.missed.load(Relaxed) as f64;
            s[5] += engine.stats.reads.load(Relaxed) as f64;
            engine.stop();
        }
        for (name, s) in ["off", "on"].iter().zip(sums) {
            eprintln!(
                "mixed, read pool {name:>3}: {:.0} reads, {:.0} MB, {:.0} ms wall, {:.0} ms cpu ({:.1} us a MB), {:.0} buffers made, {:.0} missed",
                s[5],
                s[3],
                s[0],
                s[1],
                s[1] * 1e3 / s[3],
                s[2],
                s[4]
            );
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

    /// What the engine's thread takes from the heap for a read (its buffers and
    /// the requests' share of them included).
    #[test]
    #[ignore = "a measurement"]
    fn serial_read_allocs_bench() {
        let (_d, f) = overlapped_file(&pattern(16 << 20));
        let engine = Engine::start(cfg(12, true)).unwrap();
        let h = f.as_raw_handle() as usize;
        assert!(engine.associate(h));
        let (mut seq, mut reads0) = (0, 0);
        for round in 0..4 {
            let c0 = crate::modules::xmem::heap_count::all();
            let mut cpu = 0.0;
            for i in 0..200u64 {
                // Eight reads of four near requests each.
                let wants: Vec<Want> = (0..32)
                    .map(|k| {
                        want(
                            seq + k,
                            h,
                            ((i % 8) * 8 + k / 4) << 18 | (k % 4) << 14,
                            12 << 10,
                        )
                    })
                    .collect();
                let t = Instant::now();
                engine.want(wants);
                for k in 0..32 {
                    while (engine.lock().entries.get(&(seq + k)))
                        .is_some_and(|e| !matches!(e.slot, Slot::Done(_)))
                    {
                        std::thread::yield_now();
                    }
                }
                cpu += t.elapsed().as_secs_f64() * 1e6;
                (0..32).for_each(|k| assert_eq!(engine.take(seq + k).unwrap().len(), 12 << 10));
                seq += 32;
            }
            let c = crate::modules::xmem::heap_count::all();
            let reads = engine.stats.reads.load(Relaxed);
            let n = (reads - std::mem::replace(&mut reads0, reads)) as f64;
            eprintln!(
                "bench reads, round {round}: {n} reads, {:.1} blocks, {:.0} bytes, {:.1} us a read; {} buffers made so far",
                (c[0] - c0[0]) as f64 / n,
                (c[1] - c0[1]) as f64 / n,
                cpu / n,
                engine.pool.made.load(Relaxed)
            );
        }
        engine.stop();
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

    /// With `wait_pending`, a worker asking for a read that is still
    /// `Slot::Pending` waits for `io_batch` (promoted ahead of queued reads)
    /// instead of stealing it into a buffered `ReadFile`.
    #[test]
    fn pending_read_waits_for_batch_instead_of_missing() {
        use std::io::Write;
        let (server, mut client) = pipe();
        let bytes = pattern(128 << 10);
        let (_d, f) = overlapped_file(&bytes);
        let engine = Stopping(Engine::start(cfg(2, false)).unwrap());
        let hp = server.as_raw_handle() as usize;
        let hf = f.as_raw_handle() as usize;
        assert!(engine.0.associate(hp) && engine.0.associate(hf));
        // Fill both QD slots on the pipe so seq 10..12 stay Slot::Pending.
        engine.0.want([
            want(1, hp, 0, 4),
            want(2, hp, 0, 4),
            want(10, hf, 0, 4096),
            want(11, hf, 8192, 4096),
            want(12, hf, 16384, 4096),
        ]);
        let t = Instant::now();
        while engine.0.lock().live.len() < 2 {
            assert!(t.elapsed() < Duration::from_secs(5));
            std::thread::yield_now();
        }
        // Take seq 12 while it is still Slot::Pending.
        let e = Arc::clone(&engine.0);
        let waiter = std::thread::spawn(move || e.take(12).map(|g| g.bytes().to_vec()));
        let t = Instant::now();
        while engine.0.stats.waited_pending.load(Relaxed) == 0 {
            assert!(t.elapsed() < Duration::from_secs(5));
            std::thread::yield_now();
        }
        assert!(!waiter.is_finished(), "waiting on pending read");
        // Free one QD slot: seq 12 must be issued urgently and land.
        client.write_all(b"abcd").unwrap();
        let got = waiter.join().unwrap().expect("served by batch");
        assert_eq!(got, &bytes[16384..16384 + 4096]);
        assert_eq!(engine.0.stats.missed.load(Relaxed), 0);
        assert_eq!(engine.0.stats.waited_pending.load(Relaxed), 1);
        client.write_all(b"efgh").unwrap();
    }

    /// A worker waiting on a `Slot::Pending` read behind a full buffer cap
    /// (`Slot::Done` entries from another lane not yet taken) bypasses the cap
    /// and completes without deadlocking.
    #[test]
    fn pending_waiter_bypasses_cap_without_deadlocking() {
        let bytes = pattern(256 << 10);
        let (_d, f) = overlapped_file(&bytes);
        let mut c = cfg(4, false);
        c.cap = GRAIN;
        c.span = GRAIN as u64;
        let engine = Stopping(Engine::start(c).unwrap());
        let h = f.as_raw_handle() as usize;
        assert!(engine.0.associate(h));
        let mut w0 = want(0, h, 0, 60_000);
        w0.lane = 1;
        let mut w1 = want(1, h, 65_536, 60_000);
        w1.lane = 2;
        engine.0.want([w0, w1]);
        // Wait for seq 0 to complete and fill the entire cap (seq 1 stays Pending).
        let t = Instant::now();
        while !matches!(
            engine.0.lock().entries.get(&0).map(|e| &e.slot),
            Some(Slot::Done(_))
        ) {
            assert!(t.elapsed() < Duration::from_secs(5));
            std::thread::yield_now();
        }
        assert!(engine.0.stats.cap_blocks.load(Relaxed) >= 1);
        // Never taking seq 0 yet: taking seq 1 must still succeed urgently!
        let got1 = engine.0.take(1).expect("urgent bypass of cap");
        assert_eq!(got1.bytes(), &bytes[65_536..65_536 + 60_000]);
        assert_eq!(engine.0.stats.missed.load(Relaxed), 0);
        assert_eq!(engine.0.stats.waited_pending.load(Relaxed), 1);
        let got0 = engine.0.take(0).expect("seq 0 still intact");
        assert_eq!(got0.bytes(), &bytes[..60_000]);
    }
}
