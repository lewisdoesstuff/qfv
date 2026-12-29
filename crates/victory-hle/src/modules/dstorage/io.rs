//! DirectStorage file reads that run in parallel, and the buffers a worker
//! keeps (on by default; `VICTORY_DSTORAGE_IO=0`: off, as before). With it and
//! the two other switches of runs 161 and 173 the world was reached after
//! 113 and 111 s, against 195 and 127 s without (runs 159, 151).
//!
//! After upstream PR #2427 (Marvisak/VIctory, "cut cold launch to the first
//! screen from 49 s to 21 s", by imjustprism; GPL-3.0 like this tree),
//! ported by hand to this tree's scheduler: a file opened for synchronous
//! reads has the kernel run one read of it at a time however many workers
//! wait on it (the title reads its packs through a handful of files), so
//! files are opened `FILE_FLAG_OVERLAPPED` and each worker reads at an
//! offset with an event of its own; a submit wakes one worker a read
//! rather than all of them; and a worker keeps its source and intermediate
//! buffers (up to 1 MiB each) rather than allocating and faulting in new
//! ones for every request.

use std::cell::RefCell;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};

use windows_sys::Win32::Foundation::{ERROR_HANDLE_EOF, ERROR_IO_PENDING, STATUS_PENDING};
use windows_sys::Win32::Storage::FileSystem::ReadFile;
use windows_sys::Win32::System::IO::{
    CancelIoEx, GetOverlappedResult, OVERLAPPED, OVERLAPPED_0, OVERLAPPED_0_0,
};
use windows_sys::Win32::System::Threading::CreateEventW;

use super::{E_OUTOFMEMORY, HRESULT, from_win32};

/// Whether files open overlapped, submits wake one worker a read, workers
/// keep their buffers and a read that holds no staging is never refused
/// for staging (unless `VICTORY_DSTORAGE_IO=0`).
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DSTORAGE_IO").map_or(true, |v| v.trim() != "0"))
}

/// Largest buffer a worker keeps for its next request; a larger one is
/// freed. Each worker so keeps at most two buffers of up to this size.
pub(super) const KEPT_BUFFER_BYTES: usize = 1 << 20;

/// A manual-reset event that one worker's overlapped reads wait on.
struct Event(OwnedHandle);

impl Event {
    fn new() -> Option<Event> {
        // SAFETY: no attributes and no name; manual reset, not signalled.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        if event.is_null() {
            return None;
        }
        // SAFETY: an event we just created and nobody else owns.
        Some(Event(unsafe { OwnedHandle::from_raw_handle(event) }))
    }
}

/// What a worker keeps between requests: a source buffer and a buffer for
/// zlib output that is unpacked further.
#[derive(Default)]
pub(super) struct Buffers {
    pub(super) source: Vec<u8>,
    pub(super) intermediate: Vec<u8>,
}

impl Buffers {
    /// Frees the buffers grown past [`KEPT_BUFFER_BYTES`] (with Wave 27B,
    /// into the shared pool).
    fn release_large(&mut self) {
        let pooled = pooled();
        for buffer in [&mut self.source, &mut self.intermediate] {
            if buffer.len() > KEPT_BUFFER_BYTES {
                give_with(std::mem::take(buffer), pooled);
            }
        }
    }
}

/// Wave 27B (`victory_gpu::w27b_ds_opt`, lap-flippable): buffers over
/// [`KEPT_BUFFER_BYTES`] and up to this size are kept between requests in a
/// pool every worker shares, at most [`POOL_BUFFERS`] of them (64 MiB at
/// most), instead of a zeroed allocation (fresh pages, each faulted in and
/// zeroed by the kernel) and a free per request. A buffer handed out holds
/// what an earlier request left, as a worker's kept buffer always has: every
/// user fills the bytes it reads first.
pub(super) const POOL_MAX_BYTES: usize = 16 << 20;
pub(super) const POOL_BUFFERS: usize = 4;
static POOL: std::sync::Mutex<Vec<Vec<u8>>> = std::sync::Mutex::new(Vec::new());

fn pooled() -> bool {
    victory_gpu::w27b_ds_opt()
}

/// A pooled buffer of at least `len` bytes (the shortest that fits).
fn pool_take(len: usize) -> Option<Vec<u8>> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let (i, _) = pool
        .iter()
        .enumerate()
        .filter(|(_, b)| b.len() >= len)
        .min_by_key(|(_, b)| b.len())?;
    Some(pool.swap_remove(i))
}

/// `buffer` back to the pool when `pooled` and it fits; otherwise freed. A
/// full pool keeps its longest buffers.
pub(super) fn give_with(buffer: Vec<u8>, pooled: bool) {
    if !pooled || buffer.len() <= KEPT_BUFFER_BYTES || buffer.len() > POOL_MAX_BYTES {
        return;
    }
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if pool.len() < POOL_BUFFERS {
        pool.push(buffer);
    } else if let Some(shortest) = pool.iter_mut().min_by_key(|b| b.len())
        && shortest.len() < buffer.len()
    {
        *shortest = buffer;
    }
}

/// [`give_with`] by the switch.
pub(super) fn give(buffer: Vec<u8>) {
    give_with(buffer, pooled());
}

thread_local! {
    static EVENT: RefCell<Option<Event>> = const { RefCell::new(None) };
    static KEPT: RefCell<Buffers> = RefCell::new(Buffers::default());
}

/// Runs `f` with this thread's kept buffers when [`on`], fresh ones
/// otherwise (as before: allocated for each request).
pub(super) fn with_buffers<R>(f: impl FnOnce(&mut Buffers) -> R) -> R {
    if !on() {
        return f(&mut Buffers::default());
    }
    let mut buffers = KEPT.take();
    let r = f(&mut buffers);
    buffers.release_large();
    KEPT.set(buffers);
    r
}

/// `buffer`'s first `len` bytes, for the caller to fill: they hold what the
/// last request left. A buffer too short is replaced by one of `len` bytes.
pub(super) fn reused_prefix(buffer: &mut Vec<u8>, len: usize) -> &mut [u8] {
    reused_prefix_with(buffer, len, pooled())
}

/// [`reused_prefix`]; with `pooled` (Wave 27B), a buffer over
/// [`KEPT_BUFFER_BYTES`] comes from the shared pool when one fits, and the
/// one it replaces goes back to it.
pub(super) fn reused_prefix_with(buffer: &mut Vec<u8>, len: usize, pooled: bool) -> &mut [u8] {
    use super::w27b::{C, add};
    if buffer.len() < len {
        let taken = if pooled && len > KEPT_BUFFER_BYTES && len <= POOL_MAX_BYTES {
            pool_take(len)
        } else {
            None
        };
        let old = match taken {
            Some(b) => {
                add(C::PoolHits, 1);
                add(C::PoolHitBytes, len as u64);
                std::mem::replace(buffer, b)
            }
            None => {
                if len > KEPT_BUFFER_BYTES {
                    add(C::LargeAllocs, 1);
                    add(C::LargeAllocBytes, len as u64);
                }
                std::mem::replace(buffer, vec![0; len])
            }
        };
        give_with(old, pooled);
    }
    &mut buffer[..len]
}

/// Reads into `out` from `offset` of overlapped `file`, waiting on this
/// thread's event; returns the bytes read, 0 at the end of the file. Locks
/// nothing: reads of one file by several workers run in parallel. A read
/// whose wait fails is cancelled and waited for: this returns only once the
/// read has ended.
pub(super) fn read_at(file: RawHandle, offset: u64, out: &mut [u8]) -> Result<usize, HRESULT> {
    EVENT.with_borrow_mut(|event| {
        if event.is_none() {
            *event = Event::new();
        }
        let Some(event) = event.as_ref() else {
            return Err(E_OUTOFMEMORY);
        };
        read_at_with(file, event.0.as_raw_handle(), offset, out)
    })
}

fn read_at_with(
    file: RawHandle,
    event: RawHandle,
    offset: u64,
    out: &mut [u8],
) -> Result<usize, HRESULT> {
    // A longer buffer is read in more than one call.
    let len = u32::try_from(out.len()).unwrap_or(u32::MAX);
    let mut overlapped = OVERLAPPED {
        Anonymous: OVERLAPPED_0 {
            Anonymous: OVERLAPPED_0_0 {
                Offset: offset as u32,
                OffsetHigh: (offset >> 32) as u32,
            },
        },
        // The event's low bit set: the read queues no packet to a completion
        // port the file is associated with (`batch`, whose engine would
        // otherwise see this stack `OVERLAPPED`); waits ignore the bit.
        hEvent: (event as usize | 1) as RawHandle,
        ..Default::default()
    };
    // The host writes `overlapped` until the read ends, so every access
    // from here on goes through this one pointer.
    let overlapped = &raw mut overlapped;
    // SAFETY: `file` and `event` are open handles and `out` holds `len`
    // bytes. A read that starts writes `out` and `overlapped` until it ends,
    // and this returns only once it has (waited for below, or cancelled and
    // waited for).
    let done = unsafe {
        ReadFile(
            file,
            out.as_mut_ptr(),
            len,
            std::ptr::null_mut(),
            overlapped,
        )
    } != 0;
    let started =
        done || std::io::Error::last_os_error().raw_os_error() == Some(ERROR_IO_PENDING as i32);
    let mut read = 0;
    // zero-popin: a pending read's wait leaves the decode bound.
    let _wait = (started && !done).then(super::io_wait).flatten();
    // SAFETY: as above: a read started on `overlapped`, waited for.
    let waited = started && unsafe { GetOverlappedResult(file, overlapped, &mut read, 1) != 0 };
    if waited {
        return Ok(read as usize);
    }
    let error = std::io::Error::last_os_error();
    // A read that started and whose wait failed still writes `out` and
    // `overlapped` until it ends: cancel it and wait for its status.
    const PENDING: usize = STATUS_PENDING as usize;
    // SAFETY: a field of the live `overlapped`, written by the host.
    while started && unsafe { (&raw const (*overlapped).Internal).read_volatile() } == PENDING {
        // SAFETY: an open handle and the read started on it.
        unsafe { CancelIoEx(file, overlapped) };
        std::thread::yield_now();
    }
    if error.raw_os_error() == Some(ERROR_HANDLE_EOF as i32) {
        return Ok(0);
    }
    Err(from_win32(&error))
}

/// Reads `out` from `offset` of an unbuffered (`FILE_FLAG_NO_BUFFERING`)
/// overlapped `file`, using a reused thread-local 4 KiB-aligned scratch buffer
/// (up to 256 KiB per `ReadFile` to avoid NVMe controller latency cliffs at
/// 1 MiB). Returns the exact bytes copied into `out`, or `0` at EOF. Used for
/// requests too large for `io_batch` (`> Config::span`) so no worker ever
/// mixes buffered `ReadFile` with `io_batch`'s unbuffered reads on the same
/// archive.
pub(super) fn read_at_direct(
    file: RawHandle,
    offset: u64,
    out: &mut [u8],
) -> Result<usize, HRESULT> {
    const SECTOR: usize = 4096;
    const CHUNK: usize = 256 << 10;
    if out.is_empty() {
        return Ok(0);
    }
    let at = offset & !(SECTOR as u64 - 1);
    let head = (offset - at) as usize;
    // Cap raw read to CHUNK (1 MiB) aligned to SECTOR so the scratch buffer
    // stays bounded at ~1 MiB + 4 KiB per worker thread.
    let take = out.len().min(CHUNK - head);
    let read_len = (head + take).next_multiple_of(SECTOR);
    thread_local! {
        static DIRECT_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }
    DIRECT_BUF.with_borrow_mut(|buf| {
        let need = read_len + SECTOR;
        if buf.len() < need {
            buf.resize(need, 0);
        }
        let pad = buf.as_ptr().align_offset(SECTOR);
        let aligned = &mut buf[pad..pad + read_len];
        let n = read_at(file, at, aligned)?;
        let avail = n.saturating_sub(head).min(take);
        out[..avail].copy_from_slice(&aligned[head..head + avail]);
        Ok(avail)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_worker_keeps_a_buffer_for_a_shorter_request() {
        let mut b = Buffers::default();
        let first = reused_prefix(&mut b.source, 4096);
        first.fill(0xaa);
        let at = first.as_ptr();
        b.release_large();
        let again = reused_prefix(&mut b.source, 1000);
        assert_eq!(again.as_ptr(), at);
        assert_eq!(b.source.len(), 4096);
        let longer = reused_prefix(&mut b.source, 4097);
        assert_eq!(longer, [0; 4097]);
    }

    /// `bytes` in a new file, opened overlapped.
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

    #[test]
    fn reads_at_offsets_of_one_file_run_together() {
        let bytes: Vec<u8> = (0..1 << 20).map(|i: u32| (i * 13 % 251) as u8).collect();
        let (_dir, file) = overlapped_file(&bytes);
        let handle = file.as_raw_handle() as usize;
        let bytes = &bytes;
        std::thread::scope(|s| {
            for t in 0..8u64 {
                s.spawn(move || {
                    for k in 0..32u64 {
                        let at = (t * 4099 + k * 30_011) % (1 << 20);
                        let mut out = vec![0; 1000];
                        let n = read_at(handle as RawHandle, at, &mut out).unwrap();
                        let want = &bytes[at as usize..(at as usize + 1000).min(1 << 20)];
                        assert_eq!(&out[..n], want, "at {at}");
                    }
                });
            }
        });
    }

    #[test]
    fn a_read_at_the_end_gets_nothing_and_a_short_read_what_is_there() {
        let (_dir, file) = overlapped_file(b"0123456789");
        let handle = file.as_raw_handle();
        let mut out = [0u8; 16];
        assert_eq!(read_at(handle, 10, &mut out), Ok(0));
        assert_eq!(read_at(handle, 100, &mut out), Ok(0));
        assert_eq!(read_at(handle, 4, &mut out), Ok(6));
        assert_eq!(&out[..6], b"456789");
    }

    /// Wave 27B: with the pool, a large buffer let go serves a later large
    /// request of another size (the right length, its prefix only); the
    /// pool holds at most `POOL_BUFFERS`, none small or over the bound.
    #[test]
    fn w27b_the_pool_hands_large_buffers_on_within_its_bounds() {
        let mut a = Vec::new();
        reused_prefix_with(&mut a, 3 << 20, true).fill(0x5a);
        give_with(std::mem::take(&mut a), true);
        let mut b = Vec::new();
        let len = (2 << 20) + 7;
        let got = reused_prefix_with(&mut b, len, true);
        assert_eq!(got.len(), len);
        got.fill(1);
        assert!(b.len() >= len);
        for i in 0..10 {
            give_with(vec![1; KEPT_BUFFER_BYTES + 1 + i], true);
        }
        give_with(vec![1; POOL_MAX_BYTES + 1], true);
        give_with(vec![1; KEPT_BUFFER_BYTES], true);
        let pool = POOL.lock().unwrap();
        assert!(pool.len() <= POOL_BUFFERS);
        assert!(
            pool.iter()
                .all(|b| b.len() > KEPT_BUFFER_BYTES && b.len() <= POOL_MAX_BYTES)
        );
    }

    /// Wave 27B off: nothing pooled, every large buffer a zeroed allocation,
    /// as before.
    #[test]
    fn w27b_off_allocates_as_before() {
        let mut a = vec![9u8; 10];
        let got = reused_prefix_with(&mut a, KEPT_BUFFER_BYTES + 1, false);
        assert!(got.iter().all(|&x| x == 0));
        let before = POOL.lock().unwrap().len();
        give_with(vec![7; 2 << 20], false);
        assert!(POOL.lock().unwrap().len() <= before.max(POOL_BUFFERS));
    }

    #[test]
    fn a_worker_frees_a_buffer_past_the_limit() {
        let mut b = Buffers::default();
        reused_prefix(&mut b.source, KEPT_BUFFER_BYTES);
        reused_prefix(&mut b.intermediate, KEPT_BUFFER_BYTES + 1);
        b.release_large();
        assert_eq!(b.intermediate.len(), 0);
        assert_eq!(b.source.len(), KEPT_BUFFER_BYTES, "kept");
    }

    #[test]
    fn read_at_direct_handles_unaligned_offsets_and_short_eof() {
        use windows_sys::Win32::Storage::FileSystem::{
            FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED,
        };
        let bytes: Vec<u8> = (0..10_000u32).map(|i| (i * 29 % 251) as u8).collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("direct.bin");
        std::fs::write(&path, &bytes).unwrap();
        use std::os::windows::fs::OpenOptionsExt;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING)
            .open(&path)
            .unwrap();
        let h = file.as_raw_handle();
        let mut out = vec![0u8; 5000];
        let n = read_at_direct(h, 123, &mut out).unwrap();
        assert_eq!(n, 5000);
        assert_eq!(&out[..n], &bytes[123..5123]);
        // Read across EOF.
        let mut tail = vec![0u8; 2000];
        let n = read_at_direct(h, 9500, &mut tail).unwrap();
        assert_eq!(n, 500);
        assert_eq!(&tail[..n], &bytes[9500..10_000]);
        // Past EOF.
        assert_eq!(read_at_direct(h, 12_000, &mut tail).unwrap(), 0);
    }
}
