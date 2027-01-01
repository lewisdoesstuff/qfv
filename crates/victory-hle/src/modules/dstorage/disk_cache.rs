//! Bounded, crash-safe LZ4 on-disk DirectStorage streaming cache (L2 behind RAM
//! [`super::inflate_cache`]).
//!
//! Stores inflated zlib DirectStorage blocks compressed with our pure-Rust LZ4
//! block codec ([`super::lz4`]) into a fixed-count ring of large shard files
//! (`shard-00.bin .. shard-NN.bin`, 512 MiB each by default) to avoid NTFS
//! tiny-file bloat and provide O(1) strictly bounded ring eviction with zero
//! compaction stalls.
//!
//! Switches:
//! - `VICTORY_DSTORAGE_DISK_CACHE` (`0`/`off`/`false`/`no` disables; default ON)
//! - `VICTORY_DSTORAGE_DISK_CACHE_MB` (default `16384` = 16 GiB; clamped to
//!   `0..=65536`; `0` disables)
//! - `VICTORY_DSTORAGE_DISK_CACHE_DIR` (optional override; default
//!   `<cache_dir>/dstorage-lz4`)
//! - `VICTORY_DSTORAGE_DISK_CACHE_VERIFY` (`1` re-hashes every read payload
//!   with XXH3; default OFF because `index.bin` + shard header + LZ4 block
//!   decoding already validate integrity on hot reads)
//! - `VICTORY_DSTORAGE_DISK_CACHE_UNBUFFERED` (`0` falls back from
//!   `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING` to
//!   `FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS`; default ON)

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::windows::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, UNIX_EPOCH};

use super::lz4;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

const DEFAULT_BUDGET_MB: usize = 16_384;
const MAX_BUDGET_MB: usize = 65_536;
const DEFAULT_SHARD_MAX_BYTES: u64 = 512 * MIB;
const MIN_SHARDS: usize = 2;
const MAX_SHARDS: usize = 128;

/// Keep at least 20 GiB free on the cache drive (accounting for existing cache
/// files so an already-populated cache does not falsely trip the guardrail).
const MIN_FREE_DISK_BYTES: u64 = 20 * GIB;

/// Only cache medium/large zlib blocks (skip tiny <4 KiB and huge >4 MiB).
const MIN_ENTRY_BYTES: usize = 4 * 1024;
const MAX_ENTRY_BYTES: usize = 4 * 1024 * 1024;

/// 16-way sharded in-memory index for O(1) lock-free-IO hot-path reads.
const INDEX_SHARDS: usize = 16;

/// Non-blocking write queue bounds: drops immediately when busy.
const QUEUE_MAX_ITEMS: usize = 64;
const QUEUE_MAX_BYTES: usize = 32 * 1024 * 1024;

/// Periodic `index.bin` flush cadence.
const FLUSH_INTERVAL_WRITES: u64 = 2048;
const FLUSH_INTERVAL_SECS: u64 = 10;

/// On-disk record header (40 bytes, little-endian).
const RECORD_MAGIC: u32 = 0x4C5A_3443; // "LZ4C"
const RECORD_VERSION: u16 = 1;
const FLAG_LZ4: u16 = 1;
const RECORD_HEADER_BYTES: usize = 40;

/// On-disk `index.bin` format.
const INDEX_MAGIC: [u8; 4] = *b"LZ4I";
const INDEX_VERSION: u32 = 1;
const INDEX_HEADER_BYTES: usize = 32;
const INDEX_SHARD_META_BYTES: usize = 16;
const INDEX_ENTRY_BYTES: usize = 44;

/// Stable cross-session key for an inflated zlib DirectStorage block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct DiskKey {
    pub(super) file_id: u64,
    pub(super) offset: u64,
    pub(super) src_size: u32,
    pub(super) dst_size: u32,
}

impl DiskKey {
    #[inline]
    fn shard(&self) -> usize {
        let mut h = self.file_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= self.offset.rotate_left(17);
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= u64::from(self.src_size) | (u64::from(self.dst_size) << 32);
        h ^= h >> 30;
        (h as usize) & (INDEX_SHARDS - 1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IndexEntry {
    shard_idx: u16,
    flags: u16,
    /// Byte offset of the payload in `shard-NN.bin` (immediately after header).
    file_pos: u64,
    stored_size: u32,
    checksum: u32,
}

/// Resolved index lookup returned by [`lookup`] so zero-copy callers lock the
/// shard index once instead of calling `contains` and then `get_into`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DiskTicket {
    key: DiskKey,
    entry: IndexEntry,
}

/// Computes a collision-free domain-separated `file_id` for `disk_cache`.
/// Pure zlib requests (`bc == 0`) keep the raw `file_id` unchanged so existing
/// warm `index.bin` caches remain 100% intact. BCPack requests mix a fixed
/// domain constant, `bc` format, `zlib` flag, and `intermediate_size` into a
/// non-zero 64-bit id.
#[inline]
pub(super) fn domain_file_id(file_id: u64, bc: u8, zlib: bool, intermediate_size: u32) -> u64 {
    if file_id == 0 || bc == 0 {
        return file_id;
    }
    let mut h = file_id ^ 0x4243_504B_D15C_CA4Eu64;
    h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= u64::from(bc) | (u64::from(zlib) << 8) | (u64::from(intermediate_size) << 16);
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 30;
    if h == 0 { 1 } else { h }
}

struct WriteItem {
    key: DiskKey,
    data: Vec<u8>,
}

struct WriteQueue {
    items: VecDeque<WriteItem>,
    queued_bytes: usize,
    shutdown: bool,
    flush_req: u64,
    flush_ack: u64,
    ready: bool,
}

impl WriteQueue {
    fn new() -> Self {
        Self {
            items: VecDeque::new(),
            queued_bytes: 0,
            shutdown: false,
            flush_req: 0,
            flush_ack: 0,
            ready: false,
        }
    }
}

struct Inner {
    dir: PathBuf,
    max_shards: usize,
    shard_max_bytes: u64,
    index: [RwLock<HashMap<DiskKey, IndexEntry>>; INDEX_SHARDS],
    read_handles: Vec<RwLock<Option<Arc<File>>>>,
    queue: Mutex<WriteQueue>,
    queue_cv: Condvar,
    flush_cv: Condvar,
    /// Telemetry counters.
    hits: AtomicU64,
    misses: AtomicU64,
    bytes_read_lz4: AtomicU64,
    bytes_served: AtomicU64,
    writes: AtomicU64,
    drops_busy: AtomicU64,
    active_shard: AtomicUsize,
    active_shard_bytes: AtomicU64,
    active: AtomicBool,
}

struct DiskCache {
    inner: Arc<Inner>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for DiskCache {
    fn drop(&mut self) {
        {
            let mut q = self.inner.queue.lock().unwrap_or_else(|e| e.into_inner());
            q.shutdown = true;
            self.inner.queue_cv.notify_all();
        }
        if let Some(handle) = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

/// Whether hot-path disk-cache reads re-hash the full payload with XXH3
/// (`VICTORY_DSTORAGE_DISK_CACHE_VERIFY=1`). Off by default to avoid
/// redundant full-payload hashing on every cache hit.
#[inline]
fn verify_reads_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_DSTORAGE_DISK_CACHE_VERIFY")
            .is_ok_and(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"))
    })
}

#[inline]
fn checksum32(data: &[u8]) -> u32 {
    twox_hash::XxHash3_128::oneshot(data) as u32
}

/// Computes a stable cross-session `file_id` from normalized filename + file
/// size + last-modified timestamp. Returns `0` if metadata cannot be queried
/// (treated as uncacheable so stale data is never returned).
pub(super) fn file_id(path: &str, file: &File) -> u64 {
    let Ok(meta) = file.metadata() else {
        return 0;
    };
    let size = meta.len();
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0u128, |d| d.as_nanos());

    let trimmed = path.strip_prefix(r"\\?\").unwrap_or(path);
    // FNV-1a 64-bit over normalized path + size + mtime.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    for &b in trimmed.as_bytes() {
        let norm = match b {
            b'/' => b'\\',
            b'A'..=b'Z' => b + 32,
            other => other,
        };
        h ^= u64::from(norm);
        h = h.wrapping_mul(PRIME);
    }
    h ^= 0xff;
    h = h.wrapping_mul(PRIME);
    for b in size.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(PRIME);
    }
    for b in mtime_nanos.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(PRIME);
    }
    if h == 0 { 1 } else { h }
}

fn shard_path(dir: &Path, shard_idx: usize) -> PathBuf {
    dir.join(format!("shard-{shard_idx:02}.bin"))
}

fn index_path(dir: &Path) -> PathBuf {
    dir.join("index.bin")
}

/// Whether shard read handles open with `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`
/// (`VICTORY_DSTORAGE_DISK_CACHE_UNBUFFERED`, default ON; `=0` falls back to
/// `FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS`).
#[inline]
fn unbuffered_reads_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_DSTORAGE_DISK_CACHE_UNBUFFERED")
            .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false" | "no"))
    })
}

/// 4 KiB-aligned reusable per-thread scratch buffer for unbuffered overlapped
/// reads (`FILE_FLAG_NO_BUFFERING` requires sector-aligned addresses, offsets,
/// and lengths).
struct AlignedBuf {
    ptr: *mut u8,
    cap: usize,
}

impl AlignedBuf {
    const ALIGN: usize = 4096;

    const fn new() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            cap: 0,
        }
    }

    fn ensure(&mut self, min_len: usize) {
        let need = min_len.next_multiple_of(Self::ALIGN);
        if need <= self.cap {
            return;
        }
        self.dealloc();
        let layout =
            std::alloc::Layout::from_size_align(need, Self::ALIGN).expect("valid aligned layout");
        // SAFETY: `need > 0` and `layout` has power-of-two alignment 4096.
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        self.ptr = ptr;
        self.cap = need;
    }

    fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        if len == 0 {
            return &mut [];
        }
        debug_assert!(len <= self.cap);
        // SAFETY: `self.ptr` is non-null and valid for `self.cap` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
    }

    fn as_slice(&self, len: usize) -> &[u8] {
        if len == 0 {
            return &[];
        }
        debug_assert!(len <= self.cap);
        // SAFETY: `self.ptr` is non-null and valid for `self.cap` bytes.
        unsafe { std::slice::from_raw_parts(self.ptr, len) }
    }

    fn dealloc(&mut self) {
        if !self.ptr.is_null() && self.cap > 0 {
            let layout = std::alloc::Layout::from_size_align(self.cap, Self::ALIGN)
                .expect("valid aligned layout");
            // SAFETY: allocated with the exact same `layout`.
            unsafe { std::alloc::dealloc(self.ptr, layout) };
            self.ptr = std::ptr::null_mut();
            self.cap = 0;
        }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        self.dealloc();
    }
}

/// Cap per `ReadFile` call to 256 KiB (matching `dstorage/io.rs`) to avoid
/// NVMe controller latency cliffs at 1 MiB.
const READ_CHUNK: usize = 256 << 10;

fn read_exact_aligned<'a>(
    file: &File,
    offset: u64,
    len: usize,
    scratch: &'a mut AlignedBuf,
    unbuffered: bool,
) -> io::Result<&'a [u8]> {
    if len == 0 {
        return Ok(&[]);
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        let handle = file.as_raw_handle();
        if unbuffered {
            const SECTOR: usize = AlignedBuf::ALIGN;
            let aligned_off = offset & !(SECTOR as u64 - 1);
            let lead = (offset - aligned_off) as usize;
            let want_end = lead + len;
            let aligned_len = want_end.next_multiple_of(SECTOR);
            scratch.ensure(aligned_len);
            let buf = scratch.as_mut_slice(aligned_len);
            let mut done = 0usize;
            while done < want_end {
                let chunk = (aligned_len - done).min(READ_CHUNK);
                let n = super::io::read_at(
                    handle,
                    aligned_off + done as u64,
                    &mut buf[done..done + chunk],
                )
                .map_err(|hr| {
                    io::Error::other(format!("disk_cache overlapped read failed: 0x{hr:08x}"))
                })?;
                if n == 0 || (n % SECTOR != 0 && done + n < want_end) {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "short unbuffered read",
                    ));
                }
                done += n;
            }
            Ok(&scratch.as_slice(done)[lead..want_end])
        } else {
            scratch.ensure(len);
            let buf = scratch.as_mut_slice(len);
            let mut done = 0usize;
            while done < len {
                let chunk = (len - done).min(READ_CHUNK);
                let n =
                    super::io::read_at(handle, offset + done as u64, &mut buf[done..done + chunk])
                        .map_err(|hr| {
                            io::Error::other(format!(
                                "disk_cache overlapped read failed: 0x{hr:08x}"
                            ))
                        })?;
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "short overlapped read",
                    ));
                }
                done += n;
            }
            Ok(scratch.as_slice(len))
        }
    }
    #[cfg(not(windows))]
    {
        let _ = unbuffered;
        scratch.ensure(len);
        read_exact_at(file, offset, scratch.as_mut_slice(len))?;
        Ok(scratch.as_slice(len))
    }
}

fn open_shard_reader(path: &Path, unbuffered: bool) -> io::Result<File> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::{
            FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED, FILE_FLAG_RANDOM_ACCESS,
        };
        let flags = if unbuffered {
            FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING
        } else {
            FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS
        };
        OpenOptions::new().read(true).custom_flags(flags).open(path)
    }
    #[cfg(not(windows))]
    {
        let _ = unbuffered;
        OpenOptions::new().read(true).open(path)
    }
}

fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short read"));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

fn write_all_at(file: &File, mut offset: u64, mut buf: &[u8]) -> io::Result<()> {
    while !buf.is_empty() {
        let n = file.seek_write(buf, offset)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::WriteZero, "zero write"));
        }
        offset += n as u64;
        buf = &buf[n..];
    }
    Ok(())
}

fn encode_record_header(
    buf: &mut [u8; RECORD_HEADER_BYTES],
    key: &DiskKey,
    flags: u16,
    stored_size: u32,
    checksum: u32,
) {
    buf[0..4].copy_from_slice(&RECORD_MAGIC.to_le_bytes());
    buf[4..6].copy_from_slice(&RECORD_VERSION.to_le_bytes());
    buf[6..8].copy_from_slice(&flags.to_le_bytes());
    buf[8..16].copy_from_slice(&key.file_id.to_le_bytes());
    buf[16..24].copy_from_slice(&key.offset.to_le_bytes());
    buf[24..28].copy_from_slice(&key.src_size.to_le_bytes());
    buf[28..32].copy_from_slice(&key.dst_size.to_le_bytes());
    buf[32..36].copy_from_slice(&stored_size.to_le_bytes());
    buf[36..40].copy_from_slice(&checksum.to_le_bytes());
}

fn decode_record_header(buf: &[u8; RECORD_HEADER_BYTES]) -> Option<(DiskKey, u16, u32, u32)> {
    let magic = u32::from_le_bytes(buf[0..4].try_into().ok()?);
    let version = u16::from_le_bytes(buf[4..6].try_into().ok()?);
    if magic != RECORD_MAGIC || version != RECORD_VERSION {
        return None;
    }
    let flags = u16::from_le_bytes(buf[6..8].try_into().ok()?);
    let file_id = u64::from_le_bytes(buf[8..16].try_into().ok()?);
    let offset = u64::from_le_bytes(buf[16..24].try_into().ok()?);
    let src_size = u32::from_le_bytes(buf[24..28].try_into().ok()?);
    let dst_size = u32::from_le_bytes(buf[28..32].try_into().ok()?);
    let stored_size = u32::from_le_bytes(buf[32..36].try_into().ok()?);
    let checksum = u32::from_le_bytes(buf[36..40].try_into().ok()?);
    if file_id == 0 || stored_size == 0 || (stored_size as usize) > MAX_ENTRY_BYTES {
        return None;
    }
    Some((
        DiskKey {
            file_id,
            offset,
            src_size,
            dst_size,
        },
        flags,
        stored_size,
        checksum,
    ))
}

struct LoadedIndex {
    active_shard: usize,
    shard_gens: Vec<u64>,
    shard_lens: Vec<u64>,
    entries: Vec<(DiskKey, IndexEntry)>,
}

fn load_index_file(dir: &Path, max_shards: usize, shard_max_bytes: u64) -> Option<LoadedIndex> {
    let mut file = File::open(index_path(dir)).ok()?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).ok()?;
    if bytes.len() < INDEX_HEADER_BYTES + 4 {
        return None;
    }
    let payload = &bytes[..bytes.len() - 4];
    let stored_crc = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().ok()?);
    if checksum32(payload) != stored_crc {
        return None;
    }
    if payload[0..4] != INDEX_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(payload[4..8].try_into().ok()?);
    let file_max_shards = u32::from_le_bytes(payload[8..12].try_into().ok()?) as usize;
    let active_shard = u32::from_le_bytes(payload[12..16].try_into().ok()?) as usize;
    let file_shard_max = u64::from_le_bytes(payload[16..24].try_into().ok()?);
    let num_entries = u64::from_le_bytes(payload[24..32].try_into().ok()?) as usize;

    if version != INDEX_VERSION
        || file_max_shards != max_shards
        || file_shard_max != shard_max_bytes
        || active_shard >= max_shards
    {
        return None;
    }

    let expected_len = INDEX_HEADER_BYTES
        .checked_add(max_shards.checked_mul(INDEX_SHARD_META_BYTES)?)?
        .checked_add(num_entries.checked_mul(INDEX_ENTRY_BYTES)?)?;
    if payload.len() != expected_len {
        return None;
    }

    let mut pos = INDEX_HEADER_BYTES;
    let mut shard_gens = Vec::with_capacity(max_shards);
    let mut shard_lens = Vec::with_capacity(max_shards);
    for _ in 0..max_shards {
        let generation = u64::from_le_bytes(payload[pos..pos + 8].try_into().ok()?);
        let len = u64::from_le_bytes(payload[pos + 8..pos + 16].try_into().ok()?);
        shard_gens.push(generation);
        shard_lens.push(len);
        pos += INDEX_SHARD_META_BYTES;
    }

    let mut entries = Vec::with_capacity(num_entries);
    for _ in 0..num_entries {
        let file_id = u64::from_le_bytes(payload[pos..pos + 8].try_into().ok()?);
        let offset = u64::from_le_bytes(payload[pos + 8..pos + 16].try_into().ok()?);
        let src_size = u32::from_le_bytes(payload[pos + 16..pos + 20].try_into().ok()?);
        let dst_size = u32::from_le_bytes(payload[pos + 20..pos + 24].try_into().ok()?);
        let shard_idx = u16::from_le_bytes(payload[pos + 24..pos + 26].try_into().ok()?);
        let flags = u16::from_le_bytes(payload[pos + 26..pos + 28].try_into().ok()?);
        let file_pos = u64::from_le_bytes(payload[pos + 28..pos + 36].try_into().ok()?);
        let stored_size = u32::from_le_bytes(payload[pos + 36..pos + 40].try_into().ok()?);
        let checksum = u32::from_le_bytes(payload[pos + 40..pos + 44].try_into().ok()?);
        pos += INDEX_ENTRY_BYTES;
        if (shard_idx as usize) < max_shards && file_id != 0 {
            entries.push((
                DiskKey {
                    file_id,
                    offset,
                    src_size,
                    dst_size,
                },
                IndexEntry {
                    shard_idx,
                    flags,
                    file_pos,
                    stored_size,
                    checksum,
                },
            ));
        }
    }

    Some(LoadedIndex {
        active_shard,
        shard_gens,
        shard_lens,
        entries,
    })
}

/// Scans record headers in `file` starting at `start_pos`, appending valid
/// `(DiskKey, IndexEntry)` pairs to `out` and returning the byte offset right
/// after the last complete valid record.
fn scan_shard_records(
    file: &File,
    shard_idx: u16,
    mut pos: u64,
    file_len: u64,
    out: &mut Vec<(DiskKey, IndexEntry)>,
) -> u64 {
    let mut hdr = [0u8; RECORD_HEADER_BYTES];
    while pos + (RECORD_HEADER_BYTES as u64) <= file_len {
        if read_exact_at(file, pos, &mut hdr).is_err() {
            break;
        }
        let Some((key, flags, stored_size, checksum)) = decode_record_header(&hdr) else {
            break;
        };
        let payload_pos = pos + (RECORD_HEADER_BYTES as u64);
        let next_pos = payload_pos + u64::from(stored_size);
        if next_pos > file_len {
            break;
        }
        out.push((
            key,
            IndexEntry {
                shard_idx,
                flags,
                file_pos: payload_pos,
                stored_size,
                checksum,
            },
        ));
        pos = next_pos;
    }
    pos
}

impl Inner {
    fn open_read_handle(&self, shard_idx: usize) -> Option<Arc<File>> {
        let path = shard_path(&self.dir, shard_idx);
        let file = open_shard_reader(&path, unbuffered_reads_on()).ok()?;
        let arc = Arc::new(file);
        *self.read_handles[shard_idx]
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&arc));
        Some(arc)
    }

    fn get_read_handle(&self, shard_idx: usize) -> Option<Arc<File>> {
        if let Some(h) = self.read_handles[shard_idx]
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            return Some(Arc::clone(h));
        }
        self.open_read_handle(shard_idx)
    }

    fn contains(&self, key: &DiskKey) -> bool {
        if key.file_id == 0 || !self.active.load(Relaxed) {
            return false;
        }
        self.index[key.shard()]
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(key)
    }

    fn remove_if_matching(&self, key: &DiskKey, expected: IndexEntry) {
        let mut map = self.index[key.shard()]
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if map.get(key) == Some(&expected) {
            map.remove(key);
        }
    }

    fn lookup(&self, key: &DiskKey) -> Option<DiskTicket> {
        if key.file_id == 0 || !self.active.load(Relaxed) || !qualifies(key.src_size, key.dst_size)
        {
            return None;
        }
        let entry = self.index[key.shard()]
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .copied();
        match entry {
            Some(entry) => Some(DiskTicket { key: *key, entry }),
            None => {
                self.misses.fetch_add(1, Relaxed);
                None
            }
        }
    }

    fn get_into_entry(&self, key: &DiskKey, entry: IndexEntry, dst: &mut [u8]) -> bool {
        if dst.len() != key.dst_size as usize {
            return false;
        }
        let stored_len = entry.stored_size as usize;
        if stored_len == 0 || stored_len > MAX_ENTRY_BYTES {
            self.remove_if_matching(key, entry);
            self.misses.fetch_add(1, Relaxed);
            return false;
        }

        let Some(file) = self.get_read_handle(entry.shard_idx as usize) else {
            self.remove_if_matching(key, entry);
            self.misses.fetch_add(1, Relaxed);
            return false;
        };

        thread_local! {
            static READ_SCRATCH: RefCell<AlignedBuf> = const { RefCell::new(AlignedBuf::new()) };
        }

        let verify = verify_reads_on();
        let unbuffered = unbuffered_reads_on();
        let ok = READ_SCRATCH.with_borrow_mut(|scratch| {
            let Ok(buf) =
                read_exact_aligned(&file, entry.file_pos, stored_len, scratch, unbuffered)
            else {
                return false;
            };
            if verify && checksum32(buf) != entry.checksum {
                return false;
            }
            if entry.flags & FLAG_LZ4 != 0 {
                lz4::decompress_block(buf, dst).is_some_and(|n| n == dst.len())
            } else if stored_len == dst.len() {
                dst.copy_from_slice(buf);
                true
            } else {
                false
            }
        });

        if ok {
            self.hits.fetch_add(1, Relaxed);
            self.bytes_read_lz4.fetch_add(stored_len as u64, Relaxed);
            self.bytes_served.fetch_add(dst.len() as u64, Relaxed);
            true
        } else {
            self.remove_if_matching(key, entry);
            self.misses.fetch_add(1, Relaxed);
            false
        }
    }

    fn get_into(&self, key: &DiskKey, dst: &mut [u8]) -> bool {
        if dst.len() != key.dst_size as usize {
            return false;
        }
        let Some(ticket) = self.lookup(key) else {
            return false;
        };
        self.get_into_entry(&ticket.key, ticket.entry, dst)
    }

    fn enqueue(&self, key: DiskKey, inflated: &[u8]) {
        if key.file_id == 0
            || !self.active.load(Relaxed)
            || inflated.len() != key.dst_size as usize
            || !qualifies(key.src_size, key.dst_size)
        {
            return;
        }
        // Skip duplicate work if already indexed.
        if self.contains(&key) {
            return;
        }
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if q.shutdown
            || q.items.len() >= QUEUE_MAX_ITEMS
            || q.queued_bytes.saturating_add(inflated.len()) > QUEUE_MAX_BYTES
        {
            self.drops_busy.fetch_add(1, Relaxed);
            return;
        }
        q.queued_bytes += inflated.len();
        q.items.push_back(WriteItem {
            key,
            data: inflated.to_vec(),
        });
        self.queue_cv.notify_one();
    }

    fn flush_index_file(&self, active_shard: usize, shard_gens: &[u64], shard_lens: &[u64]) {
        // Snapshot all index entries one shard at a time so readers are never blocked long.
        let mut snapshot = Vec::new();
        for shard in &self.index {
            let map = shard.read().unwrap_or_else(|e| e.into_inner());
            snapshot.reserve(map.len());
            for (&k, &v) in map.iter() {
                snapshot.push((k, v));
            }
        }

        let total_size = INDEX_HEADER_BYTES
            + self.max_shards * INDEX_SHARD_META_BYTES
            + snapshot.len() * INDEX_ENTRY_BYTES
            + 4;
        let mut buf = Vec::with_capacity(total_size);
        buf.extend_from_slice(&INDEX_MAGIC);
        buf.extend_from_slice(&INDEX_VERSION.to_le_bytes());
        buf.extend_from_slice(&(self.max_shards as u32).to_le_bytes());
        buf.extend_from_slice(&(active_shard as u32).to_le_bytes());
        buf.extend_from_slice(&self.shard_max_bytes.to_le_bytes());
        buf.extend_from_slice(&(snapshot.len() as u64).to_le_bytes());

        for i in 0..self.max_shards {
            buf.extend_from_slice(&shard_gens[i].to_le_bytes());
            buf.extend_from_slice(&shard_lens[i].to_le_bytes());
        }

        for (k, v) in &snapshot {
            buf.extend_from_slice(&k.file_id.to_le_bytes());
            buf.extend_from_slice(&k.offset.to_le_bytes());
            buf.extend_from_slice(&k.src_size.to_le_bytes());
            buf.extend_from_slice(&k.dst_size.to_le_bytes());
            buf.extend_from_slice(&v.shard_idx.to_le_bytes());
            buf.extend_from_slice(&v.flags.to_le_bytes());
            buf.extend_from_slice(&v.file_pos.to_le_bytes());
            buf.extend_from_slice(&v.stored_size.to_le_bytes());
            buf.extend_from_slice(&v.checksum.to_le_bytes());
        }

        let crc = checksum32(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());

        let tmp = self.dir.join("index.bin.tmp");
        let dst = index_path(&self.dir);
        let write_ok = File::create(&tmp).and_then(|mut f| {
            f.write_all(&buf)?;
            f.flush()
        });
        if write_ok.is_ok() {
            let _ = std::fs::rename(&tmp, &dst);
        }
    }

    fn evict_shard_entries(&self, shard_idx: u16) {
        for shard in &self.index {
            let mut map = shard.write().unwrap_or_else(|e| e.into_inner());
            map.retain(|_, v| v.shard_idx != shard_idx);
        }
    }

    fn line(&self) -> String {
        if !self.active.load(Relaxed) {
            return String::new();
        }
        let hits = self.hits.swap(0, Relaxed);
        let misses = self.misses.swap(0, Relaxed);
        let read_lz4_mb = self.bytes_read_lz4.swap(0, Relaxed) as f64 / 1e6;
        let served_mb = self.bytes_served.swap(0, Relaxed) as f64 / 1e6;
        let writes = self.writes.swap(0, Relaxed);
        let drops_busy = self.drops_busy.swap(0, Relaxed);
        let shard_mb = self.active_shard_bytes.load(Relaxed) as f64 / (MIB as f64);
        let active_shard = self.active_shard.load(Relaxed);
        let total = hits + misses;
        let pct = if total > 0 {
            100.0 * hits as f64 / total as f64
        } else {
            0.0
        };
        format!(
            " disk_cache=[hits={hits} ({pct:.1}%) misses={misses} read_lz4_mb={read_lz4_mb:.1} served_mb={served_mb:.1} writes={writes} drops_busy={drops_busy} shard_mb={shard_mb:.1} active_shard={active_shard}]"
        )
    }
}

fn lower_worker_priority() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        // SAFETY: lowering our own background thread priority is always safe.
        unsafe {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }
}

fn open_write_shard(dir: &Path, shard_idx: usize) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(shard_path(dir, shard_idx))
}

fn run_worker(inner: Arc<Inner>) {
    lower_worker_priority();

    if let Err(err) = std::fs::create_dir_all(&inner.dir) {
        tracing::warn!(dir = %inner.dir.display(), %err, "dstorage: disk_cache failed to create directory; disabling");
        inner.active.store(false, Relaxed);
        let mut q = inner.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.ready = true;
        inner.flush_cv.notify_all();
        return;
    }

    let max_shards = inner.max_shards;
    let mut shard_gens = vec![0u64; max_shards];
    let mut shard_lens = vec![0u64; max_shards];
    let mut active_shard: usize = 0;

    // Startup load/rebuild on the background thread so game boot isn't blocked.
    let load_start = Instant::now();
    let mut recovered_entries = Vec::new();
    let mut rebuilt = false;

    if let Some(loaded) = load_index_file(&inner.dir, max_shards, inner.shard_max_bytes) {
        active_shard = loaded.active_shard;
        shard_gens = loaded.shard_gens;
        let mut valid_shard = vec![false; max_shards];

        for (i, &recorded_len) in loaded.shard_lens.iter().enumerate() {
            let path = shard_path(&inner.dir, i);
            let actual_len = std::fs::metadata(&path).map_or(0, |m| m.len());
            if actual_len < recorded_len {
                // Shard was truncated or deleted; discard its entries.
                shard_lens[i] = 0;
                valid_shard[i] = false;
            } else {
                valid_shard[i] = true;
                shard_lens[i] = recorded_len;
                if actual_len > 0 {
                    let _ = inner.open_read_handle(i);
                }
                // Recover any records appended after the last index.bin flush.
                if actual_len > recorded_len
                    && let Ok(f) = File::open(&path)
                {
                    let end = scan_shard_records(
                        &f,
                        i as u16,
                        recorded_len,
                        actual_len,
                        &mut recovered_entries,
                    );
                    shard_lens[i] = end;
                }
            }
        }

        for (k, v) in loaded.entries {
            if valid_shard[v.shard_idx as usize] {
                inner.index[k.shard()]
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(k, v);
            }
        }
        for (k, v) in recovered_entries {
            inner.index[k.shard()]
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(k, v);
        }
    } else {
        rebuilt = true;
        for (i, shard_len) in shard_lens.iter_mut().enumerate() {
            let path = shard_path(&inner.dir, i);
            if let Ok(f) = File::open(&path) {
                let actual_len = f.metadata().map_or(0, |m| m.len());
                if actual_len > 0 {
                    let end =
                        scan_shard_records(&f, i as u16, 0, actual_len, &mut recovered_entries);
                    *shard_len = end;
                    if end > 0 {
                        let _ = inner.open_read_handle(i);
                    }
                }
            }
        }
        for (k, v) in recovered_entries {
            inner.index[k.shard()]
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(k, v);
        }
        // Pick the last non-empty shard that still has room, or shard 0.
        for (i, &len) in shard_lens.iter().enumerate() {
            if len > 0 && len < inner.shard_max_bytes {
                active_shard = i;
            }
        }
    }

    let total_entries: usize = inner
        .index
        .iter()
        .map(|s| s.read().unwrap_or_else(|e| e.into_inner()).len())
        .sum();
    inner.active_shard.store(active_shard, Relaxed);
    inner
        .active_shard_bytes
        .store(shard_lens[active_shard], Relaxed);

    if total_entries > 0 || !rebuilt {
        tracing::info!(
            entries = total_entries,
            active_shard,
            rebuilt,
            load_ms = format_args!("{:.1}", load_start.elapsed().as_secs_f64() * 1000.0),
            "dstorage: disk_cache index ready"
        );
    }

    {
        let mut q = inner.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.ready = true;
        inner.flush_cv.notify_all();
    }

    let mut active_file: Option<File> = open_write_shard(&inner.dir, active_shard).ok();
    if active_file.is_some() {
        let _ = inner.open_read_handle(active_shard);
    }
    let mut compress_buf = Vec::new();
    let mut record_buf = Vec::new();
    let mut writes_since_flush: u64 = 0;
    let mut last_flush = Instant::now();

    loop {
        let (item, flush_target, should_exit) = {
            let mut q = inner.queue.lock().unwrap_or_else(|e| e.into_inner());
            while q.items.is_empty() && !q.shutdown && q.flush_ack == q.flush_req {
                let wait = Duration::from_secs(FLUSH_INTERVAL_SECS);
                let (guard, timeout) = inner
                    .queue_cv
                    .wait_timeout(q, wait)
                    .unwrap_or_else(|e| e.into_inner());
                q = guard;
                if timeout.timed_out() && writes_since_flush > 0 {
                    break;
                }
            }
            if let Some(item) = q.items.pop_front() {
                q.queued_bytes = q.queued_bytes.saturating_sub(item.data.len());
                (Some(item), None, false)
            } else if q.flush_ack < q.flush_req {
                (None, Some(q.flush_req), false)
            } else if q.shutdown {
                (None, None, true)
            } else {
                (None, None, false)
            }
        };

        if let Some(item) = item {
            // Skip if already present (e.g. two workers decoded the same block concurrently).
            if !inner.contains(&item.key) {
                // Compress with LZ4; store raw if LZ4 doesn't save >= 5%.
                let (flags, payload): (u16, &[u8]) =
                    if lz4::compress_block(&item.data, &mut compress_buf)
                        && compress_buf.len() * 100 <= item.data.len() * 95
                    {
                        (FLAG_LZ4, &compress_buf)
                    } else {
                        (0, &item.data)
                    };

                let record_len = (RECORD_HEADER_BYTES + payload.len()) as u64;
                let mut active_pos = shard_lens[active_shard];

                // Ring shard rollover: O(1) strictly bounded eviction.
                if active_pos + record_len > inner.shard_max_bytes && active_pos > 0 {
                    active_shard = (active_shard + 1) % max_shards;
                    inner.evict_shard_entries(active_shard as u16);
                    shard_gens[active_shard] = shard_gens[active_shard].wrapping_add(1);
                    shard_lens[active_shard] = 0;
                    active_pos = 0;

                    active_file = open_write_shard(&inner.dir, active_shard).ok();
                    if let Some(ref f) = active_file {
                        let _ = f.set_len(0);
                        let _ = inner.open_read_handle(active_shard);
                    }
                    inner.active_shard.store(active_shard, Relaxed);
                    inner.active_shard_bytes.store(0, Relaxed);
                }

                if active_file.is_none() {
                    active_file = open_write_shard(&inner.dir, active_shard).ok();
                    if active_file.is_some() {
                        let _ = inner.open_read_handle(active_shard);
                    }
                }

                if let Some(ref f) = active_file {
                    let stored_size = payload.len() as u32;
                    let csum = checksum32(payload);
                    let mut hdr = [0u8; RECORD_HEADER_BYTES];
                    encode_record_header(&mut hdr, &item.key, flags, stored_size, csum);

                    record_buf.clear();
                    record_buf.reserve(RECORD_HEADER_BYTES + payload.len());
                    record_buf.extend_from_slice(&hdr);
                    record_buf.extend_from_slice(payload);

                    if write_all_at(f, active_pos, &record_buf).is_ok() {
                        let payload_pos = active_pos + RECORD_HEADER_BYTES as u64;
                        let new_pos = active_pos + record_len;
                        shard_lens[active_shard] = new_pos;
                        inner.active_shard_bytes.store(new_pos, Relaxed);

                        inner.index[item.key.shard()]
                            .write()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(
                                item.key,
                                IndexEntry {
                                    shard_idx: active_shard as u16,
                                    flags,
                                    file_pos: payload_pos,
                                    stored_size,
                                    checksum: csum,
                                },
                            );
                        inner.writes.fetch_add(1, Relaxed);
                        writes_since_flush += 1;
                    }
                }
            }
        }

        let periodic_flush = writes_since_flush >= FLUSH_INTERVAL_WRITES
            || (writes_since_flush > 0
                && last_flush.elapsed() >= Duration::from_secs(FLUSH_INTERVAL_SECS));

        if periodic_flush || flush_target.is_some() || should_exit {
            if writes_since_flush > 0 || flush_target.is_some() {
                inner.flush_index_file(active_shard, &shard_gens, &shard_lens);
                writes_since_flush = 0;
                last_flush = Instant::now();
            }
            if let Some(target) = flush_target {
                let mut q = inner.queue.lock().unwrap_or_else(|e| e.into_inner());
                q.flush_ack = target;
                inner.flush_cv.notify_all();
            }
            if should_exit {
                break;
            }
        }
    }
}

impl DiskCache {
    fn open(dir: PathBuf, max_shards: usize, shard_max_bytes: u64) -> Option<Self> {
        let max_shards = max_shards.clamp(MIN_SHARDS, MAX_SHARDS);
        let inner = Arc::new(Inner {
            dir,
            max_shards,
            shard_max_bytes,
            index: std::array::from_fn(|_| RwLock::new(HashMap::new())),
            read_handles: (0..max_shards).map(|_| RwLock::new(None)).collect(),
            queue: Mutex::new(WriteQueue::new()),
            queue_cv: Condvar::new(),
            flush_cv: Condvar::new(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            bytes_read_lz4: AtomicU64::new(0),
            bytes_served: AtomicU64::new(0),
            writes: AtomicU64::new(0),
            drops_busy: AtomicU64::new(0),
            active_shard: AtomicUsize::new(0),
            active_shard_bytes: AtomicU64::new(0),
            active: AtomicBool::new(true),
        });
        let worker_inner = Arc::clone(&inner);
        let handle = thread::Builder::new()
            .name("dstorage-disk-cache".into())
            .spawn(move || run_worker(worker_inner))
            .ok()?;
        Some(Self {
            inner,
            worker: Mutex::new(Some(handle)),
        })
    }

    fn contains(&self, key: &DiskKey) -> bool {
        self.inner.contains(key)
    }

    fn lookup(&self, key: &DiskKey) -> Option<DiskTicket> {
        self.inner.lookup(key)
    }

    fn get_into_ticket(&self, ticket: DiskTicket, dst: &mut [u8]) -> bool {
        self.inner.get_into_entry(&ticket.key, ticket.entry, dst)
    }

    fn get_into(&self, key: &DiskKey, dst: &mut [u8]) -> bool {
        self.inner.get_into(key, dst)
    }

    fn enqueue(&self, key: DiskKey, inflated: &[u8]) {
        self.inner.enqueue(key, inflated);
    }

    fn line(&self) -> String {
        self.inner.line()
    }

    #[cfg(test)]
    fn flush_and_wait(&self) {
        let mut q = self.inner.queue.lock().unwrap_or_else(|e| e.into_inner());
        while !q.ready {
            q = self
                .inner
                .flush_cv
                .wait(q)
                .unwrap_or_else(|e| e.into_inner());
        }
        q.flush_req += 1;
        let target = q.flush_req;
        self.inner.queue_cv.notify_one();
        while q.flush_ack < target && !q.shutdown {
            q = self
                .inner
                .flush_cv
                .wait(q)
                .unwrap_or_else(|e| e.into_inner());
        }
    }
}

fn parse_enabled(val: Option<&str>) -> bool {
    val.is_none_or(|v| {
        let t = v.trim();
        !["0", "off", "false", "no"]
            .iter()
            .any(|o| t.eq_ignore_ascii_case(o))
    })
}

fn parse_budget_mb(val: Option<&str>) -> usize {
    val.and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(DEFAULT_BUDGET_MB, |n| n.min(MAX_BUDGET_MB))
}

fn resolve_cache_dir() -> Option<PathBuf> {
    if let Some(v) = std::env::var_os("VICTORY_DSTORAGE_DISK_CACHE_DIR")
        && !v.is_empty()
    {
        return Some(PathBuf::from(v));
    }
    // Never touch the user's real cache directory during unit tests unless
    // explicitly opted in via `VICTORY_DSTORAGE_DISK_CACHE_DIR`.
    #[cfg(test)]
    {
        None
    }
    #[cfg(not(test))]
    {
        if let Some(v) = std::env::var_os("VICTORY_CACHE_DIR")
            && !v.is_empty()
        {
            return Some(PathBuf::from(v).join("dstorage-lz4"));
        }
        if let Ok(cfg) = victory_core::Config::load() {
            return Some(cfg.cache_dir.join("dstorage-lz4"));
        }
        std::env::var_os("LOCALAPPDATA")
            .filter(|v| !v.is_empty())
            .map(|base| {
                PathBuf::from(base)
                    .join("victory")
                    .join("cache")
                    .join("dstorage-lz4")
            })
    }
}

fn existing_cache_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if (s.starts_with("shard-") && s.ends_with(".bin")) || s == "index.bin" {
            total = total.saturating_add(entry.metadata().map_or(0, |m| m.len()));
        }
    }
    total
}

#[cfg(windows)]
fn free_disk_space(dir: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

    let probe = dir.ancestors().find(|p| p.exists())?;
    let wide: Vec<u16> = probe
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut free_avail: u64 = 0;
    // SAFETY: `wide` is NUL-terminated UTF-16 and `free_avail` is a valid out pointer.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free_avail,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(free_avail)
}

#[cfg(not(windows))]
fn free_disk_space(_dir: &Path) -> Option<u64> {
    None
}

/// Applies the 20 GiB free-disk guardrail. Returns `Some(effective_budget_bytes)`
/// or `None` if there isn't enough free space for even the minimum 2 shards.
fn apply_disk_guardrail(
    requested_bytes: u64,
    free_bytes: u64,
    existing_bytes: u64,
    shard_max_bytes: u64,
) -> Option<u64> {
    let headroom = free_bytes
        .saturating_add(existing_bytes)
        .saturating_sub(MIN_FREE_DISK_BYTES);
    let min_budget = shard_max_bytes.saturating_mul(MIN_SHARDS as u64);
    if headroom < min_budget {
        None
    } else {
        Some(requested_bytes.min(headroom))
    }
}

fn init_from_config(
    enabled_env: Option<&str>,
    budget_mb_env: Option<&str>,
    dir: Option<PathBuf>,
    free_space: Option<u64>,
) -> Option<DiskCache> {
    if !parse_enabled(enabled_env) {
        return None;
    }
    let budget_mb = parse_budget_mb(budget_mb_env);
    if budget_mb == 0 {
        return None;
    }
    let dir = dir?;
    let requested_bytes = (budget_mb as u64) * MIB;
    let existing = existing_cache_bytes(&dir);

    let effective_bytes = if let Some(free) = free_space {
        match apply_disk_guardrail(requested_bytes, free, existing, DEFAULT_SHARD_MAX_BYTES) {
            None => {
                tracing::warn!(
                    dir = %dir.display(),
                    free_gb = free / GIB,
                    existing_mb = existing / MIB,
                    "dstorage: disk_cache disabled (<20 GiB free disk space guardrail)"
                );
                return None;
            }
            Some(capped) if capped < requested_bytes => {
                tracing::warn!(
                    dir = %dir.display(),
                    free_gb = free / GIB,
                    requested_mb = budget_mb,
                    capped_mb = capped / MIB,
                    "dstorage: disk_cache capped to preserve >=20 GiB free disk space"
                );
                capped
            }
            Some(ok) => ok,
        }
    } else {
        requested_bytes
    };

    let effective_mb = (effective_bytes / MIB) as usize;
    let max_shards = (effective_mb / 512).clamp(MIN_SHARDS, MAX_SHARDS);
    tracing::info!(
        dir = %dir.display(),
        budget_mb = max_shards * 512,
        max_shards,
        "dstorage: LZ4 on-disk streaming cache active (VICTORY_DSTORAGE_DISK_CACHE=0: off)"
    );
    DiskCache::open(dir, max_shards, DEFAULT_SHARD_MAX_BYTES)
}

fn cache() -> Option<&'static DiskCache> {
    static CACHE: OnceLock<Option<DiskCache>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let enabled_env = std::env::var("VICTORY_DSTORAGE_DISK_CACHE").ok();
            let budget_mb_env = std::env::var("VICTORY_DSTORAGE_DISK_CACHE_MB").ok();
            let dir = resolve_cache_dir();
            let free = dir.as_deref().and_then(free_disk_space);
            init_from_config(enabled_env.as_deref(), budget_mb_env.as_deref(), dir, free)
        })
        .as_ref()
}

pub(super) fn qualifies(src_size: u32, dst_size: u32) -> bool {
    let dst = dst_size as usize;
    src_size > 0 && (MIN_ENTRY_BYTES..=MAX_ENTRY_BYTES).contains(&dst)
}

pub(super) fn contains(key: &DiskKey) -> bool {
    cache().is_some_and(|c| c.contains(key))
}

pub(super) fn lookup(key: &DiskKey) -> Option<DiskTicket> {
    cache()?.lookup(key)
}

pub(super) fn get_into_ticket(ticket: DiskTicket, dst: &mut [u8]) -> bool {
    cache().is_some_and(|c| c.get_into_ticket(ticket, dst))
}

pub(super) fn get_into(key: &DiskKey, dst: &mut [u8]) -> bool {
    cache().is_some_and(|c| c.get_into(key, dst))
}

pub(super) fn enqueue(key: DiskKey, inflated: &[u8]) {
    if let Some(c) = cache() {
        c.enqueue(key, inflated);
    }
}

pub(super) fn line() -> String {
    cache().map_or_else(String::new, DiskCache::line)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_key(file_id: u64, offset: u64, dst_size: u32) -> DiskKey {
        DiskKey {
            file_id,
            offset,
            src_size: dst_size / 2,
            dst_size,
        }
    }

    fn compressible_block(len: usize, seed: u8) -> Vec<u8> {
        let mut out = vec![0u8; len];
        for (i, b) in out.iter_mut().enumerate() {
            *b = seed.wrapping_add(((i % 32) as u8).wrapping_mul(7));
        }
        out
    }

    fn incompressible_block(len: usize, mut seed: u64) -> Vec<u8> {
        let mut out = vec![0u8; len];
        for chunk in out.chunks_mut(8) {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let bytes = seed.to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
        out
    }

    #[test]
    fn switches_and_guardrail_logic() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some("true")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(!parse_enabled(Some("FALSE")));
        assert!(!parse_enabled(Some("no")));

        assert_eq!(parse_budget_mb(None), DEFAULT_BUDGET_MB);
        assert_eq!(parse_budget_mb(Some("0")), 0);
        assert_eq!(parse_budget_mb(Some("4096")), 4096);
        assert_eq!(parse_budget_mb(Some("999999")), MAX_BUDGET_MB);

        // Guardrail: <20 GiB free with no existing cache -> disabled.
        assert_eq!(
            apply_disk_guardrail(16 * GIB, 19 * GIB, 0, DEFAULT_SHARD_MAX_BYTES),
            None
        );
        // Guardrail: 28 GiB free with 16 GiB requested -> capped to 8 GiB.
        assert_eq!(
            apply_disk_guardrail(16 * GIB, 28 * GIB, 0, DEFAULT_SHARD_MAX_BYTES),
            Some(8 * GIB)
        );
        // Guardrail: 25 GiB free + 16 GiB existing cache = 41 GiB -> full 16 GiB allowed.
        assert_eq!(
            apply_disk_guardrail(16 * GIB, 25 * GIB, 16 * GIB, DEFAULT_SHARD_MAX_BYTES),
            Some(16 * GIB)
        );

        // Disabled via switch or 0 MB budget never creates the directory.
        let tmp = tempfile::tempdir().unwrap();
        let d_off = tmp.path().join("off");
        assert!(init_from_config(Some("0"), None, Some(d_off.clone()), Some(100 * GIB)).is_none());
        assert!(!d_off.exists());

        let d_zero = tmp.path().join("zero");
        assert!(init_from_config(None, Some("0"), Some(d_zero.clone()), Some(100 * GIB)).is_none());
        assert!(!d_zero.exists());

        // Low free disk space disables cleanly without creating the directory.
        let d_low = tmp.path().join("low");
        assert!(init_from_config(None, None, Some(d_low.clone()), Some(10 * GIB)).is_none());
        assert!(!d_low.exists());
    }

    #[test]
    fn write_flush_reload_across_restart_and_byte_exact_read() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("cache");

        let k1 = test_key(101, 0, 16_384);
        let k2 = test_key(101, 16_384, 8_192);
        let d1 = compressible_block(16_384, 0x11);
        let d2 = incompressible_block(8_192, 0x9988_7766_5544_3322);

        {
            let cache = DiskCache::open(dir.clone(), 4, 256 * 1024).unwrap();
            cache.flush_and_wait();
            cache.enqueue(k1, &d1);
            cache.enqueue(k2, &d2);
            cache.flush_and_wait();

            assert!(cache.contains(&k1));
            assert!(cache.contains(&k2));

            let mut out1 = vec![0u8; d1.len()];
            let mut out2 = vec![0u8; d2.len()];
            assert!(cache.get_into(&k1, &mut out1));
            assert!(cache.get_into(&k2, &mut out2));
            assert_eq!(out1, d1);
            assert_eq!(out2, d2);
        }

        // Reopen fresh instance from the same directory (simulates game restart).
        assert!(index_path(&dir).is_file());
        {
            let cache = DiskCache::open(dir.clone(), 4, 256 * 1024).unwrap();
            cache.flush_and_wait();

            assert!(cache.contains(&k1));
            assert!(cache.contains(&k2));

            let mut out1 = vec![0u8; d1.len()];
            let mut out2 = vec![0u8; d2.len()];
            assert!(cache.get_into(&k1, &mut out1));
            assert!(cache.get_into(&k2, &mut out2));
            assert_eq!(out1, d1);
            assert_eq!(out2, d2);
        }

        // Delete index.bin and verify crash-safe shard header scan rebuilds it.
        std::fs::remove_file(index_path(&dir)).unwrap();
        {
            let cache = DiskCache::open(dir.clone(), 4, 256 * 1024).unwrap();
            cache.flush_and_wait();

            let mut out1 = vec![0u8; d1.len()];
            let mut out2 = vec![0u8; d2.len()];
            assert!(cache.get_into(&k1, &mut out1));
            assert!(cache.get_into(&k2, &mut out2));
            assert_eq!(out1, d1);
            assert_eq!(out2, d2);
        }
    }

    #[test]
    fn corrupt_payload_checksum_returns_false_cleanly() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("cache");

        let k = test_key(777, 4096, 16_384);
        let data = compressible_block(16_384, 0x33);

        let cache = DiskCache::open(dir.clone(), 2, 256 * 1024).unwrap();
        cache.flush_and_wait();
        cache.enqueue(k, &data);
        cache.flush_and_wait();

        // Corrupt a byte inside shard-00.bin payload (past the 40-byte header)
        // in the LZ4 stream length/offset so even without full-payload re-hash,
        // the LZ4 decoder rejects it cleanly and evicts the entry.
        let shard = shard_path(&dir, 0);
        let mut raw = std::fs::read(&shard).unwrap();
        assert!(raw.len() > RECORD_HEADER_BYTES + 16);
        raw[RECORD_HEADER_BYTES] = 0xf0;
        raw[RECORD_HEADER_BYTES + 1] = 0xff;
        std::fs::write(&shard, &raw).unwrap();

        let mut out = vec![0u8; data.len()];
        assert!(
            !cache.get_into(&k, &mut out),
            "corrupt payload must be rejected"
        );
        assert!(
            !cache.contains(&k),
            "bad entry should be evicted after failure"
        );
    }

    #[test]
    fn ring_shard_rollover_evicts_oldest_and_stays_bounded() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("cache");

        // 2 shards of 32 KiB each = 64 KiB max total disk usage.
        let shard_max = 32 * 1024u64;
        let cache = DiskCache::open(dir.clone(), 2, shard_max).unwrap();
        cache.flush_and_wait();

        // Write 10 incompressible 8 KiB blocks (80 KiB > 64 KiB total budget).
        // Each shard fits 3 blocks (~24 KiB + headers <= 32 KiB), so writing 10
        // blocks forces multiple ring rollovers and evicts early keys.
        let mut keys = Vec::new();
        let mut blocks = Vec::new();
        for i in 0..10u64 {
            let k = test_key(55, i * 8192, 8192);
            let b = incompressible_block(8192, 0x1000 + i * 97);
            cache.enqueue(k, &b);
            keys.push(k);
            blocks.push(b);
        }
        cache.flush_and_wait();

        // Oldest keys must have been evicted by ring rollover.
        assert!(!cache.contains(&keys[0]));
        // Newest keys must still be present and byte-exact.
        let last = keys.len() - 1;
        let mut out = vec![0u8; 8192];
        assert!(cache.get_into(&keys[last], &mut out));
        assert_eq!(out, blocks[last]);

        // Total shard bytes on disk must stay strictly <= 2 * shard_max.
        let mut total_shard_bytes = 0u64;
        for i in 0..2 {
            let p = shard_path(&dir, i);
            let len = std::fs::metadata(&p).map_or(0, |m| m.len());
            assert!(len <= shard_max, "shard-{i:02} exceeded cap: {len}");
            total_shard_bytes += len;
        }
        assert!(total_shard_bytes <= 2 * shard_max);
    }

    #[test]
    fn file_id_changes_when_file_size_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("pack.rpf");
        std::fs::write(&p, b"hello world").unwrap();
        let f1 = File::open(&p).unwrap();
        let id1 = file_id(p.to_str().unwrap(), &f1);
        assert_ne!(id1, 0);
        drop(f1);

        // Same path, different content length -> different file_id.
        std::fs::write(&p, b"hello world extended").unwrap();
        let f2 = File::open(&p).unwrap();
        let id2 = file_id(p.to_str().unwrap(), &f2);
        assert_ne!(id1, id2);
    }

    #[test]
    fn unbuffered_overlapped_reads_handle_unaligned_large_eof_and_concurrency() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("shard-test.bin");
        // Non-4 KiB total length (700 KiB + 123 bytes) to exercise both
        // multi-chunk (> 256 KiB) reads and near-EOF tail reads.
        let file_len: usize = 700 * 1024 + 123;
        let data: Vec<u8> = (0..file_len)
            .map(|i: usize| ((i.wrapping_mul(131) ^ (i >> 7)) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &data).unwrap();

        for unbuffered in [true, false] {
            let file = open_shard_reader(&path, unbuffered).unwrap();
            let mut scratch = AlignedBuf::new();

            // Small unaligned read inside first sector.
            let s = read_exact_aligned(&file, 40, 1234, &mut scratch, unbuffered).unwrap();
            assert_eq!(s, &data[40..40 + 1234]);

            // Cross-sector unaligned read.
            let s = read_exact_aligned(&file, 4090, 8200, &mut scratch, unbuffered).unwrap();
            assert_eq!(s, &data[4090..4090 + 8200]);

            // Large multi-chunk (> 256 KiB) unaligned read.
            let large_off = 12345;
            let large_len = 600 * 1024 + 77;
            let s =
                read_exact_aligned(&file, large_off, large_len, &mut scratch, unbuffered).unwrap();
            assert_eq!(s, &data[large_off as usize..large_off as usize + large_len]);

            // Near-EOF tail read where aligned_off + aligned_len > file_len.
            let tail_off = (file_len - 513) as u64;
            let s = read_exact_aligned(&file, tail_off, 513, &mut scratch, unbuffered).unwrap();
            assert_eq!(s, &data[tail_off as usize..file_len]);

            // Reading past EOF returns UnexpectedEof.
            assert!(read_exact_aligned(&file, tail_off, 514, &mut scratch, unbuffered).is_err());

            // 8-thread concurrent overlapped reads against the single shared handle.
            let file = Arc::new(file);
            let data = &data;
            std::thread::scope(|scope| {
                for t in 0..8usize {
                    let f = Arc::clone(&file);
                    scope.spawn(move || {
                        let mut local = AlignedBuf::new();
                        for i in 0..16usize {
                            let off = (t * 4099 + i * 31_337) % (file_len - 5000);
                            let len = 300 + ((t * 977 + i * 1999) % 4500);
                            let got =
                                read_exact_aligned(&f, off as u64, len, &mut local, unbuffered)
                                    .unwrap();
                            assert_eq!(
                                got,
                                &data[off..off + len],
                                "unbuffered={unbuffered} t={t} i={i} off={off} len={len}"
                            );
                        }
                    });
                }
            });
        }
    }

    #[test]
    fn domain_file_id_separates_bcpack_and_preserves_zlib() {
        let base = 0x1234_5678_9abc_def0u64;
        assert_eq!(domain_file_id(0, 0, true, 0), 0);
        assert_eq!(domain_file_id(0, 7, true, 4096), 0);
        assert_eq!(domain_file_id(base, 0, true, 0), base);
        let bc7_zlib = domain_file_id(base, 7, true, 4096);
        let bc7_raw = domain_file_id(base, 7, false, 0);
        let bc1_zlib = domain_file_id(base, 1, true, 4096);
        let bc7_other_mid = domain_file_id(base, 7, true, 8192);
        assert_ne!(bc7_zlib, 0);
        assert_ne!(bc7_zlib, base);
        assert_ne!(bc7_zlib, bc7_raw);
        assert_ne!(bc7_zlib, bc1_zlib);
        assert_ne!(bc7_zlib, bc7_other_mid);
    }

    #[test]
    fn ticket_lookup_reads_exact_bytes_and_handles_wrong_len() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("ticket-cache");
        let cache = DiskCache::open(dir, 2, 256 * 1024).unwrap();
        cache.flush_and_wait();

        let k_zlib = DiskKey {
            file_id: 0xABCD,
            offset: 4096,
            src_size: 2048,
            dst_size: 8192,
        };
        let k_bc = DiskKey {
            file_id: domain_file_id(0xABCD, 7, true, 4096),
            offset: 4096,
            src_size: 2048,
            dst_size: 8192,
        };
        let d_zlib = compressible_block(8192, 0x11);
        let d_bc = compressible_block(8192, 0x55);
        cache.enqueue(k_zlib, &d_zlib);
        cache.enqueue(k_bc, &d_bc);
        cache.flush_and_wait();

        let t_zlib = cache.lookup(&k_zlib).expect("zlib ticket");
        let t_bc = cache.lookup(&k_bc).expect("bcpack ticket");
        let mut out = vec![0u8; 8192];
        assert!(cache.get_into_ticket(t_zlib, &mut out));
        assert_eq!(out, d_zlib);
        assert!(cache.get_into_ticket(t_bc, &mut out));
        assert_eq!(out, d_bc);

        let mut short = vec![0u8; 4096];
        assert!(!cache.get_into_ticket(t_bc, &mut short));
    }
}
