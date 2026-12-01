//! Compiled host pipelines kept on disk, and the title pipelines worth
//! starting early (decision 0007, "Pipeline cache").
//!
//! 1. Every host pipeline goes into the host's pipeline library, named by
//!    a hash of all that its host description holds (the translated
//!    shaders' code, which changes when a translation does, our root
//!    signature, the graphics state). The library is saved under the cache
//!    folder; the host refuses a library of another adapter or driver, and
//!    an entry whose description differs, so neither is ever used.
//! 2. The title pipelines a run drew or dispatched with are listed by a key
//!    known when the title creates them (their shader containers and
//!    graphics state); the next run hands those to the workers at
//!    creation, during loading.
//! 3. Each of those is also recorded whole (its containers and graphics
//!    state, `warm.rs`), so that `victory warm` can compile them into the
//!    library with the title not running.
//! 4. The names known to be in the shard files are kept beside them
//!    ([`names`], `library-names.txt`), so that `victory warm` skips a
//!    pipeline the library holds instead of loading it: a new build's first
//!    load of each costs the driver ~60 ms of CPU (30-100 s a warm-up).
//!
//! Library calls overlap: the host documents the library as safe to use
//! from several threads ("The pipeline library is thread-safe to use, and
//! will internally synchronize as necessary", `CreatePipelineLibrary`,
//! Thread Safety), with one exception kept here: two loads of the same
//! pipeline are made one after the other ([`same_name`]). Under one lock of
//! ours for every call, the eight workers made pipelines one at a time:
//! 87 to 96 of 110 looks at each worker found it waiting for that lock
//! (run 49), and an earlier run's 2,300 pipelines, all in the library, were
//! still being loaded 46 s into the opening cutscene.
//! `VICTORY_LIBRARY_LOCK=1`: one call at a time, as before.
//!
//! The library is split into 16 shards by the first digit of the name,
//! each its own host library and file ([`disk`]): the host serialises a
//! library only whole, and the single library had grown to 688 MB, all of it
//! written again by every save (at most every 20 s while pipelines were
//! added, and by `victory warm`). A save now serialises and writes only the
//! shards that gained pipelines, each to a new file (its next generation).
//!
//! The single library of earlier builds (`host-pipelines.bin`) is still
//! read: a pipeline not in its shard is looked for there and, when found,
//! stored into the shard (promoted), so the next save writes it into the
//! shard's file. `victory warm`, and `victory library split` (which only
//! promotes and compiles nothing), move every recorded pipeline over at
//! once. The old file is never written. `VICTORY_LIBRARY_LEGACY=0`: the old
//! file is not read.
//!
//! Library files are mapped, not read into memory ([`disk::Blob`]): the
//! host keeps pointing into the bytes it was made from for as long as it
//! lives, and read into a buffer they were 1,352 MB of the process's own
//! memory for the whole run (run 60), all of it in physical memory. Mapped,
//! the pages are the file's: only those the host reads are in memory, and
//! the system can drop them without writing them anywhere. A save writes a
//! shard through a mapping of its new file in the same way.
//! `VICTORY_LIBRARY_MAP=0`: read and written through buffers, as before.
//!
//! A mapped file's handle stays open for as long as the mapping, and lets
//! others read the file but not delete or rename it. The fork renamed each
//! save over the file the run had mapped; with the handle closed, Windows
//! then gave up the old file's contents, and every page of the mapping not
//! in memory at that moment read as zeros from then on. The host's library
//! read such pages as stored pipelines; the driver, handed a pipeline of
//! zeros, removed the device with DXGI_ERROR_DRIVER_INTERNAL_ERROR (runs
//! 72, 73 and 82, each within 5 ms of the first library call after a save
//! and a trim; and the library run 77 saved from such pages was refused by
//! run 78). Shard saves never replace or delete a file someone has open
//! ([`disk`]), and the sharing makes Windows refuse anyone else who tries.

mod disk;
mod names;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, TryLockError};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{HSTRING, Interface, PCWSTR};

pub(crate) use disk::write_atomically;
use disk::{Blob, Written};

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps the pipeline library and the early list in `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// The folder set with [`use_pipeline_cache`].
pub(crate) fn dir() -> Option<&'static Path> {
    DIR.get().map(PathBuf::as_path)
}

/// Host pipelines created, loaded from the library (from a shard or the old
/// single file), loaded from the old file and stored into their shard, and
/// title pipelines started at creation, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);
pub(crate) static PROMOTED: AtomicU64 = AtomicU64::new(0);
pub(crate) static EARLY: AtomicU64 = AtomicU64::new(0);
/// For the memory lines: the bytes of the library files mapped (or held)
/// while their libraries live, and the bytes the last save wrote.
pub(crate) static BLOB: AtomicU64 = AtomicU64::new(0);
pub(crate) static SAVED: AtomicU64 = AtomicU64::new(0);

/// Whether library files are mapped ([`Blob`]) and saved through a
/// mapping. On by default; `VICTORY_LIBRARY_MAP=0` uses buffers, as before.
fn mapped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_MAP").is_none_or(|v| v != "0"))
}

/// Whether a pipeline not in its shard is looked for in the old single
/// library. On by default; `VICTORY_LIBRARY_LEGACY=0` turns it off.
fn legacy_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_LEGACY").is_none_or(|v| v != "0"))
}

/// Whether a pipeline in no library is compiled. Off for `victory library
/// split`, which only moves pipelines from the old file into shards.
static COMPILE: AtomicBool = AtomicBool::new(true);

/// `false`: a pipeline in no library is not compiled, and its
/// [`take_outcome`] is [`MISSING_HERE`].
pub(crate) fn set_compile(on: bool) {
    COMPILE.store(on, Ordering::Relaxed);
}

/// Whether a pipeline the index ([`names`]) knows to be in its shard is
/// not loaded at all: for `victory warm`, which only needs the library to
/// hold it. Its [`take_outcome`] is then [`KNOWN_HERE`]. Off unless set.
static SKIP_KNOWN: AtomicBool = AtomicBool::new(false);
/// Pipelines not loaded since the start, being known to be in the library.
pub(crate) static KNOWN: AtomicU64 = AtomicU64::new(0);

/// `true`: [`pipeline`] gives a pipeline the index knows to be in the
/// library no pipeline, and loads nothing (`victory warm`).
pub(crate) fn set_skip_known(on: bool) {
    SKIP_KNOWN.store(on, Ordering::Relaxed);
}

/// Whether this thread's last [`pipeline`] call skipped a pipeline known to
/// be in the library ([`set_skip_known`]): not a refusal.
pub(crate) fn skipped() -> bool {
    OUTCOME.with(std::cell::Cell::get) == KNOWN_HERE
}

/// Names stored into each shard since its last save: in memory only, so
/// not in the index ([`names`]) until a save writes them.
static STORED: [Mutex<Option<HashSet<String>>>; disk::SHARDS] =
    [const { Mutex::new(None) }; disk::SHARDS];

fn stored(index: usize) -> MutexGuard<'static, Option<HashSet<String>>> {
    STORED[index].lock().unwrap_or_else(|e| e.into_inner())
}

/// The mapped library files' views (address, bytes, which file), for
/// [`trim`] and [`removal_note`]; when a pipeline was last loaded from a
/// library (`crate::host::now_ms`), and whether the views' pages were let
/// go since.
static VIEWS: Mutex<Vec<(usize, usize, String)>> = Mutex::new(Vec::new());
static LOADED_AT: AtomicU64 = AtomicU64::new(0);
static TRIMMED: AtomicBool = AtomicBool::new(false);
/// The bytes of the views let go so far, for the memory line.
pub(crate) static TRIMMED_BYTES: AtomicU64 = AtomicU64::new(0);
/// When the views' pages were last let go (`crate::host::now_ms`), and how
/// many shard saves this run made and when the last was: for
/// [`removal_note`].
static TRIMMED_AT: AtomicU64 = AtomicU64::new(0);
static SAVES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Notes a library's blob: its bytes for the memory line, and its view
/// when mapped.
fn note_blob(blob: &Blob, what: String) {
    BLOB.fetch_add(blob.bytes().len() as u64, Ordering::Relaxed);
    if let Blob::Mapped(file) = blob {
        VIEWS.lock().unwrap_or_else(|e| e.into_inner()).push((
            file.at.Value as usize,
            file.len,
            what,
        ));
        LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
        TRIMMED.store(false, Ordering::Relaxed);
    }
}

/// The library calls running now: thread, what (load, make, store,
/// serialise), the pipeline, and since when (`crate::host::now_us`).
static CALLS: Mutex<Vec<(u32, &'static str, String, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    /// How this thread's last [`pipeline`] call got its pipeline
    /// ([`LOADED_HERE`], [`MADE_HERE`], [`MISSING_HERE`]; 0: none since
    /// [`take_outcome`]).
    static OUTCOME: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// [`take_outcome`]: loaded from the library, compiled, or in no library
/// and not compiled ([`set_compile`]).
pub(crate) const LOADED_HERE: u8 = 1;
pub(crate) const MADE_HERE: u8 = 2;
pub(crate) const MISSING_HERE: u8 = 3;
/// Known to be in the library and not loaded ([`set_skip_known`]).
pub(crate) const KNOWN_HERE: u8 = 4;

/// How this thread's last pipeline was got since the last call (for
/// `victory warm`'s report).
pub(crate) fn take_outcome() -> u8 {
    OUTCOME.with(|o| o.replace(0))
}

/// Names the pipeline this thread makes next.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// A library call of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64);

fn call(what: &'static str, name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = LABEL.with(|l| l.borrow().clone());
    CALLS.lock().unwrap_or_else(|e| e.into_inner()).push((
        thread,
        what,
        format!("{name} {label}"),
        since,
    ));
    Call(thread, since)
}

impl Drop for Call {
    fn drop(&mut self) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.3) != (self.0, self.1));
    }
}

/// For the report when the host device is removed: the library calls
/// running at that moment, this run's saves and trims, and how many pages
/// of the mapped files read as zeros now. A library holds no page of zeros
/// (the 259 MB one of run 83 has no run of 2,048 zero bytes): each such page
/// is one whose contents were lost, and a pipeline stored there is what the
/// driver was handed.
pub(crate) fn removal_note() -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipeline library: ");
    {
        let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
        if calls.is_empty() {
            text.push_str("no call running");
        }
        for (i, (thread, what, name, since)) in calls.iter().enumerate() {
            let _ = write!(
                text,
                "{}{what} of {name} running for {:.1} ms on thread {thread}",
                if i == 0 { "" } else { ", " },
                now.saturating_sub(*since) as f64 / 1000.0
            );
        }
    }
    let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if views.is_empty() {
        text.push_str("; no file is mapped");
        return text;
    }
    let ago = |ms: u64| crate::host::now_ms().saturating_sub(ms) as f64 / 1000.0;
    let bytes: usize = views.iter().map(|v| v.1).sum();
    let _ = write!(
        text,
        "; {} files mapped ({bytes} bytes), never replaced while mapped",
        views.len()
    );
    match SAVES[0].load(Ordering::Relaxed) {
        0 => text.push_str("; this run saved no shard"),
        n => {
            let _ = write!(
                text,
                "; this run saved {n} shard files, the last {:.1} s ago",
                ago(SAVES[1].load(Ordering::Relaxed))
            );
        }
    }
    if TRIMMED_BYTES.load(Ordering::Relaxed) > 0 {
        let _ = write!(
            text,
            "; their pages were last let go {:.1} s ago",
            ago(TRIMMED_AT.load(Ordering::Relaxed))
        );
    }
    // Within two seconds in all: pages not in memory come from the disk.
    let started = Instant::now();
    let (mut zero, mut looked, mut first) = (0u64, 0u64, None);
    'views: for (at, len, what) in &views {
        // SAFETY: the views live as long as their libraries, which are
        // never dropped.
        let bytes = unsafe { std::slice::from_raw_parts(*at as *const u8, *len) };
        for (n, page) in bytes.chunks(4096).enumerate() {
            if n % 4096 == 0 && started.elapsed() > Duration::from_secs(2) {
                break 'views;
            }
            looked += 1;
            if page.iter().all(|&b| b == 0) {
                zero += 1;
                if first.is_none() {
                    first = Some((n, what.clone()));
                }
            }
        }
    }
    let _ = write!(
        text,
        "; {zero} of the {looked} pages looked at read as zeros now"
    );
    if let Some((page, what)) = first {
        let _ = write!(
            text,
            " (the first is page {page} of {what}): the library's contents were lost there"
        );
    }
    text
}

/// Lets the mapped library files' pages go from the process's memory once
/// no pipeline has been loaded for ten seconds. The host reads nearly the
/// whole file while the early pipelines load (run 65: all 1,490 MB of it
/// were in the process's memory a minute in, and 1,300 MB still at the
/// end, on a PC with 2 GB free); after that it reads the files again only
/// when a new pipeline loads. Pages let go stay in Windows' file cache
/// while nothing else wants the memory, and come back on the next read.
/// Called once a second by the sweep; does its work on a thread of its own
/// (hundreds of thousands of pages), once after each burst of loads.
/// `VICTORY_LIBRARY_TRIM=0`: the pages stay until Windows takes them.
pub(crate) fn trim() {
    static ON: OnceLock<bool> = OnceLock::new();
    let quiet_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
    if TRIMMED.load(Ordering::Relaxed)
        || crate::host::now_ms() < LOADED_AT.load(Ordering::Relaxed) + quiet_ms
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_TRIM").is_none_or(|v| v != "0"))
    {
        return;
    }
    let views: Vec<(usize, usize)> = VIEWS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|v| (v.0, v.1))
        .collect();
    if views.is_empty() || TRIMMED.swap(true, Ordering::Relaxed) {
        return;
    }
    let work = move || {
        let mut len = 0;
        for (at, bytes) in views {
            // SAFETY: the views live as long as their libraries, which are
            // never dropped. Unlocking pages that are not locked fails, as
            // expected, and takes them out of the working set: the
            // documented way to let pages of a mapped file go.
            unsafe { windows_sys::Win32::System::Memory::VirtualUnlock(at as *const _, bytes) };
            len += bytes;
        }
        TRIMMED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
        TRIMMED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
        crate::host::trail(|| {
            format!("pipeline library: the mapped files' pages let go from memory ({len} bytes)")
        });
    };
    if std::thread::Builder::new()
        .name("victory-library-trim".into())
        .spawn(work)
        .is_err()
    {
        TRIMMED.store(false, Ordering::Relaxed);
    }
}

struct Library {
    library: ID3D12PipelineLibrary1,
    /// The blob the library was made from: it must outlive the library.
    _blob: Blob,
}

// SAFETY: D3D12 objects are free-threaded, and the library synchronises
// its own calls (see the module's notes); what it does not, two loads of
// one name, is serialised by `same_name`.
unsafe impl Send for Library {}
// SAFETY: as above; the blob is read only.
unsafe impl Sync for Library {}

type Shard = disk::Shard<Library>;

/// Held by a load of the pipeline named `name`: loads of the same name
/// wait for each other (the host's one exception to the library's thread
/// safety: such a load may change that pipeline's entry). Names share 64
/// locks, so two different names seldom wait.
fn same_name(name: &str) -> MutexGuard<'static, ()> {
    static LOADING: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];
    let at = name.bytes().fold(0usize, |h, b| {
        h.wrapping_mul(31).wrapping_add(usize::from(b))
    });
    LOADING[at % LOADING.len()]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// With `VICTORY_LIBRARY_LOCK=1`: held by every library call, as before.
fn one_call() -> Option<MutexGuard<'static, ()>> {
    static ON: OnceLock<bool> = OnceLock::new();
    static CALLING: Mutex<()> = Mutex::new(());
    ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_LOCK").is_some_and(|v| v == "1"))
        .then(|| CALLING.lock().unwrap_or_else(|e| e.into_inner()))
}

const EARLY_FILE: &str = "early-pipelines.txt";
/// Title pipelines listed for an early start, at most.
pub(crate) const EARLY_MAX: usize = 8192;

fn device() -> Option<&'static ID3D12Device1> {
    static DEVICE: OnceLock<Option<ID3D12Device1>> = OnceLock::new();
    DEVICE
        .get_or_init(|| crate::host::host()?.device.cast().ok())
        .as_ref()
}

static SHARDS: [OnceLock<Option<Shard>>; disk::SHARDS] = [const { OnceLock::new() }; disk::SHARDS];

/// Shard `index`, opened from its newest generation the host accepts at
/// its first use. `None`: no host device, or its file cannot be read (its
/// pipelines are then compiled and not kept, rather than saved over it).
/// `VICTORY_PIPELINE_LIBRARY=0` (diagnostic): no host pipeline library is
/// read or written; every pipeline is made with `Create*PipelineState`, as
/// with RenderDoc loaded. For the NVIDIA library fault (pipelines loaded
/// with state not theirs: 3f13e9221, hzqst/NvD3D12NativePSOCache_BugRepro),
/// which runs 580/582 showed changes what a run draws with the same DXIL.
pub(crate) fn library_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_PIPELINE_LIBRARY").is_none_or(|v| v != "0");
        if !on {
            tracing::warn!(
                "VICTORY_PIPELINE_LIBRARY=0: no host pipeline library is read or written; every pipeline is made"
            );
        }
        on
    })
}

fn shard(index: usize) -> Option<&'static Shard> {
    if !library_on() {
        return None;
    }
    SHARDS[index]
        .get_or_init(|| {
            // With RenderDoc loaded the device is RenderDoc's: the card's
            // library is not for it, and what it would save is not for
            // the card. Neither read nor written in such a run (the fork's
            // run 263 saved an empty library over 366 MB of pipelines).
            #[cfg(feature = "diagnostics")]
            if crate::renderdoc::loaded() {
                tracing::info!(shard = index, "RenderDoc is loaded: this host pipeline library shard is neither read nor saved in this run");
                return None;
            }
            let device = device()?;
            let Some(dir) = DIR.get() else {
                return open_shard(device, index, Vec::new()).0;
            };
            match open_in(device, dir, index) {
                Ok(shard) => shard,
                Err(e) => {
                    tracing::warn!(error = %e, shard = index, "host pipeline library shard not read: its pipelines are not kept");
                    None
                }
            }
        })
        .as_ref()
}

/// Shard `index` from `dir`; the generations before the one opened are
/// deleted, except those another process still has open (a process
/// cannot delete what it has mapped itself, so the generation a run
/// opened goes at the next start).
fn open_in(device: &ID3D12Device1, dir: &Path, index: usize) -> std::io::Result<Option<Shard>> {
    let (shard, rejected) = open_shard(device, index, disk::newest(dir, index, mapped())?);
    // Every generation refused (a driver that changed, or another device):
    // the newest is kept aside, not pruned by the first save of the empty
    // shard (the fork's 085ee7c keeps its one library file the same way).
    if let Some(generation) = rejected {
        disk::keep_rejected(dir, index, generation);
    }
    if let Some(shard) = &shard {
        let pruned = disk::prune(dir, index, shard.generation.load(Ordering::Relaxed));
        if pruned != disk::Pruned::default() {
            tracing::debug!(
                shard = index,
                removed = pruned.removed,
                held = pruned.held,
                "old host pipeline library shard generations pruned"
            );
        }
    }
    Ok(shard)
}

/// Shard `index` from the first of `generations` (newest first) the host
/// accepts, or an empty one; with an empty one made because the host
/// refused every generation, the newest of them (their files are unmapped
/// by then).
fn open_shard(
    device: &ID3D12Device1,
    index: usize,
    generations: Vec<(u64, Blob)>,
) -> (Option<Shard>, Option<u64>) {
    let newest = generations.first().map_or(0, |g| g.0);
    let rejected = (!generations.is_empty()).then_some(newest);
    for (generation, blob) in generations {
        let started = Instant::now();
        match make(device, blob.bytes()) {
            Ok(library) => {
                tracing::info!(
                    shard = index,
                    generation,
                    bytes = blob.bytes().len(),
                    mapped = matches!(blob, Blob::Mapped(_)),
                    ms = started.elapsed().as_secs_f64() * 1e3,
                    "host pipeline library shard loaded"
                );
                note_blob(&blob, disk::generation_file(index, generation));
                if generation != newest {
                    // The newer generations' pipelines are not in this one.
                    names::reset(index);
                }
                return (
                    Some(disk::Shard::new(
                        Library {
                            library,
                            _blob: blob,
                        },
                        generation,
                    )),
                    None,
                );
            }
            Err(e) => tracing::info!(
                error = %e,
                shard = index,
                generation,
                "host pipeline library shard rejected"
            ),
        }
    }
    let Ok(library) = make(device, &[]) else {
        return (None, rejected);
    };
    // From nothing (no file, or none the host accepts): none of the
    // shard's names are in what it holds.
    names::reset(index);
    (
        Some(disk::Shard::new(
            Library {
                library,
                _blob: Blob::None,
            },
            newest,
        )),
        rejected,
    )
}

/// The host library made from `bytes`, which must outlive it.
fn make(device: &ID3D12Device1, bytes: &[u8]) -> windows::core::Result<ID3D12PipelineLibrary1> {
    // SAFETY: the bytes outlive the library (kept beside it).
    unsafe {
        device
            .CreatePipelineLibrary::<ID3D12PipelineLibrary>(bytes)?
            .cast()
    }
}

/// The old single library, opened at the first pipeline not in its shard;
/// `None` when there is none, the host rejects it, or it is turned off.
fn legacy() -> Option<&'static Library> {
    static LEGACY: OnceLock<Option<Library>> = OnceLock::new();
    if !legacy_on() || !library_on() {
        return None;
    }
    LEGACY
        .get_or_init(|| {
            // Not with RenderDoc's device (as the shards).
            #[cfg(feature = "diagnostics")]
            if crate::renderdoc::loaded() {
                return None;
            }
            let (device, dir) = (device()?, DIR.get()?);
            open_legacy(device, dir)
        })
        .as_ref()
}

/// Shard `index` as the last rotation kept it ([`disk::rotate`]), opened at
/// the first pipeline not in the shard; `None` when there is none or the
/// host rejects it. Read only: what is found there is stored into the shard.
fn previous(index: usize) -> Option<&'static Library> {
    static PREVIOUS: [OnceLock<Option<Library>>; disk::SHARDS] =
        [const { OnceLock::new() }; disk::SHARDS];
    if !library_on() {
        return None;
    }
    PREVIOUS[index]
        .get_or_init(|| {
            // Not with RenderDoc's device (as the shards).
            #[cfg(feature = "diagnostics")]
            if crate::renderdoc::loaded() {
                return None;
            }
            let (device, dir) = (device()?, DIR.get()?);
            open_previous(device, &dir.join(disk::PREVIOUS_DIR), index)
        })
        .as_ref()
}

fn open_previous(device: &ID3D12Device1, dir: &Path, index: usize) -> Option<Library> {
    let generations = match disk::newest(dir, index, mapped()) {
        Ok(g) => g,
        Err(e) => {
            tracing::warn!(error = %e, shard = index, "rotated host pipeline library shard not read");
            return None;
        }
    };
    for (generation, blob) in generations {
        let started = Instant::now();
        match make(device, blob.bytes()) {
            Ok(library) => {
                tracing::info!(
                    shard = index,
                    generation,
                    bytes = blob.bytes().len(),
                    ms = started.elapsed().as_secs_f64() * 1e3,
                    "rotated host pipeline library shard opened: pipelines found there move into their shard"
                );
                note_blob(
                    &blob,
                    format!(
                        "{}/{}",
                        disk::PREVIOUS_DIR,
                        disk::generation_file(index, generation)
                    ),
                );
                return Some(Library {
                    library,
                    _blob: blob,
                });
            }
            Err(e) => tracing::info!(
                error = %e,
                shard = index,
                generation,
                "rotated host pipeline library shard rejected"
            ),
        }
    }
    None
}

/// The library budget (`VICTORY_LIBRARY_BUDGET_MB`): `victory warm` rotates
/// the library ([`rotate_if_over`]) when its shards hold more. Unset or 0:
/// never.
fn budget() -> Option<u64> {
    std::env::var("VICTORY_LIBRARY_BUDGET_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| mb > 0)
        .map(|mb| mb << 20)
}

/// Rotates the library in `dir` ([`disk::rotate`]) if its shards' newest
/// generations hold more than the budget ([`budget`]). For `victory warm`
/// only, before any shard or the index is opened, with no other process
/// holding a library file. A line for the report when it rotated.
///
/// Why (11-30): nothing ever left the library. It held 80,204 pipelines
/// (12.4 GB) for a run's ~4,800; a process opening it read all of it
/// (~8.6 GB more in memory), and a cold warm-up, whose new pipelines dirty
/// every shard, wrote all of it at each save: 29 GB over three saves, 259 s
/// of an 860 s warm-up.
pub(crate) fn rotate_if_over(dir: &Path) -> std::io::Result<Option<String>> {
    let Some(budget) = budget() else {
        return Ok(None);
    };
    let held = disk::held_bytes(dir);
    if held <= budget {
        return Ok(None);
    }
    let started = Instant::now();
    let r = disk::rotate(dir, names::FILE)?;
    let line = format!(
        "{} shard files ({:.1} GB, over the {:.1} GB budget) moved into {}/, {} files of the rotation before deleted, in {:.1} s: \
         pipelines still in use move back as they are loaded",
        r.moved,
        r.bytes as f64 / 1e9,
        budget as f64 / 1e9,
        disk::PREVIOUS_DIR,
        r.dropped,
        started.elapsed().as_secs_f64()
    );
    tracing::info!("host pipeline library rotated: {line}");
    Ok(Some(line))
}

fn open_legacy(device: &ID3D12Device1, dir: &Path) -> Option<Library> {
    for file in [disk::LEGACY_NEXT, disk::LEGACY_FILE] {
        let path = dir.join(file);
        let blob = match Blob::open(&path, mapped()) {
            Ok(Some(blob)) => blob,
            Ok(None) => continue,
            Err(e) => {
                tracing::warn!(error = %e, file, "old host pipeline library not read");
                continue;
            }
        };
        let started = Instant::now();
        match make(device, blob.bytes()) {
            Ok(library) => {
                tracing::info!(
                    file,
                    bytes = blob.bytes().len(),
                    ms = started.elapsed().as_secs_f64() * 1e3,
                    "old host pipeline library opened: pipelines found there move into their shards"
                );
                note_blob(&blob, file.to_owned());
                return Some(Library {
                    library,
                    _blob: blob,
                });
            }
            Err(e) => tracing::info!(error = %e, file, "old host pipeline library rejected"),
        }
    }
    None
}

/// A pipeline's name in the library: the hash of what its host
/// description holds.
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root]
        .into_iter()
        .chain(code.iter().copied())
        .chain([state.as_bytes()])
    {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

/// The pipeline named `name`: loaded from its shard by `load` if it is
/// there with the same description, else from the shard the last rotation
/// kept ([`previous`]) or, with none, the old single library (and stored
/// into the shard), else made by `create` and stored.
pub(crate) fn pipeline(
    name: &str,
    load: impl Fn(&ID3D12PipelineLibrary1, PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
    create: impl FnOnce() -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    let index = disk::shard_of(name);
    get(
        shard(index),
        || previous(index).or_else(legacy),
        COMPILE.load(Ordering::Relaxed),
        name,
        load,
        create,
    )
}

/// [`pipeline`], with its shard, the old library and whether to compile
/// given.
fn get<'a>(
    shard: Option<&Shard>,
    legacy: impl FnOnce() -> Option<&'a Library>,
    compile: bool,
    name: &str,
    load: impl Fn(&ID3D12PipelineLibrary1, PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
    create: impl FnOnce() -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    if SKIP_KNOWN.load(Ordering::Relaxed) && shard.is_some() && names::contains(name) {
        KNOWN.fetch_add(1, Ordering::Relaxed);
        OUTCOME.with(|o| o.set(KNOWN_HERE));
        return Err(windows::core::Error::new(
            windows::core::HRESULT(0x8000_4004_u32 as i32),
            "known to be in the pipeline library; not loaded",
        ));
    }
    let wide = HSTRING::from(name);
    let wide = PCWSTR(wide.as_ptr());
    let began = Instant::now();
    let mut refused = None;
    let promoted = {
        let _all = one_call();
        let _one = same_name(name);
        if let Some(shard) = shard {
            let loaded = {
                let _call = call("load", name);
                load(&shard.value.library, wide)
            };
            // The load read the library's file (see `trim`).
            LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
            TRIMMED.store(false, Ordering::Relaxed);
            match loaded {
                Ok(pso) => {
                    LOADED.fetch_add(1, Ordering::Relaxed);
                    OUTCOME.with(|o| o.set(LOADED_HERE));
                    // In the shard's file, unless this run stored it.
                    if !stored(disk::shard_of(name))
                        .as_ref()
                        .is_some_and(|s| s.contains(name))
                    {
                        names::add(name);
                    }
                    crate::host::trail(|| {
                        let label = LABEL.with(|l| l.borrow().clone());
                        format!(
                            "pipeline library: loaded {label} in {:.1} ms",
                            began.elapsed().as_secs_f64() * 1e3
                        )
                    });
                    return Ok(pso);
                }
                Err(e) => refused = Some(e),
            }
        }
        legacy().and_then(|old| {
            let _call = call("load from the old library", name);
            let loaded = load(&old.library, wide).ok();
            LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
            TRIMMED.store(false, Ordering::Relaxed);
            loaded
        })
    };
    let pso = match promoted {
        Some(pso) => {
            LOADED.fetch_add(1, Ordering::Relaxed);
            PROMOTED.fetch_add(1, Ordering::Relaxed);
            OUTCOME.with(|o| o.set(LOADED_HERE));
            crate::host::trail(|| {
                let label = LABEL.with(|l| l.borrow().clone());
                format!(
                    "pipeline library: loaded {label} from the old library in {:.1} ms",
                    began.elapsed().as_secs_f64() * 1e3
                )
            });
            pso
        }
        None if !compile => {
            OUTCOME.with(|o| o.set(MISSING_HERE));
            return Err(refused.unwrap_or_else(|| {
                windows::core::Error::new(
                    windows::core::HRESULT(0x8000_4005_u32 as i32),
                    "in no pipeline library, and not compiled",
                )
            }));
        }
        None => {
            // Compiled outside any lock: compiles take up to seconds.
            let pso = {
                let _call = call("make", name);
                create()?
            };
            MADE.fetch_add(1, Ordering::Relaxed);
            OUTCOME.with(|o| o.set(MADE_HERE));
            crate::host::trail(|| {
                let label = LABEL.with(|l| l.borrow().clone());
                let why = refused
                    .as_ref()
                    .map_or_else(|| "no shard".to_owned(), ToString::to_string);
                format!(
                    "pipeline library: made {label} in {:.1} ms (the library did not load it: {why})",
                    began.elapsed().as_secs_f64() * 1e3
                )
            });
            pso
        }
    };
    if let Some(shard) = shard {
        let _all = one_call();
        let _stores = shard.saving.read().unwrap_or_else(|e| e.into_inner());
        let _call = call("store", name);
        // SAFETY: a live pipeline; a name already stored (a description
        // that differs, or another thread's store) is refused, which leaves
        // the library as it was.
        if unsafe { shard.value.library.StorePipeline(wide, &pso) }.is_ok() {
            shard.note_store();
            stored(disk::shard_of(name))
                .get_or_insert_with(HashSet::new)
                .insert(name.to_owned());
        }
    }
    Ok(pso)
}

/// Writes the shards that gained pipelines, the early list and the
/// records for `victory warm`, if `SAVE_EVERY` has passed since the last
/// save (or `now`). One save at a time: a save asked for while one runs is
/// skipped, unless `now` (which waits for it).
pub(crate) fn save(now: bool) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    static SAVING: Mutex<()> = Mutex::new(());
    const SAVE_EVERY: Duration = Duration::from_secs(20);
    let Some(dir) = DIR.get() else {
        return;
    };
    // Each save rewrites every dirty shard whole (~145 MB each): during a
    // load that was GBs every 20 s. Saves now come only when the world is
    // reached and at exit (`now`); VICTORY_LIBRARY_SAVE_EVERY=1 keeps the
    // old saves every 20 s while pipelines are made.
    if !now && !save_every() {
        return;
    }
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if !now && last.is_some_and(|t| t.elapsed() < SAVE_EVERY) {
            return;
        }
        *last = Some(Instant::now());
    }
    let _saving = if now {
        SAVING.lock().unwrap_or_else(|e| e.into_inner())
    } else {
        match SAVING.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return,
        }
    };
    if let Err(e) = std::fs::create_dir_all(dir) {
        tracing::warn!(error = %e, "host pipeline library not saved");
        return;
    }
    let totals = save_shards(dir);
    names::flush();
    if totals.shards > 0 || totals.failed > 0 {
        SAVED.store(totals.bytes as u64, Ordering::Relaxed);
        static LAUNCH: AtomicU64 = AtomicU64::new(0);
        static SAVES: AtomicU64 = AtomicU64::new(0);
        let launch = LAUNCH.fetch_add(totals.bytes as u64, Ordering::Relaxed) + totals.bytes as u64;
        let saves = SAVES.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::info!(
            saves,
            bytes_this_launch = launch,
            "host pipeline library bytes written"
        );
        tracing::info!(
            shards = totals.shards,
            failed = totals.failed,
            bytes = totals.bytes,
            ms = totals.time.as_secs_f64() * 1e3,
            serialise_ms = totals.serialise.as_secs_f64() * 1e3,
            write_ms = totals.write.as_secs_f64() * 1e3,
            old_files_kept_open_elsewhere = totals.held,
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            promoted = PROMOTED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            "host pipeline library saved"
        );
        crate::host::trail(|| {
            format!(
                "pipeline library: saved {} shards, {} bytes, in {:.1} ms",
                totals.shards,
                totals.bytes,
                totals.time.as_secs_f64() * 1e3
            )
        });
    }
    // Apart from the library: a failed shard does not hold the list back.
    if USED_CHANGED.swap(false, Ordering::Relaxed) {
        // Through `used`: a process that never looked at the list (`victory
        // warm` before it asks) writes it back as it was, not empty.
        let used: Vec<String> = used().iter().flatten().cloned().collect();
        match write_atomically(&dir.join(EARLY_FILE), used.join("\n").as_bytes()) {
            Ok(()) => tracing::info!(early = used.len(), "early pipeline list saved"),
            Err(e) => {
                USED_CHANGED.store(true, Ordering::Relaxed);
                tracing::warn!(error = %e, "early pipeline list not saved");
            }
        }
    }
    if super::warm::changed()
        && let Err(e) = super::warm::save(dir)
    {
        tracing::warn!(error = %e, "pipeline records not saved");
    }
}

/// `VICTORY_LIBRARY_SAVE_EVERY=1`: the old saves every 20 s while
/// pipelines are made (off unless set).
fn save_every() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_LIBRARY_SAVE_EVERY").is_ok_and(|v| v == "1"))
}

/// The world was reached: the shards that gained pipelines are saved once,
/// on a thread of their own (not the present's).
pub(crate) fn save_at_world() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let spawned = std::thread::Builder::new()
            .name("pipeline-save".into())
            .spawn(|| save(true));
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no pipeline save at the world");
        }
    });
}

/// What a save wrote, and where its time went.
#[derive(Default)]
struct Totals {
    shards: usize,
    failed: usize,
    bytes: usize,
    held: usize,
    time: Duration,
    serialise: Duration,
    write: Duration,
}

/// Saves every opened shard that gained pipelines into `dir`.
fn save_shards(dir: &Path) -> Totals {
    let started = Instant::now();
    let mut totals = Totals::default();
    for (index, cell) in SHARDS.iter().enumerate() {
        let Some(Some(shard)) = cell.get() else {
            continue;
        };
        // The names stored before the serialisation (it runs with stores
        // held off): in the file once the save is on the disk.
        let mut written = HashSet::new();
        let saved = {
            let _all = one_call();
            let _call = call("serialise", &format!("shard {index:x}"));
            disk::save_dirty(shard, dir, index, |library, tmp| {
                written = stored(index).take().unwrap_or_default();
                serialise(&library.library, tmp)
            })
        };
        if matches!(saved, Ok(Some(_))) {
            names::add_all(&written.into_iter().collect::<Vec<_>>());
        } else if !written.is_empty() {
            stored(index)
                .get_or_insert_with(HashSet::new)
                .extend(written);
        }
        match saved {
            Ok(None) => {}
            Ok(Some(s)) => {
                totals.shards += 1;
                totals.bytes += s.bytes;
                totals.serialise += s.serialise;
                totals.write += s.write;
                totals.held += s.pruned.held;
                SAVES[1].store(crate::host::now_ms(), Ordering::Relaxed);
                SAVES[0].fetch_add(1, Ordering::Relaxed);
                tracing::debug!(
                    shard = index,
                    generation = s.generation,
                    bytes = s.bytes,
                    serialise_ms = s.serialise.as_secs_f64() * 1e3,
                    write_ms = s.write.as_secs_f64() * 1e3,
                    removed = s.pruned.removed,
                    held = s.pruned.held,
                    "host pipeline library shard saved"
                );
            }
            Err(e) => {
                totals.failed += 1;
                tracing::warn!(error = %e, shard = index, "host pipeline library shard not saved; kept for the next save");
            }
        }
    }
    totals.time = started.elapsed();
    totals
}

/// Writes the library into the new file `tmp`: through a mapping of that
/// file, so that the bytes are the file's pages and not more of the
/// process's own memory for the time a save takes; through a buffer where
/// the file cannot be mapped (and with `VICTORY_LIBRARY_MAP=0`).
fn serialise(library: &ID3D12PipelineLibrary1, tmp: &Path) -> std::io::Result<Written> {
    let failed = |e: windows::core::Error| std::io::Error::other(e.to_string());
    // SAFETY: a plain query.
    let size = unsafe { library.GetSerializedSize() };
    if mapped() && size > 0 {
        let mut file = disk::Mapped::create(tmp, size)?;
        // SAFETY: a buffer of the size the library asks for.
        unsafe { library.Serialize(file.bytes_mut()) }.map_err(failed)?;
        return Ok(Written::Mapped(file));
    }
    let mut bytes = vec![0u8; size];
    // SAFETY: a buffer of the size the library asks for.
    unsafe { library.Serialize(&mut bytes) }.map_err(failed)?;
    Ok(Written::Buffer(bytes))
}

/// The library files in `dir` a process may have open (for `victory
/// warm`'s check that no game is running).
pub(crate) fn files(dir: &Path) -> Vec<PathBuf> {
    disk::files(dir)
}

/// What the library in `dir` holds on disk, a line per file.
pub(crate) fn describe(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut total = 0;
    for path in disk::files(dir) {
        let bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
        total += bytes;
        out.push(format!(
            "{:>10.1} MB  {}",
            bytes as f64 / 1e6,
            path.strip_prefix(dir).unwrap_or(&path).to_string_lossy()
        ));
    }
    out.push(format!("{:>10.1} MB  in all", total as f64 / 1e6));
    out
}

/// Renames the old single library in `dir` to `*.retired`, so that runs no
/// longer read it. Refused while anyone has it open (it is opened without
/// sharing deletes).
pub(crate) fn retire_legacy(dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for file in [disk::LEGACY_NEXT, disk::LEGACY_FILE] {
        let path = dir.join(file);
        if path.exists() {
            let to = dir.join(format!("{file}.retired"));
            std::fs::rename(&path, &to)?;
            out.push(to);
        }
    }
    Ok(out)
}

/// Times a save of the whole old single library (as the builds before
/// shards saved at every save) and of each shard, in `dir`: opening each
/// library, serialising it into a new file and flushing that to the disk.
/// The files written are removed. Lines for the report.
pub(crate) fn bench(dir: &Path) -> std::io::Result<Vec<String>> {
    let device = device().ok_or_else(|| std::io::Error::other("no host device"))?;
    let mut out = Vec::new();
    let mut time = |what: String, blob: Blob| -> std::io::Result<Option<Duration>> {
        let started = Instant::now();
        let Ok(library) = make(device, blob.bytes()) else {
            out.push(format!("{what}: rejected by the host"));
            return Ok(None);
        };
        let opened = started.elapsed();
        let tmp = disk::temp_path(dir, 0);
        let begun = Instant::now();
        let written = serialise(&library, &tmp)?;
        let serialised = begun.elapsed();
        let bytes = match written {
            Written::Mapped(file) => {
                // SAFETY: our view.
                unsafe { windows_sys::Win32::System::Memory::FlushViewOfFile(file.at.Value, 0) };
                file.len
            }
            Written::Buffer(bytes) => {
                std::fs::write(&tmp, &bytes)?;
                bytes.len()
            }
        };
        std::fs::OpenOptions::new()
            .write(true)
            .open(&tmp)?
            .sync_all()?;
        let save = begun.elapsed();
        let _ = std::fs::remove_file(&tmp);
        out.push(format!(
            "{what}: {:.1} MB, opened in {:.0} ms; save {:.0} ms (serialise {:.0} ms, write {:.0} ms)",
            bytes as f64 / 1e6,
            opened.as_secs_f64() * 1e3,
            save.as_secs_f64() * 1e3,
            serialised.as_secs_f64() * 1e3,
            (save - serialised).as_secs_f64() * 1e3
        ));
        Ok(Some(save))
    };
    for file in [disk::LEGACY_NEXT, disk::LEGACY_FILE] {
        if let Some(blob) = Blob::open(&dir.join(file), mapped())? {
            time(format!("old single library {file}"), blob)?;
        }
    }
    let mut saves = Vec::new();
    for index in 0..disk::SHARDS {
        if let Some((generation, blob)) = disk::newest(dir, index, mapped())?.into_iter().next()
            && let Some(save) = time(format!("shard {index:x} generation {generation}"), blob)?
        {
            saves.push(save);
        }
    }
    if !saves.is_empty() {
        saves.sort();
        out.push(format!(
            "shards: {} saved one at a time, median {:.0} ms, max {:.0} ms, all {:.0} ms",
            saves.len(),
            saves[saves.len() / 2].as_secs_f64() * 1e3,
            saves[saves.len() - 1].as_secs_f64() * 1e3,
            saves.iter().sum::<Duration>().as_secs_f64() * 1e3
        ));
    }
    Ok(out)
}

/// Title pipeline keys requested by draws or dispatches (this run and the last).
static USED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
static USED_CHANGED: AtomicBool = AtomicBool::new(false);

fn used() -> std::sync::MutexGuard<'static, Option<HashSet<String>>> {
    let mut used = USED.lock().unwrap_or_else(|e| e.into_inner());
    if used.is_none() {
        let listed = DIR
            .get()
            .and_then(|d| std::fs::read_to_string(d.join(EARLY_FILE)).ok())
            .unwrap_or_default();
        let set: HashSet<String> = listed
            .lines()
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect();
        tracing::info!(pipelines = set.len(), "title pipelines to start early");
        *used = Some(set);
    }
    used
}

/// The keys of the early list (this run's and the last's).
pub(crate) fn early_keys() -> Vec<String> {
    let mut keys: Vec<String> = used().iter().flatten().cloned().collect();
    keys.sort();
    keys
}

/// Whether the title pipeline with `key` was requested in this or an earlier run.
pub(crate) fn wanted_early(key: &str) -> bool {
    used().as_ref().is_some_and(|s| s.contains(key))
}

/// A draw or dispatch requested the title pipeline with `key`.
pub(crate) fn note_used(key: &str) {
    let mut used = used();
    let set = used.get_or_insert_with(HashSet::new);
    if set.len() < EARLY_MAX && set.insert(key.to_owned()) {
        USED_CHANGED.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_change_with_what_goes_into_the_pipeline() {
        let a = name("graphics", b"root", &[b"vs", b"ps"], "state");
        assert_eq!(a, name("graphics", b"root", &[b"vs", b"ps"], "state"));
        assert_ne!(a, name("graphics", b"root", &[b"vs", b"ps2"], "state"));
        assert_ne!(a, name("graphics", b"root", &[b"vs", b"ps"], "state2"));
        assert_ne!(a, name("graphics", b"root2", &[b"vs", b"ps"], "state"));
        assert_ne!(a, name("mesh", b"root", &[b"vs", b"ps"], "state"));
        // Parts do not run into each other.
        assert_ne!(a, name("graphics", b"root", &[b"vsp", b"s"], "state"));
        // Names spread over every shard.
        let mut seen = [0usize; disk::SHARDS];
        for i in 0..4096u32 {
            seen[disk::shard_of(&name("compute", b"", &[&i.to_le_bytes()], ""))] += 1;
        }
        assert!(seen.iter().all(|&n| n > 150), "{seen:?}");
    }

    #[test]
    fn gpu_a_rejected_blob_gives_an_empty_library() {
        let Some(device) = device() else {
            return; // no host GPU here
        };
        let (shard, rejected) = open_shard(
            device,
            3,
            vec![(7, Blob::Held(b"not a pipeline library".repeat(16)))],
        );
        let shard = shard.expect("an empty library");
        // The refused generation is named, to be kept aside.
        assert_eq!(rejected, Some(7));
        // SAFETY: a plain query on a live library.
        assert!(unsafe { shard.value.library.GetSerializedSize() } > 0);
        assert!(matches!(shard.value._blob, Blob::None));
        // Saves go after the rejected generation.
        assert_eq!(shard.generation.load(Ordering::Relaxed), 7);
    }

    /// A compute pipeline of its own (the `n`th: different code, different
    /// name): its description's parts and its name. The description points
    /// into the returned parts.
    struct Test {
        _code: windows::Win32::Graphics::Direct3D::ID3DBlob,
        root: ID3D12RootSignature,
        bytes: Vec<u8>,
        name: String,
    }

    impl Test {
        fn new(device: &ID3D12Device1, n: u32) -> Test {
            use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
            let source = format!(
                "[RootSignature(\"RootFlags(0)\")] [numthreads({}, 1, 1)] void main() {{}}",
                n + 1
            );
            let mut code = None;
            // SAFETY: the source and the out pointer live through the call.
            unsafe {
                D3DCompile(
                    source.as_ptr().cast(),
                    source.len(),
                    windows::core::s!("library-test"),
                    None,
                    None,
                    windows::core::s!("main"),
                    windows::core::s!("cs_5_1"),
                    0,
                    0,
                    &mut code,
                    None,
                )
                .expect("the test shader compiles");
            }
            let code: windows::Win32::Graphics::Direct3D::ID3DBlob = code.unwrap();
            // SAFETY: the blob's own bytes.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    code.GetBufferPointer().cast::<u8>(),
                    code.GetBufferSize(),
                )
            }
            .to_vec();
            // SAFETY: a root signature the shader carries.
            let root: ID3D12RootSignature =
                unsafe { device.CreateRootSignature(0, &bytes) }.expect("the test root signature");
            let name = name("compute test", b"", &[&bytes], "");
            Test {
                _code: code,
                root,
                bytes,
                name,
            }
        }

        fn desc(&self) -> D3D12_COMPUTE_PIPELINE_STATE_DESC {
            D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&self.root) },
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: self.bytes.as_ptr().cast(),
                    BytecodeLength: self.bytes.len(),
                },
                ..Default::default()
            }
        }

        /// The pipeline through [`get`]; `compiled` says whether `create`
        /// was called.
        fn get(
            &self,
            device: &ID3D12Device1,
            shard: Option<&Shard>,
            legacy: Option<&Library>,
        ) -> (windows::core::Result<ID3D12PipelineState>, bool) {
            let desc = self.desc();
            let compiled = std::cell::Cell::new(false);
            let made = get(
                shard,
                || legacy,
                true,
                &self.name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadComputePipeline(name, &desc) },
                || {
                    compiled.set(true);
                    // SAFETY: as above.
                    unsafe { device.CreateComputePipelineState(&desc) }
                },
            );
            (made, compiled.get())
        }
    }

    fn save_one(shard: &Shard, dir: &Path, index: usize) -> Option<disk::Saved> {
        disk::save_dirty(shard, dir, index, |l, tmp| serialise(&l.library, tmp)).unwrap()
    }

    fn reopen(device: &ID3D12Device1, dir: &Path, index: usize) -> Shard {
        open_in(device, dir, index).unwrap().unwrap()
    }

    /// Compiled and stored into a shard, saved to its file, and loaded from
    /// that file by the next "run" without compiling.
    #[test]
    fn gpu_a_pipeline_round_trips_through_a_shard_file() {
        let Some(device) = device() else {
            return; // no host GPU here
        };
        let dir = tempfile::tempdir().unwrap();
        let test = Test::new(device, 0);
        let index = disk::shard_of(&test.name);
        let shard = open_shard(device, index, Vec::new()).0.unwrap();
        let (made, compiled) = test.get(device, Some(&shard), None);
        assert!(made.is_ok() && compiled);
        assert_eq!(shard.added.load(Ordering::Relaxed), 1);
        let saved = save_one(&shard, dir.path(), index).expect("a dirty shard is saved");
        assert_eq!(saved.generation, 1);
        assert!(save_one(&shard, dir.path(), index).is_none(), "clean now");
        // A second pipeline in the same shard library: the next generation.
        let other = Test::new(device, 1);
        let (made, _) = other.get(device, Some(&shard), None);
        assert!(made.is_ok());
        assert_eq!(save_one(&shard, dir.path(), index).unwrap().generation, 2);
        let next = reopen(device, dir.path(), index);
        assert!(matches!(next.value._blob, Blob::Mapped(_)));
        for t in [&test, &other] {
            let (made, compiled) = t.get(device, Some(&next), None);
            assert!(made.is_ok() && !compiled, "loaded from the saved shard");
        }
        assert_eq!(next.added.load(Ordering::Relaxed), 0);
        // The first generation went with the save; the second is mapped.
        assert_eq!(disk::generations(dir.path())[index], [2]);
        // A third pipeline: generation 3 is saved, and generation 2, mapped
        // by `next`, stays until the next start opens generation 3.
        let third = Test::new(device, 4);
        assert!(third.get(device, Some(&next), None).0.is_ok());
        assert_eq!(save_one(&next, dir.path(), index).unwrap().pruned.held, 1);
        assert_eq!(disk::generations(dir.path())[index], [3, 2]);
        drop(next);
        let last = reopen(device, dir.path(), index);
        assert_eq!(disk::generations(dir.path())[index], [3]);
        for t in [&test, &other, &third] {
            let (made, compiled) = t.get(device, Some(&last), None);
            assert!(made.is_ok() && !compiled);
        }
        assert_eq!(last.added.load(Ordering::Relaxed), 0);
    }

    /// A pipeline in the old single library only: loaded from it without
    /// compiling and stored into its shard, which the next save writes;
    /// from then on the shard alone has it.
    #[test]
    fn gpu_a_pipeline_in_the_old_library_moves_into_its_shard() {
        let Some(device) = device() else {
            return; // no host GPU here
        };
        let dir = tempfile::tempdir().unwrap();
        let test = Test::new(device, 2);
        let index = disk::shard_of(&test.name);
        // The old library, written as the builds before shards did.
        {
            let old = open_shard(device, index, Vec::new()).0.unwrap();
            let (made, compiled) = test.get(device, Some(&old), None);
            assert!(made.is_ok() && compiled);
            let tmp = dir.path().join("old.tmp");
            let bytes = match serialise(&old.value.library, &tmp).unwrap() {
                Written::Mapped(file) => file.bytes().to_vec(),
                Written::Buffer(bytes) => bytes,
            };
            std::fs::remove_file(&tmp).ok();
            std::fs::write(dir.path().join(disk::LEGACY_FILE), bytes).unwrap();
        }
        let legacy = open_legacy(device, dir.path()).expect("the old library");
        assert!(matches!(legacy._blob, Blob::Mapped(_)));
        let shard = open_shard(device, index, Vec::new()).0.unwrap();
        let promoted = PROMOTED.load(Ordering::Relaxed);
        let (made, compiled) = test.get(device, Some(&shard), Some(&legacy));
        assert!(made.is_ok() && !compiled, "loaded from the old library");
        assert!(PROMOTED.load(Ordering::Relaxed) > promoted);
        assert_eq!(
            shard.added.load(Ordering::Relaxed),
            1,
            "stored into the shard"
        );
        save_one(&shard, dir.path(), index).unwrap();
        // The next run: the shard has it, with no old library at all.
        let next = reopen(device, dir.path(), index);
        let (made, compiled) = test.get(device, Some(&next), None);
        assert!(made.is_ok() && !compiled);
        assert_eq!(next.added.load(Ordering::Relaxed), 0);
        // The old file is as it was.
        assert!(dir.path().join(disk::LEGACY_FILE).exists());
    }

    /// With compiling off (`victory library split`), a pipeline in no
    /// library is not made.
    #[test]
    fn gpu_split_compiles_nothing() {
        let Some(device) = device() else {
            return; // no host GPU here
        };
        let test = Test::new(device, 3);
        let shard = open_shard(device, 0, Vec::new()).0.unwrap();
        let desc = test.desc();
        take_outcome();
        let made = get(
            Some(&shard),
            || None,
            false,
            &test.name,
            // SAFETY: the description points at live data.
            |library, name| unsafe { library.LoadComputePipeline(name, &desc) },
            || -> windows::core::Result<ID3D12PipelineState> {
                panic!("compiled with compiling off")
            },
        );
        assert!(made.is_err());
        assert_eq!(take_outcome(), MISSING_HERE);
        assert_eq!(shard.added.load(Ordering::Relaxed), 0);
    }
}
