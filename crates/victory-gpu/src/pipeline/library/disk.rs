//! The pipeline library's files: 16 shards, each kept as numbered
//! generations, and the old single file (`host-pipelines.bin`).
//!
//! A pipeline's name is a hex hash; its first digit picks the shard
//! ([`shard_of`]), so a pipeline always lands in the same shard, in every
//! run, with no index beside the files.
//!
//! No file a process may have mapped is ever replaced or deleted under it:
//! - A save writes the shard's whole library to a temporary file of its own
//!   ([`temp_path`]), flushes it, and renames it to the next generation's
//!   name ([`publish`]). The rename never replaces a file: when another
//!   process took that number first, the next number is tried.
//! - The newest generation that the host accepts is the shard ([`newest`]).
//! - Every file is mapped through a handle that lets others read it but
//!   not delete or rename it ([`Mapped::open`]), and the handle stays open
//!   as long as the mapping. Windows refuses to delete or rename over such
//!   a file, so the old generations still mapped by some process (this
//!   one, or a game while `victory warm --force` runs) survive [`prune`],
//!   which deletes only the ones nobody has open; a later save or start
//!   takes the rest.
//!
//! The device losses of runs 72, 73 and 82 came from a save renaming the new
//! library over the file the run had mapped: with its handle closed, the
//! mapping's pages that were not in memory read as zeros afterwards.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub(super) const SHARDS: usize = 16;
/// The single library file of the builds before shards. Read, never written.
pub(super) const LEGACY_FILE: &str = "host-pipelines.bin";
/// A single library such a build could not rename over [`LEGACY_FILE`]:
/// newer than it when present.
pub(super) const LEGACY_NEXT: &str = "host-pipelines.next";
const PREFIX: &str = "host-pipelines-v1-";

/// The shard of the pipeline named `name` (a hex hash): its first digit.
pub(super) fn shard_of(name: &str) -> usize {
    name.chars()
        .next()
        .and_then(|c| c.to_digit(16))
        .unwrap_or_default() as usize
}

/// The file of generation `generation` of shard `shard`.
pub(super) fn generation_file(shard: usize, generation: u64) -> String {
    format!("{PREFIX}{shard:x}.g{generation}.bin")
}

/// The file a refused generation of shard `shard` is kept as
/// ([`keep_rejected`]); not a generation's name, so never opened or pruned.
pub(super) fn rejected_file(shard: usize) -> String {
    format!("{PREFIX}{shard:x}.rejected.bin")
}

/// Keeps generation `generation` of shard `shard`, which the host refused,
/// as [`rejected_file`] (replacing an earlier one), so that the empty
/// shard's first save does not prune it: a refusal may be one device's
/// alone.
pub(super) fn keep_rejected(dir: &Path, shard: usize, generation: u64) {
    let (from, to) = (
        dir.join(generation_file(shard, generation)),
        dir.join(rejected_file(shard)),
    );
    let _ = std::fs::remove_file(&to);
    match std::fs::rename(&from, &to) {
        Ok(()) => tracing::warn!(
            shard,
            generation,
            "every generation of a host pipeline library shard was refused: the newest is kept as {}",
            rejected_file(shard)
        ),
        Err(e) => {
            tracing::warn!(error = %e, shard, generation, "a refused host pipeline library shard could not be kept aside")
        }
    }
}

/// The shard and generation of a shard file's name.
fn parse(file: &str) -> Option<(usize, u64)> {
    let rest = file.strip_prefix(PREFIX)?.strip_suffix(".bin")?;
    let (shard, generation) = rest.split_once(".g")?;
    if shard.len() != 1 {
        return None;
    }
    Some((
        usize::from_str_radix(shard, 16).ok()?,
        generation.parse().ok()?,
    ))
}

/// The generations of every shard in `dir`, newest first.
pub(super) fn generations(dir: &Path) -> [Vec<u64>; SHARDS] {
    let mut out: [Vec<u64>; SHARDS] = Default::default();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            if let Some((shard, generation)) = entry.file_name().to_str().and_then(parse) {
                out[shard].push(generation);
            }
        }
    }
    for list in &mut out {
        list.sort_unstable_by(|a, b| b.cmp(a));
    }
    out
}

/// The folder under the library's that [`rotate`] moves the shards into:
/// read when a pipeline is not in its shard, never written but by the next
/// rotation, which empties it first.
pub(super) const PREVIOUS_DIR: &str = "previous";

/// The library files in `dir` a process may have open: every shard
/// generation, those in [`PREVIOUS_DIR`], and the old single file.
pub(super) fn files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let previous = dir.join(PREVIOUS_DIR);
    for at in [dir, previous.as_path()] {
        for (shard, list) in generations(at).iter().enumerate() {
            out.extend(list.iter().map(|&g| at.join(generation_file(shard, g))));
        }
    }
    for legacy in [LEGACY_NEXT, LEGACY_FILE] {
        let path = dir.join(legacy);
        if path.exists() {
            out.push(path);
        }
    }
    out
}

/// A new temporary file's name beside shard `shard`'s files, unique to
/// this process and call.
pub(super) fn temp_path(dir: &Path, shard: usize) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    dir.join(format!(
        "{PREFIX}{shard:x}.{}.{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ))
}

/// The newest generations of shard `shard` in `dir`, newest first, mapped
/// ([`Mapped::open`]) or read (`map` false). A generation that is not
/// there any more (another process pruned it) is skipped; one that cannot
/// be opened ends the list with an error, so that a shard nobody can read
/// is not started again empty and then saved over what it held.
pub(super) fn newest(dir: &Path, shard: usize, map: bool) -> io::Result<Vec<(u64, Blob)>> {
    let mut out = Vec::new();
    for generation in &generations(dir)[shard] {
        let path = dir.join(generation_file(shard, *generation));
        match Blob::open(&path, map) {
            Ok(Some(blob)) => out.push((*generation, blob)),
            Ok(None) => {}
            Err(e) if out.is_empty() => return Err(e),
            Err(_) => break,
        }
    }
    Ok(out)
}

/// Renames the written file `tmp` to the next generation of shard `shard`
/// (after `after` and every generation in `dir`), never over an existing
/// file. Its generation.
pub(super) fn publish(dir: &Path, shard: usize, tmp: &Path, after: u64) -> io::Result<u64> {
    let mut generation = generations(dir)[shard]
        .first()
        .copied()
        .unwrap_or(0)
        .max(after)
        + 1;
    for _ in 0..64 {
        match rename_new(tmp, &dir.join(generation_file(shard, generation))) {
            Ok(()) => return Ok(generation),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => generation += 1,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::other("no free generation number"))
}

/// Renames `from` to `to`, failing (`AlreadyExists`) when `to` exists:
/// `std::fs::rename` would replace it.
fn rename_new(from: &Path, to: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{MOVEFILE_WRITE_THROUGH, MoveFileExW};
    let wide = |p: &Path| -> Vec<u16> { p.as_os_str().encode_wide().chain([0]).collect() };
    let (from, to) = (wide(from), wide(to));
    // SAFETY: two NUL-terminated paths. Without MOVEFILE_REPLACE_EXISTING
    // the call fails if the target exists.
    if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), MOVEFILE_WRITE_THROUGH) } != 0 {
        return Ok(());
    }
    let e = io::Error::last_os_error();
    // ERROR_FILE_EXISTS, ERROR_ALREADY_EXISTS
    Err(match e.raw_os_error() {
        Some(80 | 183) => io::Error::new(io::ErrorKind::AlreadyExists, e),
        _ => e,
    })
}

/// The bytes of every shard's newest generation in `dir`: what a process
/// opening the library reads, and what a save of every shard writes.
pub(super) fn held_bytes(dir: &Path) -> u64 {
    generations(dir)
        .iter()
        .enumerate()
        .filter_map(|(shard, list)| {
            let g = list.first()?;
            std::fs::metadata(dir.join(generation_file(shard, *g))).ok()
        })
        .map(|m| m.len())
        .sum()
}

/// What [`rotate`] did: the shard files moved into [`PREVIOUS_DIR`] and
/// their bytes, and the files of the rotation before deleted.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Rotated {
    pub moved: usize,
    pub bytes: u64,
    pub dropped: usize,
}

/// Starts the library in `dir` again empty, keeping its newest shards one
/// rotation longer: deletes what [`PREVIOUS_DIR`] holds, then `index` (the
/// names known to be in the shard files, which then are not), then moves
/// each shard's newest generation into [`PREVIOUS_DIR`] and deletes its
/// older ones. A process loading a pipeline its shard lacks looks there
/// next, and stores what it finds into its shard, so the pipelines still
/// in use come back over the next warm-ups and the rest go at the next
/// rotation. The caller makes sure no process has a library file open
/// (`victory warm`); a file someone has open fails the step that needs it,
/// before anything in `dir` has moved when it is the first two.
pub(super) fn rotate(dir: &Path, index: &str) -> io::Result<Rotated> {
    let mut rotated = Rotated::default();
    let previous = dir.join(PREVIOUS_DIR);
    if previous.is_dir() {
        for entry in std::fs::read_dir(&previous)? {
            let path = entry?.path();
            if path.is_file() {
                std::fs::remove_file(&path)?;
                rotated.dropped += 1;
            }
        }
    }
    std::fs::create_dir_all(&previous)?;
    match std::fs::remove_file(dir.join(index)) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    for (shard, list) in generations(dir).iter().enumerate() {
        let Some(&newest) = list.first() else {
            continue;
        };
        let file = generation_file(shard, newest);
        let bytes = std::fs::metadata(dir.join(&file)).map_or(0, |m| m.len());
        std::fs::rename(dir.join(&file), previous.join(&file))?;
        rotated.moved += 1;
        rotated.bytes += bytes;
        prune(dir, shard, u64::MAX);
    }
    Ok(rotated)
}

/// What [`prune`] did: old generations deleted, and those kept because a
/// process still has them open.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Pruned {
    pub removed: usize,
    pub held: usize,
}

/// Deletes the generations of shard `shard` older than `keep`, and its
/// temporary files left an hour ago or more (a process that ended while
/// saving). A file another process has open is refused by Windows, and
/// stays.
pub(super) fn prune(dir: &Path, shard: usize, keep: u64) -> Pruned {
    let mut pruned = Pruned::default();
    for generation in &generations(dir)[shard] {
        if *generation >= keep {
            continue;
        }
        match std::fs::remove_file(dir.join(generation_file(shard, *generation))) {
            Ok(()) => pruned.removed += 1,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(_) => pruned.held += 1,
        }
    }
    let stem = format!("{PREFIX}{shard:x}.");
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            let old = entry
                .metadata()
                .and_then(|m| m.modified())
                .is_ok_and(|t| t.elapsed().unwrap_or_default() > Duration::from_secs(3600));
            if name.starts_with(&stem) && name.ends_with(".tmp") && old {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
    pruned
}

/// A whole file mapped into memory, read-only or writable, with the file's
/// handle open until the view is unmapped. Unmapped when dropped.
pub(super) struct Mapped {
    pub(super) at: windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS,
    pub(super) len: usize,
    /// Open for as long as the view: a file renamed over or deleted with
    /// only the mapping left loses the pages not in memory (see above).
    file: std::fs::File,
}

// SAFETY: a view of a file is plain memory; the handle is a kernel handle.
unsafe impl Send for Mapped {}
// SAFETY: as above; shared use only reads.
unsafe impl Sync for Mapped {}

/// FILE_SHARE_READ: others may read the file, not write, delete or rename
/// it.
const SHARE_READ: u32 = 0x1;

impl Mapped {
    fn map(file: std::fs::File, len: usize, write: bool) -> io::Result<Mapped> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MapViewOfFile, PAGE_READONLY,
            PAGE_READWRITE,
        };
        if len == 0 {
            return Err(io::Error::other("an empty file is not mapped"));
        }
        // SAFETY: a file we hold open; the view keeps the file's pages
        // after the mapping object is closed.
        let at = unsafe {
            let mapping = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                if write { PAGE_READWRITE } else { PAGE_READONLY },
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return Err(io::Error::last_os_error());
            }
            let at = MapViewOfFile(
                mapping,
                if write { FILE_MAP_WRITE } else { FILE_MAP_READ },
                0,
                0,
                0,
            );
            let e = io::Error::last_os_error();
            CloseHandle(mapping);
            if at.Value.is_null() {
                return Err(e);
            }
            at
        };
        Ok(Mapped { at, len, file })
    }

    /// The file at `path`, mapped for reading, opened so that nobody can
    /// delete or rename it while it is mapped. `None` if it is not there or
    /// is empty.
    pub(super) fn open(path: &Path) -> io::Result<Option<Mapped>> {
        use std::os::windows::fs::OpenOptionsExt;
        let file = match std::fs::OpenOptions::new()
            .read(true)
            .share_mode(SHARE_READ)
            .open(path)
        {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let len = usize::try_from(file.metadata()?.len()).map_err(io::Error::other)?;
        if len == 0 {
            return Ok(None);
        }
        Mapped::map(file, len, false).map(Some)
    }

    /// A new file of `len` bytes at `path` (which must not exist), mapped
    /// for writing.
    pub(super) fn create(path: &Path, len: usize) -> io::Result<Mapped> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(path)?;
        file.set_len(len as u64)?;
        Mapped::map(file, len, true)
    }

    pub(super) fn bytes(&self) -> &[u8] {
        // SAFETY: the view holds `len` readable bytes until dropped.
        unsafe { std::slice::from_raw_parts(self.at.Value.cast(), self.len) }
    }

    /// Only for a view made by [`Mapped::create`].
    pub(super) fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: a writable view of `len` bytes, ours alone.
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }

    /// Writes the view's pages and the file to the disk.
    fn flush(&self) -> io::Result<()> {
        use windows_sys::Win32::System::Memory::FlushViewOfFile;
        // SAFETY: our view.
        if unsafe { FlushViewOfFile(self.at.Value, 0) } == 0 {
            return Err(io::Error::last_os_error());
        }
        self.file.sync_all()
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: our view; the file closes after it.
        unsafe { windows_sys::Win32::System::Memory::UnmapViewOfFile(self.at) };
    }
}

/// The bytes a library is made from: the host reads them for as long as
/// the library lives, so they are kept beside it.
pub(super) enum Blob {
    /// No file (an empty library).
    None,
    /// The file read into memory (`VICTORY_LIBRARY_MAP=0`, tests, or a file
    /// that could not be mapped).
    Held(Vec<u8>),
    /// The file itself, mapped.
    Mapped(Mapped),
}

impl Blob {
    /// The file at `path`, mapped (`map`) or read; `None` when it is not
    /// there or is empty.
    pub(super) fn open(path: &Path, map: bool) -> io::Result<Option<Blob>> {
        if map {
            match Mapped::open(path) {
                Ok(Some(m)) => return Ok(Some(Blob::Mapped(m))),
                Ok(None) => return Ok(None),
                // Kept by another process with no sharing: not read either.
                Err(e) if e.raw_os_error() == Some(32) => return Err(e),
                Err(_) => {}
            }
        }
        match std::fs::read(path) {
            Ok(bytes) if bytes.is_empty() => Ok(None),
            Ok(bytes) => Ok(Some(Blob::Held(bytes))),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    pub(super) fn bytes(&self) -> &[u8] {
        match self {
            Blob::None => &[],
            Blob::Held(bytes) => bytes,
            Blob::Mapped(file) => file.bytes(),
        }
    }
}

/// A serialised library on its way to the disk: written into a mapping of
/// the temporary file, or into a buffer.
pub(super) enum Written {
    Mapped(Mapped),
    Buffer(Vec<u8>),
}

/// One library and what its saves need: stores since the last save, the
/// generation its file is at, and a lock stores share and a save takes
/// alone (the size the library asks for must still be its size when it is
/// written out).
pub(super) struct Shard<T> {
    pub(super) value: T,
    pub(super) added: AtomicU64,
    pub(super) generation: AtomicU64,
    pub(super) saving: RwLock<()>,
}

impl<T> Shard<T> {
    pub(super) fn new(value: T, generation: u64) -> Shard<T> {
        Shard {
            value,
            added: AtomicU64::new(0),
            generation: AtomicU64::new(generation),
            saving: RwLock::new(()),
        }
    }

    /// A pipeline was stored: the shard is saved next time.
    pub(super) fn note_store(&self) {
        self.added.fetch_add(1, Ordering::Relaxed);
    }
}

/// A shard save: the bytes, the generation written, and where its time
/// went.
#[derive(Debug, Clone, Copy)]
pub(super) struct Saved {
    pub bytes: usize,
    pub generation: u64,
    /// Serialising (stores into the shard wait meanwhile).
    pub serialise: Duration,
    /// Writing the bytes to the disk (flushing the mapping) and renaming.
    pub write: Duration,
    pub pruned: Pruned,
}

/// Saves shard `index` of `dir` if pipelines were stored since its last
/// save: `serialise` writes the library into the temporary file it is
/// given ([`Written`]), under the shard's lock; the file is then flushed
/// and published as the next generation, with stores going on. The shard
/// stays dirty unless the new generation is on the disk: a failed save is
/// tried again by the next one. Callers make saves of a shard one at a
/// time.
pub(super) fn save_dirty<T>(
    shard: &Shard<T>,
    dir: &Path,
    index: usize,
    serialise: impl FnOnce(&T, &Path) -> io::Result<Written>,
) -> io::Result<Option<Saved>> {
    let tmp = temp_path(dir, index);
    let started = Instant::now();
    let (written, added) = {
        let _alone = shard.saving.write().unwrap_or_else(|e| e.into_inner());
        let added = shard.added.load(Ordering::Relaxed);
        if added == 0 {
            return Ok(None);
        }
        match serialise(&shard.value, &tmp) {
            Ok(written) => (written, added),
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                return Err(e);
            }
        }
    };
    let serialised = started.elapsed();
    let result = finish(written, &tmp).and_then(|bytes| {
        Ok((
            bytes,
            publish(dir, index, &tmp, shard.generation.load(Ordering::Relaxed))?,
        ))
    });
    let (bytes, generation) = match result {
        Ok(done) => done,
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
    };
    let write = started.elapsed() - serialised;
    shard.generation.store(generation, Ordering::Relaxed);
    // Stores made while the file was written stay counted.
    shard.added.fetch_sub(added, Ordering::Relaxed);
    let pruned = prune(dir, index, generation);
    Ok(Some(Saved {
        bytes,
        generation,
        serialise: serialised,
        write,
        pruned,
    }))
}

/// Puts `written` on the disk as the file `tmp`; its bytes.
fn finish(written: Written, tmp: &Path) -> io::Result<usize> {
    match written {
        Written::Mapped(file) => {
            file.flush()?;
            Ok(file.len)
        }
        Written::Buffer(bytes) => {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(tmp)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
            Ok(bytes.len())
        }
    }
}

/// Writes `bytes` to a temporary file of its own beside `path`, then
/// renames it over `path`: a reader never sees a part, and two writers
/// never share a temporary file. Only for files read whole, never mapped.
pub(crate) fn write_atomically(path: &Path, bytes: &[u8]) -> io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let tmp = path.with_extension(format!(
        "{}.{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let result = std::fs::write(&tmp, bytes).and_then(|()| std::fs::rename(&tmp, path));
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

#[cfg(test)]
mod rejected_tests {
    /// A refused generation kept aside is not read as a generation (so it is
    /// neither opened nor pruned).
    #[test]
    fn a_kept_rejected_shard_is_no_generation() {
        for shard in [0, 7, 15] {
            assert_eq!(super::parse(&super::rejected_file(shard)), None);
            assert_eq!(
                super::parse(&super::generation_file(shard, 12)),
                Some((shard, 12))
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::ptr_arg)] // the shard's own type
    fn buffer(v: &Vec<u8>, _: &Path) -> io::Result<Written> {
        Ok(Written::Buffer(v.clone()))
    }

    fn newest_bytes(dir: &Path, shard: usize) -> Vec<u8> {
        newest(dir, shard, false).unwrap()[0].1.bytes().to_vec()
    }

    fn count(dir: &Path) -> usize {
        std::fs::read_dir(dir).unwrap().count()
    }

    #[test]
    fn names_map_to_every_shard_and_back() {
        for (index, hex) in "0123456789abcdef".chars().enumerate() {
            assert_eq!(shard_of(&format!("{hex}0123456789abcdef")), index);
            let file = generation_file(index, 42);
            assert_eq!(file, format!("host-pipelines-v1-{hex}.g42.bin"));
            assert_eq!(parse(&file), Some((index, 42)));
        }
        assert_eq!(parse("host-pipelines.bin"), None);
        assert_eq!(parse("host-pipelines-v1-3.1234.0.tmp"), None);
        assert_eq!(parse("host-pipelines-v1-10.g1.bin"), None);
    }

    /// Saved, then read back as the shard's newest generation; a clean
    /// shard is not written again.
    #[test]
    fn a_saved_shard_reads_back_and_a_clean_one_is_not_written() {
        let dir = tempfile::tempdir().unwrap();
        let shard = Shard::new(vec![1u8, 2, 3], 0);
        assert!(save_dirty(&shard, dir.path(), 5, buffer).unwrap().is_none());
        assert_eq!(count(dir.path()), 0);
        shard.note_store();
        let saved = save_dirty(&shard, dir.path(), 5, buffer).unwrap().unwrap();
        assert_eq!((saved.bytes, saved.generation), (3, 1));
        assert_eq!(newest_bytes(dir.path(), 5), [1, 2, 3]);
        assert!(
            save_dirty(&shard, dir.path(), 5, |_, _| -> io::Result<Written> {
                panic!("a clean shard serialised")
            })
            .unwrap()
            .is_none()
        );
        assert_eq!(shard.added.load(Ordering::Relaxed), 0);
    }

    /// Only shards with stores are written, each as its next generation,
    /// and the older generation goes once nothing has it open.
    #[test]
    fn only_dirty_shards_are_written_and_old_generations_go() {
        let dir = tempfile::tempdir().unwrap();
        let shards: Vec<Shard<Vec<u8>>> =
            (0..SHARDS).map(|i| Shard::new(vec![i as u8], 0)).collect();
        for s in &shards {
            s.note_store();
        }
        for (i, s) in shards.iter().enumerate() {
            save_dirty(s, dir.path(), i, buffer).unwrap().unwrap();
        }
        assert_eq!(count(dir.path()), SHARDS);
        let changed = Shard::new(vec![7u8, 7], 1);
        changed.note_store();
        shards[3].note_store();
        let saved: Vec<usize> = shards
            .iter()
            .enumerate()
            .filter_map(|(i, s)| save_dirty(s, dir.path(), i, buffer).unwrap().map(|_| i))
            .collect();
        assert_eq!(saved, [3]);
        let s = save_dirty(&changed, dir.path(), 9, buffer)
            .unwrap()
            .unwrap();
        assert_eq!(s.generation, 2);
        assert_eq!(
            s.pruned,
            Pruned {
                removed: 1,
                held: 0
            }
        );
        assert_eq!(generations(dir.path())[9], [2]);
        assert_eq!(newest_bytes(dir.path(), 9), [7, 7]);
        assert_eq!(count(dir.path()), SHARDS);
    }

    /// A failed serialisation or a failed write keeps the shard dirty and
    /// leaves no temporary file; the next save writes it.
    #[test]
    fn a_failed_save_keeps_the_shard_dirty() {
        let dir = tempfile::tempdir().unwrap();
        let shard = Shard::new(vec![9u8], 0);
        shard.note_store();
        let e = save_dirty(&shard, dir.path(), 8, |_, _| {
            Err(io::Error::other("serialise"))
        });
        assert!(e.is_err());
        assert_eq!(shard.added.load(Ordering::Relaxed), 1);
        // The write fails: the temporary file's name is taken by a folder.
        let e = save_dirty(&shard, dir.path(), 8, |v, tmp| {
            std::fs::create_dir(tmp)?;
            Ok(Written::Buffer(v.clone()))
        });
        assert!(e.is_err(), "{e:?}");
        assert_eq!(shard.added.load(Ordering::Relaxed), 1);
        assert!(generations(dir.path())[8].is_empty());
        for entry in std::fs::read_dir(dir.path()).unwrap().flatten() {
            std::fs::remove_dir(entry.path()).unwrap();
        }
        let saved = save_dirty(&shard, dir.path(), 8, buffer).unwrap().unwrap();
        assert_eq!(saved.generation, 1);
        assert_eq!(shard.added.load(Ordering::Relaxed), 0);
        assert_eq!(count(dir.path()), 1);
    }

    /// Stores counted after a save took its count (made while it wrote the
    /// file) stay counted for the next save.
    #[test]
    fn stores_during_a_save_stay_dirty() {
        let dir = tempfile::tempdir().unwrap();
        let shard = Shard::new(vec![1u8], 0);
        shard.note_store();
        shard.note_store();
        save_dirty(&shard, dir.path(), 0, |v, _| {
            shard.note_store();
            Ok(Written::Buffer(v.clone()))
        })
        .unwrap()
        .unwrap();
        assert_eq!(shard.added.load(Ordering::Relaxed), 1);
        assert!(save_dirty(&shard, dir.path(), 0, buffer).unwrap().is_some());
        assert_eq!(shard.added.load(Ordering::Relaxed), 0);
    }

    /// A generation mapped by a reader (here, ourselves) can be neither
    /// deleted nor renamed over: the prune keeps it, and a save publishes
    /// beside it. The mapping reads its own bytes throughout.
    #[test]
    fn a_mapped_generation_is_never_replaced_or_deleted() {
        let dir = tempfile::tempdir().unwrap();
        let shard = Shard::new(vec![1u8; 100_000], 0);
        shard.note_store();
        save_dirty(&shard, dir.path(), 2, buffer).unwrap();
        let path = dir.path().join(generation_file(2, 1));
        let mapped = Mapped::open(&path).unwrap().unwrap();
        // Another writer's file, renamed over it: refused.
        let other = dir.path().join("other");
        std::fs::write(&other, [2u8; 10]).unwrap();
        assert!(std::fs::rename(&other, &path).is_err());
        assert!(std::fs::remove_file(&path).is_err());
        let shard = Shard::new(vec![3u8; 50], 1);
        shard.note_store();
        let saved = save_dirty(&shard, dir.path(), 2, buffer).unwrap().unwrap();
        assert_eq!(saved.generation, 2);
        assert_eq!(
            saved.pruned,
            Pruned {
                removed: 0,
                held: 1
            }
        );
        assert!(mapped.bytes().iter().all(|&b| b == 1));
        assert_eq!(mapped.bytes().len(), 100_000);
        // Its reader gone, the next save's prune takes it.
        drop(mapped);
        shard.note_store();
        let saved = save_dirty(&shard, dir.path(), 2, buffer).unwrap().unwrap();
        assert_eq!(
            saved.pruned,
            Pruned {
                removed: 2,
                held: 0
            }
        );
        assert_eq!(generations(dir.path())[2], [3]);
        // The writer that fails to publish (its rename refused) removes
        // its temporary file: only `other` and the shard remain.
        assert_eq!(count(dir.path()), 2);
    }

    /// Two processes that save the same shard at once publish two
    /// generations; neither replaces the other's file.
    #[test]
    fn a_taken_generation_number_moves_to_the_next() {
        let dir = tempfile::tempdir().unwrap();
        let a = temp_path(dir.path(), 4);
        let b = temp_path(dir.path(), 4);
        std::fs::write(&a, b"a").unwrap();
        std::fs::write(&b, b"b").unwrap();
        // Both believed generation 0 was the newest.
        assert_eq!(publish(dir.path(), 4, &a, 0).unwrap(), 1);
        let path = dir.path().join(generation_file(4, 1));
        let _hold = Mapped::open(&path).unwrap();
        assert!(matches!(
            rename_new(&b, &path),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists
        ));
        assert_eq!(publish(dir.path(), 4, &b, 0).unwrap(), 2);
        assert_eq!(
            std::fs::read(dir.path().join(generation_file(4, 2))).unwrap(),
            b"b"
        );
    }

    /// Written through a mapping: the file holds what was written.
    #[test]
    fn a_shard_written_through_a_mapping() {
        let dir = tempfile::tempdir().unwrap();
        let shard = Shard::new((), 0);
        shard.note_store();
        let saved = save_dirty(&shard, dir.path(), 1, |_, tmp| {
            let mut file = Mapped::create(tmp, 300_000)?;
            for (i, b) in file.bytes_mut().iter_mut().enumerate() {
                *b = (i * 7) as u8;
            }
            Ok(Written::Mapped(file))
        })
        .unwrap()
        .unwrap();
        assert_eq!(saved.bytes, 300_000);
        let read = newest(dir.path(), 1, true).unwrap();
        assert!(matches!(read[0].1, Blob::Mapped(_)));
        assert!(
            read[0]
                .1
                .bytes()
                .iter()
                .enumerate()
                .all(|(i, &b)| b == (i * 7) as u8)
        );
    }

    #[test]
    fn files_lists_shards_and_the_old_library() {
        let dir = tempfile::tempdir().unwrap();
        assert!(files(dir.path()).is_empty());
        std::fs::write(dir.path().join(LEGACY_FILE), b"x").unwrap();
        std::fs::write(dir.path().join(generation_file(15, 3)), b"x").unwrap();
        std::fs::write(dir.path().join("early-pipelines.txt"), b"x").unwrap();
        let names: Vec<String> = files(dir.path())
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["host-pipelines-v1-f.g3.bin", "host-pipelines.bin"]);
    }

    /// A rotation keeps each shard's newest generation in `previous/` (and
    /// only that), drops the old generations and the index, and the next
    /// rotation replaces what the one before kept.
    #[test]
    fn rotations_keep_one_set_of_shards_aside() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        let put = |at: &Path, shard: usize, g: u64, len: usize| {
            std::fs::write(at.join(generation_file(shard, g)), vec![7u8; len]).unwrap();
        };
        put(d, 0, 1, 10);
        put(d, 0, 2, 20);
        put(d, 5, 9, 30);
        std::fs::write(d.join("library-names.txt"), "driver x\n").unwrap();
        assert_eq!(held_bytes(d), 50);

        let r = rotate(d, "library-names.txt").unwrap();
        assert_eq!(
            r,
            Rotated {
                moved: 2,
                bytes: 50,
                dropped: 0
            }
        );
        let previous = d.join(PREVIOUS_DIR);
        assert_eq!(generations(d), <[Vec<u64>; SHARDS]>::default());
        assert_eq!(generations(&previous)[0], [2]);
        assert_eq!(generations(&previous)[5], [9]);
        assert!(!d.join("library-names.txt").exists());
        assert_eq!(held_bytes(d), 0);
        // `victory warm` checks these too before it rotates.
        assert_eq!(files(d).len(), 2);

        put(d, 0, 3, 5);
        let r = rotate(d, "library-names.txt").unwrap();
        assert_eq!(
            r,
            Rotated {
                moved: 1,
                bytes: 5,
                dropped: 2
            }
        );
        assert_eq!(generations(&previous)[0], [3]);
        assert!(generations(&previous)[5].is_empty());
    }
}
