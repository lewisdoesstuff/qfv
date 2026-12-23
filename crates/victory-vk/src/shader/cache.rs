//! The translation cache: DXIL → SPIR-V results on disk (made by
//! victory-shader's direct emitter since the dxil-spirv route went), keyed so a stale
//! entry can never be used, plus the driver's `VkPipelineCache` blob.
//!
//! Key = blake3 over every input, each length-prefixed so no two inputs can
//! run together: the DXIL, the stage, [`super::layout::RootLayout::key_bytes`],
//! [`super::layout::Target::key_bytes`] and the converter revision (which
//! names the emitter options' version too). Use `key_bytes`, never
//! hand-picked fields: a field added later must change the key. The
//! driver's own shader cache is keyed on the device's extension/feature
//! set (M0), which [`crate::device::WANTED`] keeps fixed.
//!
//! Disk layout and format are WP-07's choice (one file per entry or a pack;
//! SQLite only if it earns its weight), with these rules (the tests check
//! them): every entry and the blob carry a checksum, and a torn, cut,
//! empty or altered one is a miss, never an error; writes are atomic (a
//! temporary file, then a rename); many threads may `put` and `get` at
//! once. Lives under the existing cache dir victory-gpu uses (passed in,
//! not looked up).
//!
//! Package: WP-07 (CPU only, t3-OK).

use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use super::layout::{RootLayout, Spirv, Stage, Target};
use crate::error::{Error, Result};

const KEY_DOMAIN: &[u8] = b"victory-vk shader cache key/1";
const ENTRY_MAGIC: &[u8] = b"VKSPV\0\0\x01";
const BLOB_MAGIC: &[u8] = b"VKPCB\0\0\x01";
const BLOB_NAME: &str = "pipeline.blob";
/// Windows refuses a rename over a file another thread has open for a
/// moment, so a failed rename is retried with a short back-off.
const RENAME_TRIES: u32 = 400;
const SUM_LEN: usize = 32;

/// A cache key (32 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key(pub [u8; 32]);

impl Key {
    pub fn new(
        dxil: &[u8],
        stage: Stage,
        root: &RootLayout,
        target: &Target,
        converter_rev: &str,
    ) -> Key {
        Key::of_program(&KeyProgram::new(dxil), stage, root, target, converter_rev)
    }

    /// [`Key::new`] of the program `program` was made of.
    pub fn of_program(
        program: &KeyProgram,
        stage: Stage,
        root: &RootLayout,
        target: &Target,
        converter_rev: &str,
    ) -> Key {
        let stage_tag = match stage {
            Stage::Vertex => "vertex",
            Stage::Pixel => "pixel",
            Stage::Compute => "compute",
            Stage::Geometry => "geometry",
            Stage::Mesh => "mesh",
            Stage::Amplification => "amplification",
        };
        let root_bytes = root.key_bytes();
        let target_bytes = target.key_bytes();
        let parts: [&[u8]; 4] = [
            stage_tag.as_bytes(),
            root_bytes.as_slice(),
            target_bytes.as_slice(),
            converter_rev.as_bytes(),
        ];
        let mut h = program.0.clone();
        for part in parts {
            h.update(&(part.len() as u64).to_le_bytes());
            h.update(part);
        }
        Key(*h.finalize().as_bytes())
    }
}

/// The part of a [`Key`] that is the program: the hash's state after the
/// domain and the program's bytes. A holder that makes keys for one program
/// again and again (a stage per root layout) keeps this instead of the
/// bytes; [`Key::of_program`] finishes it to the key [`Key::new`] gives for
/// the same bytes.
#[derive(Clone)]
pub struct KeyProgram(blake3::Hasher);

impl KeyProgram {
    pub fn new(dxil: &[u8]) -> KeyProgram {
        let mut h = blake3::Hasher::new();
        for part in [KEY_DOMAIN, dxil] {
            h.update(&(part.len() as u64).to_le_bytes());
            h.update(part);
        }
        KeyProgram(h)
    }
}

pub struct Cache {
    dir: PathBuf,
    /// Serialises this process's renames; readers never take it.
    rename_lock: Mutex<()>,
    seq: AtomicU64,
}

impl Cache {
    /// Opens (or makes) the cache in `dir`.
    pub fn open(dir: &Path) -> Result<Cache> {
        fs::create_dir_all(dir).map_err(io_err)?;
        Ok(Cache {
            dir: dir.to_path_buf(),
            rename_lock: Mutex::new(()),
            seq: AtomicU64::new(0),
        })
    }

    pub fn get(&self, key: &Key) -> Option<Spirv> {
        let bytes = fs::read(self.dir.join(entry_name(key))).ok()?;
        decode_entry(key, &bytes)
    }

    /// Whether `key` has an entry file (not read or checked: a torn one is
    /// still a miss to [`Cache::get`]).
    pub fn has(&self, key: &Key) -> bool {
        self.dir.join(entry_name(key)).is_file()
    }

    /// Stores `spirv` (atomically: a crash never leaves a torn entry).
    pub fn put(&self, key: &Key, spirv: &Spirv) -> Result<()> {
        self.write_atomic(&entry_name(key), &encode_entry(key, spirv))
    }

    /// The driver pipeline-cache blob saved last run, if any.
    pub fn pipeline_blob(&self) -> Option<Vec<u8>> {
        let bytes = fs::read(self.dir.join(BLOB_NAME)).ok()?;
        decode_blob_owned(bytes)
    }

    /// Removes the blob, if there is one.
    pub fn drop_pipeline_blob(&self) {
        let _ = fs::remove_file(self.dir.join(BLOB_NAME));
    }

    pub fn save_pipeline_blob(&self, blob: &[u8]) -> Result<()> {
        // Wave 46: stream header + blob + blake3 checksum directly to the temp file
        // without allocating a second 2+ GiB copy of `blob` in RAM.
        let n = self.seq.fetch_add(1, Ordering::Relaxed);
        let tmp = self
            .dir
            .join(format!("{BLOB_NAME}.{}-{n}.tmp", std::process::id()));
        let write_res = (|| -> std::io::Result<()> {
            let len_bytes = (blob.len() as u64).to_le_bytes();
            let mut hasher = blake3::Hasher::new();
            hasher.update(BLOB_MAGIC);
            hasher.update(&len_bytes);
            hasher.update(blob);
            let sum = hasher.finalize();
            let mut f = fs::File::create(&tmp)?;
            f.write_all(BLOB_MAGIC)?;
            f.write_all(&len_bytes)?;
            f.write_all(blob)?;
            f.write_all(sum.as_bytes())?;
            f.sync_all()
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp);
            return Err(io_err(e));
        }
        let dst = self.dir.join(BLOB_NAME);
        let _guard = self.rename_lock.lock().unwrap_or_else(|p| p.into_inner());
        let mut attempt = 0u32;
        loop {
            match fs::rename(&tmp, &dst) {
                Ok(()) => return Ok(()),
                Err(e) if attempt + 1 >= RENAME_TRIES => {
                    let _ = fs::remove_file(&tmp);
                    return Err(io_err(e));
                }
                Err(_) => {
                    attempt += 1;
                    std::thread::sleep(Duration::from_millis(u64::from(attempt.min(10))));
                }
            }
        }
    }

    /// Writes `bytes` to a unique temporary file, then renames it over `name`.
    fn write_atomic(&self, name: &str, bytes: &[u8]) -> Result<()> {
        let n = self.seq.fetch_add(1, Ordering::Relaxed);
        let tmp = self
            .dir
            .join(format!("{name}.{}-{n}.tmp", std::process::id()));
        if let Err(e) = write_file(&tmp, bytes) {
            let _ = fs::remove_file(&tmp);
            return Err(io_err(e));
        }
        let dst = self.dir.join(name);
        let _guard = self.rename_lock.lock().unwrap_or_else(|p| p.into_inner());
        let mut attempt = 0u32;
        loop {
            match fs::rename(&tmp, &dst) {
                Ok(()) => return Ok(()),
                Err(e) if attempt + 1 >= RENAME_TRIES => {
                    let _ = fs::remove_file(&tmp);
                    return Err(io_err(e));
                }
                Err(_) => {
                    attempt += 1;
                    std::thread::sleep(Duration::from_millis(u64::from(attempt.min(10))));
                }
            }
        }
    }
}

fn io_err(e: std::io::Error) -> Error {
    Error::Other(format!("shader cache: {e}"))
}

fn write_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut f = fs::File::create(path)?;
    f.write_all(bytes)?;
    f.sync_all()
}

fn entry_name(key: &Key) -> String {
    let mut hex = String::with_capacity(64 + 4);
    for b in key.0 {
        let _ = write!(hex, "{b:02x}");
    }
    hex.push_str(".spv");
    hex
}

/// Appends the checksum over everything before it.
fn seal(mut body: Vec<u8>) -> Vec<u8> {
    let sum = blake3::hash(&body);
    body.extend_from_slice(sum.as_bytes());
    body
}

/// The bytes before the checksum, if the checksum matches.
fn verify(bytes: &[u8]) -> Option<&[u8]> {
    if bytes.len() < SUM_LEN {
        return None;
    }
    let (body, sum) = bytes.split_at(bytes.len() - SUM_LEN);
    (blake3::hash(body).as_bytes().as_slice() == sum).then_some(body)
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.0.len() < n {
            return None;
        }
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Some(head)
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
}

fn encode_entry(key: &Key, s: &Spirv) -> Vec<u8> {
    let mut out = Vec::with_capacity(ENTRY_MAGIC.len() + 32 + 12 + 4 * s.words.len() + SUM_LEN);
    out.extend_from_slice(ENTRY_MAGIC);
    out.extend_from_slice(&key.0);
    out.extend_from_slice(&s.wave_size.to_le_bytes());
    out.extend_from_slice(&(s.words.len() as u64).to_le_bytes());
    for w in &s.words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    seal(out)
}

fn decode_entry(key: &Key, bytes: &[u8]) -> Option<Spirv> {
    let mut r = Reader(verify(bytes)?);
    if r.take(ENTRY_MAGIC.len())? != ENTRY_MAGIC {
        return None;
    }
    if r.take(32)? != key.0.as_slice() {
        return None;
    }
    let wave_size = r.u32()?;
    let n = usize::try_from(r.u64()?).ok()?;
    let raw = r.take(n.checked_mul(4)?)?;
    if !r.0.is_empty() {
        return None;
    }
    let words = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Some(Spirv { words, wave_size })
}

fn decode_blob_owned(mut bytes: Vec<u8>) -> Option<Vec<u8>> {
    let body = verify(&bytes)?;
    let hdr = BLOB_MAGIC.len() + 8;
    if body.len() < hdr || &body[..BLOB_MAGIC.len()] != BLOB_MAGIC {
        return None;
    }
    let n = usize::try_from(u64::from_le_bytes(
        body[BLOB_MAGIC.len()..hdr].try_into().ok()?,
    ))
    .ok()?;
    if body.len() != hdr + n {
        return None;
    }
    // Wave 46: strip header/trailer in-place instead of allocating a second 2+ GiB Vec.
    bytes.copy_within(hdr..hdr + n, 0);
    bytes.truncate(n);
    Some(bytes)
}

#[cfg(test)]
#[allow(dead_code)]
fn encode_blob(blob: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(BLOB_MAGIC.len() + 8 + blob.len() + SUM_LEN);
    out.extend_from_slice(BLOB_MAGIC);
    out.extend_from_slice(&(blob.len() as u64).to_le_bytes());
    out.extend_from_slice(blob);
    seal(out)
}

#[cfg(test)]
#[allow(dead_code)]
fn decode_blob(bytes: &[u8]) -> Option<Vec<u8>> {
    decode_blob_owned(bytes.to_vec())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use super::*;
    use crate::shader::layout::RootViewKind;

    /// A fresh directory per test (removed at the end).
    fn dir(name: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("victory-vk-cache-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    /// Every file under `d` (any layout the cache chose).
    fn files(d: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let mut todo = vec![d.to_path_buf()];
        while let Some(p) = todo.pop() {
            for e in std::fs::read_dir(&p).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    todo.push(p);
                } else {
                    out.push(p);
                }
            }
        }
        out
    }

    fn spirv(n: u32) -> Spirv {
        Spirv {
            words: (0..64 + n)
                .map(|i| 0x0723_0203 ^ i.wrapping_mul(n + 1))
                .collect(),
            wave_size: if n % 2 == 0 { 32 } else { 64 },
        }
    }

    fn root() -> RootLayout {
        RootLayout {
            user_data_words: 4,
            root_views: vec![(0, RootViewKind::Cbv)],
            ..Default::default()
        }
    }

    #[test]
    fn vk_cpu_keys_change_with_every_input() {
        let root = root();
        let t = Target::default();
        let k = Key::new(b"dxil", Stage::Compute, &root, &t, "b540c8a2");
        assert_eq!(k, Key::new(b"dxil", Stage::Compute, &root, &t, "b540c8a2"));
        // The key is the one hash over the six length-prefixed parts it has
        // always been (entries on disk stay hits), also when it is finished
        // from a kept program part.
        let (root_bytes, target_bytes) = (root.key_bytes(), t.key_bytes());
        let parts: [&[u8]; 6] = [
            KEY_DOMAIN,
            b"dxil",
            b"compute",
            root_bytes.as_slice(),
            target_bytes.as_slice(),
            b"b540c8a2",
        ];
        let mut h = blake3::Hasher::new();
        for part in parts {
            h.update(&(part.len() as u64).to_le_bytes());
            h.update(part);
        }
        assert_eq!(k.0, *h.finalize().as_bytes());
        let program = KeyProgram::new(b"dxil");
        assert_eq!(
            k,
            Key::of_program(&program, Stage::Compute, &root, &t, "b540c8a2")
        );
        assert_ne!(
            k,
            Key::of_program(&program, Stage::Pixel, &root, &t, "b540c8a2")
        );
        assert_ne!(k, Key::new(b"dxil2", Stage::Compute, &root, &t, "b540c8a2"));
        assert_ne!(k, Key::new(b"dxil", Stage::Pixel, &root, &t, "b540c8a2"));
        assert_ne!(k, Key::new(b"dxil", Stage::Compute, &root, &t, "other"));
        let mut t2 = t;
        t2.subgroup_max = 64;
        assert_ne!(k, Key::new(b"dxil", Stage::Compute, &root, &t2, "b540c8a2"));
        let mut t3 = t;
        t3.f16_denorm_preserve = !t3.f16_denorm_preserve;
        assert_ne!(k, Key::new(b"dxil", Stage::Compute, &root, &t3, "b540c8a2"));
        // Every root-layout field counts, through RootLayout::key_bytes.
        let changed = [
            RootLayout {
                user_data_words: 5,
                ..root.clone()
            },
            RootLayout {
                push_base: 64,
                ..root.clone()
            },
            RootLayout {
                root_views: vec![(0, RootViewKind::Srv)],
                ..root.clone()
            },
            RootLayout {
                root_views: vec![(1, RootViewKind::Cbv)],
                ..root.clone()
            },
            RootLayout {
                static_samplers: vec![(0, 7)],
                ..root.clone()
            },
            RootLayout {
                static_samplers: vec![(0, 8)],
                ..root.clone()
            },
        ];
        for r in &changed {
            assert_ne!(
                k,
                Key::new(b"dxil", Stage::Compute, r, &t, "b540c8a2"),
                "{r:?}"
            );
        }
        // No ambiguity from joining the inputs: moving bytes between the
        // DXIL and the revision string gives another key.
        assert_ne!(
            Key::new(b"ab", Stage::Compute, &root, &t, "c"),
            Key::new(b"a", Stage::Compute, &root, &t, "bc")
        );
    }

    #[test]
    fn vk_cpu_put_then_get_round_trips_and_survives_reopen() {
        let d = dir("round");
        let (a, b) = (Key([7; 32]), Key([8; 32]));
        let c = Cache::open(&d).unwrap();
        assert!(c.get(&a).is_none());
        c.put(&a, &spirv(1)).unwrap();
        c.put(&b, &spirv(2)).unwrap();
        // A second put of the same key replaces the entry.
        c.put(&b, &spirv(4)).unwrap();
        drop(c);
        let c = Cache::open(&d).unwrap();
        let (ga, gb) = (c.get(&a).unwrap(), c.get(&b).unwrap());
        assert_eq!(
            (ga.words, ga.wave_size),
            (spirv(1).words, spirv(1).wave_size)
        );
        assert_eq!(
            (gb.words, gb.wave_size),
            (spirv(4).words, spirv(4).wave_size)
        );
        assert!(c.get(&Key([9; 32])).is_none());
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn vk_cpu_a_damaged_entry_is_a_miss_never_an_error() {
        let d = dir("damaged");
        let k = Key([3; 32]);
        Cache::open(&d).unwrap().put(&k, &spirv(3)).unwrap();
        let before = files(&d);
        assert!(!before.is_empty());
        // Torn: every file cut to half its length.
        for f in &before {
            let bytes = std::fs::read(f).unwrap();
            std::fs::write(f, &bytes[..bytes.len() / 2]).unwrap();
        }
        assert!(Cache::open(&d).unwrap().get(&k).is_none());
        // Same length, other bytes: every file's middle byte flipped.
        Cache::open(&d).unwrap().put(&k, &spirv(3)).unwrap();
        for f in files(&d) {
            let mut bytes = std::fs::read(&f).unwrap();
            if !bytes.is_empty() {
                let i = bytes.len() / 2;
                bytes[i] ^= 0x5a;
                std::fs::write(&f, &bytes).unwrap();
            }
        }
        let c = Cache::open(&d).unwrap();
        assert!(c.get(&k).is_none());
        // And the cache still works after it.
        c.put(&k, &spirv(5)).unwrap();
        assert_eq!(c.get(&k).unwrap().words, spirv(5).words);
        // A leftover temporary file (a crash mid-write) is not an entry and
        // doesn't stop the cache opening.
        std::fs::write(d.join("leftover.tmp"), b"partial").unwrap();
        let c = Cache::open(&d).unwrap();
        assert_eq!(c.get(&k).unwrap().words, spirv(5).words);
        // An empty file where the cache keeps things is a miss too.
        for f in files(&d) {
            std::fs::write(&f, b"").unwrap();
        }
        assert!(Cache::open(&d).unwrap().get(&k).is_none());
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn vk_cpu_many_threads_put_and_get_at_once() {
        let d = dir("threads");
        let c = Arc::new(Cache::open(&d).unwrap());
        let threads: Vec<_> = (0..8u8)
            .map(|t| {
                let c = Arc::clone(&c);
                std::thread::spawn(move || {
                    for i in 0..50u8 {
                        // Own keys, plus one key every thread writes.
                        let own = Key([
                            t, i, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
                            19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
                        ]);
                        c.put(&own, &spirv(u32::from(t) * 100 + u32::from(i)))
                            .unwrap();
                        let got = c.get(&own).unwrap();
                        assert_eq!(got.words, spirv(u32::from(t) * 100 + u32::from(i)).words);
                        c.put(&Key([0xEE; 32]), &spirv(9)).unwrap();
                        if let Some(s) = c.get(&Key([0xEE; 32])) {
                            assert_eq!(s.words, spirv(9).words, "a torn shared entry");
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        drop(c);
        let c = Cache::open(&d).unwrap();
        assert_eq!(c.get(&Key([0xEE; 32])).unwrap().words, spirv(9).words);
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn vk_cpu_pipeline_blob_round_trips_and_a_damaged_one_is_none() {
        let d = dir("blob");
        let c = Cache::open(&d).unwrap();
        assert!(c.pipeline_blob().is_none());
        let blob: Vec<u8> = (0..100_000u32).map(|i| (i * 7) as u8).collect();
        c.save_pipeline_blob(&blob).unwrap();
        c.save_pipeline_blob(&blob).unwrap();
        drop(c);
        let c = Cache::open(&d).unwrap();
        assert_eq!(c.pipeline_blob().unwrap(), blob);
        c.drop_pipeline_blob();
        assert!(c.pipeline_blob().is_none());
        c.drop_pipeline_blob();
        c.save_pipeline_blob(&blob).unwrap();
        // A torn blob is none (a cut blob must never reach the driver).
        let blob_files: Vec<_> = files(&d)
            .into_iter()
            .filter(|f| std::fs::metadata(f).unwrap().len() >= 100_000)
            .collect();
        assert_eq!(blob_files.len(), 1, "one file holds the blob");
        let bytes = std::fs::read(&blob_files[0]).unwrap();
        std::fs::write(&blob_files[0], &bytes[..bytes.len() - 1000]).unwrap();
        assert!(Cache::open(&d).unwrap().pipeline_blob().is_none());
        let _ = std::fs::remove_dir_all(&d);
        // Entries and the blob don't clobber each other.
        let c = Cache::open(&d).unwrap();
        c.save_pipeline_blob(&blob).unwrap();
        c.put(&Key([1; 32]), &spirv(1)).unwrap();
        c.save_pipeline_blob(&blob[..5000]).unwrap();
        drop(c);
        let c = Cache::open(&d).unwrap();
        assert_eq!(c.pipeline_blob().unwrap(), &blob[..5000]);
        assert_eq!(c.get(&Key([1; 32])).unwrap().words, spirv(1).words);
        let _ = std::fs::remove_dir_all(d);
    }
}
