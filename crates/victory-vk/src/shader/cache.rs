//! The translation cache: DXIL → SPIR-V results on disk, keyed so a stale
//! entry can never be used, plus the driver's `VkPipelineCache` blob.
//!
//! Key = blake3 over every input, each length-prefixed so no two inputs can
//! run together: the DXIL, the stage, [`super::dxil::RootLayout::key_bytes`],
//! [`super::dxil::Target::key_bytes`] and the converter revision (which
//! names the converter options' version too). Use `key_bytes`, never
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

use std::path::Path;

use super::dxil::{RootLayout, Spirv, Stage, Target};
use crate::error::Result;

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
        todo!("WP-07")
    }
}

pub struct Cache {
    // (implementation: WP-07)
}

impl Cache {
    /// Opens (or makes) the cache in `dir`.
    pub fn open(dir: &Path) -> Result<Cache> {
        todo!("WP-07")
    }

    pub fn get(&self, key: &Key) -> Option<Spirv> {
        todo!("WP-07")
    }

    /// Stores `spirv` (atomically: a crash never leaves a torn entry).
    pub fn put(&self, key: &Key, spirv: &Spirv) -> Result<()> {
        todo!("WP-07")
    }

    /// The driver pipeline-cache blob saved last run, if any.
    pub fn pipeline_blob(&self) -> Option<Vec<u8>> {
        todo!("WP-07")
    }

    pub fn save_pipeline_blob(&self, blob: &[u8]) -> Result<()> {
        todo!("WP-07")
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use super::*;
    use crate::shader::dxil::RootViewKind;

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
    #[ignore = "WP-07: not built yet"]
    fn vk_cpu_keys_change_with_every_input() {
        let root = root();
        let t = Target::default();
        let k = Key::new(b"dxil", Stage::Compute, &root, &t, "b540c8a2");
        assert_eq!(k, Key::new(b"dxil", Stage::Compute, &root, &t, "b540c8a2"));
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
    #[ignore = "WP-07: not built yet"]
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
    #[ignore = "WP-07: not built yet"]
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
    #[ignore = "WP-07: not built yet"]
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
    #[ignore = "WP-07: not built yet"]
    fn vk_cpu_pipeline_blob_round_trips_and_a_damaged_one_is_none() {
        let d = dir("blob");
        let c = Cache::open(&d).unwrap();
        assert!(c.pipeline_blob().is_none());
        let blob: Vec<u8> = (0..100_000u32).map(|i| (i * 7) as u8).collect();
        c.save_pipeline_blob(&blob).unwrap();
        c.save_pipeline_blob(&blob).unwrap();
        drop(c);
        assert_eq!(Cache::open(&d).unwrap().pipeline_blob().unwrap(), blob);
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
