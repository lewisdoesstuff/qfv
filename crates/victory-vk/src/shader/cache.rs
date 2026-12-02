//! The translation cache: DXIL → SPIR-V results on disk, keyed so a stale
//! entry can never be used, plus the driver's `VkPipelineCache` blob.
//!
//! Key = blake3(DXIL) + dxil-spirv revision + [`super::dxil::Target`] +
//! [`super::dxil::RootLayout`] + the converter options' version. The
//! driver's own shader cache is keyed on the device's extension/feature
//! set (M0), which [`crate::device::WANTED`] keeps fixed.
//!
//! Disk layout and format are WP-07's choice (one file per entry or a pack;
//! SQLite only if it earns its weight). Lives under the existing cache dir
//! victory-gpu uses (passed in, not looked up).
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
    use super::*;
    use crate::shader::dxil::RootViewKind;

    #[test]
    #[ignore = "WP-07: not built yet"]
    fn vk_cpu_keys_change_with_every_input() {
        let root = RootLayout {
            user_data_words: 4,
            root_views: vec![(0, RootViewKind::Cbv)],
            ..Default::default()
        };
        let t = Target::default();
        let k = Key::new(b"dxil", Stage::Compute, &root, &t, "b540c8a2");
        assert_ne!(k, Key::new(b"dxil2", Stage::Compute, &root, &t, "b540c8a2"));
        assert_ne!(k, Key::new(b"dxil", Stage::Pixel, &root, &t, "b540c8a2"));
        assert_ne!(k, Key::new(b"dxil", Stage::Compute, &root, &t, "other"));
        let mut t2 = t.clone();
        t2.subgroup_max = 64;
        assert_ne!(k, Key::new(b"dxil", Stage::Compute, &root, &t2, "b540c8a2"));
    }

    #[test]
    #[ignore = "WP-07: not built yet"]
    fn vk_cpu_put_then_get_round_trips_and_survives_reopen() {
        let dir = std::env::temp_dir().join(format!("victory-vk-cache-{}", std::process::id()));
        let k = Key([7; 32]);
        let s = Spirv {
            words: vec![0x0723_0203, 1, 2, 3],
            wave_size: 32,
        };
        Cache::open(&dir).unwrap().put(&k, &s).unwrap();
        let got = Cache::open(&dir).unwrap().get(&k).unwrap();
        assert_eq!((got.words, got.wave_size), (s.words, s.wave_size));
        let _ = std::fs::remove_dir_all(dir);
    }
}
