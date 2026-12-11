//! The pipeline lists "Warm Shaders" can compile, and the cache's state.
//!
//! A list names pipelines by the hashes of their shaders and the title's
//! pipeline state; it holds no shader code. `victory warm --vk --list`
//! takes any shader it names that the cache lacks from the user's own
//! `shaders.rpf`.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::config::{Preset, Settings};

/// The recommended area preset, in `presets/shaders/` beside the launcher.
pub const INTRO_CANAL: &str = "intro-canal-vk.txt.gz";
/// The runs' own record, in `<cache>/pipelines/vk/`.
pub const RECORD_FILE: &str = "vk-warm.txt";
/// Pipelines in the whole game, about (for the note beside the count).
pub const FULL_GAME: usize = 90_000;

/// Where the presets shipped with the launcher are.
pub fn presets_dir(launcher_dir: &Path) -> PathBuf {
    launcher_dir.join("presets").join("shaders")
}

/// The list file the chosen preset is, if it can be named.
pub fn list_path(s: &Settings, launcher_dir: &Path, cache: Option<&Path>) -> Option<PathBuf> {
    match s.preset {
        Preset::IntroCanal => {
            let dir = presets_dir(launcher_dir);
            // The packed preset, or the same list unpacked.
            let packed = dir.join(INTRO_CANAL);
            let plain = dir.join(INTRO_CANAL.trim_end_matches(".gz"));
            Some(if !packed.is_file() && plain.is_file() {
                plain
            } else {
                packed
            })
        }
        Preset::Recorded => Some(cache?.join("pipelines").join("vk").join(RECORD_FILE)),
        Preset::Custom => {
            let p = s.custom_list.trim();
            (!p.is_empty()).then(|| PathBuf::from(p))
        }
    }
}

/// Unpacks one gzip member.
pub fn gunzip(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let tail = bytes
        .len()
        .checked_sub(4)
        .and_then(|at| bytes.get(at..))
        .ok_or("gzip: too short")?;
    let size = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]) as usize;
    if size > 512 << 20 {
        return Err("gzip: unpacks past 512 MB".into());
    }
    let mut out = vec![0u8; size + 1];
    let (got, code) =
        zlib_rs::decompress_slice(&mut out, bytes, zlib_rs::InflateConfig { window_bits: 31 });
    if code != zlib_rs::ReturnCode::Ok || got.len() != size {
        return Err(format!("gzip: corrupt ({code:?})"));
    }
    out.truncate(size);
    Ok(out)
}

/// How many pipelines a list holds (its records), reading `.gz` too.
pub fn count_records(path: &Path) -> Result<usize, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let bytes = if bytes.starts_with(&[0x1f, 0x8b]) {
        gunzip(&bytes)?
    } else {
        bytes
    };
    Ok(bytes
        .split(|&b| b == b'\n')
        .filter(|l| l.first().is_some_and(|&c| c == b'c' || c == b'g') && l.get(1) == Some(&b'\t'))
        .count())
}

/// A list's count, kept until the file changes (the window asks each frame).
#[derive(Default)]
pub struct Counter {
    key: Option<(PathBuf, Option<SystemTime>, u64)>,
    value: Option<Result<usize, String>>,
}

impl Counter {
    pub fn get(&mut self, path: &Path) -> Result<usize, String> {
        let meta = std::fs::metadata(path).ok();
        let key = (
            path.to_path_buf(),
            meta.as_ref().and_then(|m| m.modified().ok()),
            meta.as_ref().map_or(0, |m| m.len()),
        );
        if self.key.as_ref() != Some(&key) || self.value.is_none() {
            self.value = Some(if meta.is_some() {
                count_records(path)
            } else {
                Err("not found".into())
            });
            self.key = Some(key);
        }
        self.value.clone().unwrap_or_else(|| Err("?".into()))
    }
}

/// The driver's pipeline blob a warm writes and a run loads.
pub fn blob_path(cache: &Path) -> PathBuf {
    cache.join("pipelines").join("vk").join("pipeline.blob")
}

/// `pipeline.blob`'s size and age, or that there is none yet.
pub fn cache_status(cache: Option<&Path>, now: SystemTime) -> String {
    let Some(cache) = cache else {
        return "Cache folder unknown".into();
    };
    match std::fs::metadata(blob_path(cache)) {
        Ok(m) => {
            let age = m
                .modified()
                .ok()
                .and_then(|t| now.duration_since(t).ok())
                .map(|d| ago(d.as_secs()))
                .unwrap_or_else(|| "at an unknown time".into());
            format!("Warmed: pipeline.blob {}, saved {age}", size(m.len()))
        }
        Err(_) => "Not warmed yet".into(),
    }
}

pub fn size(bytes: u64) -> String {
    match bytes {
        0..1024 => format!("{bytes} B"),
        1024..1_048_576 => format!("{:.0} KB", bytes as f64 / 1024.0),
        1_048_576..1_073_741_824 => format!("{:.0} MB", bytes as f64 / 1_048_576.0),
        _ => format!("{:.2} GB", bytes as f64 / 1_073_741_824.0),
    }
}

fn ago(s: u64) -> String {
    match s {
        0..60 => "just now".into(),
        60..3600 => format!("{} min ago", s / 60),
        3600..86_400 => format!("{} h ago", s / 3600),
        _ => format!("{} days ago", s / 86_400),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// A small list as one gzip member, built by hand: a stored
    /// (uncompressed) deflate block is valid gzip, and needs no compressor.
    fn packed_list() -> Vec<u8> {
        let text = b"c\tcompute:0123456789abcdef\ng\tx\n\nnoise\n";
        let mut out = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff];
        out.push(1); // final stored block
        let n = text.len() as u16;
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&(!n).to_le_bytes());
        out.extend_from_slice(text);
        out.extend_from_slice(&crc32(text).to_le_bytes());
        out.extend_from_slice(&(text.len() as u32).to_le_bytes());
        out
    }

    fn crc32(data: &[u8]) -> u32 {
        let mut c = !0u32;
        for &b in data {
            c ^= u32::from(b);
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    0xedb8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
        }
        !c
    }

    #[test]
    fn counts_plain_and_packed_lists() {
        let dir = tempfile::tempdir().unwrap();
        let plain = dir.path().join("a.txt");
        std::fs::write(&plain, "c\tcompute:0123456789abcdef\ng\tx\n\nnoise\n").unwrap();
        assert_eq!(count_records(&plain), Ok(2));
        let packed = dir.path().join("a.txt.gz");
        std::fs::write(&packed, packed_list()).unwrap();
        assert_eq!(count_records(&packed), Ok(2));
        let mut bad = packed_list();
        let at = bad.len() - 6;
        bad[at] ^= 0xff; // the CRC
        std::fs::write(&packed, &bad).unwrap();
        assert!(count_records(&packed).is_err());
        let mut c = Counter::default();
        assert_eq!(c.get(&plain), Ok(2));
        assert!(c.get(&dir.path().join("none.txt")).is_err());
    }

    #[test]
    fn names_each_presets_file() {
        let launcher = Path::new(r"C:\vl");
        let cache = Path::new(r"D:\cache");
        let mut s = Settings::default();
        assert_eq!(
            list_path(&s, launcher, Some(cache)),
            Some(presets_dir(launcher).join(INTRO_CANAL))
        );
        s.preset = Preset::Recorded;
        assert_eq!(
            list_path(&s, launcher, Some(cache)),
            Some(cache.join("pipelines").join("vk").join(RECORD_FILE))
        );
        assert_eq!(list_path(&s, launcher, None), None);
        s.preset = Preset::Custom;
        assert_eq!(list_path(&s, launcher, Some(cache)), None);
        s.custom_list = r"E:\mine.txt".into();
        assert_eq!(
            list_path(&s, launcher, Some(cache)),
            Some(PathBuf::from(r"E:\mine.txt"))
        );
    }

    #[test]
    fn cache_status_reads_the_blob() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            cache_status(Some(dir.path()), SystemTime::now()),
            "Not warmed yet"
        );
        let blob = blob_path(dir.path());
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, vec![0u8; 3 << 20]).unwrap();
        let later = SystemTime::now() + Duration::from_secs(7200);
        let s = cache_status(Some(dir.path()), later);
        assert!(s.contains("3 MB") && s.contains("2 h ago"), "{s}");
    }
}
