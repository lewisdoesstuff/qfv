//! Where the driver keeps what it compiles for us: NVIDIA's has a cache of
//! its own on disk, and that one is put in our folder and relied on.
//!
//! **A `VkPipelineCache` blob does not carry over there.** NVIDIA's driver
//! (seen on 621.40) trains a zstd dictionary once its own cache holds
//! about 50 MB of pipelines, and packs everything it makes from then on
//! with it, in every `VkPipelineCache` of the process too. The blob has the
//! dictionary in it (an entry named `_NVDICT_`), but a process that is given
//! the blob does not read those entries: they are compiled again. So a blob
//! of a few hundred MB was loaded (into RAM, whole), grown, written every
//! few minutes and never hit: what made a warmed game start quickly was the
//! driver's own cache beside it. That one works, dictionary and all, but by
//! default it is one file per path of the exe, cut back at a size the user
//! never sees, so another folder or another game's shaders undid a warm-up
//! of an hour.
//!
//! **So on NVIDIA** ([`settle`], before the driver is loaded): its cache goes
//! to [`FOLDER`] beside our own files, under one name whatever the exe is
//! called, with room for all of it; and once it is seen to work there
//! ([`DriverCache::keeps`]: a driver or a user can have it switched off)
//! pipelines are made with no `VkPipelineCache` and no blob is saved. The
//! driver writes each pipeline as it is made, so there is nothing to
//! save and nothing to lose. Every other driver keeps the blob.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::SystemTime;

/// The driver's folder, in the `vk` folder of a pipeline folder.
pub const FOLDER: &str = "driver";

/// What NVIDIA's driver reads (documented in the README of its Linux
/// driver; the Windows one reads them too): the folder, the name of the
/// file in it (else made from the exe's path), the size it is cut back to,
/// and not to cut it back at all.
const PATH: &str = "__GL_SHADER_DISK_CACHE_PATH";
const NAME: &str = "__GL_SHADER_DISK_CACHE_APP_NAME";
const SIZE: &str = "__GL_SHADER_DISK_CACHE_SIZE";
const KEEP: &str = "__GL_SHADER_DISK_CACHE_SKIP_CLEANUP";

/// Has NVIDIA's driver keep its cache in `vk/driver`. Called when the folder
/// of the pipelines is settled, before anything loads the driver (which
/// reads its settings then); another driver reads none of this. What the
/// user has set stays.
pub fn settle(vk: &Path) {
    let Ok(dir) = std::path::absolute(vk.join(FOLDER)) else {
        return;
    };
    if std::env::var_os(PATH).is_none() && std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    for (name, value) in [
        (PATH, dir.as_os_str()),
        (NAME, "victory".as_ref()),
        (SIZE, "8000000000".as_ref()),
        (KEEP, "1".as_ref()),
    ] {
        if std::env::var_os(name).is_none() {
            // SAFETY: at startup, before the Vulkan loader is loaded; nothing
            // else in the process writes these, and only the driver reads them.
            unsafe { std::env::set_var(name, value) };
        }
    }
}

/// The folder [`settle`] gives the driver for pipeline folder `vk`: ours, or
/// the user's own.
pub fn folder(vk: &Path) -> PathBuf {
    std::env::var_os(PATH).map_or_else(|| vk.join(FOLDER), PathBuf::from)
}

/// The bytes the driver keeps in its folder `dir`, and when it last wrote
/// there; `None`: nothing yet. (`GLCache/<driver>/<card>/<name>.bin`, with
/// a small index beside each.)
pub fn kept_in(dir: &Path) -> Option<(u64, SystemTime)> {
    fn walk(dir: &Path, depth: u32, out: &mut Option<(u64, SystemTime)>) {
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = e.path();
            if path.is_dir() {
                if depth > 0 {
                    walk(&path, depth - 1, out);
                }
            } else if path.extension().is_some_and(|x| x == "bin")
                // (not `e.metadata()`: on Windows that is what the folder
                // last noted, and the driver holds the file open)
                && let Ok(m) = std::fs::metadata(&path)
                && m.len() > EMPTY
            {
                let at = m.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                let (bytes, last) = out.get_or_insert((0, at));
                *bytes += m.len();
                *last = at.max(*last);
            }
        }
    }
    let mut out = None;
    walk(dir, 3, &mut out);
    out
}

/// A file of the driver's with nothing in it yet is smaller than this.
const EMPTY: u64 = 256;

/// Whether the driver's own cache is in use (the module docs), for one
/// device.
pub struct DriverCache {
    /// Its folder, on NVIDIA.
    dir: Option<PathBuf>,
    keeps: AtomicBool,
    asked: AtomicU32,
}

impl DriverCache {
    /// For a card of `vendor`.
    pub fn new(vendor: u32) -> DriverCache {
        const NVIDIA: u32 = 0x10de;
        let dir = std::env::var_os(PATH)
            .filter(|_| vendor == NVIDIA)
            .map(PathBuf::from);
        let c = DriverCache {
            keeps: AtomicBool::new(false),
            asked: AtomicU32::new(0),
            dir,
        };
        c.look();
        c
    }

    /// Whether pipelines are left to the driver's cache: there is something
    /// in it. While there is not (the first pipelines of a new folder, or for
    /// good where it is switched off), it is looked at again now and then.
    pub fn keeps(&self) -> bool {
        if self.keeps.load(Ordering::Relaxed) {
            return true;
        }
        if self.dir.is_none() {
            return false;
        }
        let n = self.asked.fetch_add(1, Ordering::Relaxed);
        (n < 64 || n.is_multiple_of(256)) && self.look()
    }

    fn look(&self) -> bool {
        let keeps = self.dir.as_deref().and_then(kept_in).is_some();
        if keeps && !self.keeps.swap(true, Ordering::Relaxed) {
            tracing::info!(
                folder = %self.dir.as_deref().unwrap_or(Path::new("")).display(),
                bytes = self.bytes(),
                "vk: the driver keeps the pipelines in its own cache"
            );
        }
        keeps
    }

    /// The bytes in it.
    pub fn bytes(&self) -> u64 {
        self.dir
            .as_deref()
            .and_then(kept_in)
            .map_or(0, |(bytes, _)| bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("victory-vk-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn vk_cpu_the_drivers_cache_is_used_once_something_is_in_it() {
        let d = dir("driver-cache");
        let own = DriverCache {
            dir: Some(d.clone()),
            keeps: AtomicBool::new(false),
            asked: AtomicU32::new(0),
        };
        assert!(!own.keeps() && own.bytes() == 0);
        let files = d.join("GLCache").join("one").join("two");
        std::fs::create_dir_all(&files).unwrap();
        // Its index, or a file with only a head, is nothing.
        std::fs::write(files.join("a.toc"), [0; 5000]).unwrap();
        std::fs::write(files.join("a.bin"), [0; 32]).unwrap();
        assert!(!own.keeps() && kept_in(&d).is_none());
        std::fs::write(files.join("a.bin"), [0; 5000]).unwrap();
        std::fs::write(files.join("b.bin"), [0; 1000]).unwrap();
        assert!(own.keeps());
        assert_eq!(own.bytes(), 6000);
        // From then on without a look.
        std::fs::remove_dir_all(&d).unwrap();
        assert!(own.keeps());
    }

    #[test]
    fn vk_cpu_another_vendors_card_has_no_such_cache() {
        assert!(!DriverCache::new(0x1002).keeps());
    }
}
