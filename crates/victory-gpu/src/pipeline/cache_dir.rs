//! Where the pipeline caches live, and the two helpers every cache file
//! shares: [`dir`] (set once from the launcher through
//! [`use_pipeline_cache`]), [`write_atomically`] and [`container_hash`].
//!
//! Re-homed out of `library.rs` and `warm.rs` (Cleanup Stage 2): the vk
//! pipeline warm (`vk_warm`, `vk_list`) and `backend::vk()`'s blob folder use
//! them.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps the pipeline caches in `dir` from now on, the driver's own with
/// them (so this comes before anything that loads the driver).
pub fn use_pipeline_cache(dir: PathBuf) {
    #[cfg(feature = "vk")]
    victory_vk::shader::driver_cache::settle(&dir.join("vk"));
    let _ = DIR.set(dir);
}

/// The folder set with [`use_pipeline_cache`].
pub(crate) fn dir() -> Option<&'static Path> {
    DIR.get().map(PathBuf::as_path)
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

/// The 16 hex digits a container is named by in the logs and records.
pub fn container_hash(container: &[u8]) -> String {
    blake3::hash(container).to_hex()[..16].to_owned()
}
