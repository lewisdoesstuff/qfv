//! Diagnostics: the shader translator from a DLL, reloaded while the title
//! runs, to work on the translator without leaving the scene being
//! debugged (ported from the upstream-based `local/dev` ca53dd2/f439b50
//! onto the fork's base; how-to in the notes' `devloop/HOTRELOAD.md`).
//!
//! With `VICTORY_SHADER_DLL=<path>` (a build of `victory-shader-dll`),
//! shaders are translated by that DLL instead of the translator built into
//! the executable. The shader cache keys its translations by the DLL's
//! translator fingerprint and settings (`crate::shader_cache`), so a DLL
//! built from this build's translator sources shares this build's entries,
//! and one built from changed sources has its own.
//!
//! A file named `reload-shaders` in the capture folder (`VICTORY_CAPTURE`),
//! or without one in the DLL's folder, reloads it at the next present: the
//! file is removed, the DLL loaded again (from a new copy, so the original
//! can be rebuilt while a copy is loaded), and every shader's translation
//! and every host pipeline forgotten, to be made again on next use. A host
//! pipeline made again looks itself up in the pipeline library by a name
//! made from its translated code (`pipeline::library::name`): a shader
//! whose translation did not change loads its pipelines from the library,
//! one whose translation changed compiles new ones (and the library keeps
//! them under their own names, beside the old).
//!
//! Nothing is freed: draws being recorded on other threads may hold the
//! old host pipelines and translations, submissions in flight use the old
//! pipeline objects, and another thread may be inside the old DLL, so they
//! all stay for the rest of the process. Each reload costs the memory of
//! what it replaces (host pipelines too).
//!
//! shortcut: the console resources a shader reads (`Translated::used`)
//! come from the container parser built into the executable, not the DLL.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use victory_shader_abi::{HostValues, Library};

/// A loaded translator DLL.
pub(crate) struct Translator {
    pub(crate) library: Library,
    /// The BLAKE3 of its file.
    hash: [u8; 32],
}

impl Translator {
    fn hash(&self) -> String {
        self.hash[..8].iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// `VICTORY_SHADER_DLL`.
fn dll_path() -> Option<&'static PathBuf> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| std::env::var_os("VICTORY_SHADER_DLL").map(PathBuf::from))
        .as_ref()
}

/// The DLL in use, and whether the first load was tried.
static CURRENT: Mutex<(bool, Option<&'static Translator>)> = Mutex::new((false, None));

/// The translator DLL to use, if `VICTORY_SHADER_DLL` names one that
/// loads (loaded on first use; without it the built-in translator is).
pub(crate) fn translator() -> Option<&'static Translator> {
    let path = dll_path()?;
    let mut current = CURRENT.lock().unwrap_or_else(|e| e.into_inner());
    if !current.0 {
        current.0 = true;
        current.1 = match load(path, None) {
            Ok(t) => {
                tracing::info!(
                    dll = %path.display(),
                    hash = %t.hash(),
                    fingerprint = t.library.fingerprint(),
                    same_translator = t.library.fingerprint() == victory_shader::TRANSLATOR_FINGERPRINT,
                    copy = %t.library.path().display(),
                    "shaders translated by a translator DLL"
                );
                if std::env::var_os("VICTORY_CACHE_DIR").is_none() {
                    tracing::warn!(
                        "VICTORY_SHADER_DLL without VICTORY_CACHE_DIR: a changed translator's translations and pipelines \
                         go into the cache folder of victory.toml (usually the shared one); point VICTORY_CACHE_DIR at a scratch copy"
                    );
                }
                Some(t)
            }
            Err(e) => {
                tracing::warn!(dll = %path.display(), error = %e, "VICTORY_SHADER_DLL not loaded; the built-in translator is used");
                None
            }
        };
    }
    current.1
}

/// The host's values the DLL needs with each call (its statics are its
/// own): the widest wave and the view-heap cap, as given to the built-in
/// translator.
pub(crate) fn host_values() -> HostValues {
    HostValues {
        max_wave: crate::backend::HOST_MAX_WAVE.load(Ordering::Relaxed),
        view_heap_limit: victory_shader::emit::view_heap_limit(),
        nvidia: victory_shader::emit::host_nvidia(),
    }
}

/// Loads the DLL at `path`, or returns `same` if its file is unchanged.
fn load(path: &Path, same: Option<&'static Translator>) -> Result<&'static Translator, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let hash = *blake3::hash(&bytes).as_bytes();
    if let Some(t) = same.filter(|t| t.hash == hash) {
        return Ok(t);
    }
    let library = Library::load(&bytes)?;
    // The settings must be the built-in translator's (the same switches and
    // loop limit), or the DLL emits for another configuration.
    let host = host_values();
    let theirs = library.settings(host)?;
    let ours = victory_shader::emit::translation_settings();
    if theirs != ours {
        tracing::warn!(
            dll = theirs,
            built_in = ours,
            "the translator DLL's settings are not this build's (a DLL built without the diagnostics feature has no \
             VICTORY_SHADER_LOOP_LIMIT); its translations are keyed by its own"
        );
    }
    Ok(Box::leak(Box::new(Translator { library, hash })))
}

/// Reloads since the start.
static RELOADS: AtomicU64 = AtomicU64::new(0);

/// Since the last reload: shaders translated, shaders that do not
/// translate, host pipelines made, pipelines refused.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Counts a translation made (diagnostics).
pub(crate) fn note_translation(ok: bool) {
    COUNTS[usize::from(!ok)].fetch_add(1, Ordering::Relaxed);
}

/// Counts a host pipeline made or refused (diagnostics).
pub(crate) fn note_pipeline(ok: bool) {
    COUNTS[2 + usize::from(!ok)].fetch_add(1, Ordering::Relaxed);
}

/// The file whose presence asks for a reload: in the capture folder, else
/// next to the DLL.
fn trigger(dll: &Path) -> Option<PathBuf> {
    crate::capture::folder()
        .map(PathBuf::as_path)
        .or_else(|| dll.parent())
        .map(|d| d.join("reload-shaders"))
}

/// At each present: reloads the DLL if asked (see the module notes), and
/// reports what was translated again once that settles.
pub(crate) fn poll(frame: u64) {
    let Some(dll) = dll_path() else { return };
    let counts = COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed));
    let settled = SETTLED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .step(frame, counts);
    if let Some([translated, failed, made, refused]) = settled {
        tracing::info!(
            reload = RELOADS.load(Ordering::Relaxed),
            translated,
            failed,
            made,
            refused,
            "since the translator DLL was (re)loaded: shaders translated and not, host pipelines made and refused"
        );
    }
    // A file check per present (diagnostics builds only, and only with the DLL).
    let Some(trigger) = trigger(dll) else { return };
    if trigger.exists() && std::fs::remove_file(&trigger).is_ok() {
        reload(dll, frame);
    }
}

fn reload(path: &Path, frame: u64) {
    let started = std::time::Instant::now();
    let translator = {
        let mut current = CURRENT.lock().unwrap_or_else(|e| e.into_inner());
        let previous = current.1;
        match load(path, previous) {
            Ok(t) => {
                current.0 = true;
                current.1 = Some(t);
                if previous.is_some_and(|p| std::ptr::eq(p, t)) {
                    tracing::info!(
                        "reload-shaders: the translator DLL is unchanged; translating again anyway"
                    );
                }
                t
            }
            Err(e) => {
                tracing::warn!(dll = %path.display(), error = %e, "reload-shaders: translator DLL not loaded; the one in use stays");
                return;
            }
        }
    };
    let (shaders, pipelines) = crate::pipeline::invalidate();
    for c in &COUNTS {
        c.store(0, Ordering::Relaxed);
    }
    *SETTLED.lock().unwrap_or_else(|e| e.into_inner()) = Settle::new(frame);
    let reload = RELOADS.fetch_add(1, Ordering::Relaxed) + 1;
    tracing::info!(
        reload,
        frame,
        dll = %path.display(),
        hash = %translator.hash(),
        fingerprint = translator.library.fingerprint(),
        copy = %translator.library.path().display(),
        shaders,
        pipelines,
        ms = started.elapsed().as_millis() as u64,
        "translator DLL reloaded; forgotten shader translations and host pipelines are made again on next use"
    );
}

/// Presents without a new translation or pipeline before the counts since
/// a reload are reported.
const SETTLE_FRAMES: u64 = 60;

static SETTLED: Mutex<Settle> = Mutex::new(Settle::new(0));

/// When to report the counts since a reload: once they stop changing for
/// [`SETTLE_FRAMES`] presents, and again whenever they change and settle
/// after that.
struct Settle {
    seen: [u64; 4],
    changed: u64,
    reported: [u64; 4],
}

impl Settle {
    const fn new(frame: u64) -> Settle {
        Settle {
            seen: [0; 4],
            changed: frame,
            reported: [0; 4],
        }
    }

    /// The counts at present `frame`; the counts to report, if now.
    fn step(&mut self, frame: u64, counts: [u64; 4]) -> Option<[u64; 4]> {
        if counts != self.seen {
            self.seen = counts;
            self.changed = frame;
            return None;
        }
        if counts == self.reported || frame.saturating_sub(self.changed) < SETTLE_FRAMES {
            return None;
        }
        self.reported = counts;
        Some(counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_are_reported_once_they_settle() {
        let mut s = Settle::new(100);
        assert_eq!(s.step(101, [0; 4]), None, "nothing to report");
        assert_eq!(s.step(500, [0; 4]), None, "still nothing");
        assert_eq!(s.step(501, [3, 1, 0, 0]), None);
        assert_eq!(s.step(502, [9, 1, 2, 1]), None);
        assert_eq!(s.step(561, [9, 1, 2, 1]), None, "59 frames quiet");
        assert_eq!(s.step(562, [9, 1, 2, 1]), Some([9, 1, 2, 1]));
        assert_eq!(s.step(700, [9, 1, 2, 1]), None, "reported once");
        assert_eq!(s.step(701, [10, 1, 2, 1]), None);
        assert_eq!(s.step(761, [10, 1, 2, 1]), Some([10, 1, 2, 1]));
    }

    #[test]
    fn the_trigger_is_next_to_the_dll_without_a_capture_folder() {
        // The capture folder is the process's VICTORY_CAPTURE, unset in tests.
        if crate::capture::folder().is_none() {
            assert_eq!(
                trigger(Path::new(r"D:\x\victory_shader_dll.dll")),
                Some(PathBuf::from(r"D:\x\reload-shaders"))
            );
        }
    }
}
