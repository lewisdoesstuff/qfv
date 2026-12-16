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
//! The DLL is loaded once, on first use (the D3D12 host's reload at a
//! present, `reload-shaders`, went with that host).
//!
//! shortcut: the console resources a shader reads (`Translated::used`)
//! come from the container parser built into the executable, not the DLL.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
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
        current.1 = match load(path) {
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
        khr_derivatives: victory_shader::emit::host_khr_derivatives(),
    }
}

/// Loads the DLL at `path`.
fn load(path: &Path) -> Result<&'static Translator, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let hash = *blake3::hash(&bytes).as_bytes();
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
