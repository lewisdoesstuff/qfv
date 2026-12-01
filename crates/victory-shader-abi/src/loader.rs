//! Loading a translator DLL (see the crate notes for its exports).

use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

use victory_shader::emit::HostShader;

use crate::{
    ABI, ABI_VERSION, AbiFn, BAD_ARGUMENTS, FINGERPRINT, FREE, FingerprintFn, FreeFn, HostValues,
    OK, PANICKED, SETTINGS, SettingsFn, TRANSLATE, TranslateFn,
};

/// What `GetProcAddress` returns.
type Proc = unsafe extern "system" fn() -> isize;

/// A loaded translator DLL. It stays loaded for the rest of the process:
/// another thread may be inside it, and what it returned was copied out.
pub struct Library {
    copy: PathBuf,
    fingerprint: String,
    settings: SettingsFn,
    translate: TranslateFn,
    free: FreeFn,
}

impl Library {
    /// Loads the DLL whose file contents are `bytes`, from a copy of its
    /// own in the temporary folder (so the original can be rebuilt while
    /// this one is loaded). Copies of earlier runs that no process holds
    /// any more are removed.
    pub fn load(bytes: &[u8]) -> Result<Library, String> {
        static COPIES: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join("victory-shader-dll");
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        if COPIES.load(Ordering::Relaxed) == 0 {
            remove_stale(&dir);
        }
        let n = COPIES.fetch_add(1, Ordering::Relaxed);
        let copy = dir.join(format!("{}-{n}.dll", std::process::id()));
        std::fs::write(&copy, bytes).map_err(|e| format!("{}: {e}", copy.display()))?;
        // SAFETY: loading a DLL runs its initialisation; a translator DLL
        // (a Rust cdylib) has none of its own.
        let library = unsafe { Self::open(&copy) };
        if library.is_err() {
            let _ = std::fs::remove_file(&copy);
        }
        library
    }

    /// # Safety
    /// `path` is a translator DLL (see [`Library::load`]).
    unsafe fn open(path: &Path) -> Result<Library, String> {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: a NUL-terminated path.
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            return Err(format!(
                "cannot load {}: {}",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }
        let find = |name: &CStr| {
            // SAFETY: a loaded module and a NUL-terminated name.
            unsafe { GetProcAddress(module, name.as_ptr().cast()) }.ok_or_else(|| {
                format!(
                    "{} does not export {}",
                    path.display(),
                    name.to_string_lossy()
                )
            })
        };
        // SAFETY: the exports have these signatures in every DLL whose
        // ABI number is ours, checked first.
        unsafe {
            let abi = std::mem::transmute::<Proc, AbiFn>(find(ABI)?);
            let version = abi();
            if version != ABI_VERSION {
                return Err(format!(
                    "{} has translator ABI {version}, this build {ABI_VERSION}: rebuild both",
                    path.display()
                ));
            }
            let fingerprint = std::mem::transmute::<Proc, FingerprintFn>(find(FINGERPRINT)?);
            let (mut at, mut len) = (std::ptr::null(), 0);
            fingerprint(&mut at, &mut len);
            let fingerprint = if at.is_null() {
                String::new()
            } else {
                // SAFETY: static bytes of the DLL, which stays loaded.
                String::from_utf8_lossy(std::slice::from_raw_parts(at, len)).into_owned()
            };
            Ok(Library {
                copy: path.to_owned(),
                fingerprint,
                settings: std::mem::transmute::<Proc, SettingsFn>(find(SETTINGS)?),
                translate: std::mem::transmute::<Proc, TranslateFn>(find(TRANSLATE)?),
                free: std::mem::transmute::<Proc, FreeFn>(find(FREE)?),
            })
        }
    }

    /// The copy loaded.
    pub fn path(&self) -> &Path {
        &self.copy
    }

    /// The DLL's translator fingerprint (`victory_shader::TRANSLATOR_FINGERPRINT`
    /// of the sources it was built from).
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    /// The DLL's translation settings with the host's values `host`.
    pub fn settings(&self, host: HostValues) -> Result<String, String> {
        self.call(|out, len| {
            // SAFETY: the export's signature (checked at load).
            unsafe { (self.settings)(host.max_wave, host.view_heap_limit, host.flags(), out, len) }
        })
        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
    }

    /// The DLL's translation of `container` with the host's values `host`.
    pub fn translate(&self, container: &[u8], host: HostValues) -> Result<HostShader, String> {
        let bytes = self.call(|out, len| {
            // SAFETY: the export's signature (checked at load); the
            // container is `container.len()` readable bytes.
            unsafe {
                (self.translate)(
                    container.as_ptr(),
                    container.len(),
                    host.max_wave,
                    host.view_heap_limit,
                    host.flags(),
                    out,
                    len,
                )
            }
        })?;
        crate::codec::decode(&bytes)
            .ok_or_else(|| "translator DLL returned an undecodable shader".to_owned())
    }

    /// Runs an export that writes an output (and returns a status), copies
    /// the output out and frees it: the bytes on [`OK`], else the message.
    fn call(&self, f: impl FnOnce(*mut *mut u8, *mut usize) -> i32) -> Result<Vec<u8>, String> {
        let mut out = std::ptr::null_mut();
        let mut len = 0;
        let status = f(&mut out, &mut len);
        if status == BAD_ARGUMENTS || out.is_null() {
            return Err(format!("translator DLL refused the call (status {status})"));
        }
        // SAFETY: the DLL hands back `len` bytes at `out`, ours until freed.
        let bytes = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
        // SAFETY: its own allocation, freed once.
        unsafe { (self.free)(out, len) };
        match status {
            OK => Ok(bytes),
            PANICKED => Err(format!(
                "translator DLL panicked: {}",
                String::from_utf8_lossy(&bytes)
            )),
            _ => Err(String::from_utf8_lossy(&bytes).into_owned()),
        }
    }
}

/// Removes the copies in `dir` that no process has loaded (Windows refuses
/// to delete a loaded DLL).
fn remove_stale(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        if e.path().extension().is_some_and(|x| x == "dll") {
            let _ = std::fs::remove_file(e.path());
        }
    }
}
