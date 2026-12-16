//! The shader translator (`victory-shader`) as a DLL with a C interface,
//! which a diagnostics build of VIctory loads instead of its own translator
//! (`VICTORY_SHADER_DLL`) and reloads while a title runs. The exports and
//! their contract are documented in `victory_shader_abi`, which also
//! loads the DLL.
//!
//! ```text
//! cargo build --profile diag -p victory-shader-dll   # target\diag\victory_shader_dll.dll
//! ```

use std::panic::{AssertUnwindSafe, catch_unwind};

use victory_shader_abi::{ABI_VERSION, BAD_ARGUMENTS, FAILED, HostValues, OK, PANICKED, codec};

/// The interface version (`victory_shader_abi::ABI`).
#[unsafe(no_mangle)]
pub extern "C" fn victory_shader_abi() -> u32 {
    ABI_VERSION
}

/// The translator's fingerprint (`victory_shader_abi::FINGERPRINT`):
/// static bytes, not freed. Null outputs are ignored.
///
/// # Safety
/// `out` and `out_len` are writable or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn victory_shader_fingerprint(out: *mut *const u8, out_len: *mut usize) {
    if out.is_null() || out_len.is_null() {
        return;
    }
    let print = victory_shader::TRANSLATOR_FINGERPRINT;
    // SAFETY: the caller's writable pointers, checked non-null above.
    unsafe {
        *out = print.as_ptr();
        *out_len = print.len();
    }
}

/// The translation settings with the host's values set
/// (`victory_shader_abi::SETTINGS`), to be freed with [`victory_free`].
///
/// # Safety
/// `out` and `out_len` are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn victory_shader_settings(
    host_max_wave: u32,
    view_heap_limit: u32,
    host_flags: u32,
    out: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if out.is_null() || out_len.is_null() {
        return BAD_ARGUMENTS;
    }
    let host = HostValues::from_args(host_max_wave, view_heap_limit, host_flags);
    let done = run(|| {
        host.apply();
        Ok(victory_shader::emit::translation_settings().into_bytes())
    });
    // SAFETY: checked non-null above.
    unsafe { hand_out(done, out, out_len) }
}

/// Translates `len` bytes of console shader container at `container` with
/// the host's values set (`victory_shader_abi::TRANSLATE`). Writes the
/// encoded shader, or the error message, to `*out` / `*out_len`, to be
/// freed with [`victory_free`].
///
/// # Safety
/// `container` points at `len` readable bytes (or `len` is 0); `out` and
/// `out_len` are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn victory_translate(
    container: *const u8,
    len: usize,
    host_max_wave: u32,
    view_heap_limit: u32,
    host_flags: u32,
    out: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if out.is_null() || out_len.is_null() || (container.is_null() && len != 0) {
        return BAD_ARGUMENTS;
    }
    let input: &[u8] = if len == 0 {
        &[]
    } else {
        // SAFETY: the caller passes `len` readable bytes.
        unsafe { std::slice::from_raw_parts(container, len) }
    };
    let host = HostValues::from_args(host_max_wave, view_heap_limit, host_flags);
    let done = run(|| {
        host.apply();
        victory_shader::emit::translate(input)
            .map(|shader| codec::encode(&shader))
            .map_err(|e| e.to_string())
    });
    // SAFETY: checked non-null above.
    unsafe { hand_out(done, out, out_len) }
}

/// Frees what [`victory_translate`] or [`victory_shader_settings`] wrote
/// (`victory_shader_abi::FREE`).
///
/// # Safety
/// `ptr` and `len` are such an output not freed yet, or `ptr` is null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn victory_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        // SAFETY: a boxed slice of `len` bytes from `hand_out`.
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)) });
    }
}

/// `f`'s bytes, or its message, with the status for it; a panic is caught
/// here (unwinding into the host's frames is undefined).
fn run(f: impl FnOnce() -> Result<Vec<u8>, String>) -> (i32, Vec<u8>) {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(bytes)) => (OK, bytes),
        Ok(Err(message)) => (FAILED, message.into_bytes()),
        Err(panic) => {
            let message = panic
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "a panic without a message".to_owned());
            (PANICKED, message.into_bytes())
        }
    }
}

/// Writes `bytes` to the caller's outputs as a boxed slice; returns the
/// status.
///
/// # Safety
/// `out` and `out_len` are writable.
unsafe fn hand_out((status, bytes): (i32, Vec<u8>), out: *mut *mut u8, out_len: *mut usize) -> i32 {
    let bytes = bytes.into_boxed_slice();
    // SAFETY: the caller's writable pointers.
    unsafe {
        *out_len = bytes.len();
        *out = Box::into_raw(bytes).cast::<u8>();
    }
    status
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The host values every test passes: the DLL's statics are the
    /// process's, so tests running at once must agree on them (as every
    /// call of one host does).
    const HOST: HostValues = HostValues {
        max_wave: 64,
        view_heap_limit: 999,
        nvidia: false,
        khr_derivatives: false,
    };

    /// Calls the export as the loader does: status and output bytes.
    fn call(container: &[u8]) -> (i32, Vec<u8>) {
        let mut out = std::ptr::null_mut();
        let mut len = 0;
        // SAFETY: a live slice and writable outputs.
        let status = unsafe {
            victory_translate(
                container.as_ptr(),
                container.len(),
                HOST.max_wave,
                HOST.view_heap_limit,
                HOST.flags(),
                &mut out,
                &mut len,
            )
        };
        assert!(!out.is_null());
        // SAFETY: the export's output, freed once.
        let bytes = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
        // SAFETY: as above.
        unsafe { victory_free(out, len) };
        (status, bytes)
    }

    #[test]
    fn failures_come_back_as_messages() {
        let direct = victory_shader::emit::translate(b"not a container")
            .unwrap_err()
            .to_string();
        assert_eq!(call(b"not a container"), (FAILED, direct.into_bytes()));
        assert_eq!(call(&[]).0, FAILED);
    }

    #[test]
    fn panics_are_caught_at_the_boundary() {
        let (status, message) = run(|| panic!("translator bug"));
        assert_eq!(
            (status, message.as_slice()),
            (PANICKED, &b"translator bug"[..])
        );
    }

    #[test]
    fn the_settings_carry_the_host_values() {
        let mut out = std::ptr::null_mut();
        let mut len = 0;
        // SAFETY: writable outputs.
        let status = unsafe {
            victory_shader_settings(
                HOST.max_wave,
                HOST.view_heap_limit,
                HOST.flags(),
                &mut out,
                &mut len,
            )
        };
        assert_eq!(status, OK);
        // SAFETY: the export's output, freed once.
        let text = String::from_utf8(unsafe { std::slice::from_raw_parts(out, len) }.to_vec());
        // SAFETY: as above.
        unsafe { victory_free(out, len) };
        let text = text.unwrap();
        assert!(text.contains("host-wave=64"), "{text}");
        assert!(text.contains("view-limit=999"), "{text}");
    }

    #[test]
    fn bad_arguments_are_refused() {
        let mut len = 0;
        // SAFETY: null outputs are checked before anything is written.
        let status = unsafe {
            victory_translate(
                std::ptr::null(),
                4,
                32,
                0,
                0,
                std::ptr::null_mut(),
                &mut len,
            )
        };
        assert_eq!(status, BAD_ARGUMENTS);
        assert_eq!(victory_shader_abi(), ABI_VERSION);
        let (mut at, mut n) = (std::ptr::null(), 0);
        // SAFETY: writable outputs.
        unsafe { victory_shader_fingerprint(&mut at, &mut n) };
        assert_eq!(n, 64);
        // SAFETY: null is allowed.
        unsafe { victory_free(std::ptr::null_mut(), 0) };
    }
}
