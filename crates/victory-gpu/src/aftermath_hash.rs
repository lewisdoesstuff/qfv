//! Diagnostics: the names an Nsight Aftermath GPU crash dump gives a
//! translated program, logged beside its console hash ("shader translated").
//!
//! A dump names the faulting shader by Aftermath's own 64-bit hash of the
//! bytecode the driver was given (not the container's digest), so without
//! this a dump has to be matched by hashing every translation again. Two
//! fields:
//! - `digest`: the DXBC container's 128-bit digest (bytes 4..20), always;
//! - `aftermath`: `GFSDK_Aftermath_GetShaderHash` of the bytecode, with
//!   `VICTORY_AFTERMATH_DLL=<full path of GFSDK_Aftermath_Lib.x64.dll>`
//!   (Nsight Graphics ships it under `host/windows-desktop-nomad-x64/`).
//!   The library is only loaded to hash; Aftermath itself is switched on
//!   outside the process (`nv-aftermath-control`, gpu-passes REPORT.md).

use std::ffi::c_void;
use std::sync::OnceLock;

/// `GFSDK_Aftermath_Version_API` of the SDK the export is called with
/// (2.27, Nsight Graphics 2026.4); the library refuses other versions.
const VERSION_API: u32 = 0x21B;

/// `D3D12_SHADER_BYTECODE`.
#[repr(C)]
struct Bytecode {
    data: *const c_void,
    len: usize,
}

type GetShaderHash = unsafe extern "C" fn(u32, *const Bytecode, *mut u64) -> u32;

/// `GFSDK_Aftermath_Result_Success`.
const SUCCESS: u32 = 0x1;

/// The DXBC digest of a container, as hex (empty if it is not one).
pub(crate) fn digest(container: &[u8]) -> String {
    if container.len() < 20 || &container[..4] != b"DXBC" {
        return String::new();
    }
    container[4..20]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Aftermath's hash of `dxil` as a dump prints it (`0x...`), when
/// `VICTORY_AFTERMATH_DLL` names the library; else empty.
pub(crate) fn aftermath(dxil: &[u8]) -> String {
    let Some(get) = *loaded() else {
        return String::new();
    };
    let code = Bytecode {
        data: dxil.as_ptr().cast(),
        len: dxil.len(),
    };
    let mut hash = 0u64;
    // SAFETY: the export's documented signature; `code` points at live
    // bytes, `hash` is a valid out pointer.
    let r = unsafe { get(VERSION_API, &code, &mut hash) };
    if r == SUCCESS {
        format!("0x{hash:016x}")
    } else {
        format!("error 0x{r:x}")
    }
}

fn loaded() -> &'static Option<GetShaderHash> {
    static GET: OnceLock<Option<GetShaderHash>> = OnceLock::new();
    GET.get_or_init(|| {
        let path = std::path::PathBuf::from(std::env::var_os("VICTORY_AFTERMATH_DLL")?);
        if !path.is_absolute() || !path.is_file() {
            tracing::warn!(
                path = %path.display(),
                "VICTORY_AFTERMATH_DLL: not the full path of a file; translated programs are logged without Aftermath hashes"
            );
            return None;
        }
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::System::LibraryLoader::{
            GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW,
        };
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: a NUL-terminated full path, named by the user.
        let module = unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                std::ptr::null_mut(),
                LOAD_WITH_ALTERED_SEARCH_PATH,
            )
        };
        if module.is_null() {
            tracing::warn!(path = %path.display(), "VICTORY_AFTERMATH_DLL: the DLL does not load");
            return None;
        }
        // SAFETY: a loaded module and a NUL-terminated name.
        let Some(get) =
            (unsafe { GetProcAddress(module, c"GFSDK_Aftermath_GetShaderHash".as_ptr().cast()) })
        else {
            tracing::warn!("VICTORY_AFTERMATH_DLL: no GFSDK_Aftermath_GetShaderHash export");
            return None;
        };
        tracing::info!(path = %path.display(), "translated programs are logged with their Aftermath hashes (VICTORY_AFTERMATH_DLL)");
        // SAFETY: the export's documented signature,
        // `GFSDK_Aftermath_Result GFSDK_Aftermath_GetShaderHash(GFSDK_Aftermath_Version,
        // const D3D12_SHADER_BYTECODE*, GFSDK_Aftermath_ShaderBinaryHash*)` (a u64).
        Some(unsafe {
            std::mem::transmute::<unsafe extern "system" fn() -> isize, GetShaderHash>(get)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_container_digest_is_its_bytes_4_to_20() {
        let mut c = b"DXBC".to_vec();
        c.extend(0u8..16);
        c.extend([0; 8]);
        assert_eq!(digest(&c), "000102030405060708090a0b0c0d0e0f");
        assert_eq!(digest(b"DXBX0123456789abcdefgh"), "");
        assert_eq!(digest(b"DXBC"), "");
    }
}
