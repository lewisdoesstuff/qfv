//! `dxcompiler.dll` (DXC) for what the translator itself does not do: the
//! textual form of a module (`IDxcCompiler::Disassemble`, for measuring)
//! and LLVM's optimisation passes (`IDxcOptimizer`, what `dxopt` runs).
//!
//! The DLL is found at `VICTORY_DXCOMPILER` if set, else beside the
//! validator's `dxil.dll` (the newest Windows SDK's `bin\<version>\x64`),
//! else wherever `LoadLibrary` finds it.

use std::ffi::c_void;
use std::path::PathBuf;

use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

use super::validator::{Blob, CreateInstance, Guid, Hresult, Object, Validator, method, release};

const CLSID_DXC_COMPILER: Guid = Guid(
    0x73e2_2d93,
    0xe6ce,
    0x47f3,
    [0xb5, 0xbf, 0xf0, 0x66, 0x4f, 0x39, 0xc1, 0xb0],
);
const IID_IDXC_COMPILER: Guid = Guid(
    0x8c21_0bf3,
    0x011f,
    0x4422,
    [0x8d, 0x70, 0x6f, 0x9a, 0xcb, 0x8d, 0xb6, 0x17],
);
const CLSID_DXC_OPTIMIZER: Guid = Guid(
    0xae2c_d79f,
    0xcc22,
    0x453f,
    [0x9b, 0x6b, 0xb1, 0x24, 0xe7, 0xa5, 0x20, 0x4c],
);
const IID_IDXC_OPTIMIZER: Guid = Guid(
    0x2574_0e2e,
    0x9cba,
    0x401b,
    [0x91, 0x19, 0x4f, 0xb4, 0x2f, 0x39, 0xf2, 0x70],
);

pub struct Dxc {
    compiler: Object,
    optimizer: Object,
}

// SAFETY: DXC's compiler and optimizer objects have no thread affinity;
// calls are serialised by `&mut self`.
unsafe impl Send for Dxc {}

/// The bytes of an `IDxcBlob`, released after.
unsafe fn take_blob(blob: Object) -> Vec<u8> {
    if blob.is_null() {
        return Vec::new();
    }
    // SAFETY: IDxcBlob GetBufferPointer (3) / GetBufferSize (4).
    unsafe {
        let ptr: unsafe extern "system" fn(Object) -> *const u8 = method(blob, 3);
        let len: unsafe extern "system" fn(Object) -> usize = method(blob, 4);
        let (p, n) = (ptr(blob), len(blob));
        let out = if p.is_null() {
            Vec::new()
        } else {
            std::slice::from_raw_parts(p, n).to_vec()
        };
        release(blob);
        out
    }
}

impl Dxc {
    /// Where `dxcompiler.dll` is looked for.
    pub fn default_path() -> Option<PathBuf> {
        if let Some(p) = std::env::var_os("VICTORY_DXCOMPILER") {
            return Some(p.into());
        }
        Validator::default_path()
            .map(|p| p.with_file_name("dxcompiler.dll"))
            .filter(|p| p.exists())
    }

    pub fn load(path: Option<&std::path::Path>) -> Result<Self, String> {
        let name: Vec<u16> = path
            .map_or_else(|| "dxcompiler.dll".into(), |p| p.as_os_str().to_owned())
            .to_string_lossy()
            .encode_utf16()
            .chain([0])
            .collect();
        // SAFETY: plain Win32 calls with a NUL-terminated name.
        unsafe {
            let module = LoadLibraryW(name.as_ptr());
            if module.is_null() {
                return Err(format!("cannot load {}", String::from_utf16_lossy(&name)));
            }
            let create = GetProcAddress(module, c"DxcCreateInstance".as_ptr().cast())
                .ok_or("dxcompiler.dll lacks DxcCreateInstance")?;
            let create: CreateInstance = std::mem::transmute(create);
            let mut compiler: *mut c_void = std::ptr::null_mut();
            let hr = create(&CLSID_DXC_COMPILER, &IID_IDXC_COMPILER, &mut compiler);
            if hr < 0 || compiler.is_null() {
                return Err(format!("DxcCreateInstance(compiler) failed: {hr:#x}"));
            }
            let mut optimizer: *mut c_void = std::ptr::null_mut();
            let hr = create(&CLSID_DXC_OPTIMIZER, &IID_IDXC_OPTIMIZER, &mut optimizer);
            if hr < 0 || optimizer.is_null() {
                release(compiler.cast());
                return Err(format!("DxcCreateInstance(optimizer) failed: {hr:#x}"));
            }
            Ok(Dxc {
                compiler: compiler.cast(),
                optimizer: optimizer.cast(),
            })
        }
    }

    /// The module of a container (or bitcode) as LLVM assembly text.
    pub fn disassemble(&mut self, dxil: &[u8]) -> Result<String, String> {
        let mut blob = Blob::over(dxil);
        // SAFETY: IDxcCompiler::Disassemble (slot 5) with our blob; the
        // result is an IDxcBlobEncoding.
        unsafe {
            let f: unsafe extern "system" fn(Object, *mut Blob, *mut Object) -> Hresult =
                method(self.compiler, 5);
            let mut text: Object = std::ptr::null_mut();
            let hr = f(self.compiler, &mut blob, &mut text);
            if hr < 0 {
                release(text);
                return Err(format!("Disassemble failed: {hr:#x}"));
            }
            let bytes = take_blob(text);
            Ok(String::from_utf8_lossy(&bytes)
                .trim_end_matches('\0')
                .into())
        }
    }

    /// The module of a container (or bitcode) after `passes` (`dxopt`
    /// options such as `-mem2reg`), as bitcode; the optimizer's text output
    /// as the error when it produced no module.
    pub fn optimize(&mut self, dxil: &[u8], passes: &[&str]) -> Result<Vec<u8>, String> {
        let mut blob = Blob::over(dxil);
        let wide: Vec<Vec<u16>> = passes
            .iter()
            .map(|p| p.encode_utf16().chain([0]).collect())
            .collect();
        let ptrs: Vec<*const u16> = wide.iter().map(|w| w.as_ptr()).collect();
        // SAFETY: IDxcOptimizer::RunOptimizer (slot 5) with our blob and
        // NUL-terminated option strings that outlive the call.
        unsafe {
            let f: unsafe extern "system" fn(
                Object,
                *mut Blob,
                *const *const u16,
                u32,
                *mut Object,
                *mut Object,
            ) -> Hresult = method(self.optimizer, 5);
            let (mut module, mut text): (Object, Object) =
                (std::ptr::null_mut(), std::ptr::null_mut());
            let hr = f(
                self.optimizer,
                &mut blob,
                ptrs.as_ptr(),
                ptrs.len() as u32,
                &mut module,
                &mut text,
            );
            let text = String::from_utf8_lossy(&take_blob(text))
                .trim_end_matches('\0')
                .to_owned();
            let module = take_blob(module);
            if hr < 0 || module.is_empty() {
                return Err(format!("RunOptimizer failed: {hr:#x} {}", text.trim()));
            }
            Ok(module)
        }
    }
}

impl Drop for Dxc {
    fn drop(&mut self) {
        // SAFETY: we own one reference to each.
        unsafe {
            release(self.compiler);
            release(self.optimizer);
        }
    }
}
