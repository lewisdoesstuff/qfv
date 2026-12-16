//! The shader translator as a DLL, for diagnostics builds that reload it
//! while a title runs (`VICTORY_SHADER_DLL`, `victory-gpu`'s `reload`):
//! the C interface the DLL (crate `victory-shader-dll`) exports, the
//! loader ([`Library`]), and [`codec`], the bytes a translated shader
//! crosses the interface as (also the shader cache's entries).
//!
//! The translator crate itself (`victory-shader`) knows nothing of this, so
//! adding it left the translator's fingerprint, and every shader cache
//! entry keyed by it, as they were.
//!
//! The boundary is plain C: bytes in, bytes out, no Rust types. Exports:
//!
//! * [`ABI`]`() -> u32`: [`ABI_VERSION`]; a DLL with another number is
//!   refused.
//! * [`FINGERPRINT`]`(&out, &out_len)`: the DLL's translator fingerprint
//!   (`victory_shader::TRANSLATOR_FINGERPRINT`, 64 hex digits), static
//!   bytes not to be freed.
//! * [`SETTINGS`]`(host_max_wave, view_heap_limit, &out, &out_len) ->
//!   status`: `victory_shader::emit::translation_settings` as the DLL sees
//!   them once the host's two values are set in it.
//! * [`TRANSLATE`]`(container, len, host_max_wave, view_heap_limit, &out,
//!   &out_len) -> status`: `victory_shader::emit::translate` with the host's
//!   two values set in the DLL first. On [`OK`] the output is the shader as
//!   [`codec`] encodes it; otherwise the error message in UTF-8 ([`FAILED`]:
//!   the translation failed, [`PANICKED`]: the translator panicked, caught
//!   at the boundary).
//! * [`FREE`]`(ptr, len)`: frees an output of [`SETTINGS`] or
//!   [`TRANSLATE`]. Except on [`BAD_ARGUMENTS`] (null output pointers)
//!   those outputs are the DLL's allocations, handed back with it.
//!
//! The host's widest wave and view-heap cap are statics of the translator,
//! set by the GPU side once it knows the host (`set_host_max_wave`,
//! `set_view_heap_limit`). A DLL has its own copy of every static, so the
//! host passes its values with each call. Everything else the translator
//! reads (the `VICTORY_*` switches, the loop limit) comes from the process
//! environment, which the DLL shares.

pub mod codec;
#[cfg(windows)]
mod loader;

use std::ffi::CStr;

#[cfg(windows)]
pub use loader::Library;

/// The version of the exports' signatures and of the output encoding.
pub const ABI_VERSION: u32 = 3;

pub const ABI: &CStr = c"victory_shader_abi";
pub const FINGERPRINT: &CStr = c"victory_shader_fingerprint";
pub const SETTINGS: &CStr = c"victory_shader_settings";
pub const TRANSLATE: &CStr = c"victory_translate";
pub const FREE: &CStr = c"victory_free";

/// Statuses of [`SETTINGS`] and [`TRANSLATE`].
pub const OK: i32 = 0;
pub const FAILED: i32 = 1;
pub const PANICKED: i32 = 2;
pub const BAD_ARGUMENTS: i32 = 3;

pub type AbiFn = unsafe extern "C" fn() -> u32;
pub type FingerprintFn = unsafe extern "C" fn(out: *mut *const u8, out_len: *mut usize);
pub type SettingsFn = unsafe extern "C" fn(
    host_max_wave: u32,
    view_heap_limit: u32,
    host_flags: u32,
    out: *mut *mut u8,
    out_len: *mut usize,
) -> i32;
pub type TranslateFn = unsafe extern "C" fn(
    container: *const u8,
    len: usize,
    host_max_wave: u32,
    view_heap_limit: u32,
    host_flags: u32,
    out: *mut *mut u8,
    out_len: *mut usize,
) -> i32;
pub type FreeFn = unsafe extern "C" fn(ptr: *mut u8, len: usize);

/// The host's values the translator keeps as statics (see the crate
/// notes): `victory_shader::emit::set_host_max_wave`, `set_view_heap_limit`,
/// `set_host_nvidia` (ABI 3: in `host_flags`, bit 0) and
/// `set_host_khr_derivatives` (bit 1, AMD 12-16; a DLL that predates it
/// ignores the bit and says settings without ` derivs=khr`, which the host
/// reports as another configuration).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostValues {
    pub max_wave: u32,
    pub view_heap_limit: u32,
    pub nvidia: bool,
    pub khr_derivatives: bool,
}

impl HostValues {
    /// Sets them in this copy of the translator (the DLL's side).
    pub fn apply(self) {
        victory_shader::emit::set_host_max_wave(self.max_wave);
        victory_shader::emit::set_view_heap_limit(self.view_heap_limit);
        victory_shader::emit::set_host_nvidia(self.nvidia);
        victory_shader::emit::set_host_khr_derivatives(self.khr_derivatives);
    }

    /// The exports' `host_flags`: bit 0, an NVIDIA host; bit 1, compute
    /// derivatives under the KHR extension's name.
    pub fn flags(self) -> u32 {
        u32::from(self.nvidia) | (u32::from(self.khr_derivatives) << 1)
    }

    /// The values from the exports' arguments.
    pub fn from_args(max_wave: u32, view_heap_limit: u32, host_flags: u32) -> HostValues {
        HostValues {
            max_wave,
            view_heap_limit,
            nvidia: host_flags & 1 != 0,
            khr_derivatives: host_flags & 2 != 0,
        }
    }
}
