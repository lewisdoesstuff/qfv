//! Xbox Series shaders to host shaders.
//!
//! An Xbox Series shader is a standard DXBC container ([`dxbc`]). Its `DXIL`
//! part ([`dxil`]) may carry Xbox additions around the LLVM bitcode: an
//! `XDAT` table before it indexing blobs after it, among them `xbop`
//! (compiler options) and the zlib-compressed GFX10 code. The bitcode may use
//! console-only intrinsics, so the GFX10 code is translated in general.

pub mod bvh;
pub mod dxbc;
pub mod dxil;
pub mod emit;
pub mod emit_spirv;
pub mod gfx10;
pub mod io;
pub mod ir;
pub mod native;
pub mod phase;
pub mod resource;
pub mod spill;
pub mod ssa;
pub mod structure;

pub use dxbc::{Container, FourCC, Part};
pub use dxil::{DxilProgram, ShaderKind, XboxExtras};
pub use native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource, native_programs,
};

/// The translator's fingerprint: 64 hex digits of a hash of this crate's
/// sources, the locked versions of its dependencies, the compiler and the
/// target (`build/fingerprint.rs`). Equal in two builds whose translator is
/// the same, whatever else differs: the shader cache keys translations by
/// it (with [`emit::translation_settings`], what is chosen at run time).
pub const TRANSLATOR_FINGERPRINT: &str = env!("VICTORY_TRANSLATOR_FINGERPRINT");

#[cfg(test)]
#[path = "../build/fingerprint.rs"]
#[allow(dead_code)]
mod fingerprint;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
}
