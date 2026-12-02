//! vk_shader: DXIL -> SPIR-V ([`dxil`]), reflection ([`reflect`]), the
//! translation cache ([`cache`]), pipelines and the compile pool
//! ([`pipeline`]).

pub mod cache;
pub mod dxil;
pub mod pipeline;
pub mod reflect;
#[cfg(test)]
pub(crate) mod test_shaders;
