//! vk_shader: the binding model and its types ([`layout`]; the SPIR-V comes
//! from victory-shader's direct emitter), reflection ([`reflect`]), the
//! translation cache ([`cache`]), pipelines and the compile pool
//! ([`pipeline`]).

pub mod cache;
pub mod layout;
pub mod pipeline;
pub mod reflect;
#[cfg(test)]
pub(crate) mod test_shaders;
