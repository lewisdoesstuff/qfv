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
// AMD blocker 2: a D24 target's depth bias on D32S8, on the card.
#[cfg(test)]
mod d24_bias_tests;
