//! vk_shader: the binding model and its types ([`layout`]; the SPIR-V comes
//! from victory-shader's direct emitter), reflection ([`reflect`]), the
//! translation cache ([`cache`]), pipelines and the compile pool
//! ([`pipeline`]).

// The clock evictions go by (`VICTORY_VK_PIPE_AGE_CLOCK`).
mod age;
pub mod cache;
// SPIR-V held only while in use (`VICTORY_VK_SPIRV_DROP`).
pub mod keep;
pub mod layout;
// Guard-tree simplification (`VICTORY_SHADER_GUARD_SIMPLIFY`).
pub mod guard_simplify;
// Mesh output store placement (`VICTORY_SHADER_MESH_HOIST`).
pub mod mesh_hoist;
pub mod pipeline;
pub mod reflect;
#[cfg(test)]
pub(crate) mod test_shaders;
// AMD blocker 2: a D24 target's depth bias on D32S8, on the card.
#[cfg(test)]
mod d24_bias_tests;
