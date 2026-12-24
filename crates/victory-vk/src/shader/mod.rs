//! vk_shader: the binding model and its types ([`layout`]; the SPIR-V comes
//! from victory-shader's direct emitter), reflection ([`reflect`]), the
//! translation cache ([`cache`]), pipelines and the compile pool
//! ([`pipeline`]).

pub mod cache;
pub mod driver_cache;
// SPIR-V held only while in use (`VICTORY_VK_SPIRV_DROP`).
pub mod keep;
pub mod layout;
// Guard-tree simplification (`VICTORY_SHADER_GUARD_SIMPLIFY`).
pub mod guard_simplify;
// Mesh output store placement (`VICTORY_SHADER_MESH_HOIST`).
pub mod mesh_hoist;
pub mod pipeline;
// Pixels of each quad left out (the title's level-of-detail fades).
pub mod quad_fade;
pub mod reflect;
// Where making pipelines spends its time (`VICTORY_WARM_TIMES`).
#[cfg(test)]
pub(crate) mod test_shaders;
pub mod times;
// AMD blocker 2: a D24 target's depth bias on D32S8, on the card.
#[cfg(test)]
mod d24_bias_tests;
