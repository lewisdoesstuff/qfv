//! The probes' own test shaders (`shaders/*`), compiled with glslang 16.6 into
//! `spv_data.rs` (word arrays; `.spv` files are kept out of the repository).
//! Sources are `shaders/<name>.<stage>.txt` (the hook allows no GLSL extension); regenerate on t3 with
//! `glslang -V --target-env vulkan1.3 -x -S <stage> -o <name>.hex shaders/<name>.<stage>.txt`. Not title data.

#[allow(clippy::unreadable_literal)]
#[rustfmt::skip]
mod data {
    include!("spv_data.rs");
}

fn bytes(w: &'static [u32]) -> &'static [u8] {
    // SAFETY: u32 words viewed as bytes (little-endian host), same lifetime.
    unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), w.len() * 4) }
}

pub fn fill() -> &'static [u8] {
    bytes(data::FILL_COMP)
}
pub fn twofamily() -> &'static [u8] {
    bytes(data::TWOFAMILY_COMP)
}
pub fn draw_vert() -> &'static [u8] {
    bytes(data::DRAW_VERT)
}
pub fn draw_frag() -> &'static [u8] {
    bytes(data::DRAW_FRAG)
}
pub fn rayq() -> &'static [u8] {
    bytes(data::RAYQ_COMP)
}
