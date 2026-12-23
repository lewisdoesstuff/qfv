//! The probes' own test shaders (`shaders/*`), compiled with glslang 16.6 into
//! `spv_data.rs` (word arrays; `.spv` files are kept out of the repository).
//! Sources are `shaders/<name>.<stage>.txt` (the hook allows no GLSL extension); regenerate on t3 with
//! `glslang -V --target-env vulkan1.3 -x -S <stage> -o <name>.hex shaders/<name>.<stage>.txt`. Not title data.

#[allow(clippy::unreadable_literal)]
#[rustfmt::skip]
mod data {
    include!("spv_data.rs");
}

/// The scaling bench's ([`crate::scaling`]): glslang 11.4.0 from RGA 2.9.1 on
/// this PC (`glslangValidator -V --target-env vulkan1.2 -S <stage> -x`).
#[allow(clippy::unreadable_literal)]
#[rustfmt::skip]
mod scaling {
    include!("spv_scaling.rs");
}

/// The draw bench's ([`crate::draws`]); how each is compiled is in the file.
#[allow(clippy::unreadable_literal)]
#[rustfmt::skip]
pub(crate) mod draws {
    include!("spv_draws.rs");
}

/// The mesh split bench's ([`crate::draws::split`]).
#[allow(clippy::unreadable_literal)]
#[rustfmt::skip]
pub(crate) mod split {
    include!("spv_split.rs");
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
pub fn full_vert() -> &'static [u8] {
    bytes(scaling::FULL_VERT)
}
pub fn full_frag() -> &'static [u8] {
    bytes(scaling::FULL_FRAG)
}
pub fn image_comp() -> &'static [u8] {
    bytes(scaling::IMAGE_COMP)
}
pub fn buffer_comp() -> &'static [u8] {
    bytes(scaling::BUFFER_COMP)
}
pub fn buffer_split_comp() -> &'static [u8] {
    bytes(scaling::BUFFER_SPLIT_COMP)
}
