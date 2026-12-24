//! The translation cache's revision string.
//!
//! It keys the caches players have on disk: a changed character misses every
//! one of them.

use super::*;

/// The head of the translation cache's revision string (with the root layout
/// and target, which key themselves). It names the converter dxil-spirv had
/// when the cache was first filled and is **kept verbatim** after the route
/// went: changing a character misses every cached SPIR-V. Bump the emitter's
/// own revision (`direct-spv-vN` in [`revision()`]) for a change of output.
pub(crate) const CONVERTER_REV: &str = "dxil-spirv b540c8a2 api-2.79 victory-vk-options/1";

/// The program bytes the translation-cache key of a rectangle stage hashes:
/// the stage is made from those two programs and nothing else.
pub(super) fn rect_key_program(vs: &[u8], ps: Option<&[u8]>) -> Vec<u8> {
    let mut out = b"rect-list-gs-spv/1".to_vec();
    out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
    out.extend_from_slice(vs);
    match ps {
        Some(ps) => {
            out.push(1);
            out.extend_from_slice(&(ps.len() as u64).to_le_bytes());
            out.extend_from_slice(ps);
        }
        None => out.push(0),
    }
    out
}

/// The `option` part of the revision the dxil-spirv route keyed its
/// translations with (`VICTORY_VK_DXS_EXTRA`'s default: invariant position,
/// 32-bit SSBO offsets, conservative vectorisation). Kept as it was so the
/// SPIR-V cache made by the direct emitter (`C:/victory-cache/vk-w21a-fctrl`
/// and its kin) still hits; the emitter has these behaviours built in.
const LEGACY_OPTIONS_KEY: &str = "extra=19,52,56";

/// [`revision()`] without the emitter's options: what `victory warm`'s stamp
/// (`pipeline::warm_stamp`) compares, with no backend made. The options
/// part is not: its float controls come from the device
/// (`emit_spirv::options::module_float_controls`), and `revision` keeps the
/// first value it is asked for, so asking before the backend would key
/// every translation wrongly. The stamp's switches and card stand for it.
pub fn revision_base() -> String {
    format!("{CONVERTER_REV} {LEGACY_OPTIONS_KEY} direct-spv-v15")
}

/// The translation cache's revision string: [`CONVERTER_REV`], the legacy
/// options key, then the direct emitter's own revision. Character for character what the
/// cache was made with (the BDA-records mode's ` bda-rec-v2` segment is gone with the mode).
pub(super) fn revision() -> &'static str {
    static REV: OnceLock<String> = OnceLock::new();
    REV.get_or_init(|| {
        format!(
            "{}{}",
            revision_base(),
            // T3.4 P2/P3/P4 (empty with them off)
            victory_shader::emit_spirv::options::options_key()
        )
    })
}

/// [`revision()`] for mesh stages translated with `VICTORY_SHADER_MESH_HOIST`
/// on: only their entries are made again.
pub(super) fn mesh_revision() -> &'static str {
    static REV: OnceLock<String> = OnceLock::new();
    REV.get_or_init(|| format!("{}{}", revision(), victory_vk::shader::mesh_hoist::KEY_SALT))
}

/// [`revision()`] or [`mesh_revision`] with `guard_simplify::KEY_SALT`: the
/// key of a stage the guard-tree pass rewrote (and, with no SPIR-V, the
/// mark that the pass left that stage as it was).
pub(super) fn guard_revision(mesh: bool) -> &'static str {
    use victory_vk::shader::guard_simplify::KEY_SALT;
    static REV: OnceLock<String> = OnceLock::new();
    static MESH: OnceLock<String> = OnceLock::new();
    if mesh {
        MESH.get_or_init(|| format!("{}{KEY_SALT}", mesh_revision()))
    } else {
        REV.get_or_init(|| format!("{}{KEY_SALT}", revision()))
    }
}
