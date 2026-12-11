//! T3.4 switches of the direct SPIR-V path (`VICTORY_VK_DIRECT_SPIRV=1`), each default off and
//! in `TRANSLATION_SWITCHES`:
//! - P2 `VICTORY_SHADER_F16_NATIVE=1`: packed console f16 math (`v_pk_add_f16`, `v_pk_mul_f16`,
//!   `v_pk_fma_f16`) as native `f16vec2` SPIR-V ([`PACKED_F16`]). Set it only on a device with
//!   `shaderFloat16` (the device enables the feature where it exists; both of our cards have it).
//! - P3 `VICTORY_VK_ROBUST_NARROW=1`: each load from a bounded root view is clamped against
//!   `OpArrayLength` (zero past its end, as `robustBufferAccess2` reads), and a program whose
//!   bounded-view accesses are all such loads carries [`NARROW_MARKER`]; `victory-vk` then
//!   makes its stage without pipeline robustness (`shader/pipeline.rs`).
//!
//! The SPIR-V cache keys converted programs by their DXIL, which these switches leave alone:
//! the host adds [`options_key`] to its converter revision.

/// The private `dx.op` opcode of a packed f16 operation as the lowering hands it to this
/// emitter (only under `translate_spirv`, never in DXIL): operands `kind` (0 add, 1 mul,
/// 2 fma), `clamp` (0/1), then three packed `i32` words (the third unused but for fma).
pub const PACKED_F16: u32 = 0x5643_1600;

/// What a program whose bounded root views are only read, each read clamped, says in its
/// SPIR-V (`OpSourceExtension`): the host may drop pipeline robustness for its stage.
pub const NARROW_MARKER: &str = "victory-robust-narrow";

/// `VICTORY_SHADER_F16_NATIVE=1` (P2), or this program's override (P4).
pub fn f16_native() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let global = *ON
        .get_or_init(|| std::env::var("VICTORY_SHADER_F16_NATIVE").is_ok_and(|v| v.trim() == "1"));
    crate::emit::overrides::current()
        .and_then(|o| o.f16_native)
        .unwrap_or(global)
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`robust_narrow`], for its thread only.
    pub(crate) static TEST_NARROW: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_VK_ROBUST_NARROW=1` (P3; `victory-vk` reads it too, for the pipeline).
pub fn robust_narrow() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_NARROW.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_ROBUST_NARROW").is_ok_and(|v| v.trim() == "1"))
}

/// What the direct emitter's output depends on beyond the DXIL the host keys its SPIR-V cache
/// by: empty with every switch off, so existing keys stay.
pub fn options_key() -> String {
    let mut k = String::new();
    if f16_native_any() {
        k.push_str(" f16-native=1");
    }
    if robust_narrow() {
        k.push_str(" robust-narrow=1");
    }
    k.push_str(&crate::emit::overrides::settings_key());
    // Wave 19C (`emit::w19c`): on by default; `=0` keeps every key.
    match crate::emit::w19c::opt() {
        0 => {}
        bits => k.push_str(&format!(" w19c-opt={bits}")),
    }
    k
}

/// Whether native f16 may be on for some program (the switch, or any override).
fn f16_native_any() -> bool {
    std::env::var("VICTORY_SHADER_F16_NATIVE").is_ok_and(|v| v.trim() == "1")
}
