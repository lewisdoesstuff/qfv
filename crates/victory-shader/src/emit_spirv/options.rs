//! T3.4 switches of the direct SPIR-V path (the vk backend's only one), each default off and
//! in `TRANSLATION_SWITCHES`:
//! - P2 `VICTORY_SHADER_F16_NATIVE` (on by default when the device has `shaderFloat16`; `=0`/`off`
//!   to disable): packed console f16 math (`v_pk_add_f16`, `v_pk_mul_f16`, `v_pk_fma_f16`) as
//!   native `f16vec2` SPIR-V ([`PACKED_F16`]). The host reports `shaderFloat16` via
//!   [`set_float16`] (defaults to `true` for offline tools/tests).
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

static DEVICE_FLOAT16: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether the host's device supports `shaderFloat16` (default `true` for offline tools/tests;
/// `victory-gpu` sets it from `v12.shader_float16 != 0`).
pub fn set_float16(on: bool) {
    DEVICE_FLOAT16.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// See [`set_float16`].
pub fn device_float16() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_FLOAT16.get() {
        return on;
    }
    DEVICE_FLOAT16.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`device_float16`], for its thread only.
    pub(crate) static TEST_FLOAT16: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// `VICTORY_SHADER_F16_NATIVE` (P2; on by default when the device has `shaderFloat16`,
/// `=0`/`off` to disable), or this program's override (P4, still gated by `device_float16()`).
pub fn f16_native() -> bool {
    if !device_float16() {
        return false;
    }
    let global = f16_native_env();
    crate::emit::overrides::current()
        .and_then(|o| o.f16_native)
        .unwrap_or(global)
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`robust_narrow`], for its thread only.
    pub(crate) static TEST_NARROW: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_VK_ROBUST_NARROW=1` (P3; `victory-vk` reads it too, for the pipeline), or this
/// program's override (P4).
pub fn robust_narrow() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_NARROW.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let global = *ON
        .get_or_init(|| std::env::var("VICTORY_VK_ROBUST_NARROW").is_ok_and(|v| v.trim() == "1"));
    crate::emit::overrides::current()
        .and_then(|o| o.robust_narrow)
        .unwrap_or(global)
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`skip_edges`], for its thread only.
    pub(crate) static TEST_SKIP_EDGES: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// H19 (`VICTORY_SHADER_SKIP_EDGES`, on unless `=0`/`off`; H17c-2's `skip_empty_edges`,
/// ported from ka1qux/clancy-larp 0d66ded): empty forward edge blocks into joins are left
/// out before structurizing (`bitcode::Module::skip_empty_edges`), so a loop whose exits all
/// lead to one join has one exit block. Exact (no instruction moves); a structurizer refusal
/// undoes it.
pub fn skip_edges() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_SKIP_EDGES.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_SHADER_SKIP_EDGES").map_or(true, |v| {
            let v = v.trim();
            !(v == "0" || v.eq_ignore_ascii_case("off"))
        })
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`vec_bda`], for its thread only.
    pub(crate) static TEST_VEC_BDA: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// `VICTORY_SHADER_VEC_BDA` (on unless `=0`/`off`): vectorizes contiguous 32-bit
/// `rawBufferLoad`/`bufferLoad` and `rawBufferStore`/`bufferStore` on BDA root views
/// (`PhysicalStorageBuffer`) into single `uvec4` (128-bit) or `uvec2` (64-bit) loads/stores.
pub fn vec_bda() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_VEC_BDA.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_SHADER_VEC_BDA").map_or(true, |v| {
            let v = v.trim();
            !(v == "0" || v.eq_ignore_ascii_case("off"))
        })
    })
}

fn on_unless_off_env(var: &'static str) -> bool {
    std::env::var(var).map_or(true, |v| {
        let v = v.trim();
        !(v == "0" || v.eq_ignore_ascii_case("off"))
    })
}

#[cfg(test)]
thread_local! {
    /// Per-thread test override for [`barrier_uav_reach`].
    pub(crate) static TEST_BARRIER_UAV_REACH: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// Per-thread test override for [`ro_ssbo`].
    pub(crate) static TEST_RO_SSBO: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// Per-thread test override for [`quad_swizzle_fast`].
    pub(crate) static TEST_QUAD_SWIZZLE_FAST: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// Per-thread test override for [`vec_ssbo`].
    pub(crate) static TEST_VEC_SSBO: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// Per-thread test override for [`lds_guard_coalesce`].
    pub(crate) static TEST_LDS_GUARD_COALESCE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// Per-thread test override for [`lds_read_coalesce`].
    pub(crate) static TEST_LDS_READ_COALESCE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// `VICTORY_SHADER_BARRIER_UAV_REACH` (on unless `=0`/`off`): per-barrier CFG
/// forward/backward reachability for the UAV-global fence bit (`bit 1`) on `s_barrier`.
/// Barriers that have no reachable prior UAV write or no reachable subsequent UAV access
/// emit a workgroup-only barrier instead of `Scope::Device` (`MEMBAR.GPU`).
pub fn barrier_uav_reach() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_BARRIER_UAV_REACH.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_unless_off_env("VICTORY_SHADER_BARRIER_UAV_REACH"))
}

/// `VICTORY_SHADER_RO_SSBO` (on unless `=0`/`off`): decorates `HEAP_SSBO_VAR` with
/// `NonWritable` and drops `Aliased` when the shader performs zero heap writes/atomics.
pub fn ro_ssbo() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RO_SSBO.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_unless_off_env("VICTORY_SHADER_RO_SSBO"))
}

/// `VICTORY_SHADER_QUAD_SWIZZLE_FAST` (on unless `=0`/`off`): lowers constant quad-mode
/// `ds_swizzle_b32` broadcast/swap/identity patterns directly to a single
/// `quadReadLaneAt` / `quadOp` / value instead of 4× broadcast + select.
pub fn quad_swizzle_fast() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_QUAD_SWIZZLE_FAST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_unless_off_env("VICTORY_SHADER_QUAD_SWIZZLE_FAST"))
}

/// `VICTORY_SHADER_VEC_SSBO` (on unless `=0`/`off`): vectorizes contiguous 32-bit
/// room-checked root buffer loads (`Access::BdaRoom`) behind a single wrap-free bounds check
/// using `PhysicalStorageBuffer` loads with explicit `Aligned 4|8|16` (from DXIL `raw_align`).
///
/// NOTE (NVIDIA 595.99 alignment safety): `HEAP_SSBO_VAR` (`Access::Ssbo` at set 0 binding 0)
/// is intentionally NOT vectorized via `Block { uvec4[] }` / `Block { uvec2[] }` because
/// `victory_vk::desc::heap` packs raw title GPU VAs without 16B/8B alignment (real runs log
/// 410k-513k `misaligned_ssbo_ro` descriptors, e.g. `0x3a9f56f14`), and SPIR-V exposes no
/// descriptor base VA to check dynamically.
pub fn vec_ssbo() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_VEC_SSBO.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_unless_off_env("VICTORY_SHADER_VEC_SSBO"))
}

/// `VICTORY_SHADER_LDS_GUARD_COALESCE` (on unless `=0`/`off`): coalesces consecutive
/// bounds-checked LDS store blocks that share the same guard predicate.
pub fn lds_guard_coalesce() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LDS_GUARD_COALESCE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_unless_off_env("VICTORY_SHADER_LDS_GUARD_COALESCE"))
}

/// `VICTORY_SHADER_LDS_READ_COALESCE` (on unless `=0`/`off`): coalesces multi-dword
/// `ds_read` (`b64`/`b96`/`b128`/`read2`) bounds checks into a single wrap-free fast-path
/// check with contiguous unchecked loads, falling back to per-dword clamped loads on
/// partial-OOB or 32-bit address wrap.
///
/// Verified on RTX 5070 Ti (`#3344` vs `#3345` dense downtown 4K `city-dense-drive`):
/// `9f017d90` runs faster at `0.252 ms/call` (`19.1%`) vs `0.277 ms/call` (`21.4%`) off.
pub fn lds_read_coalesce() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LDS_READ_COALESCE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_unless_off_env("VICTORY_SHADER_LDS_READ_COALESCE"))
}

/// What the direct emitter's output depends on beyond the DXIL the host keys its SPIR-V cache
/// by: empty with every switch off, so existing keys stay. (H19's CBV row loads are keyed by
/// the host's `RootLayout::key_bytes`, from `SpirvLayout::{root_cbv_a16, cbv_vec4}`.)
pub fn options_key() -> String {
    let mut k = String::new();
    // H19: on by default; `=0` keeps the key of before.
    if skip_edges() {
        k.push_str(" skip-edges=1");
    }
    if vec_bda() {
        k.push_str(" vec-bda=1");
    }
    if barrier_uav_reach() {
        k.push_str(" barrier-uav-reach=1");
    }
    if ro_ssbo() {
        k.push_str(" ro-ssbo=1");
    }
    if quad_swizzle_fast() {
        k.push_str(" quad-swizzle-fast=1");
    }
    if vec_ssbo() {
        k.push_str(" vec-ssbo=3");
    }
    if lds_guard_coalesce() {
        k.push_str(" lds-guard-coalesce=1");
    }
    if lds_read_coalesce() {
        k.push_str(" lds-read-coalesce=2");
    }
    if f16_native_global() {
        k.push_str(" f16-native=1");
    }
    if crate::emit::bitcode::barriers::lds_barrier_opt() {
        k.push_str(" lds-barrier-opt=1");
    }
    if crate::emit::wave64_per_lane() {
        k.push_str(" wave64-per-lane=1");
    }
    if crate::emit::slot_base_push() {
        k.push_str(" slot-base-push=1");
    }
    if robust_narrow() {
        k.push_str(" robust-narrow=1");
    }
    // Wave 19C (`emit::w19c`): on by default; `=0` keeps every key.
    match crate::emit::w19c::opt() {
        0 => {}
        bits => k.push_str(&format!(" w19c-opt={bits}")),
    }
    // Wave 21A: only when a module declares float controls, so every other key stays.
    if module_float_controls() != 0 {
        k.push_str(&format!(" fctrl={}", module_float_controls()));
    }
    if reconverge() {
        k.push_str(" reconverge=1");
    }
    if ray_guard() {
        k.push_str(" ray-guard=1");
    }
    // The passes over the finished program (`crate::ssa`): on by default; `=0` keeps every key.
    k.push_str(&crate::ssa::settings_key());
    k
}

/// Float-control bit (Wave 21A): `SignedZeroInfNanPreserve 32`.
pub const PRESERVE_F32: u32 = 2;
/// Float-control bit (Wave 21A): `DenormFlushToZero 32`, as the console's float mode (192:
/// f32 denormals flushed on input and output; `valu_tests::host_float::host_denormals_probe`).
pub const FTZ_F32: u32 = 0x20;

static DEVICE_FLOAT_CONTROLS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Wave 21A: the float controls the vk host's device honours ([`PRESERVE_F32`]:
/// `shaderSignedZeroInfNanPreserveFloat32`; [`FTZ_F32`]: `shaderDenormFlushToZeroFloat32` with
/// a denormal mode settable for 32 bits alone). Unset: none.
pub fn set_float_controls(bits: u32) {
    DEVICE_FLOAT_CONTROLS.store(bits, std::sync::atomic::Ordering::Relaxed);
}

/// See [`set_float_controls`].
pub fn device_float_controls() -> u32 {
    #[cfg(test)]
    if let Some(bits) = TEST_FLOAT_CONTROLS.get() {
        return bits;
    }
    DEVICE_FLOAT_CONTROLS.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// Tests: [`device_float_controls`] on this thread, whatever the host said.
    pub(crate) static TEST_FLOAT_CONTROLS: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_SHADER_W21A_FCTRL`: which float controls the bare forms may declare (a mask of
/// [`PRESERVE_F32`] and [`FTZ_F32`], for A/B); unset: both.
fn wanted_float_controls() -> u32 {
    static BITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *BITS.get_or_init(|| {
        std::env::var("VICTORY_SHADER_W21A_FCTRL")
            .ok()
            .and_then(|v| {
                let v = v.trim();
                match v.strip_prefix("0x") {
                    Some(h) => u32::from_str_radix(h, 16).ok(),
                    None => v.parse().ok(),
                }
            })
            .unwrap_or(PRESERVE_F32 | FTZ_F32)
            & (PRESERVE_F32 | FTZ_F32)
    })
}

/// Wave 21A: the float controls every module declares where the lowering writes
/// `host_float`'s bare FMax/FMin forms (`MAX_MIN`, `MED3`; vk sets them only with
/// `w19c::HOST`): those the device honours, of [`wanted_float_controls`]. Without them Vulkan
/// lets the driver assume no NaN, infinity or signed zero, and keep or flush f32 denormals as
/// it likes, where the spelled-out forms pinned the console's results with integer tests (run
/// 2084, bare forms without float controls, lit the house black; on the card, the forms differ
/// only in a denormal a min/max passes to a store:
/// `valu_tests::host_float::gpu_host_float_forms_give_the_spelled_out_bits_on_the_direct_path`). 0
/// otherwise, as before.
pub fn module_float_controls() -> u32 {
    if crate::emit::bare_max_min() {
        #[cfg(test)]
        if TEST_FLOAT_CONTROLS.get().is_some() {
            return device_float_controls();
        }
        device_float_controls() & wanted_float_controls()
    } else {
        0
    }
}

static DEVICE_RECONVERGE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the host's device has `VK_KHR_shader_maximal_reconvergence` on, in a driver that can
/// be asked for it (`victory_vk::device::Device::maximal_reconvergence`).
pub fn set_reconverge(on: bool) {
    DEVICE_RECONVERGE.store(on, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`reconverge`], for its thread only.
    pub(crate) static TEST_RECONVERGE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Whether a pixel program with a loop that asks other lanes something declares
/// `MaximallyReconvergesKHR` (where the device has it; `VICTORY_SHADER_RECONVERGE=0`: never).
///
/// The console's pixel loops go round until a lane reads its own value from the first one, helper
/// lanes with the rest: they keep the quad whole for the texture reads inside. Vulkan lets a driver
/// count helper lanes as inactive in subgroup operations, and what an inactive lane reads is
/// undefined, so it may never leave. This mode is the promise that they take part. (To let a helper
/// lane read its own value instead would end its loop in the first round, and the live lanes would
/// lose their derivatives in the later ones.) NVIDIA's driver (595) counts them in with or without
/// it and makes the same code of both. AMD's own compiler (LLPC) breaks every program that
/// declares it, and lets helper lanes leave such a loop without it: each round reads the first of
/// the lanes still in the loop (`v_readfirstlane` under `exec`) and takes the lanes that match out.
///
/// A program whose blocks join in a way the mode forbids goes without it (`super::reconverge`).
pub fn reconverge() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RECONVERGE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    DEVICE_RECONVERGE.load(std::sync::atomic::Ordering::Relaxed)
        && *ON.get_or_init(|| {
            std::env::var("VICTORY_SHADER_RECONVERGE").map_or(true, |v| v.trim() != "0")
        })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`ray_guard`], for its thread only.
    pub(crate) static TEST_RAY_GUARD: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Whether a ray that Vulkan has no meaning for (not finite, or between two ends the wrong way
/// round) is made one that misses (`rayquery::guard`): on unless `VICTORY_SHADER_RAY_GUARD=0`.
pub fn ray_guard() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RAY_GUARD.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SHADER_RAY_GUARD").map_or(true, |v| v.trim() != "0"))
}

/// Whether `VICTORY_SHADER_F16_NATIVE` is enabled by environment (default ON unless `=0`/`off`).
fn f16_native_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_SHADER_F16_NATIVE").map_or(true, |v| {
            let v = v.trim();
            !(v == "0" || v.eq_ignore_ascii_case("off"))
        })
    })
}

/// Whether the global `VICTORY_SHADER_F16_NATIVE` setting is active on this device.
fn f16_native_global() -> bool {
    device_float16() && f16_native_env()
}

/// Whether native f16 may be on for some program (the global switch, or any per-program
/// override in `VICTORY_SHADER_OVERRIDES`), provided the device supports `shaderFloat16`.
#[allow(dead_code)]
pub(crate) fn f16_native_any() -> bool {
    device_float16() && (f16_native_env() || crate::emit::overrides::any_f16_native())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::overrides::{Override, with_override};

    #[test]
    fn f16_native_and_robust_narrow_respect_per_program_overrides() {
        let base_f16 = f16_native();
        let base_narrow = robust_narrow();
        assert!(
            base_f16,
            "f16_native should default ON when float16 is available"
        );

        with_override(
            Override {
                f16_native: Some(!base_f16),
                robust_narrow: Some(!base_narrow),
                ..Default::default()
            },
            || {
                assert_eq!(f16_native(), !base_f16);
                assert_eq!(robust_narrow(), !base_narrow);
            },
        );

        // Restored after override scope exits.
        assert_eq!(f16_native(), base_f16);
        assert_eq!(robust_narrow(), base_narrow);
    }

    #[test]
    fn f16_native_is_disabled_without_device_float16() {
        TEST_FLOAT16.set(Some(false));
        assert!(!f16_native());
        assert!(!f16_native_global());
        assert!(!f16_native_any());
        with_override(
            Override {
                f16_native: Some(true),
                ..Default::default()
            },
            || assert!(!f16_native()),
        );
        TEST_FLOAT16.set(None);
    }
}
