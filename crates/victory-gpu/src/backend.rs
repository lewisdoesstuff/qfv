//! The Vulkan backend's life in this process: made once, on first use
//! ([`vk`]), and handed to whoever asks. Vulkan (victory-vk) is the only host
//! there is; the title's D3D12.X objects are run on it directly.
//!
//! `VICTORY_BACKEND` is not a choice: `apps/victory` exports `vk` (the shader
//! translator keys its cache on it) and any other value only gets a warning.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// A CPU-only test process wants no card ([`disable_vk_for_tests`]).
static TEST_NO_VK: AtomicBool = AtomicBool::new(false);

/// Disables the Vulkan backend for the rest of the process (used by CPU-only
/// unit tests in downstream crates so they never touch the card or attach the
/// real memory engine).
#[doc(hidden)]
pub fn disable_vk_for_tests() {
    TEST_NO_VK.store(true, Relaxed);
}

/// Whether the backend may run in this process: always, but in a test
/// process that turned it off. One relaxed load, for the hot paths that ask.
#[inline]
pub(crate) fn on() -> bool {
    !TEST_NO_VK.load(Relaxed)
}

static VK: OnceLock<Option<victory_vk::backend::Backend>> = OnceLock::new();

/// The vk backend if it already exists: never makes it (a kernel write into
/// title memory is announced to its engine only once there is one; WP-M20e).
pub(crate) fn vk_if_made() -> Option<&'static victory_vk::backend::Backend> {
    VK.get().and_then(|b| b.as_ref())
}

/// Functions given the vk backend's memory engine once it exists (S6:
/// victory-hle's xmem registers at init, WP-M7). One registered after the
/// backend exists is called at once; each is called once.
pub type EngineHook = fn(std::sync::Arc<victory_mem::Engine>);
static ENGINE_HOOKS: std::sync::Mutex<Vec<EngineHook>> = std::sync::Mutex::new(Vec::new());
/// Wave 26: fast-path flag so `backend::vk()` (called millions of times/sec
/// from `sync_pages` / `copy_views`) does not lock `ENGINE_HOOKS` once the
/// startup hooks have drained.
static ENGINE_HOOKS_PENDING: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Registers `f` to receive the vk memory engine (see [`ENGINE_HOOKS`]).
pub fn on_vk_engine(f: EngineHook) {
    let mut hooks = ENGINE_HOOKS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(Some(b)) = VK.get() {
        drop(hooks);
        f(b.engine.clone());
        return;
    }
    hooks.push(f);
    ENGINE_HOOKS_PENDING.store(true, std::sync::atomic::Ordering::Release);
}

/// The host's widest wave as given to the translator
/// (`victory_shader::emit::set_host_max_wave`; 0 until the backend is made),
/// for a translator DLL, which keeps its own copy (`crate::reload`).
pub(crate) static HOST_MAX_WAVE: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

/// The translator's host wave: the card's widest subgroup (D3D12's
/// `WaveLaneCountMax`). Without it the translator's host wave is 0 and console
/// wave64 compute programs never get their 32-lane forms (rung 1, run 1114:
/// compute 926c46bab3b86bd6 translated on D3D12, refused under vk).
fn set_host_wave(b: &victory_vk::backend::Backend) {
    use ash::vk;
    let mut v13 = vk::PhysicalDeviceVulkan13Properties::default();
    let mut v12 = vk::PhysicalDeviceVulkan12Properties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut v13)
        .push_next(&mut v12);
    // SAFETY: a plain query of the backend's physical device; `v13` and `v12` outlive it.
    unsafe {
        b.dev
            .instance
            .get_physical_device_properties2(b.dev.pdev, &mut p2)
    };
    let vendor = p2.properties.vendor_id;
    let lanes = v13.max_subgroup_size;
    victory_shader::emit::set_host_max_wave(lanes);
    // Its programs are SPIR-V: the DXIL only names them (no DXC passes over
    // it), and the module lowered for it is the one the SPIR-V is written from.
    victory_shader::emit::set_spirv_host(true);
    // AMD (12-16): quad-derivative compute programs name the KHR extension
    // the device enables on a card that is not NVIDIA's (in the translation
    // settings only then: NVIDIA's keys and SPIR-V are unchanged).
    let khr_derivatives = vendor != victory_vk::device::NVIDIA;
    victory_shader::emit::set_host_khr_derivatives(khr_derivatives);
    if khr_derivatives {
        tracing::info!(
            vendor = format_args!("{vendor:#x}"),
            "vk: compute derivatives as SPV_KHR_compute_shader_derivatives (not an NVIDIA card)"
        );
    }
    // Wave 19C (`VICTORY_SHADER_W19C_OPT` bit HOST, opt-in, `w19c::HOST`): the
    // card's vendor. On NVIDIA the
    // translator's `host_float` default forms then apply under vk too (bare
    // FMax/FMin, which NVIDIA orders -0 below +0 as the console does). Unset
    // or without the bit: never said, as before (the spelled-out forms).
    // Wave 21A: only where the device keeps signed zeros, infinities and NaNs
    // on request (Vulkan 1.2 float controls); the direct emitter then declares
    // SignedZeroInfNanPreserve 32 in those modules, and DenormFlushToZero 32
    // (the console's mode) where the device has it too. Run 2084 had the bare
    // forms without float controls and lit the house black; no unit case on
    // the card has reproduced why (Wave 21A notes).
    if victory_shader::emit::w19c::opt() & victory_shader::emit::w19c::HOST != 0 {
        use victory_shader::emit_spirv::options::{FTZ_F32, PRESERVE_F32};
        let preserve32 = v12.shader_signed_zero_inf_nan_preserve_float32 != 0;
        let ftz32 = v12.shader_denorm_flush_to_zero_float32 != 0
            && v12.denorm_behavior_independence != vk::ShaderFloatControlsIndependence::NONE;
        let bits = if preserve32 { PRESERVE_F32 } else { 0 } | if ftz32 { FTZ_F32 } else { 0 };
        victory_shader::emit_spirv::options::set_float_controls(bits);
        // FTZ only where the device has it (run 2090: the RTX 5070 Ti does
        // not; it flushes f32 denormals at arithmetic anyway, as the card test
        // shows), so it is not required for the bare forms.
        victory_shader::emit::set_host_nvidia(vendor == 0x10DE && preserve32);
        tracing::info!(
            vendor = format_args!("{vendor:#x}"),
            preserve32,
            ftz32,
            ftz_float32 = v12.shader_denorm_flush_to_zero_float32,
            denorm_independence = ?v12.denorm_behavior_independence,
            "vk: the translator's host vendor (bare FMax/FMin only with float controls)"
        );
    }
    let reconverge = b.dev.maximal_reconvergence();
    victory_shader::emit_spirv::options::set_reconverge(reconverge);
    let float16 = b.dev.feats.v12.shader_float16 == vk::TRUE;
    victory_shader::emit_spirv::options::set_float16(float16);
    HOST_MAX_WAVE.store(lanes, std::sync::atomic::Ordering::Relaxed);
    tracing::info!(
        lanes,
        reconverge,
        float16,
        "vk: the translator's host wave (the card's widest subgroup); helper lanes promised in pixel wave loops"
    );
}

/// victory-vk's backend, made on the first call; `None` if this PC cannot
/// make it (said once in the log; the title's lists then do not run).
pub(crate) fn vk() -> Option<&'static victory_vk::backend::Backend> {
    let b = VK.get_or_init(|| {
        if !on() {
            return None;
        }
        if let Ok(asked) = std::env::var("VICTORY_BACKEND")
            && !matches!(asked.trim(), "" | "vk")
        {
            tracing::warn!(asked, "VICTORY_BACKEND is no longer a choice: Vulkan runs");
        }
        crate::gate::card("backend::vk()");
        // The host's topology first: every thread pool is sized from it
        // (`victory_mem::cpu`).
        crate::cores::init();
        // r1x (run 1150): a stall with no device loss names its threads.
        #[cfg(windows)]
        crate::hang::start();
        let cfg = victory_vk::backend::Config {
            vvl: std::env::var_os("VICTORY_VK_VVL").is_some_and(|v| v == "1"),
            // The title's own heap size (one host slot per title slot) and
            // the null slot past it that view indices clamp to (r1u).
            heap_slots: victory_vk::desc::HOST_VIEW_SLOTS,
            sampler_slots: 4096,
            // `VICTORY_VK_COMPILE_THREADS=n` (main 12-03, run 1181: title
            // threads waited ~1.1 s per pipeline at the world load). Default
            // scales to the host's topology (10 on a 12-thread CPU: the
            // background's processors less 2, 4 to 16;
            // `victory_mem::cpu`).
            compile_threads: crate::cores::threads(victory_mem::cpu::Pool::Compile),
            // The runtime's pipeline folder, never in %TEMP%.
            cache_dir: crate::pipeline::cache_dir::dir()
                .map(|d| d.join("vk"))
                .unwrap_or_else(|| std::path::PathBuf::from("victory-vk-cache")),
            staging_slab: 64 << 20,
            staging_slabs: 8,
            fence_slots: 4096,
            // What DLSS (Streamline) needs of the device; empty without
            // `VICTORY_DLSS=1`, and then the device is made as before.
            device_extra: crate::streamline::device_extra(),
            // Wave B (`VICTORY_HDR`): HDR10 output and the display's levels;
            // `None` (SDR) leaves the device's extension set as before.
            hdr: crate::hdr::backend_levels(),
        };
        let made = std::panic::catch_unwind(|| victory_vk::backend::Backend::new(&cfg));
        // The card lacks what DLSS asked for: made without it, DLSS off.
        let made = match made {
            Ok(Err(e))
                if !cfg.device_extra.is_empty()
                    && e.to_string().contains(victory_vk::device::extra::REFUSED) =>
            {
                crate::streamline::device_refused(&e.to_string());
                let plain = victory_vk::backend::Config {
                    device_extra: Default::default(),
                    ..cfg.clone()
                };
                std::panic::catch_unwind(|| victory_vk::backend::Backend::new(&plain))
            }
            other => other,
        };
        match made {
            Ok(Ok(b)) => {
                set_host_wave(&b);
                crate::streamline::device_made(&b.dev);
                Some(b)
            }
            Ok(Err(e)) => {
                tracing::error!(error = %e, "no Vulkan backend; command lists will not run");
                None
            }
            Err(_) => {
                tracing::error!("making the Vulkan backend panicked; command lists will not run");
                None
            }
        }
    });
    // The engine hooks run after the backend is published (never inside
    // its OnceLock: a hook may call back into this).
    if let Some(b) = b
        && ENGINE_HOOKS_PENDING.load(std::sync::atomic::Ordering::Acquire)
    {
        let hooks = {
            let mut g = ENGINE_HOOKS.lock().unwrap_or_else(|e| e.into_inner());
            ENGINE_HOOKS_PENDING.store(false, std::sync::atomic::Ordering::Release);
            std::mem::take(&mut *g)
        };
        for f in hooks {
            f(b.engine.clone());
        }
    }
    b.as_ref()
}

#[cfg(test)]
mod tests {
    /// Vulkan is the backend, whatever `VICTORY_BACKEND` says.
    #[test]
    fn vulkan_is_the_backend() {
        assert!(super::on());
    }
}
