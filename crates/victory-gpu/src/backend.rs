//! The host backend seam: `VICTORY_BACKEND=d3d12|vk`, read once, at the
//! first use of the host device (the title's `D3D12XboxCreateDevice` path:
//! [`crate::host::host`]). Unset or anything else: Vulkan in a build with the
//! `vk` feature (the default build), D3D12 without it; `d3d12` asks for the
//! D3D12 host.
//!
//! `vk` makes victory-vk's backend instead. Until the frontend is wired to
//! it (the integration step after the work packages,
//! victory-notes/vk/WORK-PACKAGES.md), a `vk` run has no D3D12 host: the
//! title's lists do not execute, as on a PC without a D3D12 device.

use std::sync::OnceLock;

/// Which host backend this process runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Backend {
    D3d12,
    Vk,
}

/// What `VICTORY_BACKEND` unset means: Vulkan in a build with the `vk`
/// feature (Stage 0 cleanup), D3D12 without it. `VICTORY_BACKEND=d3d12` still
/// selects the D3D12 host.
pub(crate) const DEFAULT: Backend = if cfg!(feature = "vk") {
    Backend::Vk
} else {
    Backend::D3d12
};

/// The backend, read from `VICTORY_BACKEND` once.
pub(crate) fn selected() -> Backend {
    static SELECTED: OnceLock<Backend> = OnceLock::new();
    *SELECTED.get_or_init(|| match std::env::var("VICTORY_BACKEND").as_deref() {
        Ok("vk") => Backend::Vk,
        Ok("d3d12") => Backend::D3d12,
        Err(_) => DEFAULT,
        Ok(other) => {
            tracing::warn!(
                value = other,
                "VICTORY_BACKEND: not d3d12 or vk; using the default"
            );
            DEFAULT
        }
    })
}

#[cfg(feature = "vk")]
static VK: OnceLock<Option<victory_vk::backend::Backend>> = OnceLock::new();

/// The vk backend if it already exists: never makes it (a kernel write into
/// title memory is announced to its engine only once there is one; WP-M20e).
#[cfg(feature = "vk")]
pub(crate) fn vk_if_made() -> Option<&'static victory_vk::backend::Backend> {
    VK.get().and_then(|b| b.as_ref())
}

/// Functions given the vk backend's memory engine once it exists (S6:
/// victory-hle's xmem registers at init, WP-M7). One registered after the
/// backend exists is called at once; each is called once. Built with or
/// without the `vk` feature, so victory-hle needs no feature of its own;
/// without it (or with D3D12 selected) the hooks are never called.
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
    #[cfg(feature = "vk")]
    if let Some(Some(b)) = VK.get() {
        drop(hooks);
        f(b.engine.clone());
        return;
    }
    hooks.push(f);
    ENGINE_HOOKS_PENDING.store(true, std::sync::atomic::Ordering::Release);
}

/// The translator's host wave under vk: the card's widest subgroup, as the
/// D3D12 host gives `WaveLaneCountMax` when it makes its device (which never
/// happens under vk). Without it the translator's host wave is 0 and console
/// wave64 compute programs never get their 32-lane forms (rung 1, run 1114:
/// compute 926c46bab3b86bd6 translated on D3D12, refused under vk).
#[cfg(feature = "vk")]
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
    // Wave 19C (`VICTORY_SHADER_W19C_OPT` bit HOST, opt-in, `w19c::HOST`): the
    // card's vendor, as the D3D12 host says it (`host.rs`). On NVIDIA the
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
    #[cfg(windows)]
    crate::host::HOST_MAX_WAVE.store(lanes, std::sync::atomic::Ordering::Relaxed);
    tracing::info!(
        lanes,
        "vk: the translator's host wave (the card's widest subgroup)"
    );
}

/// victory-vk's backend (made on first call when `vk` is selected).
#[cfg(feature = "vk")]
pub(crate) fn vk() -> Option<&'static victory_vk::backend::Backend> {
    let b = VK.get_or_init(|| {
        if selected() != Backend::Vk {
            return None;
        }
        crate::gate::card("backend::vk()");
        // r1x (run 1150): a stall with no device loss names its threads.
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::hang::start();
        // Stage 4A Phase 2: before `Backend::new` (makes the record buffers)
        // and the first translation (the push blocks and cache keys differ).
        victory_vk::bda::set_enabled(crate::vkpipe::bda_records_on());
        let cfg = victory_vk::backend::Config {
            vvl: std::env::var_os("VICTORY_VK_VVL").is_some_and(|v| v == "1"),
            // The title's own heap size (one host slot per title slot) and
            // the null slot past it that view indices clamp to (r1u).
            heap_slots: victory_vk::desc::HOST_VIEW_SLOTS,
            sampler_slots: 4096,
            // `VICTORY_VK_COMPILE_THREADS=n` (main 12-03, run 1181: title
            // threads waited ~1.1 s per pipeline at the world load). Default
            // scales to available parallelism (10 on a 12-thread CPU).
            compile_threads: std::env::var("VICTORY_VK_COMPILE_THREADS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&n| n > 0)
                .unwrap_or_else(|| {
                    std::thread::available_parallelism().map_or(8, |n| n.get().saturating_sub(2).max(4))
                }),
            // Beside the D3D12 pipeline library, never in %TEMP%.
            cache_dir: crate::pipeline::library::dir()
                .map(|d| d.join("vk"))
                .unwrap_or_else(|| std::path::PathBuf::from("victory-vk-cache")),
            staging_slab: 64 << 20,
            staging_slabs: 8,
            fence_slots: 4096,
        };
        match std::panic::catch_unwind(|| victory_vk::backend::Backend::new(&cfg)) {
            Ok(Ok(b)) => {
                set_host_wave(&b);
                // Runs 1116/1117: the rung exe went out without the library;
                // every pipeline whose SPIR-V was not cached was refused, said
                // only per PSO among the first 16 warnings. Say it once, loudly.
                if let Err(e) = victory_vk::shader::dxil::Library::shared() {
                    tracing::error!(
                        error = %e,
                        "vk: no dxil-spirv: every pipeline whose SPIR-V is not cached is refused \
                         (dxil-spirv-c-shared.dll beside the exe, or VICTORY_DXIL_SPIRV)"
                    );
                }
                Some(b)
            }
            Ok(Err(e)) => {
                tracing::error!(error = %e, "VICTORY_BACKEND=vk: no Vulkan backend; command lists will not run");
                None
            }
            Err(_) => {
                tracing::error!("VICTORY_BACKEND=vk: the Vulkan backend is a skeleton (not built yet); command lists will not run");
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
    #[test]
    fn unset_is_the_build_default() {
        // The process-wide choice is read once; in the test process the
        // variable is not set (gpu-test.sh / the CPU set never set it).
        // Vulkan with the `vk` feature (on by default), else D3D12.
        if std::env::var_os("VICTORY_BACKEND").is_none() {
            let want = if cfg!(feature = "vk") {
                super::Backend::Vk
            } else {
                super::Backend::D3d12
            };
            assert_eq!(super::selected(), want);
        }
    }
}
