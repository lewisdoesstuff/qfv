//! The host backend seam: `VICTORY_BACKEND=d3d12|vk`, read once, at the
//! first use of the host device (the title's `D3D12XboxCreateDevice` path:
//! [`crate::host::host`]). Unset or anything else: D3D12, exactly as before.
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

/// The backend, read from `VICTORY_BACKEND` once.
pub(crate) fn selected() -> Backend {
    static SELECTED: OnceLock<Backend> = OnceLock::new();
    *SELECTED.get_or_init(|| match std::env::var("VICTORY_BACKEND").as_deref() {
        Ok("vk") => Backend::Vk,
        Ok("d3d12") | Err(_) => Backend::D3d12,
        Ok(other) => {
            tracing::warn!(
                value = other,
                "VICTORY_BACKEND: not d3d12 or vk; using d3d12"
            );
            Backend::D3d12
        }
    })
}

/// victory-vk's backend (made on first call when `vk` is selected).
#[cfg(feature = "vk")]
pub(crate) fn vk() -> Option<&'static victory_vk::backend::Backend> {
    static VK: OnceLock<Option<victory_vk::backend::Backend>> = OnceLock::new();
    VK.get_or_init(|| {
        if selected() != Backend::Vk {
            return None;
        }
        crate::gate::card("backend::vk()");
        let cfg = victory_vk::backend::Config {
            vvl: std::env::var_os("VICTORY_VK_VVL").is_some_and(|v| v == "1"),
            // The title's own heap size: one host slot per title slot.
            heap_slots: victory_vk::desc::TITLE_SLOTS,
            sampler_slots: 4096,
            compile_threads: 4,
            // Beside the D3D12 pipeline library, never in %TEMP%.
            cache_dir: crate::pipeline::library::dir()
                .map(|d| d.join("vk"))
                .unwrap_or_else(|| std::path::PathBuf::from("victory-vk-cache")),
            staging_slab: 64 << 20,
            staging_slabs: 8,
            fence_slots: 4096,
        };
        match std::panic::catch_unwind(|| victory_vk::backend::Backend::new(&cfg)) {
            Ok(Ok(b)) => Some(b),
            Ok(Err(e)) => {
                tracing::error!(error = %e, "VICTORY_BACKEND=vk: no Vulkan backend; command lists will not run");
                None
            }
            Err(_) => {
                tracing::error!("VICTORY_BACKEND=vk: the Vulkan backend is a skeleton (not built yet); command lists will not run");
                None
            }
        }
    })
    .as_ref()
}

#[cfg(test)]
mod tests {
    #[test]
    fn unset_is_d3d12() {
        // The process-wide choice is read once; in the test process the
        // variable is not set (gpu-test.sh / the CPU set never set it).
        if std::env::var_os("VICTORY_BACKEND").is_none() {
            assert_eq!(super::selected(), super::Backend::D3d12);
        }
    }
}
