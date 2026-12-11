//! The Vulkan backend as the default (D3D12 Stage 0 cleanup).
//!
//! `victory-gpu` and `victory-vk` read their own switches with the proven
//! values as defaults, so a bare `victory run` needs no environment. Two
//! switches are also read by other crates straight from the environment
//! (`victory-shader`'s `emit::hw_rt` and its translation cache key,
//! `victory-hle`'s xmem ring): `VICTORY_BACKEND` and `VICTORY_VK_HW_RT`.
//! They are exported here, once, before anything reads them, so every crate
//! sees the same choice and a bare run keys its shader cache exactly as a run
//! that sets them (`VICTORY_BACKEND=vk VICTORY_VK_HW_RT=1`) does.
//!
//! An explicit value always wins: `VICTORY_BACKEND=d3d12` keeps the D3D12
//! host (and then `VICTORY_VK_HW_RT` is left alone), `VICTORY_VK_HW_RT=0`
//! turns ray tracing off.

/// What to set in the environment, given what is set: `(name, value)` pairs
/// for the variables that are unset. A build without the `vk` feature sets
/// nothing (D3D12 is its only backend).
pub fn missing(
    vk_feature: bool,
    backend: Option<&str>,
    hw_rt: Option<&str>,
) -> Vec<(&'static str, &'static str)> {
    let mut out = Vec::new();
    if !vk_feature {
        return out;
    }
    if backend.is_none() {
        out.push(("VICTORY_BACKEND", "vk"));
    }
    if hw_rt.is_none() && matches!(backend, None | Some("vk")) {
        out.push(("VICTORY_VK_HW_RT", "1"));
    }
    out
}

/// Exports the defaults of [`missing`] into this process's environment.
/// Call it first thing in a command that runs the title (before any thread
/// of ours reads the environment).
pub fn export_defaults() {
    let get = |k: &str| std::env::var(k).ok().filter(|v| !v.trim().is_empty());
    let backend = get("VICTORY_BACKEND");
    let vk_hw_rt = get("VICTORY_VK_HW_RT");
    // Alias `VICTORY_HW_RT` -> `VICTORY_VK_HW_RT` when the vk-specific var is
    // unset (used by external bench harnesses such as actiVIty).
    if vk_hw_rt.is_none()
        && let Some(alias) = get("VICTORY_HW_RT")
    {
        // SAFETY: called at the start of `main`'s command dispatch, before
        // any thread of ours reads or writes the environment.
        unsafe { std::env::set_var("VICTORY_VK_HW_RT", alias.trim()) };
    }
    let hw_rt = get("VICTORY_VK_HW_RT");
    for (k, v) in missing(cfg!(feature = "vk"), backend.as_deref(), hw_rt.as_deref()) {
        // SAFETY: called at the start of `main`'s command dispatch, before
        // any thread of ours reads or writes the environment.
        unsafe { std::env::set_var(k, v) };
    }
    // Under Vulkan, disable D3D12-only CLWB write-back recording/dirty tracking
    // by default (saves ~98k hook calls/s, runs 2050..2094).
    if cfg!(feature = "vk") && matches!(backend.as_deref(), None | Some("vk")) {
        for k in ["VICTORY_CLWB_RECORD", "VICTORY_CLWB_DIRTY"] {
            if get(k).is_none() {
                // SAFETY: same single-threaded startup window as above.
                unsafe { std::env::set_var(k, "0") };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::missing;

    #[test]
    fn a_bare_run_gets_vulkan_with_ray_tracing() {
        assert_eq!(
            missing(true, None, None),
            vec![("VICTORY_BACKEND", "vk"), ("VICTORY_VK_HW_RT", "1")]
        );
    }

    #[test]
    fn explicit_values_win() {
        assert_eq!(missing(true, Some("vk"), Some("0")), vec![]);
        assert_eq!(
            missing(true, Some("vk"), None),
            vec![("VICTORY_VK_HW_RT", "1")]
        );
        assert_eq!(
            missing(true, None, Some("0")),
            vec![("VICTORY_BACKEND", "vk")]
        );
        // D3D12 asked for: nothing is set, not even ray tracing.
        assert_eq!(missing(true, Some("d3d12"), None), vec![]);
    }

    #[test]
    fn without_the_vk_feature_nothing_is_set() {
        assert_eq!(missing(false, None, None), vec![]);
    }
}
