//! Native DLL and ScriptHookVI / ViceHook `.asi` plugin loader.
//!
//! Two-phase loading:
//! 1. **Pre-map** (`load_pre_map`): runs before the title PE is mapped and
//!    before any QFV title hooks are installed. Loads native DLL mods from
//!    `<exe_dir>/mods/*.dll` (excluding proxy DLLs and post-map runtime SDKs).
//!    Automatically stands down QFV's built-in `mouselook`, `live_prompts`, and
//!    `gameinput` mouse capture when a pre-map input mod (such as
//!    `native_input.dll` from `jf-pc-native-controls`) is loaded or sets
//!    `LARP_MNK=0` / `LARP_CONTROLS=pad`.
//! 2. **Post-map, pre-entry** (`load_post_map`): runs after the title PE is
//!    mapped and imports are bound, right before `spawn_main`. Loads runtime
//!    SDK DLLs (`ScriptHookVI.dll`, `ViceHook.dll`) first, then `*.asi` plugins
//!    from `<exe_dir>/mods/`, `<exe_dir>/mods/shvi/plugins/`, and
//!    `<exe_dir>/scripts/`. Invokes optional `VictoryModInit` / `VertexModInit`
//!    exports once across all loaded mods from either phase.
//!
//! Safety switches:
//! - Automatically disabled when `VICTORY_BENCH`, `VICTORY_RUN_SAVES`, or
//!   `BENCH_ROUTE` is set, or when `VICTORY_MODS=0`/`off`/`false`.
//! - `VICTORY_MODS_DISABLED` accepts a comma- or semicolon-separated list of
//!   filenames (case-insensitive) to skip cleanly.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// System / graphics / input proxy DLLs that must NEVER be loaded as mods.
const PROXY_DLL_DENYLIST: &[&str] = &[
    "dxgi.dll",
    "d3d12.dll",
    "d3d11.dll",
    "dinput8.dll",
    "version.dll",
    "winmm.dll",
    "xinput1_3.dll",
    "xinput1_4.dll",
    "xinput9_1_0.dll",
    "vulkan-1.dll",
];

/// Runtime SDK DLLs loaded first in the post-map phase (in this exact order)
/// and skipped during pre-map discovery.
const POST_MAP_SDKS: &[&str] = &["scripthookvi.dll", "vicehook.dll"];

/// Returns the lowercase filename component of `name_or_path`.
fn lowercase_filename(name_or_path: &str) -> String {
    Path::new(name_or_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(name_or_path)
        .to_ascii_lowercase()
}

/// Whether `filename` is a proxy / Streamline / NGX DLL that must never be
/// loaded as a mod.
#[must_use]
pub fn is_proxy_dll(filename: &str) -> bool {
    let lower = lowercase_filename(filename);
    PROXY_DLL_DENYLIST.contains(&lower.as_str())
        || lower.starts_with("sl.")
        || lower.starts_with("nvngx_")
}

/// Whether `filename` is a post-map runtime SDK (`ScriptHookVI.dll`,
/// `ViceHook.dll`) that must be deferred to Phase 2.
#[must_use]
pub fn is_post_map_sdk(filename: &str) -> bool {
    let lower = lowercase_filename(filename);
    POST_MAP_SDKS.contains(&lower.as_str())
}

/// Pure enablement check: disabled under `VICTORY_BENCH`, `VICTORY_RUN_SAVES`,
/// `BENCH_ROUTE`, or `VICTORY_MODS=0`/`off`/`false`; enabled by default.
#[must_use]
pub fn mods_enabled_for_env(
    victory_mods: Option<&str>,
    victory_bench: Option<&str>,
    victory_run_saves: Option<&str>,
    bench_route: Option<&str>,
) -> bool {
    if victory_bench.is_some_and(|v| {
        let t = v.trim();
        !t.is_empty() && !matches!(t.to_ascii_lowercase().as_str(), "0" | "off" | "false")
    }) {
        return false;
    }
    if victory_run_saves.is_some_and(|v| !v.trim().is_empty()) {
        return false;
    }
    if bench_route.is_some_and(|v| !v.trim().is_empty()) {
        return false;
    }
    if victory_mods.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    }) {
        return false;
    }
    true
}

/// Whether mod loading is enabled for the current process environment.
#[must_use]
pub fn mods_enabled() -> bool {
    mods_enabled_for_env(
        std::env::var("VICTORY_MODS").ok().as_deref(),
        std::env::var("VICTORY_BENCH").ok().as_deref(),
        std::env::var("VICTORY_RUN_SAVES").ok().as_deref(),
        std::env::var("BENCH_ROUTE").ok().as_deref(),
    )
}

/// Parses `VICTORY_MODS_DISABLED` (comma- or semicolon-separated filenames,
/// case-insensitive).
#[must_use]
pub fn parse_disabled_list(raw: Option<&str>) -> Vec<String> {
    let Some(raw) = raw else {
        return Vec::new();
    };
    raw.split([',', ';'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(lowercase_filename)
        .collect()
}

/// Whether `filename` appears in a parsed disabled-mods list.
#[must_use]
pub fn is_disabled_mod(filename: &str, disabled: &[String]) -> bool {
    if disabled.is_empty() {
        return false;
    }
    let lower = lowercase_filename(filename);
    disabled.iter().any(|d| d == &lower)
}

/// Canonical lowercase deduplication key for a path.
fn dedup_key(path: &Path) -> String {
    std::fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .to_ascii_lowercase()
}

/// Lists regular files in `dir` whose extension matches `ext` (case-insensitive),
/// sorted deterministically by lowercase filename.
fn list_files_with_ext(dir: &Path, ext: &str) -> Vec<(String, PathBuf)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found: Vec<(String, PathBuf)> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case(ext))
        })
        .filter_map(|p| {
            let name = p.file_name()?.to_string_lossy().into_owned();
            Some((name, p))
        })
        .collect();
    found.sort_by_key(|a| a.0.to_ascii_lowercase());
    found
}

/// Discovers Phase 1 (pre-map) native DLLs in `<exe_dir>/mods/`.
/// Skips proxy DLLs, post-map SDK DLLs, and any filename in `disabled`.
#[must_use]
pub fn discover_pre_map(exe_dir: &Path, disabled: &[String]) -> Vec<PathBuf> {
    let mods_dir = exe_dir.join("mods");
    let mut out = Vec::new();
    for (name, path) in list_files_with_ext(&mods_dir, "dll") {
        if is_proxy_dll(&name) {
            tracing::warn!(file = %name, path = %path.display(), "mods: skipped proxy DLL");
            continue;
        }
        if is_post_map_sdk(&name) {
            continue;
        }
        if is_disabled_mod(&name, disabled) {
            tracing::info!(file = %name, path = %path.display(), "mods: skipped disabled mod");
            continue;
        }
        out.push(path);
    }
    out
}

/// Discovery output for Phase 2 (post-map, pre-entry).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PostMapPlan {
    /// Post-map SDK DLLs (`ScriptHookVI.dll`, `ViceHook.dll`), loaded first.
    pub sdks: Vec<PathBuf>,
    /// `*.asi` plugins from `mods/`, `mods/shvi/plugins/`, and `scripts/`.
    pub asi_plugins: Vec<PathBuf>,
}

/// Discovers Phase 2 (post-map) runtime SDK DLLs and `*.asi` plugins.
/// Deduplicates by canonical/lowercase path and skips proxy / disabled mods.
#[must_use]
pub fn discover_post_map(exe_dir: &Path, disabled: &[String]) -> PostMapPlan {
    let mut plan = PostMapPlan::default();
    let mut seen = HashSet::new();

    // 1. Runtime SDKs first, in fixed order (`ScriptHookVI.dll`, `ViceHook.dll`),
    // searching `<exe_dir>/mods/` then `<exe_dir>/`.
    let sdk_dirs = [exe_dir.join("mods"), exe_dir.to_path_buf()];
    for sdk_lower in POST_MAP_SDKS {
        for dir in &sdk_dirs {
            for (name, path) in list_files_with_ext(dir, "dll") {
                if !name.eq_ignore_ascii_case(sdk_lower) {
                    continue;
                }
                if is_disabled_mod(&name, disabled) {
                    tracing::info!(file = %name, path = %path.display(), "mods: skipped disabled mod");
                    continue;
                }
                let key = dedup_key(&path);
                if seen.insert(key) {
                    plan.sdks.push(path);
                }
            }
        }
    }

    // 2. `*.asi` plugins from `mods/`, `mods/shvi/plugins/`, and `scripts/`.
    let asi_dirs = [
        exe_dir.join("mods"),
        exe_dir.join("mods").join("shvi").join("plugins"),
        exe_dir.join("scripts"),
    ];
    for dir in &asi_dirs {
        for (name, path) in list_files_with_ext(dir, "asi") {
            if is_proxy_dll(&name) {
                tracing::warn!(file = %name, path = %path.display(), "mods: skipped proxy DLL");
                continue;
            }
            if is_disabled_mod(&name, disabled) {
                tracing::info!(file = %name, path = %path.display(), "mods: skipped disabled mod");
                continue;
            }
            let key = dedup_key(&path);
            if seen.insert(key) {
                plan.asi_plugins.push(path);
            }
        }
    }

    plan
}

/// Detects whether a pre-map input mod (such as `jf-pc-native-controls`'s
/// `native_input.dll`) is active and requires QFV's built-in KB/M & prompt
/// hooks to stand down. Returns the human-readable trigger reason if so.
#[must_use]
pub fn detect_pre_map_input_mod(
    loaded_names: &[String],
    larp_mnk: Option<&str>,
    larp_controls: Option<&str>,
) -> Option<String> {
    if loaded_names
        .iter()
        .any(|n| lowercase_filename(n) == "native_input.dll")
    {
        return Some("native_input.dll".to_owned());
    }
    if larp_mnk.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "pad"
        )
    }) {
        return Some("LARP_MNK=0".to_owned());
    }
    if larp_controls.is_some_and(|v| v.trim().eq_ignore_ascii_case("pad")) {
        return Some("LARP_CONTROLS=pad".to_owned());
    }
    None
}

#[cfg(windows)]
mod win {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::sync::Mutex;

    use windows_sys::Win32::Foundation::{GetLastError, HMODULE};
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW,
    };

    use super::*;

    struct LoadedMod {
        name: String,
        handle: usize,
        init_called: bool,
    }

    static LOADED_MODS: Mutex<Vec<LoadedMod>> = Mutex::new(Vec::new());

    fn exe_dir() -> Option<PathBuf> {
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf))
    }

    fn disabled_from_env() -> Vec<String> {
        parse_disabled_list(std::env::var("VICTORY_MODS_DISABLED").ok().as_deref())
    }

    fn to_wide_null(s: &OsStr) -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect()
    }

    fn load_library(path: &Path, phase: &str) -> Option<String> {
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        let wide = to_wide_null(path.as_os_str());
        // SAFETY: `wide` is NUL-terminated; `path` is an absolute path under `exe_dir`.
        let handle: HMODULE = unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                std::ptr::null_mut(),
                LOAD_WITH_ALTERED_SEARCH_PATH,
            )
        };
        if handle.is_null() {
            // SAFETY: thread-local Win32 error query immediately after failure.
            let err = unsafe { GetLastError() };
            tracing::warn!(
                phase,
                file = %name,
                path = %path.display(),
                err,
                "mods: failed to load"
            );
            println!("mods           failed {name} (Win32 error {err})");
            return None;
        }
        tracing::info!(phase, file = %name, path = %path.display(), "mods: loaded");
        println!("mods           loaded {name}");
        let mut guard = LOADED_MODS.lock().unwrap_or_else(|e| e.into_inner());
        guard.push(LoadedMod {
            name: name.clone(),
            handle: handle as usize,
            init_called: false,
        });
        Some(name)
    }

    /// Phase 1 — called BEFORE mapping the title image and BEFORE installing
    /// any title hooks.
    pub fn load_pre_map() {
        if !mods_enabled() {
            tracing::info!("mods: disabled for this run (bench/saves or VICTORY_MODS=0)");
            return;
        }
        let Some(dir) = exe_dir() else {
            return;
        };
        let disabled = disabled_from_env();
        let dlls = discover_pre_map(&dir, &disabled);
        let mut loaded_names = Vec::new();
        for path in dlls {
            if let Some(name) = load_library(&path, "pre-map") {
                loaded_names.push(name);
            }
        }
        if let Some(reason) = detect_pre_map_input_mod(
            &loaded_names,
            std::env::var("LARP_MNK").ok().as_deref(),
            std::env::var("LARP_CONTROLS").ok().as_deref(),
        ) {
            victory_hle::modules::mouselook::set_enabled_override(Some(false));
            victory_hle::modules::live_prompts::set_enabled_override(Some(false));
            victory_hle::modules::gameinput::set_mnk_enabled_override(Some(false));
            tracing::info!(
                reason = %reason,
                "mods: pre-map input mod detected ({reason}); standing down built-in mouselook, live_prompts, and mnk capture"
            );
            println!(
                "mods           pre-map input mod ({reason}); standing down built-in mouselook, live_prompts, and mnk capture"
            );
        }
    }

    /// Phase 2 — called AFTER the title image is mapped and imports are bound,
    /// right BEFORE `spawn_main()`.
    pub fn load_post_map(image_base: usize, hash: &str) {
        if !mods_enabled() {
            return;
        }
        let Some(dir) = exe_dir() else {
            return;
        };
        let disabled = disabled_from_env();
        let plan = discover_post_map(&dir, &disabled);
        for path in plan.sdks {
            let _ = load_library(&path, "post-map-sdk");
        }
        for path in plan.asi_plugins {
            let _ = load_library(&path, "post-map-asi");
        }
        invoke_mod_inits(image_base, hash);
    }

    type ModInitFn = unsafe extern "C" fn(base: usize, build_ptr: *const u8, build_len: usize);

    fn invoke_mod_inits(image_base: usize, hash: &str) {
        let mut guard = LOADED_MODS.lock().unwrap_or_else(|e| e.into_inner());
        for m in guard.iter_mut() {
            if m.init_called {
                continue;
            }
            m.init_called = true;
            let handle = m.handle as HMODULE;
            // SAFETY: `handle` is a live HMODULE returned by `LoadLibraryExW`
            // and never unloaded; symbol names are NUL-terminated ASCII.
            let found = unsafe {
                let p = GetProcAddress(handle, c"VictoryModInit".as_ptr().cast());
                if let Some(f) = p {
                    Some(("VictoryModInit", f))
                } else {
                    GetProcAddress(handle, c"VertexModInit".as_ptr().cast())
                        .map(|f| ("VertexModInit", f))
                }
            };
            if let Some((sym, func)) = found {
                tracing::info!(
                    file = %m.name,
                    export = sym,
                    base = format_args!("{image_base:#x}"),
                    "mods: invoking post-map init callback"
                );
                println!("mods           init {} ({sym})", m.name);
                // SAFETY: mod exports `extern "C" fn(usize, *const u8, usize)`
                // by contract; `hash` bytes remain valid for the duration of the call.
                let init: ModInitFn = unsafe { std::mem::transmute(func) };
                unsafe { init(image_base, hash.as_ptr(), hash.len()) };
            }
        }
    }
}

#[cfg(windows)]
pub use win::{load_post_map, load_pre_map};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proxy_dll_denylist_blocks_system_and_dlss_dlls() {
        for blocked in [
            "dxgi.dll",
            "DXGI.DLL",
            "d3d12.dll",
            "d3d11.dll",
            "dinput8.dll",
            "version.dll",
            "winmm.dll",
            "xinput1_3.dll",
            "XInput1_4.dll",
            "xinput9_1_0.dll",
            "vulkan-1.dll",
            "sl.interposer.dll",
            "SL.DLSS.dll",
            "nvngx_dlss.dll",
            "NVNGX_DLSSG.dll",
        ] {
            assert!(is_proxy_dll(blocked), "expected {blocked} to be blocked");
        }
        for allowed in [
            "native_input.dll",
            "Kerosene.asi",
            "ScriptHookVI.dll",
            "ViceHook.dll",
            "my_mod.dll",
        ] {
            assert!(!is_proxy_dll(allowed), "expected {allowed} to be allowed");
        }
    }

    #[test]
    fn post_map_sdk_classification() {
        assert!(is_post_map_sdk("ScriptHookVI.dll"));
        assert!(is_post_map_sdk("scripthookvi.dll"));
        assert!(is_post_map_sdk("ViceHook.dll"));
        assert!(is_post_map_sdk("VICEHOOK.DLL"));
        assert!(!is_post_map_sdk("native_input.dll"));
        assert!(!is_post_map_sdk("Kerosene.asi"));
    }

    #[test]
    fn mods_enabled_respects_bench_saves_and_opt_out() {
        assert!(mods_enabled_for_env(None, None, None, None));
        assert!(mods_enabled_for_env(Some("1"), None, None, None));
        assert!(mods_enabled_for_env(None, Some("0"), None, None));
        assert!(!mods_enabled_for_env(Some("0"), None, None, None));
        assert!(!mods_enabled_for_env(Some("off"), None, None, None));
        assert!(!mods_enabled_for_env(Some("FALSE"), None, None, None));
        assert!(!mods_enabled_for_env(None, Some("1"), None, None));
        assert!(!mods_enabled_for_env(None, Some("house-deck"), None, None));
        assert!(!mods_enabled_for_env(None, None, Some("m1-save1"), None));
        assert!(!mods_enabled_for_env(None, None, None, Some("city.route")));
    }

    #[test]
    fn discovery_ordering_filters_proxies_defers_sdks_and_collects_asis() {
        let root = std::env::temp_dir().join(format!(
            "victory-mods-discovery-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let mods_dir = root.join("mods");
        let shvi_dir = mods_dir.join("shvi").join("plugins");
        let scripts_dir = root.join("scripts");
        std::fs::create_dir_all(&shvi_dir).unwrap();
        std::fs::create_dir_all(&scripts_dir).unwrap();

        // Pre-map candidates + proxies + SDKs in mods/
        for name in [
            "z_mod.dll",
            "A_mod.dll",
            "native_input.dll",
            "dxgi.dll",
            "sl.interposer.dll",
            "nvngx_dlss.dll",
            "ScriptHookVI.dll",
            "root_plugin.asi",
        ] {
            std::fs::write(mods_dir.join(name), b"").unwrap();
        }
        // ViceHook.dll in exe_dir root
        std::fs::write(root.join("ViceHook.dll"), b"").unwrap();
        // ASI plugins in shvi/plugins/ and scripts/
        std::fs::write(shvi_dir.join("NativeTrainerVI.asi"), b"").unwrap();
        std::fs::write(shvi_dir.join("a_shvi.asi"), b"").unwrap();
        std::fs::write(scripts_dir.join("Kerosene.asi"), b"").unwrap();

        let pre = discover_pre_map(&root, &[]);
        let pre_names: Vec<String> = pre
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            pre_names,
            vec!["A_mod.dll", "native_input.dll", "z_mod.dll"]
        );

        let post = discover_post_map(&root, &[]);
        let sdk_names: Vec<String> = post
            .sdks
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(sdk_names, vec!["ScriptHookVI.dll", "ViceHook.dll"]);

        let asi_names: Vec<String> = post
            .asi_plugins
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            asi_names,
            vec![
                "root_plugin.asi",
                "a_shvi.asi",
                "NativeTrainerVI.asi",
                "Kerosene.asi"
            ]
        );

        // VICTORY_MODS_DISABLED skips matching DLLs and ASIs case-insensitively.
        let disabled = parse_disabled_list(Some("Native_Input.DLL; kerosene.asi, vicehook.dll"));
        let pre_filtered: Vec<String> = discover_pre_map(&root, &disabled)
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(pre_filtered, vec!["A_mod.dll", "z_mod.dll"]);

        let post_filtered = discover_post_map(&root, &disabled);
        let sdk_filtered: Vec<String> = post_filtered
            .sdks
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(sdk_filtered, vec!["ScriptHookVI.dll"]);
        let asi_filtered: Vec<String> = post_filtered
            .asi_plugins
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            asi_filtered,
            vec!["root_plugin.asi", "a_shvi.asi", "NativeTrainerVI.asi"]
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn pre_map_input_mod_coexistence_detection() {
        assert_eq!(
            detect_pre_map_input_mod(&["other.dll".into()], None, None),
            None
        );
        assert_eq!(
            detect_pre_map_input_mod(&["Native_Input.dll".into()], None, None),
            Some("native_input.dll".into())
        );
        assert_eq!(
            detect_pre_map_input_mod(&[], Some("0"), None),
            Some("LARP_MNK=0".into())
        );
        assert_eq!(
            detect_pre_map_input_mod(&[], None, Some("pad")),
            Some("LARP_CONTROLS=pad".into())
        );
    }
}
