//! What `victory.exe` is started with: arguments and environment, for a game
//! run and for `warm --vk` alike (the same exe and graphics switches, so the
//! pipelines warmed are the ones the run asks for: the driver's cache keys on
//! the exe's path and the shader translation keys on the RT switches).

use std::path::{Path, PathBuf};

use crate::config::{Console, GAME_EXE, Settings, ShaderMode, StatsCorner};
use crate::graphics::{DEFAULT_POPULATION_PCT, DEFAULT_RENDER_SCALE_PCT, POPULATION_PCT};

/// The validated Vulkan profile (runs 2077/2082/2087/2089, after wave 20): every switch the launcher
/// sets that the user does not choose in the window. One table, so a switch
/// that becomes victory's own default is one line to delete.
///
/// Not here: `VICTORY_SHADER_LOOP_LIMIT` (uncapped by default),
/// `VICTORY_VK_GFX_WAIT_MS` / `VICTORY_VK_WAIT_BUDGET_S` (async pipelines are
/// on by default with a 50 ms graphics wait; `VICTORY_ASYNC_PIPELINES=0` or
/// `WAIT_PIPELINES=1` forces unbounded waits), `VICTORY_VK_ALIAS_EXCLUDE_HDR`
/// (victory defaults to `10,26`), and W30, W33 and W19C=3, which
/// `victory.exe` exports itself when unset (`vk_env`). Kept:
/// `VICTORY_WAVE_SELECTIVE_SKIPS=1`, whose raw value keys the translation
/// cache (removing it would translate every shader again).
pub const VK_DEFAULTS: &[(&str, &str)] = &[
    ("VICTORY_VK_RES_SHRINK_FRAMES", "20"),
    ("VICTORY_VK_BREADCRUMBS", "0"),
    ("VICTORY_VK_CMD_POOL", "release"),
    ("VICTORY_VK_CLASS_C", "1"),
    ("VICTORY_VK_RES_HIGH", "90"),
    ("VICTORY_VK_RES_LOW", "84"),
    ("VICTORY_VK_ARENA_KEEP_EMPTY", "0"),
    ("VICTORY_VK_PIPE_EVICT_FRAMES", "18000"),
    ("VICTORY_VK_FETCH_BATCH", "1"),
    ("VICTORY_VK_ECL_COALESCE_MAX", "8"),
    ("VICTORY_VK_ECL_COALESCE_MAX_LISTS", "128"),
    ("VICTORY_VK_ECL_COALESCE_AGE_US", "2000"),
    ("VICTORY_VK_ECL_COALESCE_WRITES", "hold"),
    ("VICTORY_VK_ECL_COALESCE_STALL_MS", "20"),
    ("VICTORY_VK_MAGENTA_WATCH", "0"),
    ("VICTORY_WAVE_SELECTIVE_SKIPS", "1"),
    ("VICTORY_VK_RV_RING", "global"),
    ("VICTORY_VK_QUEUE_MODE", "async_compute"),
    ("VICTORY_VK_KEPT_MIPS_MB", "1536"),
    ("VICTORY_VK_TEX_RETIRE_FRAMES", "12"),
    ("VICTORY_VK_TEX_RETIRE_DROPS", "128"),
];

/// The validated Vulkan profile ([`VK_DEFAULTS`]).
pub fn vk_defaults() -> &'static [(&'static str, &'static str)] {
    VK_DEFAULTS
}

/// Vulkan compile threads when the user leaves it automatic: two cores left
/// for the title, at least 4, at most 10.
pub fn auto_compile_threads(cores: usize) -> u32 {
    cores.saturating_sub(2).clamp(4, 10) as u32
}

/// The user's `KEY=VALUE` lines: blank lines and `#` comments skipped. Bad
/// lines come back as messages (1-based line numbers).
pub fn parse_overrides(text: &str) -> (Vec<(String, String)>, Vec<String>) {
    let mut out = Vec::new();
    let mut errors = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("set ").unwrap_or(line).trim();
        match line.split_once('=') {
            Some((k, v))
                if !k.trim().is_empty()
                    && k.trim()
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_') =>
            {
                out.push((k.trim().to_owned(), v.trim().to_owned()));
            }
            _ => errors.push(format!("line {}: expected KEY=VALUE: {line}", i + 1)),
        }
    }
    (out, errors)
}

/// Formats a `25..=100` percentage as a compact factor (`70` -> `"0.7"`, `75` -> `"0.75"`).
fn format_pct_factor(pct: u32) -> String {
    if pct.is_multiple_of(10) {
        format!("0.{}", pct / 10)
    } else {
        format!("0.{pct:02}")
    }
}

/// Sets `key` in `env`, replacing an earlier value in place.
fn set(env: &mut Vec<(String, String)>, key: &str, value: impl Into<String>) {
    let value = value.into();
    match env.iter_mut().find(|(k, _)| k.eq_ignore_ascii_case(key)) {
        Some(slot) => slot.1 = value,
        None => env.push((key.to_owned(), value)),
    }
}

/// The environment `victory.exe` gets, in order: the Vulkan profile, the
/// window's choices (display, graphics), the paths, then the user's
/// overrides (which win).
/// `cores`: logical processors, for the automatic compile threads.
pub fn environment(s: &Settings, cores: usize) -> Vec<(String, String)> {
    let mut env: Vec<(String, String)> = vk_defaults()
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    let (w, h) = s.display_size();
    set(&mut env, "VICTORY_DISPLAY_MODE", format!("{w}x{h}"));
    // The title's own output size (`VICTORY_DISPLAY_MODE` changes nothing
    // there), always: without it the title takes the one it saved last. A
    // size it has no display mode for is the loader's ultrawide patches'
    // (`VICTORY_ULTRAWIDE=0` in the extra settings turns those off).
    let (w, h) = s.output_size();
    set(&mut env, "VICTORY_OUTPUT", format!("{w}x{h}"));
    if s.dlss {
        // DLSS does the upscaling at its mode's scale: the title's own
        // upscaler and the render scale are ignored by the engine then.
        set(&mut env, "VICTORY_DLSS", "1");
        set(&mut env, "VICTORY_DLSS_MODE", s.dlss_mode.env());
        set(&mut env, "VICTORY_DLSS_PRESET", s.dlss_preset.env());
        // Left unset when off: the engine's default is off too.
        if s.dlss_rr {
            set(&mut env, "VICTORY_DLSS_RR", "1");
            if s.dlss_rr_raw {
                set(&mut env, "VICTORY_DLSS_RR_RAW", "1");
            }
            if let Some(p) = s.dlss_rr_preset.env() {
                set(&mut env, "VICTORY_DLSS_RR_PRESET", p);
            }
        }
        // Frame generation: left unset when off (the engine's default).
        if let Some(v) = s.dlss_fg.env() {
            set(&mut env, "VICTORY_DLSS_G", v);
            set(&mut env, "VICTORY_DLSS_G_METER", s.dlss_fg_pacing.env());
        }
    } else {
        // The title's own upscaler by default: FidelityFX, the Series S
        // default, renders black.
        set(&mut env, "VICTORY_UPSCALER", s.upscaler.env());
        // Left unset at the title's own 2/3.
        if s.render_scale_pct() != DEFAULT_RENDER_SCALE_PCT {
            set(
                &mut env,
                "VICTORY_RENDER_SCALE",
                format!("{:.2}", s.render_scale()),
            );
        }
    }
    // Force minimum anisotropic filtering on linear mip-mapped samplers when
    // enabled (the console build often ignores <anisotropicFiltering> in XML).
    let af = s.graphics.anisotropic_filtering.level();
    if af >= 2 {
        set(&mut env, "VICTORY_VK_FORCE_AF", af.to_string());
    }
    set(&mut env, "VICTORY_FPS", s.fps.env());
    set(&mut env, "VICTORY_VK_PRESENT_MODE", s.present.env());
    // HDR10 output: auto (the default) follows the Windows desktop's HDR
    // mode. The warm gets it too, so its device matches the game's.
    set(&mut env, "VICTORY_HDR", s.hdr.env());
    let paper = s.hdr_paper_white.clamp(80, 500);
    if paper != 150 {
        set(&mut env, "VICTORY_HDR_PAPER_WHITE", paper.to_string());
    }
    if !s.borderless {
        set(&mut env, "VICTORY_DISPLAY", "windowed");
    }
    // Unset unless chosen: the engine's own defaults are no cap and generic
    // HID pads read.
    if let Some(fps) = s.fps_limit.fps() {
        set(&mut env, "VICTORY_FPS_LIMIT", fps.to_string());
    }
    if !s.generic_hid_pads {
        set(&mut env, "VICTORY_GENERIC_PADS", "0");
    }
    // The button prompts: the engine's default is auto too.
    if let Some(prompts) = s.prompt_glyphs.env() {
        set(&mut env, "VICTORY_PROMPTS", prompts);
    }
    // Mouse look & sensitivity: unset at defaults so bindings.ini applies.
    if let Some(mnk) = s.mnk_mode.env() {
        set(&mut env, "VICTORY_MNK", mnk);
    }
    if let Some(sens) = s.mouse_sens.filter(|v| v.is_finite()) {
        set(
            &mut env,
            "VICTORY_MOUSE_SENS",
            format!("{:.2}", sens.clamp(0.2, 3.0)),
        );
    }
    if s.mouse_invert_y {
        set(&mut env, "VICTORY_MOUSE_INVERT_Y", "1");
    }
    // Off in the engine too: unset unless chosen.
    if s.stream_boost {
        set(&mut env, "VICTORY_HOOK_STREAM_LATE", "1");
    }
    // World & CPU relief hooks: unset at defaults.
    let pop = s
        .population_pct
        .clamp(*POPULATION_PCT.start(), *POPULATION_PCT.end());
    if pop < DEFAULT_POPULATION_PCT {
        let factor = format_pct_factor(pop);
        set(
            &mut env,
            "VICTORY_PATCH_POPULATION",
            format!("cars:{factor},parked:{factor},people:{factor}"),
        );
    }
    if s.series_s_lod && s.console == Console::SeriesX {
        set(&mut env, "VICTORY_PATCH_SERIES_S_LOD", "1");
    }
    // Hardened PS5 Pro engine quality tiers: opt-in preset only.
    if s.graphics.ps5_pro_tiers {
        set(&mut env, "VICTORY_GRAPHICS_PRESET", "ps5-pro");
    }
    let tier_parts: Vec<&'static str> = [
        s.ai_tier.tier_part(),
        s.graphics.gi_tier.tier_part(),
        s.graphics.rt_tier.tier_part(),
        s.graphics.shadow_tier.tier_part(),
        s.graphics.fog_tier.tier_part(),
    ]
    .into_iter()
    .flatten()
    .collect();
    if !tier_parts.is_empty() {
        set(&mut env, "VICTORY_HOOK_SETTINGS_TIER", tier_parts.join(","));
    }
    if let Some(v) = s.graphics.visual_tier_scale.env() {
        set(&mut env, "VICTORY_HOOK_VISUAL_TIER", v);
    }
    // Said either way: `victory run` writes the dump where it is unset.
    let dump = if s.fault_dump {
        fault_dump(s).to_string_lossy().into_owned()
    } else {
        "0".into()
    };
    set(&mut env, "VICTORY_VK_FAULT_DUMP", dump);
    set(
        &mut env,
        "VICTORY_VK_HW_RT",
        if s.ray_tracing { "1" } else { "0" },
    );
    // RT lights the scene itself; without it the stand-in ambient light
    // keeps interiors from going black.
    set(
        &mut env,
        "VICTORY_AMBIENT",
        if s.ray_tracing { "0" } else { "0.6" },
    );
    let stats_lvl = s.effective_stats_level();
    set(
        &mut env,
        "VICTORY_FPS_COUNTER",
        if stats_lvl > 0 { "1" } else { "0" },
    );
    // The stats overlay starts shown (its default, level 3) unless set to
    // another level (0=hidden, 1=pill, 2=card); F8 / Shift+F8 adjust it live.
    if stats_lvl != 3 {
        set(&mut env, "VICTORY_STATS", stats_lvl.to_string());
    }
    if s.stats_corner != StatsCorner::Tl {
        set(&mut env, "VICTORY_STATS_CORNER", s.stats_corner.env());
    }
    if !s.compile_banner {
        set(&mut env, "VICTORY_COMPILE_BANNER", "0");
    }
    if !s.mods_enabled {
        set(&mut env, "VICTORY_MODS", "0");
    } else if !s.disabled_mods.is_empty() {
        let list: Vec<String> = s
            .disabled_mods
            .iter()
            .map(|m| m.trim().to_ascii_lowercase())
            .filter(|m| !m.is_empty())
            .collect();
        if !list.is_empty() {
            set(&mut env, "VICTORY_MODS_DISABLED", list.join(","));
        }
    }
    // The launcher prepares the shaders itself before Play (`prepare_args`);
    // with that off, the game's own pre-warm gate is off too. On, the game's
    // gate (if the launcher's was skipped) warms what the mode asks for:
    // the whole list, not just its core (`full`), or everything (`all`).
    if !s.auto_prepare {
        set(&mut env, "VICTORY_PREWARM", "0");
    } else if let Some(mode) = prewarm_mode(s.shader_mode) {
        set(&mut env, "VICTORY_PREWARM", mode);
    }
    let threads = match s.compile_threads {
        0 => auto_compile_threads(cores),
        n => n,
    };
    set(&mut env, "VICTORY_VK_COMPILE_THREADS", threads.to_string());
    for (key, value) in [
        ("VICTORY_GAME_DIR", &s.game_dir),
        ("VICTORY_CACHE_DIR", &s.cache_dir),
        ("VICTORY_DATA_DIR", &s.data_dir),
    ] {
        if !value.trim().is_empty() {
            set(&mut env, key, value.trim());
        }
    }
    for (k, v) in parse_overrides(&s.extra_env).0 {
        set(&mut env, &k, v);
    }
    env
}

/// `victory.exe`'s arguments for a game run.
pub fn game_args(s: &Settings) -> Vec<String> {
    vec![
        "run".into(),
        Path::new(s.game_dir.trim())
            .join(GAME_EXE)
            .to_string_lossy()
            .into_owned(),
        "--execute".into(),
        "--console".into(),
        s.console.arg().into(),
    ]
}

/// `victory.exe`'s arguments for warming `list`, on `jobs` threads.
/// `--force`: the launcher itself is no game (and nothing else runs one
/// from here while a warm does).
///
/// `stop_file`: the file the launcher makes to ask the warm to stop where
/// it is, keeping what is made ("Stop Warm & Play Now").
pub fn warm_args(s: &Settings, list: &Path, jobs: usize, stop_file: Option<&Path>) -> Vec<String> {
    let mut args: Vec<String> = vec![
        "warm".into(),
        "--force".into(),
        "--vk".into(),
        "--list".into(),
        list.to_string_lossy().into_owned(),
        "--jobs".into(),
        jobs.max(1).to_string(),
    ];
    if !s.game_dir.trim().is_empty() {
        args.push("--rpf".into());
        args.push(
            Path::new(s.game_dir.trim())
                .join("shaders.rpf")
                .to_string_lossy()
                .into_owned(),
        );
    }
    push_stop_file(&mut args, stop_file);
    args
}

/// The game's own pre-warm gate (`VICTORY_PREWARM`) for a shader mode:
/// `full` for Warm (the whole list, not stopping at its core), `all` for
/// Full (and the PSO book), unset for Translate (the game's default).
pub fn prewarm_mode(mode: ShaderMode) -> Option<&'static str> {
    match mode {
        ShaderMode::Warm => Some("full"),
        ShaderMode::Full => Some("all"),
        ShaderMode::Translate => None,
    }
}

/// `victory.exe`'s arguments for "Prepare shaders": every compute
/// pipeline of the game's archive and the `lists` (the chosen list, then
/// the runs' own record), in child batches that a driver crash cannot end
/// and that resume where a stopped one got to (`--all-compute` batches by
/// default). The first list's core and the compute the game is known to use
/// (`victory warm` keeps count: `vk-used.txt`) are the core: "Launch Now" is
/// offered when they are made, and the other compute comes last. "Precompile
/// everything" ([`ShaderMode::Full`]) adds `--all-graphics`: every graphics
/// PSO the game has created (the PSO book) too.
pub fn prepare_args(
    s: &Settings,
    lists: &[PathBuf],
    jobs: usize,
    stop_file: Option<&Path>,
) -> Vec<String> {
    let mut args: Vec<String> = vec![
        "warm".into(),
        "--force".into(),
        "--vk".into(),
        "--all-compute".into(),
    ];
    if s.shader_mode == ShaderMode::Full {
        args.push("--all-graphics".into());
    }
    for l in lists {
        args.push("--list".into());
        args.push(l.to_string_lossy().into_owned());
    }
    args.push("--jobs".into());
    args.push(jobs.max(1).to_string());
    if !s.game_dir.trim().is_empty() {
        args.push("--rpf".into());
        args.push(
            Path::new(s.game_dir.trim())
                .join("shaders.rpf")
                .to_string_lossy()
                .into_owned(),
        );
    }
    push_stop_file(&mut args, stop_file);
    args
}

/// The lists "Prepare shaders" warms: the chosen one if it is a file, then
/// the runs' own record (`record`) if it is one and another file.
pub fn prepare_lists(chosen: Option<&Path>, record: Option<&Path>) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = chosen
        .filter(|p| p.is_file())
        .map(Path::to_path_buf)
        .into_iter()
        .collect();
    if let Some(r) = record.filter(|r| r.is_file())
        && !out.iter().any(|c| c == r)
    {
        out.push(r.to_path_buf());
    }
    out
}

/// `victory.exe`'s arguments for the shader cache's check (`victory warm
/// --status`): with lists to prepare, a list's core must be warm too;
/// "Precompile everything" needs an `--all-graphics` warm that ended.
pub fn status_args(mode: ShaderMode, with_lists: bool) -> Vec<String> {
    let require = match mode {
        ShaderMode::Full => "all",
        _ if with_lists => "full",
        _ => "compute",
    };
    vec![
        "warm".into(),
        "--status".into(),
        "--require".into(),
        require.into(),
    ]
}

fn push_stop_file(args: &mut Vec<String>, stop_file: Option<&Path>) {
    if let Some(f) = stop_file {
        args.push("--stop-file".into());
        args.push(f.to_string_lossy().into_owned());
    }
}

/// `victory.exe`'s arguments for pre-translating the game's `shaders.rpf`
/// on `jobs` threads: every shader, the ones `lists` name first, then
/// compute and the systems every area draws (`--prioritize`), keyed as a
/// Vulkan run's are (`--vk`). Stops, keeping what is translated, when
/// `stop_file` appears.
pub fn translate_args(
    s: &Settings,
    lists: &[PathBuf],
    jobs: usize,
    stop_file: Option<&Path>,
) -> Vec<String> {
    let mut args: Vec<String> = vec!["translate".into()];
    // Without a game folder `victory translate` takes its configured one.
    if !s.game_dir.trim().is_empty() {
        args.push(
            Path::new(s.game_dir.trim())
                .join("shaders.rpf")
                .to_string_lossy()
                .into_owned(),
        );
    }
    args.extend(["--warm".into(), "all".into(), "--vk".into()]);
    args.extend([
        "--prioritize".into(),
        "--jobs".into(),
        jobs.max(1).to_string(),
    ]);
    for l in lists {
        args.push("--priority-list".into());
        args.push(l.to_string_lossy().into_owned());
    }
    push_stop_file(&mut args, stop_file);
    args
}

/// The file a stop is asked with: unique to this launcher run and job, in
/// the logs folder, so an older run's file never stops a newer one.
pub fn stop_file(logs: &Path, job: &str) -> PathBuf {
    logs.join(format!("{job}-{}.stop", std::process::id()))
}

/// The `victory.exe` to start: the chosen one, else one beside the launcher.
pub fn victory_exe(s: &Settings, launcher_dir: &Path) -> Option<PathBuf> {
    let chosen = s.victory_exe.trim();
    if !chosen.is_empty() {
        return Some(PathBuf::from(chosen));
    }
    crate::config::find_victory(launcher_dir)
}

/// The cache folder victory uses: the chosen one, else its default
/// (`%LOCALAPPDATA%\victory\cache`).
pub fn cache_dir(s: &Settings) -> Option<PathBuf> {
    dir_or_default(&s.cache_dir, "cache")
}

/// The data folder (saves, logs): the chosen one, else victory's default.
pub fn data_dir(s: &Settings) -> Option<PathBuf> {
    dir_or_default(&s.data_dir, "data")
}

/// The logs folder, in the data folder (beside the launcher without one).
pub fn logs_dir(s: &Settings) -> PathBuf {
    data_dir(s)
        .unwrap_or_else(crate::config::exe_dir)
        .join("logs")
}

/// Where a GPU crash's report goes with [`Settings::fault_dump`]. Absolute:
/// the game runs in another folder than the launcher.
pub fn fault_dump(s: &Settings) -> PathBuf {
    let file = logs_dir(s).join("vk-fault.bin");
    std::path::absolute(&file).unwrap_or(file)
}

fn dir_or_default(chosen: &str, name: &str) -> Option<PathBuf> {
    let chosen = chosen.trim();
    if !chosen.is_empty() {
        return Some(PathBuf::from(chosen));
    }
    std::env::var_os("VICTORY_HOME")
        .filter(|v| !v.is_empty())
        .map(|h| PathBuf::from(h).join(name))
        .or_else(|| {
            std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("victory").join(name))
        })
}

/// A PowerShell line that starts the same run by hand ("Copy Launch
/// Command"): every variable set for this window only, then the exe.
pub fn powershell_command(exe: &Path, args: &[String], env: &[(String, String)]) -> String {
    let quote = |s: &str| format!("'{}'", s.replace('\'', "''"));
    let mut out = String::new();
    for (k, v) in env {
        out.push_str(&format!("$env:{k} = {}; ", quote(v)));
    }
    out.push_str("& ");
    out.push_str(&quote(&exe.to_string_lossy()));
    for a in args {
        out.push(' ');
        out.push_str(&quote(a));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Console, FpsCap, FpsLimit, HdrMode, PresentMode, Resolution};
    use crate::dlss::{DlssMode, DlssPreset};
    use crate::graphics::{GraphicsPreset, Upscaler};

    fn get<'a>(env: &'a [(String, String)], key: &str) -> Option<&'a str> {
        env.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    #[test]
    fn defaults_are_well_formed_and_unique() {
        let mut keys: Vec<&str> = vk_defaults().iter().map(|(k, _)| *k).collect();
        assert!(keys.iter().all(|k| k.starts_with("VICTORY_")));
        assert!(vk_defaults().iter().all(|(_, v)| !v.is_empty()));
        let n = keys.len();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), n, "a switch is listed twice");
        // The window's own switches are not in the table.
        for own in [
            "VICTORY_DISPLAY_MODE",
            "VICTORY_OUTPUT",
            "VICTORY_UPSCALER",
            "VICTORY_RENDER_SCALE",
            "VICTORY_VK_FORCE_AF",
            "VICTORY_FPS",
            "VICTORY_VK_PRESENT_MODE",
            "VICTORY_VK_HW_RT",
            "VICTORY_AMBIENT",
            "VICTORY_FPS_COUNTER",
            "VICTORY_STATS",
            "VICTORY_VK_COMPILE_THREADS",
            "VICTORY_DLSS",
            "VICTORY_DLSS_MODE",
            "VICTORY_DLSS_PRESET",
            "VICTORY_FPS_LIMIT",
            "VICTORY_GENERIC_PADS",
            "VICTORY_HOOK_STREAM_LATE",
            "VICTORY_VK_FAULT_DUMP",
        ] {
            assert!(!keys.contains(&own), "{own}");
        }
        // The exe exports the backend itself (`apps/victory`'s `vk_env`), and borderless
        // is the window's default (`=0` turns it off): neither is a profile line.
        for gone in [
            "VICTORY_BACKEND",
            "VICTORY_BORDERLESS",
            "VICTORY_VK_SYNC_THREAD",
        ] {
            assert_eq!(get_default(gone), None, "{gone}");
        }
    }

    /// The post-wave-20 profile (runs 2077/2082/2087/2089), and the
    /// D3D12-only switches gone from it.
    #[test]
    fn defaults_are_the_post_wave_20_profile() {
        for (k, v) in [
            ("VICTORY_VK_RES_HIGH", "90"),
            ("VICTORY_VK_RES_LOW", "84"),
            ("VICTORY_VK_ARENA_KEEP_EMPTY", "0"),
            ("VICTORY_VK_QUEUE_MODE", "async_compute"),
            ("VICTORY_VK_KEPT_MIPS_MB", "1536"),
            ("VICTORY_VK_TEX_RETIRE_FRAMES", "12"),
            ("VICTORY_VK_TEX_RETIRE_DROPS", "128"),
        ] {
            assert_eq!(get_default(k), Some(v), "{k}");
        }
        for gone in [
            "VICTORY_LATE_WAIT",
            "VICTORY_WIDE_BACK",
            "VICTORY_TEXTURE_NO_WAIT",
        ] {
            assert_eq!(get_default(gone), None, "{gone}");
        }
    }

    /// Cleanup Stage 3: the proven always-on switches are victory's own
    /// behaviour now (their env reads are gone), so none is a profile line.
    #[test]
    fn baked_in_switches_are_not_profile_lines() {
        for gone in [
            "VICTORY_VK_RING_VRAM",
            "VICTORY_VK_CBV_SSBO",
            "VICTORY_VK_RESIDENCY",
            "VICTORY_VK_TEX_STALE",
            "VICTORY_VK_CMD_RELEASE",
            "VICTORY_VK_PRESENT_THREAD",
            "VICTORY_VK_MEM_PRIO",
            "VICTORY_VK_ALIAS_TARGETS",
            "VICTORY_VK_ALIAS_TAKEOVER",
            "VICTORY_VK_CB_TRANSFER",
            "VICTORY_VK_PREFETCH_HOT",
            "VICTORY_VK_TEX_SHRINK_SUPERSEDED",
            "VICTORY_VK_DIRECT_INDIRECT_DISPATCH",
            "VICTORY_VK_HOIST_RANGES",
            "VICTORY_VK_ECL_COALESCE",
            "VICTORY_VK_ECL_COALESCE_PERQ",
            "VICTORY_VK_DS_BATCH_NOTIFY",
            "VICTORY_VK_DS_PLAIN_VIEW",
            "VICTORY_VK_TEX_RETIRE_SUPERSEDED",
            "VICTORY_VK_FINAL_CHUNKS",
            "VICTORY_VK_RT_INPLACE",
            "VICTORY_VK_RT_REFIT",
            "VICTORY_VK_XLAT2",
            "VICTORY_VK_XLAT2_TEX",
            "VICTORY_VK_BARRIER_OPT",
            "VICTORY_VK_VALUE_DEFER",
            "VICTORY_VK_PIPE_SUBMIT",
            "VICTORY_VK_PIPE_PRESENT",
            "VICTORY_VK_DESC_HEAP_VRAM",
            "VICTORY_VK_RT_TLAS_BATCH",
            "VICTORY_VK_PRESENT_DEDICATED_QUEUE",
            "VICTORY_VK_RES_BEGIN_CAP",
            // H26: victory's own default is 5 (the flip's run-ahead).
            "VICTORY_VK_SWAPCHAIN_IMAGES",
            "VICTORY_APU_ASYNC",
            // Wave D: victory's own image-arena defaults (1 MiB dedicated
            // since the 12-18 reclaim #1, 4 MiB small blocks); the launcher's
            // old `4` / `4` held launcher users at the pre-reclaim threshold.
            "VICTORY_VK_DEDICATED_MIN_MB",
            "VICTORY_VK_SMALL_BLOCK_MB",
        ] {
            assert_eq!(get_default(gone), None, "{gone}");
        }
    }

    fn get_default(key: &str) -> Option<&'static str> {
        vk_defaults()
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| *v)
    }

    #[test]
    fn environment_follows_the_window() {
        let s = Settings {
            console: Console::SeriesS,
            resolution: Resolution::R1440,
            fps: FpsCap::Fps120,
            present: PresentMode::Fifo,
            ray_tracing: true,
            fps_overlay: false,
            ..Settings::default()
        };
        let env = environment(&s, 12);
        assert_eq!(get(&env, "VICTORY_DISPLAY_MODE"), Some("2560x1440"));
        assert_eq!(get(&env, "VICTORY_FPS"), Some("120"));
        assert_eq!(get(&env, "VICTORY_VK_PRESENT_MODE"), Some("fifo"));
        assert_eq!(
            get(&env, "VICTORY_HDR"),
            Some("auto"),
            "HDR10: auto by default"
        );
        for (mode, want) in [
            (HdrMode::On, "1"),
            (HdrMode::Off, "0"),
            (HdrMode::Auto, "auto"),
        ] {
            let s = Settings {
                hdr: mode,
                ..Settings::default()
            };
            assert_eq!(get(&environment(&s, 12), "VICTORY_HDR"), Some(want));
        }
        assert_eq!(get(&env, "VICTORY_VK_HW_RT"), Some("1"));
        assert_eq!(get(&env, "VICTORY_AMBIENT"), Some("0"));
        assert_eq!(get(&env, "VICTORY_FPS_COUNTER"), Some("0"));
        assert_eq!(
            get(&env, "VICTORY_STATS"),
            Some("0"),
            "overlay off: the game starts with it hidden (F8 shows it)"
        );
        assert_eq!(get(&env, "VICTORY_VK_COMPILE_THREADS"), Some("10"));
        // On (the default): left unset, the overlay's own default of level 3.
        let on = environment(&Settings::default(), 12);
        assert!(Settings::default().fps_overlay);
        assert_eq!(get(&on, "VICTORY_FPS_COUNTER"), Some("1"));
        assert_eq!(get(&on, "VICTORY_STATS"), None);
        assert_eq!(
            get(&env, "VICTORY_CACHE_DIR"),
            None,
            "empty: victory's default"
        );
        let args = game_args(&s);
        assert_eq!(args[0], "run");
        assert!(args[1].ends_with(GAME_EXE));
        assert_eq!(&args[2..], ["--execute", "--console", "series-s"]);
        assert_eq!(game_args(&Settings::default())[4], "series-x");
    }

    /// Set only when chosen. `VICTORY_VSYNC` never is: the present mode says it.
    const NEW_SWITCHES: [&str; 8] = [
        "VICTORY_DLSS",
        "VICTORY_DLSS_MODE",
        "VICTORY_DLSS_PRESET",
        "VICTORY_VSYNC",
        "VICTORY_FPS_LIMIT",
        "VICTORY_GENERIC_PADS",
        "VICTORY_PROMPTS",
        "VICTORY_HOOK_STREAM_LATE",
    ];

    #[test]
    fn the_default_settings_set_none_of_the_new_switches() {
        let env = environment(&Settings::default(), 12);
        for k in NEW_SWITCHES {
            assert_eq!(get(&env, k), None, "{k}");
        }
        assert_eq!(get(&env, "VICTORY_UPSCALER"), Some("6"));
    }

    #[test]
    fn the_button_prompts_are_passed_only_when_chosen() {
        use crate::config::PromptGlyphs;
        for (glyphs, want) in [
            (PromptGlyphs::Auto, None),
            (PromptGlyphs::Xbox, Some("xbox")),
            (PromptGlyphs::PlayStation, Some("playstation")),
        ] {
            let s = Settings {
                prompt_glyphs: glyphs,
                ..Settings::default()
            };
            assert_eq!(get(&environment(&s, 12), "VICTORY_PROMPTS"), want);
        }
        // The user's own line wins.
        let s = Settings {
            prompt_glyphs: PromptGlyphs::Xbox,
            extra_env: "VICTORY_PROMPTS=playstation".into(),
            ..Settings::default()
        };
        assert_eq!(
            get(&environment(&s, 12), "VICTORY_PROMPTS"),
            Some("playstation")
        );
    }

    #[test]
    fn dlss_modes_and_presets_propagate_only_when_enabled() {
        let s = Settings {
            dlss: true,
            dlss_mode: DlssMode::Quality,
            dlss_preset: DlssPreset::K,
            render_scale_pct: 80,
            ..Settings::default()
        };
        let env = environment(&s, 12);
        assert_eq!(get(&env, "VICTORY_DLSS"), Some("1"));
        assert_eq!(get(&env, "VICTORY_DLSS_MODE"), Some("quality"));
        assert_eq!(get(&env, "VICTORY_DLSS_PRESET"), Some("k"));
        assert_eq!(get(&env, "VICTORY_UPSCALER"), None);
        assert_eq!(get(&env, "VICTORY_RENDER_SCALE"), None);
        for m in DlssMode::ALL {
            let s = Settings {
                dlss: true,
                dlss_mode: m,
                ..Settings::default()
            };
            assert_eq!(
                get(&environment(&s, 12), "VICTORY_DLSS_MODE"),
                Some(m.env())
            );
        }
        for p in DlssPreset::ALL {
            let s = Settings {
                dlss: true,
                dlss_preset: p,
                ..Settings::default()
            };
            assert_eq!(
                get(&environment(&s, 12), "VICTORY_DLSS_PRESET"),
                Some(p.env())
            );
        }
        let s_off = Settings {
            dlss: false,
            dlss_mode: DlssMode::Performance,
            dlss_preset: DlssPreset::K,
            dlss_rr: true,
            render_scale_pct: 80,
            resolution: Resolution::R1440,
            ..Settings::default()
        };
        let env_off = environment(&s_off, 12);
        for k in [
            "VICTORY_DLSS",
            "VICTORY_DLSS_MODE",
            "VICTORY_DLSS_PRESET",
            "VICTORY_DLSS_RR",
        ] {
            assert_eq!(get(&env_off, k), None, "{k}");
        }
        assert_eq!(get(&env_off, "VICTORY_RENDER_SCALE"), Some("0.80"));
    }

    #[test]
    fn frame_generation_is_passed_only_with_dlss_and_when_chosen() {
        use crate::dlss::DlssFrameGen;
        let s = Settings {
            dlss: true,
            ..Settings::default()
        };
        // Off by default, and then left unset.
        assert_eq!(s.dlss_fg, DlssFrameGen::Off);
        assert_eq!(get(&environment(&s, 12), "VICTORY_DLSS_G"), None);
        assert_eq!(get(&environment(&s, 12), "VICTORY_DLSS_G_METER"), None);
        for (fg, want) in [
            (DlssFrameGen::X2, "2"),
            (DlssFrameGen::X3, "3"),
            (DlssFrameGen::X4, "4"),
        ] {
            let s = Settings {
                dlss: true,
                dlss_fg: fg,
                ..Settings::default()
            };
            assert_eq!(get(&environment(&s, 12), "VICTORY_DLSS_G"), Some(want));
            assert_eq!(get(&environment(&s, 12), "VICTORY_DLSS_G_METER"), Some("0"));
        }
        let s_drv = Settings {
            dlss: true,
            dlss_fg: DlssFrameGen::X2,
            dlss_fg_pacing: crate::dlss::DlssFgPacing::Driver,
            ..Settings::default()
        };
        assert_eq!(
            get(&environment(&s_drv, 12), "VICTORY_DLSS_G_METER"),
            Some("1")
        );
        // Chosen with DLSS off: not passed.
        let s = Settings {
            dlss: false,
            dlss_fg: DlssFrameGen::X4,
            ..Settings::default()
        };
        assert_eq!(get(&environment(&s, 12), "VICTORY_DLSS_G"), None);
        assert_eq!(get(&environment(&s, 12), "VICTORY_DLSS_G_METER"), None);
    }

    #[test]
    fn ray_reconstruction_is_passed_only_with_dlss_and_when_ticked() {
        let s = Settings {
            dlss: true,
            ..Settings::default()
        };
        // Off by default, and then left unset.
        assert!(!s.dlss_rr);
        assert_eq!(get(&environment(&s, 12), "VICTORY_DLSS_RR"), None);
        let s = Settings {
            dlss: true,
            dlss_rr: true,
            ..Settings::default()
        };
        let env = environment(&s, 12);
        assert_eq!(get(&env, "VICTORY_DLSS_RR"), Some("1"));
        assert_eq!(get(&env, "VICTORY_DLSS"), Some("1"));
        assert_eq!(get(&env, "VICTORY_DLSS_RR_RAW"), None);
        // Beer RR raw reflections: passed only with DLSS + RR and when ticked.
        let s = Settings {
            dlss: true,
            dlss_rr: false,
            dlss_rr_raw: true,
            ..Settings::default()
        };
        assert_eq!(get(&environment(&s, 12), "VICTORY_DLSS_RR_RAW"), None);
        let s = Settings {
            dlss: true,
            dlss_rr: true,
            dlss_rr_raw: true,
            ..Settings::default()
        };
        let env = environment(&s, 12);
        assert_eq!(get(&env, "VICTORY_DLSS_RR_RAW"), Some("1"));
    }

    #[test]
    fn the_present_mode_the_cap_and_the_generic_pads() {
        for m in PresentMode::ALL {
            let s = Settings {
                present: m,
                ..Settings::default()
            };
            let env = environment(&s, 12);
            assert_eq!(get(&env, "VICTORY_VK_PRESENT_MODE"), Some(m.env()));
            assert_eq!(get(&env, "VICTORY_VSYNC"), None);
        }
        let s = Settings {
            present: PresentMode::Fifo,
            fps_limit: FpsLimit::Fps60,
            generic_hid_pads: false,
            ..Settings::default()
        };
        let env = environment(&s, 12);
        assert_eq!(get(&env, "VICTORY_VK_PRESENT_MODE"), Some("fifo"));
        assert_eq!(get(&env, "VICTORY_VSYNC"), None);
        assert_eq!(get(&env, "VICTORY_FPS_LIMIT"), Some("60"));
        assert_eq!(get(&env, "VICTORY_GENERIC_PADS"), Some("0"));
        assert_eq!(get(&env, "VICTORY_DLSS"), None);
        for (l, n) in [
            (FpsLimit::Fps30, "30"),
            (FpsLimit::Fps40, "40"),
            (FpsLimit::Fps48, "48"),
            (FpsLimit::Fps90, "90"),
            (FpsLimit::Fps120, "120"),
        ] {
            let s = Settings {
                fps_limit: l,
                ..Settings::default()
            };
            assert_eq!(get(&environment(&s, 12), "VICTORY_FPS_LIMIT"), Some(n));
        }
        // The user's extras still win.
        let s = Settings {
            fps_limit: FpsLimit::Fps60,
            extra_env: "VICTORY_FPS_LIMIT=75\nVICTORY_GENERIC_PADS=1".into(),
            generic_hid_pads: false,
            ..Settings::default()
        };
        let env = environment(&s, 12);
        assert_eq!(get(&env, "VICTORY_FPS_LIMIT"), Some("75"));
        assert_eq!(get(&env, "VICTORY_GENERIC_PADS"), Some("1"));
    }

    #[test]
    fn the_streaming_boost_is_an_opt_in_and_the_fault_dump_an_opt_out() {
        let s = Settings {
            data_dir: r"D:\victory\data".into(),
            stream_boost: true,
            fault_dump: false,
            ..Settings::default()
        };
        let env = environment(&s, 12);
        assert_eq!(get(&env, "VICTORY_HOOK_STREAM_LATE"), Some("1"));
        // Not left unset: the game would write its own.
        assert_eq!(get(&env, "VICTORY_VK_FAULT_DUMP"), Some("0"));
        let s = Settings {
            data_dir: s.data_dir,
            ..Settings::default()
        };
        let env = environment(&s, 12);
        assert_eq!(get(&env, "VICTORY_HOOK_STREAM_LATE"), None);
        // Beside the game's log.
        #[cfg(windows)]
        assert_eq!(
            get(&env, "VICTORY_VK_FAULT_DUMP"),
            Some(r"D:\victory\data\logs\vk-fault.bin")
        );
        // Without a data folder of their own, and with a relative one: always
        // a whole path.
        for data_dir in ["", "data"] {
            let s = Settings {
                data_dir: data_dir.into(),
                ..s.clone()
            };
            assert!(fault_dump(&s).is_absolute(), "{data_dir:?}");
        }
        // The user's extras still win.
        let s = Settings {
            stream_boost: true,
            extra_env: "VICTORY_HOOK_STREAM_LATE=0".into(),
            ..s
        };
        let env = environment(&s, 12);
        assert_eq!(get(&env, "VICTORY_HOOK_STREAM_LATE"), Some("0"));
    }

    #[test]
    fn rt_off_brings_the_ambient_light_back() {
        let s = Settings {
            ray_tracing: false,
            fps: FpsCap::Unlimited,
            present: PresentMode::Immediate,
            resolution: Resolution::Custom,
            custom_width: 3440,
            custom_height: 1440,
            ..Settings::default()
        };
        let env = environment(&s, 6);
        assert_eq!(get(&env, "VICTORY_VK_HW_RT"), Some("0"));
        assert_eq!(get(&env, "VICTORY_AMBIENT"), Some("0.6"));
        assert_eq!(get(&env, "VICTORY_FPS"), Some("unlimited"));
        assert_eq!(get(&env, "VICTORY_VK_PRESENT_MODE"), Some("immediate"));
        assert_eq!(get(&env, "VICTORY_DISPLAY_MODE"), Some("3440x1440"));
        assert_eq!(get(&env, "VICTORY_VK_COMPILE_THREADS"), Some("4"));
    }

    #[test]
    fn overrides_win_and_paths_pass_through() {
        let s = Settings {
            game_dir: r" D:\Games\Title ".into(),
            cache_dir: r"D:\cache".into(),
            data_dir: r"D:\data".into(),
            compile_threads: 3,
            extra_env: "# mine\nVICTORY_VK_SYNC_THREADS=2\n\nset VICTORY_NEW = a b\nVICTORY_AMBIENT=0.3\nnot a line\n=x\n"
                .into(),
            ..Settings::default()
        };
        let env = environment(&s, 32);
        assert_eq!(get(&env, "VICTORY_VK_SYNC_THREADS"), Some("2"));
        assert_eq!(get(&env, "VICTORY_NEW"), Some("a b"));
        assert_eq!(get(&env, "VICTORY_AMBIENT"), Some("0.3"));
        assert_eq!(get(&env, "VICTORY_VK_COMPILE_THREADS"), Some("3"));
        assert_eq!(get(&env, "VICTORY_GAME_DIR"), Some(r"D:\Games\Title"));
        assert_eq!(get(&env, "VICTORY_CACHE_DIR"), Some(r"D:\cache"));
        assert_eq!(get(&env, "VICTORY_DATA_DIR"), Some(r"D:\data"));
        // Each key once.
        let mut keys: Vec<&str> = env.iter().map(|(k, _)| k.as_str()).collect();
        let n = keys.len();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), n);
        let (_, errors) = parse_overrides(&s.extra_env);
        assert_eq!(errors.len(), 2, "{errors:?}");
        assert!(errors[0].starts_with("line 6"));
    }

    #[test]
    fn the_titles_own_upscaler_is_the_default() {
        // Series S's FidelityFX default renders black: 6 unless asked.
        let env = environment(&Settings::default(), 12);
        assert_eq!(get(&env, "VICTORY_UPSCALER"), Some("6"));
        for p in GraphicsPreset::ALL {
            let mut s = Settings::default();
            p.apply(&mut s);
            assert_eq!(
                get(&environment(&s, 12), "VICTORY_UPSCALER"),
                Some("6"),
                "{p:?}"
            );
        }
        let s = Settings {
            upscaler: Upscaler::FidelityFx,
            ..Settings::default()
        };
        assert_eq!(get(&environment(&s, 12), "VICTORY_UPSCALER"), Some("7"));
    }

    #[test]
    fn output_follows_the_titles_display_modes() {
        for (res, out) in [
            (Resolution::R720, "1280x720"),
            (Resolution::R1080, "1920x1080"),
            (Resolution::R1440, "2560x1440"),
            (Resolution::R2160, "3840x2160"),
        ] {
            let s = Settings {
                resolution: res,
                ..Settings::default()
            };
            let env = environment(&s, 12);
            assert_eq!(get(&env, "VICTORY_OUTPUT"), Some(out));
            assert_eq!(get(&env, "VICTORY_DISPLAY_MODE"), Some(out), "as before");
        }
        // A wide size the title has no mode for: the loader's ultrawide
        // output, and the display mode as before.
        let s = Settings {
            resolution: Resolution::Custom,
            custom_width: 3440,
            custom_height: 1440,
            ..Settings::default()
        };
        let env = environment(&s, 12);
        assert_eq!(get(&env, "VICTORY_OUTPUT"), Some("3440x1440"));
        assert_eq!(get(&env, "VICTORY_DISPLAY_MODE"), Some("3440x1440"));
        // So is a 16:9 size it has no mode for (1600x900).
        let s = Settings {
            resolution: Resolution::Custom,
            custom_width: 1600,
            custom_height: 900,
            ..Settings::default()
        };
        let env = environment(&s, 12);
        assert_eq!(get(&env, "VICTORY_OUTPUT"), Some("1600x900"));
        assert_eq!(get(&env, "VICTORY_DISPLAY_MODE"), Some("1600x900"));
        // One the loader does not take: one it does, never none.
        let s = Settings {
            resolution: Resolution::Custom,
            custom_width: 800,
            custom_height: 600,
            ..Settings::default()
        };
        let env = environment(&s, 12);
        assert_eq!(get(&env, "VICTORY_OUTPUT"), Some("1280x720"));
        assert_eq!(get(&env, "VICTORY_DISPLAY_MODE"), Some("800x600"));
        // The kill switch is the user's to set in the extra settings.
        let s = Settings {
            resolution: Resolution::Custom,
            custom_width: 3440,
            custom_height: 1440,
            extra_env: "VICTORY_ULTRAWIDE=0\n".into(),
            ..Settings::default()
        };
        assert_eq!(get(&environment(&s, 12), "VICTORY_ULTRAWIDE"), Some("0"));
        // 1664x936 is one of its modes, though no menu entry.
        let s = Settings {
            resolution: Resolution::Custom,
            custom_width: 1664,
            custom_height: 936,
            ..Settings::default()
        };
        assert_eq!(
            get(&environment(&s, 12), "VICTORY_OUTPUT"),
            Some("1664x936")
        );
        // Every size VICTORY_OUTPUT is given is one the loader accepts.
        let accepted = [
            "1280x720",
            "1664x936",
            "1920x1080",
            "2560x1440",
            "3840x2160",
        ];
        for (w, h) in crate::config::OUTPUT_MODES {
            assert!(accepted.contains(&format!("{w}x{h}").as_str()));
        }
    }

    #[test]
    fn render_scale_is_set_only_off_the_titles_two_thirds() {
        let env = environment(&Settings::default(), 12);
        assert_eq!(get(&env, "VICTORY_RENDER_SCALE"), None);
        for p in [
            GraphicsPreset::Lowest,
            GraphicsPreset::SeriesS,
            GraphicsPreset::Medium,
            GraphicsPreset::SeriesX,
            GraphicsPreset::Ps5Pro,
            GraphicsPreset::Ultra,
        ] {
            let mut s = Settings::default();
            p.apply(&mut s);
            assert_eq!(
                get(&environment(&s, 12), "VICTORY_RENDER_SCALE"),
                None,
                "{p:?}"
            );
        }
        // Native 4K where asked for, and the title's own 2/3 with its memory
        // left as it is.
        let mut s = Settings {
            render_scale_pct: 100,
            ..Settings::default()
        };
        assert_eq!(
            get(&environment(&s, 12), "VICTORY_RENDER_SCALE"),
            Some("1.00")
        );
        s.extra_env = "VICTORY_LARGE_RENDER_POOLS=0".into();
        assert_eq!(get(&environment(&s, 12), "VICTORY_RENDER_SCALE"), None);
        s.resolution = Resolution::W5120x1440;
        assert_eq!(
            get(&environment(&s, 12), "VICTORY_RENDER_SCALE"),
            Some("0.50")
        );
        s.resolution = Resolution::R1440;
        assert_eq!(
            get(&environment(&s, 12), "VICTORY_RENDER_SCALE"),
            Some("1.00")
        );
        s.render_scale_pct = 50;
        assert_eq!(
            get(&environment(&s, 12), "VICTORY_RENDER_SCALE"),
            Some("0.50")
        );
        s.render_scale_pct = 85;
        assert_eq!(
            get(&environment(&s, 12), "VICTORY_RENDER_SCALE"),
            Some("0.85")
        );
        // Kept in the loader's 0.5 to 1.0.
        s.render_scale_pct = 10;
        assert_eq!(
            get(&environment(&s, 12), "VICTORY_RENDER_SCALE"),
            Some("0.50")
        );
        s.render_scale_pct = 400;
        assert_eq!(
            get(&environment(&s, 12), "VICTORY_RENDER_SCALE"),
            Some("1.00")
        );
    }

    #[test]
    fn the_presets_hardware_rt_and_ambient() {
        for p in GraphicsPreset::ALL {
            let mut s = Settings::default();
            p.apply(&mut s);
            let env = environment(&s, 12);
            let rt = p != GraphicsPreset::Lowest;
            assert_eq!(
                get(&env, "VICTORY_VK_HW_RT"),
                Some(if rt { "1" } else { "0" }),
                "{p:?}"
            );
            assert_eq!(
                get(&env, "VICTORY_AMBIENT"),
                Some(if rt { "0" } else { "0.6" }),
                "{p:?}"
            );
        }
    }

    #[test]
    fn ps5_pro_preset_sets_graphics_preset_env() {
        let mut s = Settings::default();
        GraphicsPreset::Ps5Pro.apply(&mut s);
        let env = environment(&s, 12);
        assert_eq!(get(&env, "VICTORY_GRAPHICS_PRESET"), Some("ps5-pro"));
        for p in GraphicsPreset::ALL {
            if p == GraphicsPreset::Ps5Pro {
                continue;
            }
            let mut other = Settings::default();
            p.apply(&mut other);
            assert_eq!(
                get(&environment(&other, 12), "VICTORY_GRAPHICS_PRESET"),
                None,
                "{p:?}"
            );
        }
    }

    #[test]
    fn extras_still_win_over_the_graphics_switches() {
        let s = Settings {
            extra_env: "VICTORY_UPSCALER=7\nVICTORY_OUTPUT=1664x936\nVICTORY_RENDER_SCALE=0.75\n"
                .into(),
            ..Settings::default()
        };
        let env = environment(&s, 12);
        assert_eq!(get(&env, "VICTORY_UPSCALER"), Some("7"));
        assert_eq!(get(&env, "VICTORY_OUTPUT"), Some("1664x936"));
        assert_eq!(get(&env, "VICTORY_RENDER_SCALE"), Some("0.75"));
        let mut keys: Vec<&str> = env.iter().map(|(k, _)| k.as_str()).collect();
        let n = keys.len();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), n, "each key once");
    }

    #[test]
    fn auto_threads() {
        assert_eq!(auto_compile_threads(1), 4);
        assert_eq!(auto_compile_threads(6), 4);
        assert_eq!(auto_compile_threads(8), 6);
        assert_eq!(auto_compile_threads(12), 10);
        assert_eq!(auto_compile_threads(64), 10);
    }

    #[test]
    fn warm_args_name_the_list_and_the_archive() {
        let s = Settings {
            game_dir: r"D:\Games\Title".into(),
            ..Settings::default()
        };
        let a = warm_args(&s, Path::new(r"C:\p\intro.txt.gz"), 12, None);
        assert_eq!(
            &a[..7],
            [
                "warm",
                "--force",
                "--vk",
                "--list",
                r"C:\p\intro.txt.gz",
                "--jobs",
                "12"
            ]
        );
        assert_eq!(a[7], "--rpf");
        assert!(a[8].ends_with("shaders.rpf"));
        assert_eq!(
            warm_args(&Settings::default(), Path::new("l.txt"), 0, None).len(),
            7
        );
        // The stop file, last.
        let a = warm_args(
            &Settings::default(),
            Path::new("l.txt"),
            4,
            Some(Path::new(r"C:\l\w.stop")),
        );
        assert_eq!(&a[a.len() - 2..], ["--stop-file", r"C:\l\w.stop"]);
    }

    #[test]
    fn prepare_args_warm_all_compute_and_the_lists() {
        let mut s = Settings {
            game_dir: r"D:\Games\Title".into(),
            ..Settings::default()
        };
        let lists = [
            PathBuf::from(r"C:\vl\p.txt.gz"),
            PathBuf::from(r"D:\c\vk-warm.txt"),
        ];
        let a = prepare_args(&s, &lists, 8, Some(Path::new(r"C:\logs\warm-1.stop")));
        assert_eq!(
            a,
            [
                "warm",
                "--force",
                "--vk",
                "--all-compute",
                "--list",
                r"C:\vl\p.txt.gz",
                "--list",
                r"D:\c\vk-warm.txt",
                "--jobs",
                "8",
                "--rpf",
                r"D:\Games\Title\shaders.rpf",
                "--stop-file",
                r"C:\logs\warm-1.stop",
            ]
        );
        // No game folder: the configured archive; no lists: compute only.
        s.game_dir.clear();
        let a = prepare_args(&s, &[], 0, None);
        assert_eq!(
            a,
            ["warm", "--force", "--vk", "--all-compute", "--jobs", "1"]
        );
        // "Precompile everything": the PSO book's graphics too.
        s.shader_mode = ShaderMode::Full;
        let a = prepare_args(&s, &[], 0, None);
        assert_eq!(
            a,
            [
                "warm",
                "--force",
                "--vk",
                "--all-compute",
                "--all-graphics",
                "--jobs",
                "1"
            ]
        );
    }

    #[test]
    fn prepare_lists_are_the_chosen_then_the_record() {
        let dir = tempfile::tempdir().unwrap();
        let chosen = dir.path().join("p.txt");
        let record = dir.path().join("vk-warm.txt");
        assert!(prepare_lists(Some(&chosen), Some(&record)).is_empty());
        std::fs::write(&record, "c\tcompute:0123456789abcdef\n").unwrap();
        assert_eq!(
            prepare_lists(Some(&chosen), Some(&record)),
            [record.clone()]
        );
        std::fs::write(&chosen, "c\tcompute:0123456789abcdef\n").unwrap();
        assert_eq!(
            prepare_lists(Some(&chosen), Some(&record)),
            [chosen.clone(), record.clone()]
        );
        // The record chosen as the list: once.
        assert_eq!(
            prepare_lists(Some(&record), Some(&record)),
            [record.clone()]
        );
        assert_eq!(prepare_lists(None, None), Vec::<PathBuf>::new());
    }

    #[test]
    fn translate_args_name_the_archive_the_lists_and_the_stop_file() {
        let s = Settings {
            game_dir: r"D:\Games\Title".into(),
            ..Settings::default()
        };
        let a = translate_args(
            &s,
            &[
                PathBuf::from(r"C:\p\open.txt.gz"),
                PathBuf::from(r"C:\c\vk-warm.txt"),
            ],
            8,
            Some(Path::new(r"C:\l\t.stop")),
        );
        assert_eq!(a[0], "translate");
        assert!(a[1].ends_with("shaders.rpf") && a[1].starts_with(r"D:\Games\Title"));
        assert_eq!(&a[2..5], ["--warm", "all", "--vk"]);
        assert!(a.windows(2).any(|w| w == ["--jobs", "8"]));
        assert!(a.contains(&"--prioritize".to_owned()));
        let lists: Vec<&String> = a
            .iter()
            .zip(a.iter().skip(1))
            .filter(|(k, _)| *k == "--priority-list")
            .map(|(_, v)| v)
            .collect();
        assert_eq!(lists, [r"C:\p\open.txt.gz", r"C:\c\vk-warm.txt"]);
        assert_eq!(&a[a.len() - 2..], ["--stop-file", r"C:\l\t.stop"]);
        // No game folder: the command's own configured one; no stop file.
        let a = translate_args(&Settings::default(), &[], 0, None);
        assert_eq!(a[..4], ["translate", "--warm", "all", "--vk"]);
        assert!(a.windows(2).any(|w| w == ["--jobs", "1"]));
        assert!(!a.contains(&"--stop-file".to_owned()));
    }

    #[test]
    fn powershell_command_quotes() {
        let line = powershell_command(
            Path::new(r"C:\it's\victory.exe"),
            &["run".into(), r"D:\a b\game.exe".into()],
            &[("VICTORY_X".into(), "1".into())],
        );
        assert_eq!(
            line,
            r"$env:VICTORY_X = '1'; & 'C:\it''s\victory.exe' 'run' 'D:\a b\game.exe'"
        );
    }

    #[test]
    fn cpu_relief_and_engine_tier_switches_are_emitted_only_when_set() {
        use crate::graphics::{AiTier, FogTier, GiTier, RtTier, ShadowTier, VisualTierScale};

        let def = Settings::default();
        let env0 = environment(&def, 8);
        for k in [
            "VICTORY_PATCH_POPULATION",
            "VICTORY_PATCH_SERIES_S_LOD",
            "VICTORY_HOOK_SETTINGS_TIER",
            "VICTORY_HOOK_VISUAL_TIER",
            "VICTORY_GRAPHICS_PRESET",
        ] {
            assert_eq!(get(&env0, k), None, "default should not set {k}");
        }

        // Recommended PS5 Pro + CPU relief combo.
        let mut s = Settings::default();
        crate::graphics::GraphicsPreset::Ps5Pro.apply(&mut s);
        s.population_pct = 70;
        s.series_s_lod = true;
        s.ai_tier = AiTier::Low;
        let env1 = environment(&s, 8);
        assert_eq!(get(&env1, "VICTORY_GRAPHICS_PRESET"), Some("ps5-pro"));
        assert_eq!(
            get(&env1, "VICTORY_PATCH_POPULATION"),
            Some("cars:0.7,parked:0.7,people:0.7")
        );
        assert_eq!(get(&env1, "VICTORY_PATCH_SERIES_S_LOD"), Some("1"));
        assert_eq!(get(&env1, "VICTORY_HOOK_SETTINGS_TIER"), Some("ai:low"));

        // Series S console skips Series S LOD hook (already active on Series S).
        s.console = Console::SeriesS;
        s.population_pct = 55;
        s.graphics.gi_tier = GiTier::Low;
        s.graphics.rt_tier = RtTier::Medium;
        s.graphics.shadow_tier = ShadowTier::Low;
        s.graphics.fog_tier = FogTier::Low;
        s.graphics.visual_tier_scale = VisualTierScale::Scale75;
        let env2 = environment(&s, 8);
        assert_eq!(get(&env2, "VICTORY_PATCH_SERIES_S_LOD"), None);
        assert_eq!(
            get(&env2, "VICTORY_PATCH_POPULATION"),
            Some("cars:0.55,parked:0.55,people:0.55")
        );
        assert_eq!(
            get(&env2, "VICTORY_HOOK_SETTINGS_TIER"),
            Some(
                "ai:low,gi:low,rt:medium,sun:medium,lamps:low,soft:low,grass-shadows:low,fog-light:low,fog-march:low,ambient:low"
            )
        );
        assert_eq!(
            get(&env2, "VICTORY_HOOK_VISUAL_TIER"),
            Some("probes:0.75,lights:0.75,lod-lights:0.75")
        );
    }

    #[test]
    fn f1_menu_settings_emit_expected_environment() {
        use crate::config::{MnkMode, StatsCorner};
        use crate::dlss::{DlssFrameGen, DlssRrPreset};

        // Defaults leave all optional F1 overrides unset.
        let def_env = environment(&Settings::default(), 8);
        for k in [
            "VICTORY_STATS_CORNER",
            "VICTORY_COMPILE_BANNER",
            "VICTORY_DISPLAY",
            "VICTORY_HDR_PAPER_WHITE",
            "VICTORY_DLSS_RR_PRESET",
            "VICTORY_MNK",
            "VICTORY_MOUSE_SENS",
            "VICTORY_MOUSE_INVERT_Y",
            "VICTORY_STATS",
        ] {
            assert_eq!(get(&def_env, k), None, "default should not set {k}");
        }

        let s = Settings {
            dlss: true,
            dlss_mode: DlssMode::UltraPerformance,
            dlss_preset: DlssPreset::E,
            dlss_rr: true,
            dlss_rr_preset: DlssRrPreset::F,
            dlss_fg: DlssFrameGen::X2,
            fps_limit: FpsLimit::Fps144,
            stats_level: Some(1),
            stats_corner: StatsCorner::Br,
            compile_banner: false,
            borderless: false,
            hdr_paper_white: 260,
            mnk_mode: MnkMode::On,
            mouse_sens: Some(1.35),
            mouse_invert_y: true,
            ..Settings::default()
        };
        let env = environment(&s, 8);
        assert_eq!(get(&env, "VICTORY_DLSS_MODE"), Some("ultraperformance"));
        assert_eq!(get(&env, "VICTORY_DLSS_PRESET"), Some("e"));
        assert_eq!(get(&env, "VICTORY_DLSS_RR_PRESET"), Some("f"));
        assert_eq!(get(&env, "VICTORY_DLSS_G"), Some("2"));
        assert_eq!(get(&env, "VICTORY_FPS_LIMIT"), Some("144"));
        assert_eq!(get(&env, "VICTORY_STATS"), Some("1"));
        assert_eq!(get(&env, "VICTORY_FPS_COUNTER"), Some("1"));
        assert_eq!(get(&env, "VICTORY_STATS_CORNER"), Some("br"));
        assert_eq!(get(&env, "VICTORY_COMPILE_BANNER"), Some("0"));
        assert_eq!(get(&env, "VICTORY_DISPLAY"), Some("windowed"));
        assert_eq!(get(&env, "VICTORY_HDR_PAPER_WHITE"), Some("260"));
        assert_eq!(get(&env, "VICTORY_MNK"), Some("1"));
        assert_eq!(get(&env, "VICTORY_MOUSE_SENS"), Some("1.35"));
        assert_eq!(get(&env, "VICTORY_MOUSE_INVERT_Y"), Some("1"));
    }

    #[test]
    fn mods_environment_switches_follow_settings() {
        // Default: mods enabled, nothing disabled -> neither switch is emitted.
        let def = environment(&Settings::default(), 8);
        assert_eq!(get(&def, "VICTORY_MODS"), None);
        assert_eq!(get(&def, "VICTORY_MODS_DISABLED"), None);

        // Master off -> VICTORY_MODS=0, no VICTORY_MODS_DISABLED.
        let off = Settings {
            mods_enabled: false,
            disabled_mods: vec!["kerosene.asi".into()],
            ..Settings::default()
        };
        let env_off = environment(&off, 8);
        assert_eq!(get(&env_off, "VICTORY_MODS"), Some("0"));
        assert_eq!(get(&env_off, "VICTORY_MODS_DISABLED"), None);

        // Master on + disabled list -> VICTORY_MODS_DISABLED comma-separated.
        let partial = Settings {
            mods_enabled: true,
            disabled_mods: vec!["Native_Input.DLL".into(), "kerosene.asi".into()],
            ..Settings::default()
        };
        let env_partial = environment(&partial, 8);
        assert_eq!(get(&env_partial, "VICTORY_MODS"), None);
        assert_eq!(
            get(&env_partial, "VICTORY_MODS_DISABLED"),
            Some("native_input.dll,kerosene.asi")
        );

        // Extra environment override still wins.
        let overridden = Settings {
            mods_enabled: false,
            extra_env: "VICTORY_MODS=1".into(),
            ..Settings::default()
        };
        assert_eq!(get(&environment(&overridden, 8), "VICTORY_MODS"), Some("1"));
    }
}
