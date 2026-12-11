//! What `victory.exe` is started with: arguments and environment, for a game
//! run and for `warm --vk` alike (the same exe and graphics switches, so the
//! pipelines warmed are the ones the run asks for: the driver's cache keys on
//! the exe's path and the shader translation keys on the RT switches).

use std::path::{Path, PathBuf};

use crate::config::{GAME_EXE, Settings};

/// The validated Vulkan profile (runs 2077/2082/2087/2089, after wave 20): every switch the launcher
/// sets that the user does not choose in the window. One table, so a switch
/// that becomes victory's own default is one line to delete.
pub const VK_DEFAULTS: &[(&str, &str)] = &[
    ("VICTORY_SHADER_LOOP_LIMIT", "1048576"),
    ("VICTORY_VK_RING_VRAM", "1"),
    ("VICTORY_VK_BDA_RECORDS", "0"),
    ("VICTORY_VK_CBV_SSBO", "1"),
    ("VICTORY_VK_GPU_DETILE", "0"),
    ("VICTORY_VK_RESIDENCY", "1"),
    ("VICTORY_VK_RES_SHRINK_FRAMES", "20"),
    ("VICTORY_VK_BREADCRUMBS", "0"),
    ("VICTORY_VK_TEX_STALE", "1"),
    ("VICTORY_VK_EXIT_ON_LOST", "1"),
    ("VICTORY_VK_WAIT_BUDGET_S", "8"),
    ("VICTORY_VK_GFX_WAIT_MS", "50"),
    ("VICTORY_VK_CMD_RELEASE", "1"),
    ("VICTORY_VK_CMD_POOL", "release"),
    ("VICTORY_VK_PRESENT_THREAD", "1"),
    ("VICTORY_VK_CLASS_C", "1"),
    ("VICTORY_VK_MEM_PRIO", "1"),
    ("VICTORY_VK_RES_HIGH", "90"),
    ("VICTORY_VK_RES_LOW", "84"),
    ("VICTORY_VK_DEDICATED_MIN_MB", "4"),
    ("VICTORY_VK_SMALL_BLOCK_MB", "4"),
    ("VICTORY_VK_ARENA_KEEP_EMPTY", "0"),
    ("VICTORY_VK_PIPE_EVICT_FRAMES", "1200"),
    ("VICTORY_VK_ALIAS_TARGETS", "1"),
    ("VICTORY_VK_ALIAS_TAKEOVER", "1"),
    ("VICTORY_VK_ALIAS_READERS_PRIVATE", "0"),
    ("VICTORY_VK_ALIAS_EXCLUDE_HDR", "10"),
    ("VICTORY_VK_CB_TRANSFER", "1"),
    ("VICTORY_VK_FETCH_BATCH", "1"),
    ("VICTORY_VK_PREFETCH_HOT", "1"),
    ("VICTORY_VK_ASYNC_SUBMIT", "0"),
    ("VICTORY_VK_SYNC_THREADS", "6"),
    ("VICTORY_VK_SWAPCHAIN_IMAGES", "3"),
    ("VICTORY_VK_TEX_SHRINK_SUPERSEDED", "1"),
    ("VICTORY_VK_DIRECT_INDIRECT_DISPATCH", "1"),
    ("VICTORY_VK_HOIST_RANGES", "1"),
    ("VICTORY_CLWB_RECORD", "0"),
    ("VICTORY_CLWB_DIRTY", "0"),
    ("VICTORY_VK_ECL_COALESCE", "1"),
    ("VICTORY_VK_ECL_COALESCE_PERQ", "1"),
    ("VICTORY_VK_ECL_COALESCE_MAX", "8"),
    ("VICTORY_VK_ECL_COALESCE_MAX_LISTS", "128"),
    ("VICTORY_VK_ECL_COALESCE_AGE_US", "2000"),
    ("VICTORY_VK_ECL_COALESCE_WRITES", "hold"),
    ("VICTORY_VK_ECL_COALESCE_STALL_MS", "20"),
    ("VICTORY_VK_DS_BATCH_NOTIFY", "1"),
    ("VICTORY_VK_DS_PLAIN_VIEW", "1"),
    ("VICTORY_VK_GPU_BCPACK", "0"),
    ("VICTORY_VK_TEX_RETIRE_SUPERSEDED", "1"),
    ("VICTORY_VK_ACTIVE_GROW_PCT", "0"),
    ("VICTORY_VK_FINAL_CHUNKS", "1"),
    ("VICTORY_VK_RT_INPLACE", "1"),
    ("VICTORY_VK_RT_REFIT", "1"),
    ("VICTORY_VK_MAGENTA_WATCH", "0"),
    ("VICTORY_VK_XLAT2", "1"),
    ("VICTORY_VK_XLAT2_TEX", "1"),
    ("VICTORY_VK_BARRIER_OPT", "1"),
    ("VICTORY_VK_VALUE_DEFER", "1"),
    ("VICTORY_VK_PIPE_SUBMIT", "1"),
    ("VICTORY_VK_PIPE_PRESENT", "1"),
    ("VICTORY_VK_DESC_HEAP_VRAM", "1"),
    ("VICTORY_WAVE_SELECTIVE_SKIPS", "1"),
    ("VICTORY_VK_RV_RING", "global"),
    ("VICTORY_APU_ASYNC", "1"),
    ("VICTORY_VK_ADDR_REPORT", "1"),
    ("VICTORY_VK_RT_TLAS_BATCH", "1"),
    ("VICTORY_VK_QUEUE_MODE", "async_compute"),
    ("VICTORY_VK_PRESENT_DEDICATED_QUEUE", "1"),
    ("VICTORY_VK_KEPT_MIPS_MB", "1536"),
    ("VICTORY_VK_TEX_RETIRE_FRAMES", "12"),
    ("VICTORY_VK_TEX_RETIRE_DROPS", "128"),
    ("VICTORY_VK_RES_BEGIN_CAP", "1"),
    ("VICTORY_VK_PIPE_HANG_DUMP", "0"),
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

/// Sets `key` in `env`, replacing an earlier value in place.
fn set(env: &mut Vec<(String, String)>, key: &str, value: impl Into<String>) {
    let value = value.into();
    match env.iter_mut().find(|(k, _)| k.eq_ignore_ascii_case(key)) {
        Some(slot) => slot.1 = value,
        None => env.push((key.to_owned(), value)),
    }
}

/// The environment `victory.exe` gets, in order: the Vulkan profile, the
/// window's choices, the paths, then the user's overrides (which win).
/// `cores`: logical processors, for the automatic compile threads.
pub fn environment(s: &Settings, cores: usize) -> Vec<(String, String)> {
    let mut env: Vec<(String, String)> = vk_defaults()
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    let (w, h) = s.display_size();
    set(&mut env, "VICTORY_DISPLAY_MODE", format!("{w}x{h}"));
    set(&mut env, "VICTORY_FPS", s.fps.env());
    set(&mut env, "VICTORY_VK_PRESENT_MODE", s.present.env());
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
    set(
        &mut env,
        "VICTORY_FPS_COUNTER",
        if s.fps_overlay { "1" } else { "0" },
    );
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
pub fn warm_args(s: &Settings, list: &Path, jobs: usize) -> Vec<String> {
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
    args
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
    use crate::config::{Console, FpsCap, PresentMode, Resolution};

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
            "VICTORY_FPS",
            "VICTORY_VK_PRESENT_MODE",
            "VICTORY_VK_HW_RT",
            "VICTORY_AMBIENT",
            "VICTORY_FPS_COUNTER",
            "VICTORY_VK_COMPILE_THREADS",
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
            ("VICTORY_VK_GPU_DETILE", "0"),
            ("VICTORY_VK_RES_HIGH", "90"),
            ("VICTORY_VK_RES_LOW", "84"),
            ("VICTORY_VK_ARENA_KEEP_EMPTY", "0"),
            ("VICTORY_VK_QUEUE_MODE", "async_compute"),
            ("VICTORY_VK_PRESENT_DEDICATED_QUEUE", "1"),
            ("VICTORY_VK_KEPT_MIPS_MB", "1536"),
            ("VICTORY_VK_TEX_RETIRE_FRAMES", "12"),
            ("VICTORY_VK_TEX_RETIRE_DROPS", "128"),
            ("VICTORY_VK_RES_BEGIN_CAP", "1"),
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
        assert_eq!(get(&env, "VICTORY_VK_HW_RT"), Some("1"));
        assert_eq!(get(&env, "VICTORY_AMBIENT"), Some("0"));
        assert_eq!(get(&env, "VICTORY_FPS_COUNTER"), Some("0"));
        assert_eq!(get(&env, "VICTORY_VK_COMPILE_THREADS"), Some("10"));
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
        let a = warm_args(&s, Path::new(r"C:\p\intro.txt.gz"), 12);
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
            warm_args(&Settings::default(), Path::new("l.txt"), 0).len(),
            7
        );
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
}
