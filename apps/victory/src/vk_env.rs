//! The environment a run starts from: Vulkan, and the switches that key it.
//!
//! `victory-gpu` and `victory-vk` read their own switches with the proven
//! values as defaults, so a bare `victory run` needs no environment. Two
//! switches are also read by other crates straight from the environment
//! (`victory-shader`'s `emit::hw_rt` and its translation cache key):
//! `VICTORY_BACKEND` and `VICTORY_VK_HW_RT`. They are exported here, once,
//! before anything reads them, so every crate sees the same values and the
//! shader cache is keyed as it always was
//! (`VICTORY_BACKEND=vk VICTORY_VK_HW_RT=1`).
//!
//! The switches that key translations or pipelines and
//! that every validated run set by hand are defaults too
//! ([`VK_KEYED_DEFAULTS`]: W30, W33, W19C=3), exported the same way, so the
//! caches those runs made stay valid for a bare run.
//!
//! An explicit value wins (`VICTORY_VK_HW_RT=0` turns ray tracing off), but
//! for `VICTORY_BACKEND`: Vulkan is the only host backend, so any other value
//! is said to be ignored and replaced.
//!
//! The actiVIty bench kit (`BENCH_RUN_CODE`, `BENCH_DATA_DIR`,
//! `BENCH_CONSOLE` or `BENCH_ENV` set: [`bench_mode`]) starts the title with
//! switches of its own naming and no hands on the keyboard; [`compat`] maps
//! them onto what this build reads, again only where the variable asked for
//! is unset:
//!
//! - always: `VICTORY_RESOLUTION` is also `VICTORY_OUTPUT` when it is one of
//!   the title's sizes, and `VICTORY_DEVICE_TYPE` (`series_s`, `series_x`)
//!   is `VICTORY_CONSOLE`;
//! - on Series S or in a bench run, `VICTORY_UPSCALER=off` (or empty, or no
//!   kind) is the title's own upscaler (6): the title's pick on Series S is
//!   FidelityFX, which draws black. A value that names a kind (`6`, `7`,
//!   `taau`, `fsr`) or `dlss` is left as it is, and so is a missing one;
//! - in a bench run only: `VICTORY_STATS=0` (no stats card in the shots),
//!   `VICTORY_MNK=0` (no `bindings.ini` from the repository or
//!   `%LOCALAPPDATA%` taking the keys: the stock stand-in pad, W/A/S/D,
//!   I/J/K/L, Enter), `VICTORY_VK_EXIT_ON_LOST=1` (a lost device ends the
//!   run instead of hanging it), and `VICTORY_AMBIENT=0.6` when ray tracing is
//!   off (`VICTORY_VK_HW_RT=0`), so the shots are not black or magenta
//!   there. `VICTORY_VK_KEPT_MIPS_MB` is left as it is: the kept textures'
//!   cap is a VRAM budget, and a bench run keeps the 1536 MB default's
//!   stability.

use victory_loader::resolution::{parse_output, parse_upscaler};

/// What to set in the environment, given what is set: `(name, value)` pairs.
/// `VICTORY_BACKEND` ends as `vk` whatever it was; ray tracing is on unless
/// it was said.
pub fn missing(backend: Option<&str>, hw_rt: Option<&str>) -> Vec<(&'static str, &'static str)> {
    let mut out = Vec::new();
    if backend != Some("vk") {
        out.push(("VICTORY_BACKEND", "vk"));
    }
    if hw_rt.is_none() {
        out.push(("VICTORY_VK_HW_RT", "1"));
    }
    out
}

/// The validated Vulkan switches that key translations or pipelines, set
/// when unset (12-13): Wave 30's room-checked roots, Wave
/// 33's one layout and the W19C clean-ups, exactly as the launcher's and the
/// run queue's explicit settings had them, so the raw translation key
/// (`VICTORY_SHADER_W19C_OPT=3` is one of its switches), the DXIL and `.spv`
/// caches and the warm stamp stay what those settings made. (W30 and W33
/// also default on in victory-vk itself.)
pub const VK_KEYED_DEFAULTS: [(&str, &str); 3] = [
    ("VICTORY_VK_W30_BDA_ROOTS", "1"),
    ("VICTORY_VK_W33_ONE_LAYOUT", "1"),
    ("VICTORY_SHADER_W19C_OPT", "3"),
];

/// Which of [`VK_KEYED_DEFAULTS`] to set, given what is set (`get`: a value,
/// blank counts as unset).
pub fn keyed_missing(get: &dyn Fn(&str) -> Option<String>) -> Vec<(&'static str, &'static str)> {
    VK_KEYED_DEFAULTS
        .into_iter()
        .filter(|(k, _)| get(k).is_none_or(|v| v.trim().is_empty()))
        .collect()
}

/// Exports the defaults of [`missing`] into this process's environment.
/// Call it first thing in a command that runs the title (before any thread
/// of ours reads the environment). `series_s`: the command line asks for the
/// Series S console.
pub fn export_defaults(series_s: bool) {
    let get = |k: &str| std::env::var(k).ok().filter(|v| !v.trim().is_empty());
    let backend = get("VICTORY_BACKEND");
    if let Some(asked) = backend.as_deref()
        && asked != "vk"
    {
        println!("env            VICTORY_BACKEND={asked} is ignored: Vulkan is the only backend");
    }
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
    for (k, v) in missing(backend.as_deref(), hw_rt.as_deref()) {
        // SAFETY: called at the start of `main`'s command dispatch, before
        // any thread of ours reads or writes the environment.
        unsafe { std::env::set_var(k, v) };
    }
    for (k, v) in keyed_missing(&|k| std::env::var(k).ok()) {
        // SAFETY: same single-threaded startup window as above.
        unsafe { std::env::set_var(k, v) };
    }
    // The bench kit's names and defaults, last: they read what is set now.
    for (k, v, why) in compat(&|k| std::env::var(k).ok(), series_s) {
        // SAFETY: same single-threaded startup window as above.
        unsafe { std::env::set_var(k, &v) };
        println!("env            {k}={v} ({why})");
    }
}

/// For standalone `victory.exe` launches (not from `victory-launcher` and not
/// a benchmark / automated save run), loads saved F1 menu settings from
/// `victory-launcher.toml` into ONLY unset `VICTORY_*` environment variables
/// so explicit CLI/env vars always take precedence.
pub fn export_saved_menu_settings() {
    let get = |k: &str| std::env::var(k).ok();
    if !should_load_saved_menu(&get) {
        return;
    }
    let Some(path) = victory_gpu::menu::launcher_config_path() else {
        return;
    };
    let Ok(toml) = std::fs::read_to_string(&path) else {
        return;
    };
    for (k, v) in victory_gpu::menu::saved_menu_env(&toml, &get) {
        // SAFETY: called during single-threaded startup before any worker threads spawn.
        unsafe { std::env::set_var(k, &v) };
        println!("env            {k}={v} (saved F1 menu)");
    }
}

/// Whether standalone `victory.exe` should read saved F1 menu settings from
/// `victory-launcher.toml`: disabled when launched by the launcher (which
/// already exports the exact env) or in any benchmark / automated save run.
pub fn should_load_saved_menu(get: Get) -> bool {
    if value(get, "VICTORY_LAUNCHER_CONFIG").is_some()
        || value(get, "VICTORY_BENCH").is_some()
        || value(get, "VICTORY_RUN_SAVES").is_some()
        || bench_mode(get)
    {
        return false;
    }
    true
}

/// The variable that names the file for the driver's report of a GPU crash.
const FAULT_DUMP: &str = "VICTORY_VK_FAULT_DUMP";

/// The [`FAULT_DUMP`] file to set, given what is set: `vk-fault.bin` in the
/// data folder's `logs`, where the launcher has it too. Any value the user
/// gave stands, an empty one and `0` (no report) as well.
fn fault_dump(
    set: Option<&std::ffi::OsStr>,
    cfg: &victory_core::Config,
) -> anyhow::Result<Option<std::path::PathBuf>> {
    if set.is_some() {
        return Ok(None);
    }
    // Absolute: the title may change the working folder.
    let file = cfg.data_subdir("logs")?.join("vk-fault.bin");
    Ok(Some(std::path::absolute(&file).unwrap_or(file)))
}

/// Exports [`FAULT_DUMP`]'s default for a run of the title. It costs nothing
/// until the device is lost: only then is it read. Call it beside
/// [`export_defaults`]. Without a usable data folder the run goes on without.
pub fn export_fault_dump() {
    let set = std::env::var_os(FAULT_DUMP);
    let file = victory_core::Config::load().and_then(|cfg| fault_dump(set.as_deref(), &cfg));
    match file {
        // SAFETY: called at the start of `main`'s command dispatch, before
        // any thread of ours reads or writes the environment.
        Ok(Some(file)) => unsafe { std::env::set_var(FAULT_DUMP, file) },
        Ok(None) => {}
        Err(e) => println!("env            no {FAULT_DUMP}: {e:#}"),
    }
}

/// The variables a bench run is known by.
pub const BENCH_VARS: [&str; 4] = [
    "BENCH_RUN_CODE",
    "BENCH_DATA_DIR",
    "BENCH_CONSOLE",
    "BENCH_ENV",
];

/// The environment as [`compat`] reads it.
type Get<'a> = &'a dyn Fn(&str) -> Option<String>;

/// A variable's value when it is set to something.
fn value(get: Get, name: &str) -> Option<String> {
    get(name)
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

/// Whether this is a bench run: one of [`BENCH_VARS`] is set to something.
pub fn bench_mode(get: Get) -> bool {
    BENCH_VARS.iter().any(|k| value(get, k).is_some())
}

/// `VICTORY_DEVICE_TYPE` (`series_s`, `Series-X`, ...) as a console name.
fn device_type_console(get: Get) -> Option<&'static str> {
    match value(get, "VICTORY_DEVICE_TYPE")?
        .to_ascii_lowercase()
        .replace('_', "-")
        .as_str()
    {
        "series-s" => Some("series-s"),
        "series-x" => Some("series-x"),
        _ => None,
    }
}

/// What the bench kit's names and defaults ask for, as `(variable, value,
/// why)` for the variables that are unset (see the module's notes).
/// `series_s_flag`: `--console series-s`; `VICTORY_CONSOLE` (or its alias,
/// `VICTORY_DEVICE_TYPE`) wins over it, as in `run`.
pub fn compat(get: Get, series_s_flag: bool) -> Vec<(&'static str, String, &'static str)> {
    let mut out = Vec::new();
    let bench = bench_mode(get);
    let unset = |k: &str| value(get, k).is_none();

    // The console: `VICTORY_DEVICE_TYPE` is `VICTORY_CONSOLE`.
    let named = value(get, "VICTORY_CONSOLE");
    let alias = named.is_none().then(|| device_type_console(get)).flatten();
    if let Some(console) = alias {
        out.push(("VICTORY_CONSOLE", console.to_owned(), "VICTORY_DEVICE_TYPE"));
    }
    let series_s = match named.as_deref().or(alias) {
        Some("series-s") => true,
        Some("series-x") => false,
        _ => series_s_flag,
    };

    // The output size: `VICTORY_RESOLUTION` when it is one we take.
    if unset("VICTORY_OUTPUT")
        && let Some(spec) = value(get, "VICTORY_RESOLUTION")
        && let Some((w, h)) =
            parse_output(&spec).or_else(|| victory_loader::ultrawide::parse(&spec))
    {
        out.push(("VICTORY_OUTPUT", format!("{w}x{h}"), "VICTORY_RESOLUTION"));
    }

    // The upscaler: no kind named (`off`, empty, anything else but `dlss`)
    // is the title's own where the title's pick would be FidelityFX (black).
    // On Series S, leaving `VICTORY_UPSCALER` unset also lets the title pick
    // FidelityFX (black), so default it to 6 there too. DLSS ignores this.
    let dlss = value(get, "VICTORY_DLSS").is_some_and(|v| v == "1");
    if !dlss {
        match get("VICTORY_UPSCALER") {
            Some(raw)
                if (series_s || bench)
                    && parse_upscaler(&raw).is_none()
                    && !raw.trim().eq_ignore_ascii_case("dlss") =>
            {
                out.push((
                    "VICTORY_UPSCALER",
                    "6".to_owned(),
                    "no upscaler named: the title's own, not FidelityFX",
                ));
            }
            None if series_s => {
                out.push((
                    "VICTORY_UPSCALER",
                    "6".to_owned(),
                    "Series S default: the title's own, not FidelityFX",
                ));
            }
            _ => {}
        }
    }

    if bench {
        for (k, v, why) in [
            (
                "VICTORY_STATS",
                "0",
                "bench run: no stats card in the shots",
            ),
            (
                "VICTORY_MNK",
                "0",
                "bench run: the stock keys, no bindings.ini",
            ),
            (
                "VICTORY_PADS",
                "0",
                "bench run: keyboard stand-in pad only, no physical or HID pads",
            ),
            (
                "VICTORY_VK_EXIT_ON_LOST",
                "1",
                "bench run: a lost device ends the run",
            ),
            (
                "VICTORY_PREWARM",
                "0",
                "bench run: the kit warms shaders itself",
            ),
        ] {
            if unset(k) {
                out.push((k, v.to_owned(), why));
            }
        }
        // Without rays the stand-in light keeps the shots from going black.
        let hw_rt = value(get, "VICTORY_VK_HW_RT").or_else(|| value(get, "VICTORY_HW_RT"));
        if hw_rt.as_deref() == Some("0") && unset("VICTORY_AMBIENT") {
            out.push((
                "VICTORY_AMBIENT",
                "0.6".to_owned(),
                "bench run without ray tracing",
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fault_dump_goes_to_the_logs_unless_said() {
        let dir = crate::warm::test_dir("fault-dump");
        let cfg = victory_core::Config {
            data_dir: dir.path().join("data"),
            ..Default::default()
        };
        // Said, off included: left alone, and no folder is made.
        for said in ["", "0", "mine.bin"] {
            assert_eq!(fault_dump(Some(said.as_ref()), &cfg).unwrap(), None);
        }
        assert!(!cfg.data_dir.exists());
        let logs = cfg.data_dir.join("logs");
        let file = fault_dump(None, &cfg).unwrap().unwrap();
        assert!(file.is_absolute());
        assert_eq!(
            file,
            std::path::absolute(logs.join("vk-fault.bin")).unwrap()
        );
        assert!(logs.is_dir());
    }

    #[test]
    fn a_bare_run_gets_vulkan_with_ray_tracing() {
        assert_eq!(
            missing(None, None),
            vec![("VICTORY_BACKEND", "vk"), ("VICTORY_VK_HW_RT", "1")]
        );
    }

    #[test]
    fn explicit_values_win() {
        assert_eq!(missing(Some("vk"), Some("0")), vec![]);
        assert_eq!(missing(Some("vk"), None), vec![("VICTORY_VK_HW_RT", "1")]);
        assert_eq!(missing(None, Some("0")), vec![("VICTORY_BACKEND", "vk")]);
    }

    /// The translator's cache key and `emit::hw_rt` read `VICTORY_BACKEND`:
    /// it must be `vk` in every run, also where an old profile says `d3d12`.
    #[test]
    fn another_backend_is_replaced_by_vulkan() {
        assert_eq!(
            missing(Some("d3d12"), None),
            vec![("VICTORY_BACKEND", "vk"), ("VICTORY_VK_HW_RT", "1")]
        );
        assert_eq!(
            missing(Some("d3d12"), Some("0")),
            vec![("VICTORY_BACKEND", "vk")]
        );
    }

    #[test]
    fn the_keyed_vk_switches_default_to_the_validated_profile() {
        // Unset (or blank): the launcher's and run queue's explicit values.
        assert_eq!(keyed_missing(&|_| None), VK_KEYED_DEFAULTS.to_vec());
        assert_eq!(
            keyed_missing(&|k| (k == "VICTORY_SHADER_W19C_OPT").then(|| " ".to_owned())),
            VK_KEYED_DEFAULTS.to_vec()
        );
        assert_eq!(
            VK_KEYED_DEFAULTS,
            [
                ("VICTORY_VK_W30_BDA_ROOTS", "1"),
                ("VICTORY_VK_W33_ONE_LAYOUT", "1"),
                ("VICTORY_SHADER_W19C_OPT", "3"),
            ]
        );
        // An explicit value wins (an A/B's =0 too).
        let set = |k: &str| (k == "VICTORY_VK_W30_BDA_ROOTS").then(|| "0".to_owned());
        assert_eq!(
            keyed_missing(&set),
            vec![
                ("VICTORY_VK_W33_ONE_LAYOUT", "1"),
                ("VICTORY_SHADER_W19C_OPT", "3")
            ]
        );
    }

    /// What `compat` gives for an environment of `vars` (name, value), as
    /// (name, value) pairs.
    fn asks(vars: &[(&str, &str)], series_s: bool) -> Vec<(&'static str, String)> {
        let env: std::collections::HashMap<String, String> = vars
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        compat(&|k| env.get(k).cloned(), series_s)
            .into_iter()
            .map(|(k, v, _)| (k, v))
            .collect()
    }

    fn has(asked: &[(&'static str, String)], name: &str) -> Option<String> {
        asked
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| v.clone())
    }

    fn is_bench(vars: &[(&str, &str)]) -> bool {
        let env: std::collections::HashMap<String, String> = vars
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        bench_mode(&|k| env.get(k).cloned())
    }

    #[test]
    fn a_plain_run_and_bench_detection() {
        assert_eq!(asks(&[], false), vec![]);
        assert_eq!(
            asks(
                &[("VICTORY_VK_HW_RT", "0"), ("VICTORY_UPSCALER", "off")],
                false
            ),
            vec![],
        );
        for k in BENCH_VARS {
            assert!(is_bench(&[(k, "x")]), "{k}");
            assert!(!is_bench(&[(k, "")]), "{k} empty");
        }
        assert!(!is_bench(&[("VICTORY_STATS", "0")]));
    }

    #[test]
    fn the_resolution_is_the_output_in_every_run() {
        for size in [
            "1280x720",
            "1664x936",
            "1920x1080",
            "2560x1440",
            "3840x2160",
        ] {
            let asked = asks(&[("VICTORY_RESOLUTION", size)], false);
            assert_eq!(has(&asked, "VICTORY_OUTPUT").as_deref(), Some(size));
        }
        let asked = asks(&[("VICTORY_RESOLUTION", " 1920X1080 ")], false);
        assert_eq!(has(&asked, "VICTORY_OUTPUT").as_deref(), Some("1920x1080"));
        // Nor does a size have to be one of the title's modes ...
        let asked = asks(&[("VICTORY_RESOLUTION", "3440x1440")], true);
        assert_eq!(has(&asked, "VICTORY_OUTPUT").as_deref(), Some("3440x1440"));
        // ... but one the loader does not take is not passed on.
        assert_eq!(
            has(
                &asks(&[("VICTORY_RESOLUTION", "640x480")], true),
                "VICTORY_OUTPUT"
            ),
            None
        );
        assert_eq!(
            has(
                &asks(&[("VICTORY_RESOLUTION", "big")], false),
                "VICTORY_OUTPUT"
            ),
            None
        );
        // An output of its own wins (a blank one does not).
        let asked = asks(
            &[
                ("VICTORY_RESOLUTION", "1920x1080"),
                ("VICTORY_OUTPUT", "2560x1440"),
            ],
            false,
        );
        assert_eq!(has(&asked, "VICTORY_OUTPUT"), None);
        let asked = asks(
            &[("VICTORY_RESOLUTION", "1920x1080"), ("VICTORY_OUTPUT", " ")],
            false,
        );
        assert_eq!(has(&asked, "VICTORY_OUTPUT").as_deref(), Some("1920x1080"));
    }

    #[test]
    fn no_upscaler_on_series_s_or_in_a_bench_run_is_the_titles_own() {
        for off in ["off", "OFF", "", "  ", "none", "garbage", "5"] {
            // `--console series-s`
            let asked = asks(&[("VICTORY_UPSCALER", off)], true);
            assert_eq!(
                has(&asked, "VICTORY_UPSCALER").as_deref(),
                Some("6"),
                "{off:?}"
            );
            // A bench run on either console
            let asked = asks(&[("VICTORY_UPSCALER", off), ("BENCH_DATA_DIR", "d")], false);
            assert_eq!(
                has(&asked, "VICTORY_UPSCALER").as_deref(),
                Some("6"),
                "{off:?}"
            );
            // Series X outside a bench run: the title picks 6 itself.
            let asked = asks(&[("VICTORY_UPSCALER", off)], false);
            assert_eq!(has(&asked, "VICTORY_UPSCALER"), None, "{off:?}");
        }
    }

    #[test]
    fn a_named_upscaler_is_left_alone() {
        for kind in [
            "6", "7", "taau", "TAAU", "fsr", "FSR", "dlss", "DLSS", " 7 ",
        ] {
            let asked = asks(&[("VICTORY_UPSCALER", kind), ("BENCH_ENV", "A=1")], true);
            assert_eq!(has(&asked, "VICTORY_UPSCALER"), None, "{kind:?}");
        }
        // Unset on Series S defaults to 6 so the title does not pick black FidelityFX;
        // unset on Series X stays unset (the title picks 6 itself).
        assert_eq!(
            has(&asks(&[("BENCH_ENV", "A=1")], true), "VICTORY_UPSCALER").as_deref(),
            Some("6")
        );
        assert_eq!(
            has(&asks(&[("BENCH_ENV", "A=1")], false), "VICTORY_UPSCALER"),
            None
        );
        // With DLSS the switch is ignored by the run anyway.
        let asked = asks(&[("VICTORY_UPSCALER", "off"), ("VICTORY_DLSS", "1")], true);
        assert_eq!(has(&asked, "VICTORY_UPSCALER"), None);
        let asked = asks(&[("VICTORY_UPSCALER", "off"), ("VICTORY_DLSS", "0")], true);
        assert_eq!(has(&asked, "VICTORY_UPSCALER").as_deref(), Some("6"));
    }

    #[test]
    fn the_console_of_the_environment_wins_over_the_flag() {
        let off = ("VICTORY_UPSCALER", "off");
        // `VICTORY_CONSOLE=series-x` beats `--console series-s`, as in `run`.
        let asked = asks(&[off, ("VICTORY_CONSOLE", "series-x")], true);
        assert_eq!(has(&asked, "VICTORY_UPSCALER"), None);
        let asked = asks(&[off, ("VICTORY_CONSOLE", "series-s")], false);
        assert_eq!(has(&asked, "VICTORY_UPSCALER").as_deref(), Some("6"));
        // The kit's `VICTORY_DEVICE_TYPE` names the console when nothing else does.
        for (device, console) in [
            ("series_s", "series-s"),
            ("Series-S", "series-s"),
            ("series_x", "series-x"),
        ] {
            let asked = asks(&[("VICTORY_DEVICE_TYPE", device)], false);
            assert_eq!(
                has(&asked, "VICTORY_CONSOLE").as_deref(),
                Some(console),
                "{device}"
            );
        }
        let asked = asks(&[off, ("VICTORY_DEVICE_TYPE", "series_s")], false);
        assert_eq!(has(&asked, "VICTORY_UPSCALER").as_deref(), Some("6"));
        let asked = asks(
            &[
                ("VICTORY_DEVICE_TYPE", "series_s"),
                ("VICTORY_CONSOLE", "series-x"),
            ],
            false,
        );
        assert_eq!(has(&asked, "VICTORY_CONSOLE"), None);
        assert_eq!(
            has(
                &asks(&[("VICTORY_DEVICE_TYPE", "xbox")], false),
                "VICTORY_CONSOLE"
            ),
            None
        );
    }

    #[test]
    fn a_bench_run_gets_its_defaults() {
        for k in BENCH_VARS {
            let asked = asks(&[(k, "x")], false);
            assert_eq!(has(&asked, "VICTORY_STATS").as_deref(), Some("0"), "{k}");
            assert_eq!(has(&asked, "VICTORY_MNK").as_deref(), Some("0"), "{k}");
            assert_eq!(has(&asked, "VICTORY_PADS").as_deref(), Some("0"), "{k}");
            assert_eq!(
                has(&asked, "VICTORY_VK_EXIT_ON_LOST").as_deref(),
                Some("1"),
                "{k}"
            );
            assert_eq!(has(&asked, "VICTORY_PREWARM").as_deref(), Some("0"), "{k}");
            // Ray tracing is on (unset is on): no stand-in light.
            assert_eq!(has(&asked, "VICTORY_AMBIENT"), None, "{k}");
        }
        // Without a bench variable none of them is set.
        let asked = asks(&[("VICTORY_VK_HW_RT", "0")], false);
        for k in [
            "VICTORY_STATS",
            "VICTORY_MNK",
            "VICTORY_PADS",
            "VICTORY_VK_EXIT_ON_LOST",
            "VICTORY_PREWARM",
            "VICTORY_AMBIENT",
        ] {
            assert_eq!(has(&asked, k), None, "{k}");
        }
    }

    #[test]
    fn explicit_values_beat_the_bench_defaults() {
        let asked = asks(
            &[
                ("BENCH_RUN_CODE", "ab12"),
                ("VICTORY_STATS", "3"),
                ("VICTORY_MNK", "1"),
                ("VICTORY_PADS", "1"),
                ("VICTORY_VK_EXIT_ON_LOST", "0"),
                ("VICTORY_PREWARM", "compute"),
                ("VICTORY_VK_HW_RT", "0"),
                ("VICTORY_AMBIENT", "floor:0.3"),
            ],
            false,
        );
        assert_eq!(asked, vec![]);
        // A blank value is unset.
        let asked = asks(&[("BENCH_RUN_CODE", "ab12"), ("VICTORY_STATS", " ")], false);
        assert_eq!(has(&asked, "VICTORY_STATS").as_deref(), Some("0"));
    }

    #[test]
    fn the_stand_in_light_is_for_the_ray_tracing_off_pass() {
        // `VICTORY_VK_HW_RT=0`, or the kit's `VICTORY_HW_RT=0` (aliased to it).
        for vars in [
            [("BENCH_ENV", "VICTORY_HW_RT=0"), ("VICTORY_HW_RT", "0")],
            [("BENCH_CONSOLE", "series-s"), ("VICTORY_VK_HW_RT", "0")],
        ] {
            let asked = asks(&vars, false);
            assert_eq!(
                has(&asked, "VICTORY_AMBIENT").as_deref(),
                Some("0.6"),
                "{vars:?}"
            );
        }
        // On, or anything but 0: no light of ours.
        for on in ["1", "on", "true"] {
            let asked = asks(&[("BENCH_RUN_CODE", "x"), ("VICTORY_VK_HW_RT", on)], false);
            assert_eq!(has(&asked, "VICTORY_AMBIENT"), None, "{on}");
        }
        // The vk variable wins over the alias, as in `vkrt::requested`.
        let asked = asks(
            &[
                ("BENCH_RUN_CODE", "x"),
                ("VICTORY_VK_HW_RT", "1"),
                ("VICTORY_HW_RT", "0"),
            ],
            false,
        );
        assert_eq!(has(&asked, "VICTORY_AMBIENT"), None);
    }

    #[test]
    fn standalone_menu_loading_is_gated_off_for_launcher_and_bench_runs() {
        assert!(should_load_saved_menu(&|_| None));
        for gate in [
            "VICTORY_LAUNCHER_CONFIG",
            "VICTORY_BENCH",
            "VICTORY_RUN_SAVES",
            "BENCH_RUN_CODE",
            "BENCH_DATA_DIR",
            "BENCH_CONSOLE",
            "BENCH_ENV",
        ] {
            assert!(
                !should_load_saved_menu(&|k| (k == gate).then(|| "1".into())),
                "{gate} must disable standalone saved menu loading"
            );
        }
    }
}
