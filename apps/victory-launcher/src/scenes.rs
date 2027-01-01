//! Named states of the window, for Rune's snapshots (`--snap out.png
//! --scene <name>`, with the `tooling` feature) and the window's tests.
//! Each replaces the state with one that touches no disk and starts no
//! thread (`App::fixture`), then sets what the scene shows.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use rune::TextEdit;

use crate::app::{App, Facts, Game, Message, PathField, Stop, Tab, Tone, WarmJob};
use crate::bar;
use crate::bindings;
use crate::cache_check;
use crate::config::{self, FpsLimit, HdrMode, Resolution, ShaderMode};
use crate::dlss::{DlssFrameGen, DlssMode};
use crate::game_settings;
use crate::graphics::GraphicsPreset;
use crate::lock_pages;
use crate::mods_scan::{DiscoveredMod, ModKind, ModMeta};
use crate::preset;
use crate::progress;

pub const ALL: &[(&str, fn(&mut App))] = &[
    ("play", play),
    ("play-stale", play_stale),
    ("setup", setup),
    ("prewarm", prewarm),
    ("prewarm-core", prewarm_core),
    ("prewarm-stopping", prewarm_stopping),
    ("translate", translate),
    ("warm-done", warm_done),
    ("running", running),
    ("display", display),
    ("display-dlss", display_dlss),
    ("display-menu", display_menu),
    ("display-sdk-missing", display_sdk_missing),
    ("graphics", graphics),
    ("graphics-custom", graphics_custom),
    ("controls", controls),
    ("mods", mods),
    ("mods-empty", mods_empty),
    ("advanced", advanced),
    ("advanced-open", advanced_open),
    ("advanced-large-pages", advanced_large_pages),
    ("advanced-sign-out", advanced_sign_out),
    ("error", error),
    ("plain", plain),
    ("intro", intro),
];

/// A set-up launcher: the game and `victory.exe` found, the shader cache
/// warm, the DLSS files there.
pub fn ready() -> App {
    let mut app = App::fixture();
    let cache = PathBuf::from(r"C:\Users\player\AppData\Local\victory\cache");
    let data = PathBuf::from(r"C:\Users\player\AppData\Local\victory\data");
    app.set_path(PathField::Game, r"D:\Games\Title".into());
    app.bar = Some(bar::Verdict::On {
        name: "GeForce RTX 5070 Ti".into(),
        visible: 16 << 30,
    });
    app.lock_pages = lock_pages::State::Held;
    app.cache = Some(cache_check::Status::Fresh);
    app.facts = Facts {
        game: config::GameCheck {
            exe: true,
            rpf: true,
        },
        victory_exe: Some(app.launcher_dir.join("victory.exe")),
        list: Some(preset::presets_dir(&app.launcher_dir).join(preset::PROLOGUE_OPEN_WORLD)),
        list_info: Some(Ok(preset::ListInfo {
            records: 5585,
            core: Some(2793),
        })),
        has_shipped_preset: true,
        has_pso_book: true,
        blob: "Pipeline cache: 118 MB (updated 2 h ago)".into(),
        sdk: Some(PathBuf::from(
            r"C:\Users\player\AppData\Local\victory\nvidia\Streamline",
        )),
        sdk_rr: true,
        sdk_fg: true,
        settings_xml: Some(game_settings::path(&data).display().to_string()),
        bindings_path: Some(PathBuf::from(
            r"C:\Users\player\AppData\Local\victory\bindings.ini",
        )),
        bindings_text: bindings::TEMPLATE.to_owned(),
        env_errors: Vec::new(),
        cache_dir: Some(cache),
        mods: Vec::new(),
        mods_dir: app.launcher_dir.join("mods"),
    };
    app
}

fn play(s: &mut App) {
    *s = ready();
}

fn play_stale(s: &mut App) {
    *s = ready();
    s.cache = Some(cache_check::Status::Stale(vec![
        "the GPU driver changed".into(),
    ]));
}

/// A first start: nothing chosen yet.
fn setup(s: &mut App) {
    *s = App::fixture();
    s.facts.bindings_text = bindings::TEMPLATE.to_owned();
    s.facts.blob = "Not warmed yet".into();
    s.facts.victory_exe = Some(s.launcher_dir.join("victory.exe"));
    s.bar = Some(bar::Verdict::Off {
        name: "GeForce RTX 5070 Ti".into(),
        visible: 256 << 20,
        above_4g: Some(true),
    });
    if let Some(w) = s.bar.as_ref().and_then(bar::Verdict::warning) {
        s.say(Tone::Warning, w);
    }
}

const WARM_LINES: &[&str] = &[
    "vk list      prologue-early-openworld-vk.txt.gz: 5585 records, 4012 shaders, 0 not in cache",
    "vk archive   reading D:\\Games\\Title\\shaders.rpf",
    "vk archive   4012 of 4012 shaders found",
    "vk check     5585 records: 2734 compute, 2851 graphics; 0 unreadable, 0 without a shader",
    "vk warm      1620/5585 asked or made, pool busy 14 (72.0 s, 22.5/s, ~176 s left)",
    "vk made      1480/5585 made, core 1480/2793",
    "vk warm      2190/5585 asked or made, pool busy 16 (96.0 s, 22.8/s, ~149 s left)",
    "vk made      2140/5585 made, core 2140/2793",
];

fn warm_job(lines: &[&str], mode: ShaderMode, since: u64) -> WarmJob {
    let mut state = progress::Job::new(mode);
    for l in lines {
        state.feed(l);
    }
    let now = Instant::now();
    WarmJob {
        run: None,
        state,
        mode,
        stop_file: PathBuf::new(),
        stopping: None,
        then_play: true,
        started: now.checked_sub(Duration::from_secs(since)).unwrap_or(now),
    }
}

fn with_job(s: &mut App, lines: &[&str], mode: ShaderMode, since: u64, title: &str) {
    *s = ready();
    s.cache = Some(cache_check::Status::Stale(vec![
        "the GPU driver changed".into(),
    ]));
    s.warm = Some(warm_job(lines, mode, since));
    s.log = lines.iter().map(|l| (*l).to_owned()).collect();
    s.log_title = title.into();
    s.output_open = true;
}

/// A warm under way, before its core is made.
fn prewarm(s: &mut App) {
    with_job(s, WARM_LINES, ShaderMode::Warm, 96, "Preparing shaders");
    s.say(
        Tone::Info,
        "Preparing shaders before launch. The game starts automatically when done, or click Stop Warm & Play Now once the core shaders finish.",
    );
}

/// The core is made: the game can start.
fn prewarm_core(s: &mut App) {
    let mut lines = WARM_LINES.to_vec();
    lines.extend([
        "vk warm      3100/5585 asked or made, pool busy 16 (131.0 s, 23.6/s, ~105 s left)",
        "vk made      3010/5585 made, core 2793/2793",
        "vk core      ready: the first 2793 pipelines are made and saved (128.4 s)",
    ]);
    with_job(s, &lines, ShaderMode::Warm, 131, "Preparing shaders");
}

fn prewarm_stopping(s: &mut App) {
    prewarm_core(s);
    if let Some(w) = &mut s.warm {
        w.stopping = Some(Stop {
            at: Instant::now(),
            then_play: true,
        });
    }
    s.say(
        Tone::Info,
        "Saving shader progress before launching the game...",
    );
}

fn translate(s: &mut App) {
    with_job(
        s,
        &[
            "translate    found 26503 shaders in 1 files; 5585 are on your pipeline lists",
            "translate    9000 of the 26503 shaders in shaders.rpf are the core (on a pipeline list)",
            "translate    11840/26503 shaders (11210 new, 630 in the cache already, 0 do not translate) (212.0 s, 55.8/s, ~263 s left)",
            "translate    core ready: the first 9000 shaders are translated (161.0 s)",
        ],
        ShaderMode::Translate,
        212,
        "Shader translation output",
    );
    s.s.shader_mode = ShaderMode::Translate;
}

/// A warm that has ended.
fn warm_done(s: &mut App) {
    let mut lines = WARM_LINES.to_vec();
    lines.extend([
        "vk made      5585/5585 made, core 2793/2793",
        "vk warm      records 5585 (broken 0), asked: compute 2734 graphics 2851, refused 0, failed 0; blob 118 MB; 243.0 s",
    ]);
    *s = ready();
    let job = warm_job(&lines, ShaderMode::Warm, 243);
    s.log = lines.iter().map(|l| (*l).to_owned()).collect();
    s.log_title = "Shader warm output".into();
    s.output_open = false;
    let summary = job.state.summary().unwrap_or_default().to_owned();
    s.last_warm = Some(job.state);
    s.say(Tone::Success, format!("Shaders warmed. {summary}"));
}

fn running(s: &mut App) {
    *s = ready();
    let now = Instant::now();
    let log = PathBuf::from(r"C:\Users\player\AppData\Local\victory\data\logs\victory-latest.log");
    s.game = Some(Game {
        run: None,
        started: now.checked_sub(Duration::from_secs(754)).unwrap_or(now),
        log: log.clone(),
    });
    s.log_title = "Game output".into();
    s.message = Some(Message {
        tone: Tone::Info,
        text: format!("Game started. Log: {}", log.display()),
    });
}

fn display(s: &mut App) {
    *s = ready();
    s.tab = Tab::Display;
}

fn display_dlss(s: &mut App) {
    *s = ready();
    s.tab = Tab::Display;
    s.s.dlss = true;
    s.s.dlss_mode = DlssMode::Quality;
    s.s.dlss_rr = true;
    s.s.dlss_fg = DlssFrameGen::X2;
    s.s.hdr = HdrMode::On;
    s.s.fps_limit = FpsLimit::ALL[FpsLimit::ALL.len() - 1];
    s.s.resolution = Resolution::Custom;
    s.s.custom_width = 3440;
    s.s.custom_height = 1440;
    s.fields.custom_width = rune_kit::NumberFieldState::new(Some(3440.0));
    s.fields.custom_height = rune_kit::NumberFieldState::new(Some(1440.0));
}

/// A drop-down open (drawn above the lighting).
fn display_menu(s: &mut App) {
    display(s);
    s.selects
        .insert("hdr", rune_kit::SelectState::with_open(true));
}

fn display_sdk_missing(s: &mut App) {
    display_dlss(s);
    s.facts.sdk = None;
    s.facts.sdk_rr = false;
    s.facts.sdk_fg = false;
    s.dlss_error = Some("could not reach github.com".into());
}

fn graphics(s: &mut App) {
    *s = ready();
    s.tab = Tab::Graphics;
}

fn graphics_custom(s: &mut App) {
    *s = ready();
    s.tab = Tab::Graphics;
    GraphicsPreset::Ultra.apply(&mut s.s);
    s.s.ray_tracing = false;
    s.s.graphics.grass_lod = 1.25;
    s.s.graphics.motion_blur = false;
}

fn controls(s: &mut App) {
    *s = ready();
    s.tab = Tab::Controls;
}

fn mods(s: &mut App) {
    *s = ready();
    s.tab = Tab::Mods;
    s.s.disabled_mods = vec!["kerosene.asi".into()];
    let mods_dir = s.launcher_dir.join("mods");
    s.facts.mods_dir = mods_dir.clone();
    s.facts.mods = vec![
        DiscoveredMod {
            filename: "native_input.dll".into(),
            filename_lower: "native_input.dll".into(),
            path: mods_dir.join("native_input.dll"),
            location: "mods/".into(),
            kind: ModKind::PreMapDll,
            size_bytes: 184_320,
            meta: ModMeta {
                name: Some("PC Native Controls".into()),
                version: Some("1.4.2".into()),
                author: Some("JF".into()),
                description: Some("Native mouse look, keybinds, and dynamic KB/M glyphs.".into()),
            },
        },
        DiscoveredMod {
            filename: "ScriptHookVI.dll".into(),
            filename_lower: "scripthookvi.dll".into(),
            path: mods_dir.join("ScriptHookVI.dll"),
            location: "mods/".into(),
            kind: ModKind::RuntimeSdk,
            size_bytes: 524_288,
            meta: ModMeta {
                name: Some("ScriptHookVI".into()),
                version: Some("0.9.0".into()),
                author: None,
                description: Some("Native script runtime for .asi plugins.".into()),
            },
        },
        DiscoveredMod {
            filename: "Kerosene.asi".into(),
            filename_lower: "kerosene.asi".into(),
            path: s.launcher_dir.join("scripts").join("Kerosene.asi"),
            location: "scripts/".into(),
            kind: ModKind::AsiScript,
            size_bytes: 96_256,
            meta: ModMeta::default(),
        },
        DiscoveredMod {
            filename: "dxgi.dll".into(),
            filename_lower: "dxgi.dll".into(),
            path: mods_dir.join("dxgi.dll"),
            location: "mods/".into(),
            kind: ModKind::ProxyBlocked,
            size_bytes: 40_960,
            meta: ModMeta::default(),
        },
    ];
}

fn mods_empty(s: &mut App) {
    *s = ready();
    s.tab = Tab::Mods;
}

fn advanced(s: &mut App) {
    *s = ready();
    s.tab = Tab::Advanced;
    s.s.extra_env = "VICTORY_VK_SYNC_THREADS=4\n# a note\nnot a pair".into();
    s.fields.extra_env = TextEdit::new(s.s.extra_env.clone());
    s.sync_fields();
}

fn advanced_open(s: &mut App) {
    advanced(s);
    s.defaults_open = true;
}

/// The account does not have the right yet; the streaming boost on.
fn advanced_large_pages(s: &mut App) {
    *s = ready();
    s.tab = Tab::Advanced;
    s.lock_pages = lock_pages::State::Missing;
    s.s.stream_boost = true;
}

/// The right was just given.
fn advanced_sign_out(s: &mut App) {
    advanced_large_pages(s);
    s.finish_large_pages(lock_pages::Outcome::Granted);
}

fn error(s: &mut App) {
    *s = ready();
    s.say(
        Tone::Error,
        "Game exited (exit code: 0xc0000005) after 12:34. Log: C:\\Users\\player\\AppData\\Local\\victory\\data\\logs\\victory-latest.log",
    );
}

/// The window without the lighting stage (`VICTORY_LAUNCHER_FX=0`).
fn plain(s: &mut App) {
    *s = ready();
    s.fx = false;
}

/// The startup cursive-QFV glass intro (use `--at 0.45` etc. to sample frames).
fn intro(s: &mut App) {
    *s = ready();
    s.intro = true;
}
