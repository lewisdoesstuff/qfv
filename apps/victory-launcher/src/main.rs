//! `victory-launcher`: Windows launcher for QFV (quite-fast-victory).
//!
//! It only starts `victory.exe` (beside it, or one chosen): `warm --vk
//! --list <preset>` to warm, `run <game> --execute` to play, both with the
//! same switches. Settings live in `victory-launcher.toml` beside the exe;
//! the paths are also written to `victory.toml` beside `victory.exe`.
//!
//! The Display and Graphics tabs hold the presets and switches. They reach
//! the game two ways: environment variables (`VICTORY_UPSCALER`,
//! `VICTORY_OUTPUT`, `VICTORY_RENDER_SCALE`, ...) and the game's own
//! `settings.xml`, patched before a launch (`game_settings`).
//!
//! `--grant-lock-pages <SID>` (`lock_pages`) opens no window: it is how the
//! launcher starts itself as administrator, once, when the user asks for it.
//!
//! The window is drawn with Rune (anomalyco/rune): `ui` lays it out, and
//! `stage` lights it (`VICTORY_LAUNCHER_FX=0` draws it plain).

// No console window behind the launcher in a release build.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod bar;
mod bindings;
mod cache_check;
mod config;
mod dlss;
mod game_settings;
mod graphics;
mod launch;
mod lock_pages;
mod mods_scan;
mod monitor;
mod preset;
mod process;
mod progress;

#[cfg(windows)]
mod app;
#[cfg(windows)]
mod scenes;
#[cfg(windows)]
mod stage;
#[cfg(windows)]
mod theme;
#[cfg(windows)]
mod ui;

/// The window's first size, and its smallest.
#[cfg(windows)]
const SIZE: (f32, f32) = (1100.0, 760.0);
#[cfg(windows)]
const MIN_SIZE: (f32, f32) = (780.0, 560.0);

#[cfg(windows)]
fn spec() -> rune::AppSpec<app::App> {
    rune::AppSpec::<app::App> {
        min_size: Some(MIN_SIZE),
        scenes: scenes::ALL,
        setup: Some(|s, waker| s.attach(waker)),
        poll: Some(|s, seconds, tx| s.tick(seconds, tx)),
        fonts: theme::FONTS,
        families: theme::FAMILIES,
        ..rune::AppSpec::new("QFV Launcher", SIZE, app::App::new, ui::view)
    }
}

#[cfg(windows)]
fn main() {
    // The run as administrator that the large pages button asks for: no window.
    let outcome = match lock_pages::parse_args(std::env::args_os().skip(1)) {
        lock_pages::Request::None => None,
        lock_pages::Request::Grant(sid) => Some(lock_pages::run_elevated(sid)),
        lock_pages::Request::Bad => Some(lock_pages::Outcome::BadArguments),
    };
    if let Some(outcome) = outcome {
        std::process::exit(outcome.exit_code() as i32);
    }
    rune::App::new(spec())
        .compositor(stage::Stage::default())
        .color_scheme(rune::ColorScheme::Dark)
        .on_close(|s, _| s.close())
        .on_quit(|s, _| s.close())
        .run();
}

#[cfg(not(windows))]
fn main() {
    eprintln!("victory-launcher runs on Windows only.");
    std::process::exit(1);
}

#[cfg(all(test, windows))]
mod window_tests;
