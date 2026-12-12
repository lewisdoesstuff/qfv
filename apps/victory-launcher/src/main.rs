//! `victory-launcher`: a window for testers to set VIctory up, warm the
//! Vulkan pipeline cache and start the game, without a command line.
//!
//! It only starts `victory.exe` (beside it, or one chosen): `warm --vk
//! --list <preset>` to warm, `run <game> --execute` to play, both with the
//! same switches. Settings live in `victory-launcher.toml` beside the exe;
//! the paths are also written to `victory.toml` beside `victory.exe`.
//!
//! The Settings tab holds the graphics presets and switches. They reach the
//! game two ways: environment variables (`VICTORY_UPSCALER`, `VICTORY_OUTPUT`,
//! `VICTORY_RENDER_SCALE`, ...) and the game's own `settings.xml`, patched
//! before a launch (`game_settings`).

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
mod preset;
mod process;
mod progress;

#[cfg(windows)]
mod app;
#[cfg(windows)]
mod theme;

#[cfg(windows)]
fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("VIctory Launcher")
            .with_inner_size([960.0, 820.0])
            .with_min_inner_size([720.0, 560.0]),
        centered: true,
        ..Default::default()
    };
    eframe::run_native(
        "VIctory Launcher",
        options,
        Box::new(|cc| Ok(Box::new(app::App::new(cc)))),
    )
}

#[cfg(not(windows))]
fn main() {
    eprintln!("victory-launcher runs on Windows only.");
    std::process::exit(1);
}
