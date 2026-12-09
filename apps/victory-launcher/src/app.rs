//! The window: paths, options, shader warming, and the launch bar.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use eframe::egui::{self, RichText};

use crate::config::{self, FpsCap, PresentMode, Preset, Resolution, Settings};
use crate::launch;
use crate::preset;
use crate::process::{self, Output, Running};
use crate::progress;
use crate::theme::{self, Theme, color, icon};

/// Output lines kept for the console.
const LOG_LINES: usize = 4000;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tone {
    Info,
    Success,
    Warning,
    Error,
}

struct Message {
    tone: Tone,
    text: String,
}

struct WarmJob {
    run: Running,
    state: progress::Warm,
}

pub struct App {
    s: Settings,
    saved: Settings,
    changed_at: Option<Instant>,
    settings_path: PathBuf,
    launcher_dir: PathBuf,
    theme: Theme,
    cores: usize,
    message: Option<Message>,
    warm: Option<WarmJob>,
    /// The last warm's state, kept to show how it ended.
    last_warm: Option<progress::Warm>,
    game: Option<Running>,
    log: VecDeque<String>,
    log_title: String,
    output_open: bool,
    counter: preset::Counter,
    title_bar_styled: bool,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let theme = theme::apply(&cc.egui_ctx);
        let launcher_dir = config::exe_dir();
        let settings_path = launcher_dir.join(config::FILE);
        let (s, message) = match Settings::load(&settings_path) {
            Ok(s) => (s, None),
            Err(e) => (
                Settings::default(),
                Some(Message {
                    tone: Tone::Warning,
                    text: format!("Settings not read, defaults in use: {e}"),
                }),
            ),
        };
        App {
            saved: s.clone(),
            s,
            changed_at: None,
            settings_path,
            launcher_dir,
            theme,
            cores: std::thread::available_parallelism().map_or(8, |n| n.get()),
            message,
            warm: None,
            last_warm: None,
            game: None,
            log: VecDeque::new(),
            log_title: String::new(),
            output_open: false,
            counter: preset::Counter::default(),
            title_bar_styled: false,
        }
    }

    fn say(&mut self, tone: Tone, text: impl Into<String>) {
        self.message = Some(Message {
            tone,
            text: text.into(),
        });
    }

    fn save_now(&mut self) {
        match self.s.save(&self.settings_path) {
            Ok(()) => self.saved = self.s.clone(),
            Err(e) => self.say(Tone::Error, format!("Settings not saved: {e}")),
        }
        self.changed_at = None;
    }

    /// Saves a moment after the last change (not on every keystroke).
    fn autosave(&mut self) {
        if self.s == self.saved {
            self.changed_at = None;
            return;
        }
        let at = *self.changed_at.get_or_insert_with(Instant::now);
        if at.elapsed() >= Duration::from_millis(800) {
            self.save_now();
        }
    }

    fn victory_exe(&self) -> Option<PathBuf> {
        launch::victory_exe(&self.s, &self.launcher_dir)
    }

    fn cache_dir(&self) -> Option<PathBuf> {
        launch::cache_dir(&self.s)
    }

    fn logs_dir(&self) -> PathBuf {
        launch::data_dir(&self.s)
            .unwrap_or_else(|| self.launcher_dir.clone())
            .join("logs")
    }

    /// The exe and its folder, checked, with `victory.toml` there in step.
    fn prepare(&mut self) -> Option<(PathBuf, PathBuf)> {
        let Some(exe) = self.victory_exe().filter(|p| p.is_file()) else {
            self.say(
                Tone::Error,
                "victory.exe not found: put it beside the launcher, or choose it under Setup.",
            );
            return None;
        };
        let cwd = exe
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| self.launcher_dir.clone());
        if let Err(e) = config::sync_victory_toml(&cwd.join("victory.toml"), &self.s) {
            self.say(Tone::Error, format!("victory.toml not written: {e}"));
            return None;
        }
        self.save_now();
        Some((exe, cwd))
    }

    fn notifier(ctx: &egui::Context) -> Arc<dyn Fn() + Send + Sync> {
        let ctx = ctx.clone();
        Arc::new(move || ctx.request_repaint_after(Duration::from_millis(100)))
    }

    fn start_warm(&mut self, ctx: &egui::Context) {
        if self.game.is_some() {
            self.say(Tone::Warning, "Stop the game before warming shaders.");
            return;
        }
        let cache = self.cache_dir();
        let Some(list) = preset::list_path(&self.s, &self.launcher_dir, cache.as_deref()) else {
            self.say(Tone::Error, "Choose a shader list first.");
            return;
        };
        if !list.is_file() {
            self.say(
                Tone::Error,
                format!("Shader list not found: {}", list.display()),
            );
            return;
        }
        let Some((exe, cwd)) = self.prepare() else {
            return;
        };
        let env = launch::environment(&self.s, self.cores);
        let args = launch::warm_args(&self.s, &list, self.cores);
        let spec = process::Spec {
            exe: &exe,
            args: &args,
            env: &env,
            cwd: &cwd,
            log: self.logs_dir().join("victory-warm-latest.log"),
            output: Output::Pipe,
        };
        match process::spawn(&spec, Self::notifier(ctx)) {
            Ok(run) => {
                self.log.clear();
                self.log_title = "Shader warm output".into();
                self.output_open = true;
                self.message = None;
                self.last_warm = None;
                self.warm = Some(WarmJob {
                    run,
                    state: progress::Warm::default(),
                });
            }
            Err(e) => self.say(
                Tone::Error,
                format!("Could not start {}: {e}", exe.display()),
            ),
        }
    }

    fn cancel_warm(&mut self) {
        if let Some(mut job) = self.warm.take() {
            job.run.stop();
            self.push_log("--- cancelled ---".into());
            self.say(
                Tone::Warning,
                "Shader warm cancelled. What finished stays; run it again to complete it.",
            );
        }
    }

    fn start_game(&mut self, ctx: &egui::Context) {
        if self.warm.is_some() {
            self.say(
                Tone::Warning,
                "Wait for the shader warm to finish (or cancel it) first.",
            );
            return;
        }
        let check = config::check_game_dir(&self.s.game_dir);
        if !check.exe {
            self.say(
                Tone::Error,
                format!(
                    "{} not found in the game folder: choose it under Setup.",
                    config::GAME_EXE
                ),
            );
            return;
        }
        let Some((exe, cwd)) = self.prepare() else {
            return;
        };
        let env = launch::environment(&self.s, self.cores);
        let args = launch::game_args(&self.s);
        let spec = process::Spec {
            exe: &exe,
            args: &args,
            env: &env,
            cwd: &cwd,
            log: self.logs_dir().join("victory-latest.log"),
            output: Output::File,
        };
        match process::spawn(&spec, Self::notifier(ctx)) {
            Ok(run) => {
                self.log.clear();
                self.log_title = "Game output".into();
                self.say(
                    Tone::Info,
                    format!("Game started. Log: {}", run.log.display()),
                );
                self.game = Some(run);
            }
            Err(e) => self.say(
                Tone::Error,
                format!("Could not start {}: {e}", exe.display()),
            ),
        }
    }

    fn push_log(&mut self, line: String) {
        if self.log.len() >= LOG_LINES {
            self.log.pop_front();
        }
        self.log.push_back(line);
    }

    /// Takes the children's new lines and notices when they end.
    fn poll(&mut self) {
        let mut lines = Vec::new();
        let mut warm_ended = None;
        if let Some(job) = &mut self.warm {
            while let Ok(l) = job.run.lines.try_recv() {
                job.state.feed(&l);
                lines.push(l);
            }
            if let Some(status) = job.run.finished() {
                // The last lines may still be in the pipe.
                std::thread::sleep(Duration::from_millis(50));
                while let Ok(l) = job.run.lines.try_recv() {
                    job.state.feed(&l);
                    lines.push(l);
                }
                warm_ended = Some(status);
            }
        }
        let mut game_ended = None;
        if let Some(run) = &mut self.game {
            while let Ok(l) = run.lines.try_recv() {
                lines.push(l);
            }
            if let Some(status) = run.finished() {
                game_ended = Some(status);
            }
        }
        for l in lines {
            self.push_log(l);
        }
        if let Some(status) = warm_ended
            && let Some(job) = self.warm.take()
        {
            if status.success() {
                let s = job.state.summary.clone().unwrap_or_default();
                self.say(Tone::Success, format!("Shaders warmed. {s}"));
            } else {
                self.say(
                    Tone::Error,
                    format!(
                        "Shader warm failed ({status}). See the output below or {}",
                        job.run.log.display()
                    ),
                );
            }
            self.last_warm = Some(job.state);
        }
        if let Some(status) = game_ended
            && let Some(run) = self.game.take()
        {
            let secs = run.started.elapsed().as_secs();
            if status.success() {
                self.say(Tone::Info, format!("Game closed after {}.", clock(secs)));
            } else {
                self.say(
                    Tone::Error,
                    format!(
                        "Game ended ({status}) after {}. Log: {}",
                        clock(secs),
                        run.log.display()
                    ),
                );
            }
        }
    }

    fn pick_folder(current: &str) -> Option<String> {
        let mut d = rfd::FileDialog::new();
        if !current.trim().is_empty() {
            d = d.set_directory(current.trim());
        }
        d.pick_folder().map(|p| p.to_string_lossy().into_owned())
    }

    fn pick_file(current: &str, name: &str, exts: &[&str]) -> Option<String> {
        let mut d = rfd::FileDialog::new().add_filter(name, exts);
        if let Some(dir) = Path::new(current.trim()).parent()
            && dir.is_dir()
        {
            d = d.set_directory(dir);
        }
        d.pick_file().map(|p| p.to_string_lossy().into_owned())
    }

    // ---- drawing ----

    fn header(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(RichText::new("VIctory").heading().color(color::TEXT));
                ui.label(
                    RichText::new("Vulkan launcher: set up, warm shaders, play")
                        .color(color::TEXT_SECONDARY),
                );
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let (text, fill) = if self.game.is_some() {
                    ("Game running", color::SUCCESS)
                } else if self.warm.is_some() {
                    ("Warming shaders", self.theme.accent)
                } else {
                    ("Ready", color::CONTROL_STROKE)
                };
                // A pill of the text's own size (a Frame here would stretch
                // to the header's height).
                let galley = ui.painter().layout_no_wrap(
                    text.to_owned(),
                    egui::TextStyle::Small.resolve(ui.style()),
                    color::TEXT,
                );
                let size = galley.size() + egui::vec2(24.0, 10.0);
                let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
                let painter = ui.painter();
                painter.rect(
                    rect,
                    size.y / 2.0,
                    fill.gamma_multiply(0.25),
                    egui::Stroke::new(1.0, fill),
                    egui::StrokeKind::Inside,
                );
                painter.galley(rect.center() - galley.size() / 2.0, galley, color::TEXT);
            });
        });
    }

    fn message_bar(&mut self, ui: &mut egui::Ui) {
        let Some(m) = &self.message else { return };
        let (accent, glyph) = match m.tone {
            Tone::Info => (self.theme.accent, icon::INFO),
            Tone::Success => (color::SUCCESS, icon::CHECK),
            Tone::Warning => (color::CAUTION, icon::WARNING),
            Tone::Error => (color::CRITICAL, icon::ERROR),
        };
        let text = m.text.clone();
        let mut close = false;
        egui::Frame::new()
            .fill(accent.gamma_multiply(0.12))
            .stroke(egui::Stroke::new(1.0, accent.gamma_multiply(0.6)))
            .corner_radius(egui::CornerRadius::same(4))
            .inner_margin(egui::Margin::symmetric(14, 10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    if self.theme.icons {
                        ui.label(RichText::new(glyph).color(accent));
                    }
                    ui.add(egui::Label::new(RichText::new(text).color(color::TEXT)).wrap());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let x = if self.theme.icons { icon::CANCEL } else { "x" };
                        if ui.add(egui::Button::new(x).frame(false)).clicked() {
                            close = true;
                        }
                    });
                });
            });
        if close {
            self.message = None;
        }
        ui.add_space(4.0);
    }

    fn section_title(&self, ui: &mut egui::Ui, text: &str) {
        ui.add_space(10.0);
        ui.label(
            RichText::new(text)
                .family(theme::strong())
                .size(15.0)
                .color(color::TEXT),
        );
    }

    /// One settings row: title and description on the left, the control on
    /// the right.
    fn row(ui: &mut egui::Ui, title: &str, description: &str, control: impl FnOnce(&mut egui::Ui)) {
        ui.horizontal(|ui| {
            ui.set_min_height(40.0);
            ui.vertical(|ui| {
                ui.set_width((ui.available_width() * 0.42).min(300.0));
                ui.label(RichText::new(title).color(color::TEXT));
                if !description.is_empty() {
                    ui.add(
                        egui::Label::new(
                            RichText::new(description)
                                .small()
                                .color(color::TEXT_TERTIARY),
                        )
                        .wrap(),
                    );
                }
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), control);
        });
    }

    fn divider(ui: &mut egui::Ui) {
        let (rect, _) =
            ui.allocate_exact_size(egui::vec2(ui.available_width(), 1.0), egui::Sense::hover());
        ui.painter().rect_filled(rect, 0.0, color::CARD_STROKE);
    }

    fn path_row(&mut self, ui: &mut egui::Ui, title: &str, description: &str, which: PathField) {
        let hint = match which {
            PathField::Game => String::from(r"e.g. D:\Games\Title"),
            PathField::Victory => self
                .victory_exe()
                .map(|p| format!("auto: {}", p.display()))
                .unwrap_or_else(|| "not found beside the launcher".into()),
            PathField::Cache => launch::cache_dir(&Settings::default())
                .map(|p| format!("default: {}", p.display()))
                .unwrap_or_default(),
            PathField::Data => launch::data_dir(&Settings::default())
                .map(|p| format!("default: {}", p.display()))
                .unwrap_or_default(),
        };
        let browse = self.theme.with_icon(icon::FOLDER, "Browse");
        let mut picked = None;
        let value = match which {
            PathField::Game => &mut self.s.game_dir,
            PathField::Victory => &mut self.s.victory_exe,
            PathField::Cache => &mut self.s.cache_dir,
            PathField::Data => &mut self.s.data_dir,
        };
        Self::row(ui, title, description, |ui| {
            if ui.button(browse).clicked() {
                picked = match which {
                    PathField::Victory => Self::pick_file(value, "victory.exe", &["exe"]),
                    _ => Self::pick_folder(value),
                };
            }
            ui.add(
                egui::TextEdit::singleline(value)
                    .hint_text(hint)
                    .desired_width(ui.available_width().max(160.0)),
            );
        });
        if let Some(p) = picked {
            *value = p;
        }
    }

    fn setup_card(&mut self, ui: &mut egui::Ui) {
        self.section_title(ui, "Setup");
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            self.path_row(
                ui,
                "Game folder",
                "Holds game_scarlett_master.exe and shaders.rpf",
                PathField::Game,
            );
            let check = config::check_game_dir(&self.s.game_dir);
            ui.horizontal(|ui| {
                for (ok, what) in [(check.exe, config::GAME_EXE), (check.rpf, "shaders.rpf")] {
                    let (glyph, c) = if ok {
                        (icon::CHECK, color::SUCCESS)
                    } else {
                        (icon::ERROR, color::CRITICAL)
                    };
                    let text = if self.theme.icons {
                        format!("{glyph} {what}")
                    } else {
                        format!("{} {what}", if ok { "found:" } else { "missing:" })
                    };
                    ui.label(RichText::new(text).small().color(c));
                    ui.add_space(12.0);
                }
            });
            Self::divider(ui);
            self.path_row(
                ui,
                "victory.exe",
                "Found beside the launcher unless you choose one",
                PathField::Victory,
            );
            Self::divider(ui);
            self.path_row(
                ui,
                "Cache folder",
                "Translated shaders and the pipeline cache (VICTORY_CACHE_DIR)",
                PathField::Cache,
            );
            Self::divider(ui);
            self.path_row(
                ui,
                "Data & saves folder",
                "Saves and logs (data_dir)",
                PathField::Data,
            );
        });
    }

    fn graphics_card(&mut self, ui: &mut egui::Ui) {
        self.section_title(ui, "Console & graphics");
        let accent = self.theme.accent;
        let s = &mut self.s;
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            Self::row(
                ui,
                "Console model",
                "The console the game believes it runs on",
                |ui| {
                    egui::ComboBox::from_id_salt("console")
                        .width(200.0)
                        .selected_text(s.console.label())
                        .show_ui(ui, |ui| {
                            for c in config::Console::ALL {
                                ui.selectable_value(&mut s.console, c, c.label());
                            }
                        });
                },
            );
            Self::divider(ui);
            Self::row(
                ui,
                "Resolution",
                "The display mode reported to the game",
                |ui| {
                    if s.resolution == Resolution::Custom {
                        ui.add(
                            egui::DragValue::new(&mut s.custom_height)
                                .range(config::HEIGHTS)
                                .speed(4.0),
                        );
                        ui.label("x");
                        ui.add(
                            egui::DragValue::new(&mut s.custom_width)
                                .range(config::WIDTHS)
                                .speed(4.0),
                        );
                    }
                    egui::ComboBox::from_id_salt("resolution")
                        .width(200.0)
                        .selected_text(s.resolution.label())
                        .show_ui(ui, |ui| {
                            for r in Resolution::ALL {
                                ui.selectable_value(&mut s.resolution, r, r.label());
                            }
                        });
                },
            );
            Self::divider(ui);
            Self::row(ui, "Frame rate cap", "", |ui| {
                egui::ComboBox::from_id_salt("fps")
                    .width(200.0)
                    .selected_text(s.fps.label())
                    .show_ui(ui, |ui| {
                        for f in FpsCap::ALL {
                            ui.selectable_value(&mut s.fps, f, f.label());
                        }
                    });
            });
            Self::divider(ui);
            Self::row(ui, "VSync / present mode", "", |ui| {
                egui::ComboBox::from_id_salt("present")
                    .width(200.0)
                    .selected_text(s.present.label())
                    .show_ui(ui, |ui| {
                        for p in PresentMode::ALL {
                            ui.selectable_value(&mut s.present, p, p.label());
                        }
                    });
            });
            Self::divider(ui);
            Self::row(
                ui,
                "Ray tracing",
                "Vulkan hardware RT. Off lights the scene with a flat ambient light instead.",
                |ui| {
                    theme::toggle(ui, &mut s.ray_tracing, accent);
                    ui.label(if s.ray_tracing { "On" } else { "Off" });
                },
            );
            Self::divider(ui);
            Self::row(ui, "Upscaling", "", |ui| {
                egui::ComboBox::from_id_salt("upscaling")
                    .width(200.0)
                    .selected_text("Off (Native)")
                    .show_ui(ui, |ui| {
                        let _ = ui.selectable_label(true, "Off (Native)");
                        ui.add_enabled(
                            false,
                            egui::Button::selectable(false, "NVIDIA DLSS (coming soon)"),
                        );
                    });
            });
            Self::divider(ui);
            Self::row(
                ui,
                "FPS overlay",
                "Frame rate counter in the corner",
                |ui| {
                    theme::toggle(ui, &mut s.fps_overlay, accent);
                    ui.label(if s.fps_overlay { "On" } else { "Off" });
                },
            );
        });
    }

    fn shaders_card(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        self.section_title(ui, "Shaders");
        let cache = self.cache_dir();
        let list = preset::list_path(&self.s, &self.launcher_dir, cache.as_deref());
        let count = list.as_deref().map(|p| self.counter.get(p));
        let warming = self.warm.is_some();
        let mut start = false;
        let mut cancel = false;
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            let s = &mut self.s;
            let mut pick = false;
            Self::row(
                ui,
                "Shader list",
                "Pipelines to compile before playing, so the game doesn't stall compiling them",
                |ui| {
                    if s.preset == Preset::Custom {
                        let b = self.theme.with_icon(icon::FOLDER, "Choose...");
                        if ui.button(b).clicked() {
                            pick = true;
                        }
                    }
                    ui.add_enabled_ui(!warming, |ui| {
                        egui::ComboBox::from_id_salt("preset")
                            .width(260.0)
                            .selected_text(s.preset.label())
                            .show_ui(ui, |ui| {
                                for p in Preset::ALL {
                                    ui.selectable_value(&mut s.preset, p, p.label());
                                }
                            });
                    });
                },
            );
            if pick
                && let Some(p) =
                    Self::pick_file(&s.custom_list, "Shader list", &["txt", "gz"])
            {
                s.custom_list = p;
            }
            // What the list is.
            let (what, tone) = match (&list, &count) {
                (None, _) => ("No list chosen".to_owned(), color::TEXT_TERTIARY),
                (Some(p), Some(Err(e))) => (
                    format!("{}: {e}", p.display()),
                    if s.preset == Preset::Recorded {
                        color::TEXT_TERTIARY
                    } else {
                        color::CRITICAL
                    },
                ),
                (Some(_), Some(Ok(n))) => (
                    format!(
                        "{} pipelines. The whole game has about {}k: warming an area first is recommended.",
                        group(*n),
                        preset::FULL_GAME / 1000
                    ),
                    color::TEXT_SECONDARY,
                ),
                (Some(_), None) => (String::new(), color::TEXT_SECONDARY),
            };
            ui.add(egui::Label::new(RichText::new(what).small().color(tone)).wrap());
            let status = preset::cache_status(cache.as_deref(), SystemTime::now());
            ui.label(RichText::new(status).small().color(color::TEXT_TERTIARY));
            Self::divider(ui);

            ui.horizontal(|ui| {
                if warming {
                    let b = self.theme.with_icon(icon::CANCEL, "Cancel");
                    if ui.add(egui::Button::new(b).min_size(egui::vec2(120.0, 34.0))).clicked() {
                        cancel = true;
                    }
                } else {
                    let b = self.theme.with_icon(icon::FLASH, "Warm Shaders");
                    let enabled = self.game.is_none() && count.as_ref().is_some_and(|c| c.is_ok());
                    if ui
                        .add_enabled(
                            enabled,
                            theme::accent_button(b, self.theme.accent)
                                .min_size(egui::vec2(160.0, 34.0)),
                        )
                        .clicked()
                    {
                        start = true;
                    }
                }
                let state = self
                    .warm
                    .as_ref()
                    .map(|w| &w.state)
                    .or(self.last_warm.as_ref());
                if let Some(state) = state {
                    ui.vertical(|ui| {
                        let mut bar = egui::ProgressBar::new(state.fraction())
                            .desired_height(8.0)
                            .fill(self.theme.accent)
                            .corner_radius(egui::CornerRadius::same(4));
                        if warming {
                            bar = bar.animate(state.last.is_none());
                        }
                        ui.add(bar);
                        ui.label(
                            RichText::new(state.status())
                                .small()
                                .color(color::TEXT_SECONDARY),
                        );
                    });
                } else if self.game.is_some() {
                    ui.label(
                        RichText::new("Stop the game to warm shaders.")
                            .small()
                            .color(color::TEXT_TERTIARY),
                    );
                }
            });
        });
        if cancel {
            self.cancel_warm();
        }
        if start {
            self.start_warm(ctx);
        }
    }

    fn advanced_card(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.add_space(10.0);
        egui::CollapsingHeader::new(
            RichText::new("Advanced")
                .family(theme::strong())
                .size(15.0)
                .color(color::TEXT),
        )
        .id_salt("advanced")
        .show(ui, |ui| {
            theme::card().show(ui, |ui| {
                ui.set_width(ui.available_width());
                let auto = launch::auto_compile_threads(self.cores);
                let cores = self.cores as u32;
                let s = &mut self.s;
                Self::row(
                    ui,
                    "Shader compile threads",
                    "0 = automatic (cores - 2, between 4 and 10)",
                    |ui| {
                        let label = if s.compile_threads == 0 {
                            format!("Auto ({auto})")
                        } else {
                            String::new()
                        };
                        ui.label(RichText::new(label).color(color::TEXT_SECONDARY));
                        ui.add(egui::Slider::new(&mut s.compile_threads, 0..=cores.max(4)));
                    },
                );
                Self::divider(ui);
                ui.label(RichText::new("Extra environment").color(color::TEXT));
                ui.label(
                    RichText::new(
                        "One KEY=VALUE per line; these win over every default below. # starts a comment.",
                    )
                    .small()
                    .color(color::TEXT_TERTIARY),
                );
                ui.add(
                    egui::TextEdit::multiline(&mut s.extra_env)
                        .font(egui::TextStyle::Monospace)
                        .desired_rows(4)
                        .desired_width(f32::INFINITY)
                        .hint_text("VICTORY_VK_SYNC_THREADS=4"),
                );
                for e in launch::parse_overrides(&s.extra_env).1 {
                    ui.label(RichText::new(e).small().color(color::CRITICAL));
                }
                Self::divider(ui);
                ui.horizontal_wrapped(|ui| {
                    let copy = self.theme.with_icon(icon::COPY, "Copy Launch Command");
                    if ui.button(copy).clicked() {
                        match self.victory_exe() {
                            Some(exe) => {
                                let line = launch::powershell_command(
                                    &exe,
                                    &launch::game_args(&self.s),
                                    &launch::environment(&self.s, self.cores),
                                );
                                ctx.copy_text(line);
                                self.say(
                                    Tone::Info,
                                    "Copied a PowerShell command line that starts the game with these settings.",
                                );
                            }
                            None => self.say(Tone::Error, "victory.exe not found."),
                        }
                    }
                    let open = self.theme.with_icon(icon::FOLDER, "Open Cache Folder");
                    if ui.button(open).clicked() {
                        match self.cache_dir() {
                            Some(d) => open_path(&d),
                            None => self.say(Tone::Error, "Cache folder unknown."),
                        }
                    }
                    let log = self.theme.with_icon(icon::DOCUMENT, "Open Log");
                    if ui.button(log).clicked() {
                        let dir = self.logs_dir();
                        let game = dir.join("victory-latest.log");
                        let warm = dir.join("victory-warm-latest.log");
                        let newest = [game, warm]
                            .into_iter()
                            .filter(|p| p.is_file())
                            .max_by_key(|p| p.metadata().and_then(|m| m.modified()).ok());
                        match newest {
                            Some(p) => open_path(&p),
                            None => self.say(Tone::Info, format!("No log yet in {}", dir.display())),
                        }
                    }
                });
                Self::divider(ui);
                egui::CollapsingHeader::new(format!(
                    "Vulkan profile ({} switches, applied before your extras)",
                    launch::vk_defaults().len()
                ))
                .id_salt("profile")
                .show(ui, |ui| {
                    egui::Grid::new("profile-grid")
                        .num_columns(2)
                        .spacing(egui::vec2(24.0, 2.0))
                        .show(ui, |ui| {
                            for (k, v) in launch::vk_defaults() {
                                ui.label(RichText::new(*k).monospace().color(color::TEXT_SECONDARY));
                                ui.label(RichText::new(*v).monospace());
                                ui.end_row();
                            }
                        });
                });
            });
        });
    }

    fn output_card(&mut self, ui: &mut egui::Ui) {
        if self.log.is_empty() && self.warm.is_none() && self.game.is_none() {
            return;
        }
        ui.add_space(10.0);
        let title = if self.log_title.is_empty() {
            "Output".to_owned()
        } else {
            self.log_title.clone()
        };
        let r = egui::CollapsingHeader::new(
            RichText::new(title)
                .family(theme::strong())
                .size(15.0)
                .color(color::TEXT),
        )
        .id_salt("output")
        .open(Some(self.output_open))
        .show(ui, |ui| {
            egui::Frame::new()
                .fill(color::INPUT)
                .stroke(egui::Stroke::new(1.0, color::CARD_STROKE))
                .corner_radius(egui::CornerRadius::same(8))
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    egui::ScrollArea::vertical()
                        .max_height(260.0)
                        .stick_to_bottom(true)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            for l in &self.log {
                                ui.label(RichText::new(l).monospace().color(color::TEXT_SECONDARY));
                            }
                        });
                });
        });
        if r.header_response.clicked() {
            self.output_open = !self.output_open;
        }
    }

    fn launch_bar(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal(|ui| {
            ui.set_min_height(48.0);
            let text = match &self.game {
                Some(run) => format!(
                    "Running for {}  ·  {}",
                    clock(run.started.elapsed().as_secs()),
                    self.s.console.label()
                ),
                None => {
                    let (w, h) = self.s.display_size();
                    format!(
                        "{}  ·  {w} x {h}  ·  {} fps  ·  RT {}",
                        self.s.console.label(),
                        self.s.fps.label(),
                        if self.s.ray_tracing { "on" } else { "off" }
                    )
                }
            };
            if self.theme.icons {
                ui.label(
                    RichText::new(icon::GAME)
                        .size(18.0)
                        .color(color::TEXT_SECONDARY),
                );
            }
            ui.label(RichText::new(text).color(color::TEXT_SECONDARY));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if self.game.is_some() {
                    let b = self.theme.with_icon(icon::STOP, "Stop");
                    if ui
                        .add(egui::Button::new(b).min_size(egui::vec2(110.0, 40.0)))
                        .clicked()
                        && let Some(mut run) = self.game.take()
                    {
                        run.stop();
                        self.say(Tone::Info, "Game stopped.");
                    }
                } else {
                    let b = RichText::new(self.theme.with_icon(icon::PLAY, "Launch Game"))
                        .size(16.0)
                        .family(theme::strong());
                    if ui
                        .add_enabled(
                            self.warm.is_none(),
                            theme::accent_button(b, self.theme.accent)
                                .min_size(egui::vec2(200.0, 42.0)),
                        )
                        .clicked()
                    {
                        self.start_game(ctx);
                    }
                }
            });
        });
    }
}

#[derive(Clone, Copy)]
enum PathField {
    Game,
    Victory,
    Cache,
    Data,
}

/// Opens a folder or file with Explorer (its default app for a file).
fn open_path(p: &Path) {
    let _ = std::process::Command::new("explorer.exe").arg(p).spawn();
}

/// `5,173`-style thousands.
fn group(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// `1:02:03` / `2:03`.
fn clock(secs: u64) -> String {
    let (h, m, s) = (secs / 3600, (secs % 3600) / 60, secs % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

impl eframe::App for App {
    fn logic(&mut self, _ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll();
        self.autosave();
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        if !self.title_bar_styled {
            theme::style_title_bar(frame);
            self.title_bar_styled = true;
        }
        let ctx = ui.ctx().clone();
        if self.warm.is_some() || self.game.is_some() {
            // The running clock and the bar.
            ctx.request_repaint_after(Duration::from_millis(500));
        }
        egui::Panel::bottom("launch")
            .frame(
                egui::Frame::new()
                    .fill(color::CARD)
                    .stroke(egui::Stroke::new(1.0, color::CARD_STROKE))
                    .inner_margin(egui::Margin::symmetric(24, 12)),
            )
            .show(ui, |ui| self.launch_bar(ui, &ctx));
        egui::CentralPanel::no_frame()
            .frame(egui::Frame::new().fill(color::BASE))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        egui::Frame::new()
                            .inner_margin(egui::Margin::symmetric(28, 20))
                            .show(ui, |ui| {
                                let width = ui.available_width().min(900.0);
                                ui.set_max_width(width);
                                self.header(ui);
                                ui.add_space(8.0);
                                self.message_bar(ui);
                                self.setup_card(ui);
                                self.graphics_card(ui);
                                self.shaders_card(ui, &ctx);
                                self.advanced_card(ui, &ctx);
                                self.output_card(ui);
                                ui.add_space(12.0);
                            });
                    });
            });
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if self.s != self.saved {
            let _ = self.s.save(&self.settings_path);
        }
        // A warm writes the cache's blob: not left running headless. A
        // game writes its own log file and keeps running.
        if let Some(mut job) = self.warm.take() {
            job.run.stop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats() {
        assert_eq!(group(5173), "5,173");
        assert_eq!(group(90000), "90,000");
        assert_eq!(group(12), "12");
        assert_eq!(clock(61), "1:01");
        assert_eq!(clock(3723), "1:02:03");
    }
}
