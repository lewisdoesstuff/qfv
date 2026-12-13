//! The window: a Play tab (paths, shader warming, the launch bar) and a
//! Settings tab (graphics presets and switches, advanced options).

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use eframe::egui::{self, RichText};

use crate::bar;
use crate::bindings;
use crate::cache_check;
use crate::config::{
    self, FpsCap, FpsLimit, PresentMode, Preset, Resolution, Settings, ShaderMode,
};
use crate::dlss::{self, DlssMode, DlssPreset};
use crate::game_settings;
use crate::graphics::{self, GraphicsPreset, Upscaler, WaterReflectionRes};
use crate::launch;
use crate::preset;
use crate::process::{self, Output, Running};
use crate::progress::{self, group};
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Play,
    Settings,
}

/// How long a stopped warm or translation gets to save what it has made
/// before it is ended.
const STOP_GRACE: Duration = Duration::from_secs(120);

struct WarmJob {
    run: Running,
    state: progress::Job,
    mode: ShaderMode,
    /// The file that asks the child to stop where it is, saving what it has.
    stop_file: PathBuf,
    /// A stop was asked and the child is saving.
    stopping: Option<Stop>,
    /// Started by Play ("Prepare shaders"): the game starts when it ends
    /// well.
    then_play: bool,
}

struct Stop {
    at: Instant,
    /// Start the game once the child has ended ("Stop & Play Now").
    then_play: bool,
}

pub struct App {
    tab: Tab,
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
    last_warm: Option<progress::Job>,
    game: Option<Running>,
    log: VecDeque<String>,
    log_title: String,
    output_open: bool,
    counter: preset::Counter,
    title_bar_styled: bool,
    /// The NVIDIA DLSS files' download, written by its thread.
    dlss_download: dlss::Shared,
    /// Why the last download failed (shown by its button).
    dlss_error: Option<String>,
    /// The folder holding the DLSS files, as of `sdk_checked`.
    sdk: Option<PathBuf>,
    sdk_checked: Option<Instant>,
    /// The Resizable BAR check's verdict, once its thread has answered.
    bar: Option<bar::Verdict>,
    bar_rx: Option<std::sync::mpsc::Receiver<bar::Verdict>>,
    /// `victory warm --status` for the game as Play would start it.
    check: cache_check::Checker,
    /// Play was pressed before the check had answered: decide when it does.
    play_when_checked: bool,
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
            tab: Tab::Play,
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
            dlss_download: dlss::Shared::default(),
            dlss_error: None,
            sdk: None,
            sdk_checked: None,
            bar: None,
            bar_rx: Some(Self::start_bar_check(&cc.egui_ctx)),
            check: cache_check::Checker::default(),
            play_when_checked: false,
        }
    }

    /// The Resizable BAR / Above 4G Decoding check, on a thread (it loads
    /// Vulkan and asks Windows for the card's resources).
    fn start_bar_check(ctx: &egui::Context) -> std::sync::mpsc::Receiver<bar::Verdict> {
        let (tx, rx) = std::sync::mpsc::channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(bar::check());
            ctx.request_repaint();
        });
        rx
    }

    fn say(&mut self, tone: Tone, text: impl Into<String>) {
        self.message = Some(Message {
            tone,
            text: text.into(),
        });
    }

    /// The folder `victory.exe` runs from (the DLSS files and `bindings.ini`
    /// are looked for beside it), else the launcher's.
    fn exe_dir(&self) -> PathBuf {
        self.victory_exe()
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| self.launcher_dir.clone())
    }

    /// The DLSS files' folder, looked for again at most every two seconds.
    fn refresh_sdk(&mut self) {
        if self
            .sdk_checked
            .is_none_or(|t| t.elapsed() > Duration::from_secs(2))
        {
            self.sdk = dlss::locate_sdk(&self.s.extra_env, &self.exe_dir());
            self.sdk_checked = Some(Instant::now());
        }
    }

    /// "Download NVIDIA DLSS SDK".
    fn start_dlss_download(&mut self, ctx: &egui::Context) {
        let Some(root) = dlss::install_root() else {
            self.say(
                Tone::Error,
                "%LOCALAPPDATA% is not set; cannot place the download.",
            );
            return;
        };
        self.dlss_error = None;
        if let Err(e) = dlss::start_download(&self.dlss_download, &root, Self::notifier(ctx)) {
            self.say(Tone::Error, e);
        }
    }

    /// A finished download: say how it went, and look for the files again.
    fn finish_dlss_download(&mut self) {
        let phase = {
            let Ok(mut d) = self.dlss_download.lock() else {
                return;
            };
            match d.phase {
                dlss::Phase::Done | dlss::Phase::Failed(_) => {
                    std::mem::replace(&mut d.phase, dlss::Phase::Idle)
                }
                _ => return,
            }
        };
        self.sdk_checked = None;
        match phase {
            dlss::Phase::Done => {
                self.dlss_error = None;
                self.say(
                    Tone::Success,
                    "NVIDIA DLSS SDK installed; its signatures are valid. It is used from the next game start.",
                );
            }
            dlss::Phase::Failed(why) => {
                self.say(
                    Tone::Error,
                    format!("NVIDIA DLSS SDK download failed: {why}"),
                );
                self.dlss_error = Some(why);
            }
            _ => {}
        }
    }

    /// "Edit bindings.ini": the user's copy is made first if there is none.
    fn edit_bindings(&mut self) {
        let Some(local) = bindings::local_path() else {
            self.say(Tone::Error, "%LOCALAPPDATA% is not set.");
            return;
        };
        let exe_dir = self.exe_dir();
        let shipped = bindings::shipped_candidates(&[&exe_dir, &self.launcher_dir]);
        match bindings::prepare(&local, &shipped) {
            Ok(made) => {
                open_in_editor(&local);
                let how = match made {
                    bindings::Prepared::Existing => "Opened".to_owned(),
                    bindings::Prepared::Copied(from) => {
                        format!("Copied {} and opened", from.display())
                    }
                    bindings::Prepared::Template => "Made a default copy and opened".to_owned(),
                };
                self.say(
                    Tone::Info,
                    format!(
                        "{how} {}. Save it, then start the game (it is read at game start).",
                        local.display()
                    ),
                );
            }
            Err(e) => self.say(Tone::Error, format!("{}: {e}", local.display())),
        }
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

    /// Starts what the Shaders card is set to: a warm of the chosen list, or
    /// the pre-translation of `shaders.rpf`.
    fn start_shader_job(&mut self, ctx: &egui::Context) {
        if self.game.is_some() {
            self.say(Tone::Warning, "Stop the game before warming shaders.");
            return;
        }
        let mode = self.s.shader_mode;
        // "Precompile everything" is "Prepare shaders" with the PSO book.
        if mode == ShaderMode::Full {
            return self.start_prepare(ctx, false);
        }
        let cache = self.cache_dir();
        let list = preset::list_path(&self.s, &self.launcher_dir, cache.as_deref());
        if mode == ShaderMode::Warm {
            let Some(list) = &list else {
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
        }
        let Some((exe, cwd)) = self.prepare() else {
            return;
        };
        let logs = self.logs_dir();
        let _ = std::fs::create_dir_all(&logs);
        // Ours alone, and gone before the child starts: an older file would
        // stop it at once.
        let stop_file = launch::stop_file(
            &logs,
            if mode == ShaderMode::Warm {
                "warm"
            } else {
                "translate"
            },
        );
        let _ = std::fs::remove_file(&stop_file);
        let env = launch::environment(&self.s, self.cores);
        let (args, log, title) = match mode {
            ShaderMode::Warm | ShaderMode::Full => (
                launch::warm_args(
                    &self.s,
                    list.as_deref().unwrap_or(Path::new("")),
                    self.cores,
                    Some(&stop_file),
                ),
                "victory-warm-latest.log",
                "Shader warm output",
            ),
            // The chosen list's shaders go first (the run's own record is
            // added by the command).
            ShaderMode::Translate => (
                launch::translate_args(
                    &self.s,
                    &preset::priority_lists(list.as_deref()),
                    self.cores,
                    Some(&stop_file),
                ),
                "victory-translate-latest.log",
                "Shader translation output",
            ),
        };
        let spec = process::Spec {
            exe: &exe,
            args: &args,
            env: &env,
            cwd: &cwd,
            log: logs.join(log),
            output: Output::Pipe,
        };
        match process::spawn(&spec, Self::notifier(ctx)) {
            Ok(run) => {
                self.log.clear();
                self.log_title = title.into();
                self.output_open = true;
                self.message = None;
                self.last_warm = None;
                self.warm = Some(WarmJob {
                    run,
                    state: progress::Job::new(mode),
                    mode,
                    stop_file,
                    stopping: None,
                    then_play: false,
                });
            }
            Err(e) => self.say(
                Tone::Error,
                format!("Could not start {}: {e}", exe.display()),
            ),
        }
    }

    /// Asks the running warm or translation to stop where it is. It saves
    /// what it has made and ends by itself, which [`App::poll`] notices;
    /// `then_play` starts the game then.
    fn request_stop(&mut self, then_play: bool) {
        let Some(job) = &mut self.warm else {
            return;
        };
        match &mut job.stopping {
            Some(stop) => stop.then_play |= then_play,
            None => {
                job.stopping = Some(Stop {
                    at: Instant::now(),
                    then_play,
                });
                // No way to ask: end it (what it saved already stays).
                if std::fs::write(&job.stop_file, b"stop").is_err() {
                    job.run.stop();
                }
            }
        }
        self.say(
            Tone::Info,
            if then_play {
                "Stopping the shader job and saving what it made; the game starts next..."
            } else {
                "Stopping the shader job and saving what it made..."
            },
        );
    }

    /// Ends the child now. What it saved already stays; the pipelines it was
    /// compiling are lost.
    fn cancel_warm(&mut self) {
        if let Some(mut job) = self.warm.take() {
            job.run.stop();
            let _ = std::fs::remove_file(&job.stop_file);
            self.push_log("--- ended ---".into());
            self.say(
                Tone::Warning,
                "Ended. What was saved stays; run it again to complete it.",
            );
        }
    }

    /// The lists "Prepare shaders" warms: the chosen one, then the runs'
    /// record.
    fn prepare_lists(&self) -> Vec<PathBuf> {
        let cache = self.cache_dir();
        let chosen = preset::list_path(&self.s, &self.launcher_dir, cache.as_deref());
        let record = cache.map(|c| c.join("pipelines").join("vk").join(preset::RECORD_FILE));
        launch::prepare_lists(chosen.as_deref(), record.as_deref())
    }

    /// What the cache check is for: the exe Play starts, with Play's
    /// environment. None without an exe.
    fn check_key(&self) -> Option<cache_check::Key> {
        let exe = self.victory_exe().filter(|p| p.is_file())?;
        let args = launch::status_args(self.s.shader_mode, !self.prepare_lists().is_empty());
        Some(cache_check::key(
            &exe,
            args,
            launch::environment(&self.s, self.cores),
        ))
    }

    /// The check's answer for the game as Play would start it now.
    fn cache_state(&self) -> Option<&cache_check::Status> {
        self.check_key()
            .and_then(|k| self.check.status(&k).or(self.check.last()))
    }

    /// "Prepare shaders": every compute pipeline, the chosen list and the
    /// runs' record, in resumable child batches; `then_play` starts the game
    /// when it ends well ("Launch Now" is offered at the core either way).
    fn start_prepare(&mut self, ctx: &egui::Context, then_play: bool) {
        if self.game.is_some() || self.warm.is_some() {
            return;
        }
        let lists = self.prepare_lists();
        let Some((exe, cwd)) = self.prepare() else {
            return;
        };
        let logs = self.logs_dir();
        let _ = std::fs::create_dir_all(&logs);
        let stop_file = launch::stop_file(&logs, "prepare");
        let _ = std::fs::remove_file(&stop_file);
        let env = launch::environment(&self.s, self.cores);
        let args = launch::prepare_args(&self.s, &lists, self.cores, Some(&stop_file));
        let spec = process::Spec {
            exe: &exe,
            args: &args,
            env: &env,
            cwd: &cwd,
            log: logs.join("victory-warm-latest.log"),
            output: Output::Pipe,
        };
        match process::spawn(&spec, Self::notifier(ctx)) {
            Ok(run) => {
                self.log.clear();
                self.log_title = "Preparing shaders".into();
                self.output_open = true;
                self.last_warm = None;
                self.say(
                    Tone::Info,
                    if then_play {
                        "Preparing shaders first (once after an update, a new driver or new settings); the game starts when they are ready. Launch Now is offered once the core is made."
                    } else if self.s.shader_mode == ShaderMode::Full {
                        "Precompiling shaders: every compute pipeline, the list, then every graphics pipeline the game has made."
                    } else {
                        "Preparing shaders: every compute pipeline, then the list."
                    },
                );
                self.warm = Some(WarmJob {
                    run,
                    state: progress::Job::new(ShaderMode::Warm),
                    mode: ShaderMode::Warm,
                    stop_file,
                    stopping: None,
                    then_play,
                });
            }
            Err(e) => self.say(
                Tone::Error,
                format!("Could not start {}: {e}", exe.display()),
            ),
        }
    }

    /// Play: the shader cache checked first (when "Prepare shaders before
    /// Play" is on) and prepared if it is not warm for this game, else the
    /// game.
    fn start_game(&mut self, ctx: &egui::Context) {
        if self.warm.is_some() {
            self.say(
                Tone::Warning,
                "Wait for the shader job to finish (or stop it) first.",
            );
            return;
        }
        if !self.s.auto_prepare {
            return self.launch_game(ctx);
        }
        let Some(key) = self.check_key() else {
            // No exe: `launch_game` says so.
            return self.launch_game(ctx);
        };
        match self.check.status(&key) {
            Some(cache_check::Status::Stale(_)) => self.start_prepare(ctx, true),
            Some(_) => self.launch_game(ctx),
            None => {
                self.play_when_checked = true;
                self.check.tick(&key, Instant::now(), true);
                self.say(Tone::Info, "Checking the shader cache...");
            }
        }
    }

    /// Starts the game now.
    fn launch_game(&mut self, ctx: &egui::Context) {
        if self.warm.is_some() {
            self.say(
                Tone::Warning,
                "Wait for the shader job to finish (or stop it) first.",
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
        let xml_note = self.write_game_settings();
        let dlss_missing =
            self.s.dlss && dlss::locate_sdk(&self.s.extra_env, &self.exe_dir()).is_none();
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
                match xml_note {
                    None if dlss_missing => self.say(
                        Tone::Warning,
                        format!(
                            "Game started, but the NVIDIA DLSS SDK is not installed: it upscales with the title's own upscaler. Install it under Settings, Display. Log: {}",
                            run.log.display()
                        ),
                    ),
                    Some(e) => self.say(
                        Tone::Warning,
                        format!(
                            "Game started, but its settings.xml was not updated: {e}. Log: {}",
                            run.log.display()
                        ),
                    ),
                    None => self.say(
                        Tone::Info,
                        format!("Game started. Log: {}", run.log.display()),
                    ),
                }
                self.game = Some(run);
            }
            Err(e) => self.say(
                Tone::Error,
                format!("Could not start {}: {e}", exe.display()),
            ),
        }
    }

    /// Writes the graphics switches into the game's `settings.xml` (when the
    /// Settings tab has that on). `Some(why)` if it could not be written: the
    /// game still starts, with the file as it was.
    fn write_game_settings(&self) -> Option<String> {
        if !self.s.apply_game_settings {
            return None;
        }
        let Some(dir) = launch::data_dir(&self.s) else {
            return Some("the data folder is unknown".into());
        };
        game_settings::apply(&self.s, &dir).err()
    }

    fn push_log(&mut self, line: String) {
        if self.log.len() >= LOG_LINES {
            self.log.pop_front();
        }
        self.log.push_back(line);
    }

    /// Takes the children's new lines and notices when they end.
    fn poll(&mut self, ctx: &egui::Context) {
        if let Some(rx) = &self.bar_rx
            && let Ok(v) = rx.try_recv()
        {
            self.bar_rx = None;
            if let Some(w) = v.warning() {
                self.say(Tone::Warning, w);
            }
            self.bar = Some(v);
        }
        let mut lines = Vec::new();
        let mut warm_ended = None;
        if let Some(job) = &mut self.warm {
            while let Ok(l) = job.run.lines.try_recv() {
                job.state.feed(&l);
                lines.push(l);
            }
            // A stopped job that does not end by itself is ended.
            if job
                .stopping
                .as_ref()
                .is_some_and(|s| s.at.elapsed() > STOP_GRACE)
            {
                job.run.stop();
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
        self.finish_dlss_download();
        let mut play = false;
        if let Some(status) = warm_ended
            && let Some(job) = self.warm.take()
        {
            let _ = std::fs::remove_file(&job.stop_file);
            // The stamp may have changed: check again.
            self.check.invalidate();
            let stopped = job.stopping.is_some();
            play = job.stopping.as_ref().is_some_and(|s| s.then_play)
                || (job.then_play && !stopped && status.success());
            let what = match job.mode {
                ShaderMode::Warm => "Shaders warmed",
                ShaderMode::Full => "Shaders precompiled",
                ShaderMode::Translate => "shaders.rpf translated",
            };
            let summary = job.state.summary().unwrap_or_default().to_owned();
            if status.success() && stopped {
                self.say(
                    Tone::Success,
                    format!("Stopped early; what was made is saved. {summary}"),
                );
            } else if status.success() {
                self.say(Tone::Success, format!("{what}. {summary}"));
            } else {
                self.say(
                    Tone::Error,
                    format!(
                        "Shader job ended ({status}). See the output below or {}",
                        job.run.log.display()
                    ),
                );
            }
            self.last_warm = Some(job.state);
        }
        if play {
            self.launch_game(ctx);
        }
        // The shader cache's check, while nothing runs (a warm changes it,
        // a game holds the folder).
        if self.warm.is_none()
            && self.game.is_none()
            && let Some(key) = self.check_key()
        {
            let came = self
                .check
                .tick(&key, Instant::now(), self.play_when_checked);
            if self.check.running() || self.check.status(&key).is_none() {
                ctx.request_repaint_after(Duration::from_millis(250));
            }
            if came && self.play_when_checked && self.check.status(&key).is_some() {
                self.play_when_checked = false;
                self.message = None;
                self.start_game(ctx);
            }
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
                // Resizable BAR / Above 4G Decoding (`bar`).
                if let Some((ok, what)) = self.bar.as_ref().and_then(bar::Verdict::badge) {
                    let (glyph, c) = if ok {
                        (icon::CHECK, color::SUCCESS)
                    } else {
                        (icon::WARNING, color::CAUTION)
                    };
                    let text = if self.theme.icons {
                        format!("{glyph} {what}")
                    } else {
                        what
                    };
                    let label = ui.label(RichText::new(text).small().color(c));
                    if let Some(w) = self.bar.as_ref().and_then(bar::Verdict::warning) {
                        label.on_hover_text(w);
                    }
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

    /// A row with a switch on the right.
    fn toggle_row(
        ui: &mut egui::Ui,
        accent: egui::Color32,
        title: &str,
        description: &str,
        value: &mut bool,
    ) {
        Self::row(ui, title, description, |ui| {
            theme::toggle(ui, value, accent);
            ui.label(if *value { "On" } else { "Off" });
        });
    }

    fn tab_bar(&mut self, ui: &mut egui::Ui) {
        let accent = self.theme.accent;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            for (tab, label) in [(Tab::Play, "Play"), (Tab::Settings, "Settings")] {
                if theme::tab(ui, label, self.tab == tab, accent).clicked() {
                    self.tab = tab;
                }
            }
        });
        Self::divider(ui);
        ui.add_space(2.0);
    }

    /// The Play tab's graphics line: the preset, what it comes to, and the
    /// way to the Settings tab.
    fn summary_card(&mut self, ui: &mut egui::Ui) {
        self.section_title(ui, "Graphics");
        let accent = self.theme.accent;
        let preset = self.s.graphics_preset();
        let summary = self.s.graphics_summary();
        let mut open = false;
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.set_min_height(34.0);
                theme::pill(ui, preset.label(), true, accent);
                ui.add(
                    egui::Label::new(RichText::new(summary).color(color::TEXT_SECONDARY)).wrap(),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Change in Settings").clicked() {
                        open = true;
                    }
                });
            });
        });
        if open {
            self.tab = Tab::Settings;
        }
    }

    fn preset_card(&mut self, ui: &mut egui::Ui) {
        self.section_title(ui, "Graphics preset");
        let accent = self.theme.accent;
        let current = self.s.graphics_preset();
        let summary = self.s.graphics_summary();
        let mut chosen = None;
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                for p in GraphicsPreset::ALL {
                    if theme::pill(ui, p.label(), current == p, accent).clicked() {
                        chosen = Some(p);
                    }
                }
                // Not a choice: lit when the controls below match no preset.
                ui.add_enabled_ui(current == GraphicsPreset::Custom, |ui| {
                    theme::pill(
                        ui,
                        GraphicsPreset::Custom.label(),
                        current == GraphicsPreset::Custom,
                        accent,
                    );
                });
            });
            ui.label(RichText::new(current.blurb()).color(color::TEXT_SECONDARY));
            ui.label(RichText::new(summary).small().color(color::TEXT_TERTIARY));
        });
        if let Some(p) = chosen {
            p.apply(&mut self.s);
        }
    }

    fn display_card(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        self.refresh_sdk();
        self.section_title(ui, "Display");
        let accent = self.theme.accent;
        let (iw, ih) = self.s.internal_size();
        let sdk = self.sdk.clone();
        let (downloading, status) = self
            .dlss_download
            .lock()
            .map(|d| (d.phase == dlss::Phase::Running, d.status.clone()))
            .unwrap_or((false, String::new()));
        let dl_error = self.dlss_error.clone();
        let mut start_download = false;
        let mut open_sdk = false;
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
                "Output resolution",
                "The size the game outputs and the display mode reported to it",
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
            let scale_note = if s.dlss {
                "Set by the DLSS quality mode below.".to_owned()
            } else {
                format!("Renders at {iw} x {ih}, then upscales to the output. 67% is the title's own 2/3.")
            };
            Self::row(ui, "Render scale", &scale_note, |ui| {
                ui.add_enabled(
                    !s.dlss,
                    egui::Slider::new(&mut s.render_scale_pct, graphics::RENDER_SCALE_PCT)
                        .suffix("%"),
                );
            });
            Self::divider(ui);
            Self::row(
                ui,
                "Upscaler",
                "The title's built-in upscaler (TAAU) works on every console model. FidelityFX currently renders black. DLSS needs an NVIDIA RTX card.",
                |ui| {
                    let shown = if s.dlss {
                        DLSS_LABEL
                    } else {
                        s.upscaler.label()
                    };
                    egui::ComboBox::from_id_salt("upscaling")
                        .width(240.0)
                        .selected_text(shown)
                        .show_ui(ui, |ui| {
                            for u in Upscaler::ALL {
                                if ui
                                    .add(egui::Button::selectable(
                                        !s.dlss && s.upscaler == u,
                                        u.label(),
                                    ))
                                    .clicked()
                                {
                                    s.dlss = false;
                                    s.upscaler = u;
                                }
                            }
                            if ui
                                .add(egui::Button::selectable(s.dlss, DLSS_LABEL))
                                .clicked()
                            {
                                s.dlss = true;
                            }
                        });
                },
            );
            if s.dlss {
                Self::divider(ui);
                Self::row(
                    ui,
                    "DLSS quality mode",
                    "The share of the output size the game renders at before DLSS upscales it.",
                    |ui| {
                        egui::ComboBox::from_id_salt("dlss-mode")
                            .width(240.0)
                            .selected_text(s.dlss_mode.label())
                            .show_ui(ui, |ui| {
                                for m in DlssMode::ALL {
                                    ui.selectable_value(&mut s.dlss_mode, m, m.label());
                                }
                            })
                            .response
                            .on_hover_text(DLAA_NOTE);
                    },
                );
                Self::divider(ui);
                Self::row(
                    ui,
                    "DLSS preset",
                    "Which DLSS model preset to use. Leave it on Default unless you are comparing.",
                    |ui| {
                        egui::ComboBox::from_id_salt("dlss-preset")
                            .width(240.0)
                            .selected_text(s.dlss_preset.label())
                            .show_ui(ui, |ui| {
                                for p in DlssPreset::ALL {
                                    ui.selectable_value(&mut s.dlss_preset, p, p.label());
                                }
                            });
                    },
                );
                Self::divider(ui);
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| match &sdk {
                    Some(dir) => {
                        badge(ui, &sdk_badge_text(true), color::SUCCESS);
                        ui.label(
                            RichText::new(dir.display().to_string())
                                .small()
                                .color(color::TEXT_TERTIARY),
                        );
                        if ui.button("Open Folder").clicked() {
                            open_sdk = true;
                        }
                    }
                    None => badge(ui, &sdk_badge_text(false), AMBER),
                });
                if sdk.is_none() {
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        let label = if downloading {
                            "Downloading..."
                        } else {
                            "Download NVIDIA DLSS SDK"
                        };
                        let button = theme::accent_button(
                            RichText::new(label).family(theme::strong()),
                            accent,
                        )
                        .min_size(egui::vec2(220.0, 34.0));
                        if ui.add_enabled(!downloading, button).clicked() {
                            start_download = true;
                        }
                        if downloading {
                            ui.add(egui::Spinner::new().size(16.0));
                            ui.label(RichText::new(&status).small().color(color::TEXT_SECONDARY));
                        }
                    });
                    if let Some(e) = &dl_error
                        && !downloading
                    {
                        ui.add(
                            egui::Label::new(
                                RichText::new(format!(
                                    "Download failed: {e} Check your connection and try again."
                                ))
                                .small()
                                .color(color::CRITICAL),
                            )
                            .wrap(),
                        );
                    }
                    ui.add(
                        egui::Label::new(
                            RichText::new(
                                "The files come straight from NVIDIA's GitHub, under NVIDIA's licence, and are kept only if NVIDIA's signature checks out.",
                            )
                            .small()
                            .color(color::TEXT_TERTIARY),
                        )
                        .wrap(),
                    );
                }
                ui.add_space(4.0);
            }
            Self::divider(ui);
            Self::row(
                ui,
                "Title frame rate",
                "The game's own frame and simulation rate (VICTORY_FPS)",
                |ui| {
                    egui::ComboBox::from_id_salt("fps")
                        .width(200.0)
                        .selected_text(s.fps.label())
                        .show_ui(ui, |ui| {
                            for f in FpsCap::ALL {
                                ui.selectable_value(&mut s.fps, f, f.label());
                            }
                        });
                },
            );
            Self::divider(ui);
            Self::row(
                ui,
                "Frame rate limit",
                "Caps the frames shown, however fast the card is. Uncapped unless you pick one.",
                |ui| {
                    egui::ComboBox::from_id_salt("fps-limit")
                        .width(200.0)
                        .selected_text(s.fps_limit.label())
                        .show_ui(ui, |ui| {
                            for f in FpsLimit::ALL {
                                ui.selectable_value(&mut s.fps_limit, f, f.label());
                            }
                        });
                },
            );
            Self::divider(ui);
            Self::toggle_row(
                ui,
                accent,
                "VSync",
                "Waits for the display's refresh: no tearing, a little more delay.",
                &mut s.vsync,
            );
            Self::divider(ui);
            Self::row(
                ui,
                "Present mode",
                "How the swapchain queues frames (advanced). The VSync switch above is the simple choice.",
                |ui| {
                    egui::ComboBox::from_id_salt("present")
                        .width(200.0)
                        .selected_text(s.present.label())
                        .show_ui(ui, |ui| {
                            for p in PresentMode::ALL {
                                ui.selectable_value(&mut s.present, p, p.label());
                            }
                        });
                },
            );
            Self::divider(ui);
            Self::toggle_row(
                ui,
                accent,
                "FPS overlay",
                "Frame rate and stats card in the corner (F8 toggles, Shift+F8 cycles detail)",
                &mut s.fps_overlay,
            );
        });
        if start_download {
            self.start_dlss_download(ctx);
        }
        if open_sdk && let Some(dir) = &sdk {
            open_path(dir);
        }
    }

    fn controls_card(&mut self, ui: &mut egui::Ui) {
        self.section_title(ui, "Controls");
        let accent = self.theme.accent;
        let mut edit = false;
        let s = &mut self.s;
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            Self::row(
                ui,
                "Generic HID controllers",
                "Reads joysticks, flight sticks, wheels and pads that XInput does not list. Turn it off if one of them interferes with the keyboard.",
                |ui| {
                    let r = theme::toggle(ui, &mut s.generic_hid_pads, accent);
                    r.on_hover_text(HID_NOTE);
                    ui.label(if s.generic_hid_pads { "On" } else { "Off" });
                },
            );
            Self::divider(ui);
            Self::row(
                ui,
                "Keyboard & mouse bindings",
                "Your own keys, mouse buttons and look sensitivity, in %LOCALAPPDATA%\\victory\\bindings.ini. Edit while the game is closed.",
                |ui| {
                    if ui
                        .button("Edit bindings.ini")
                        .on_hover_text(BINDINGS_NOTE)
                        .clicked()
                    {
                        edit = true;
                    }
                },
            );
        });
        if edit {
            self.edit_bindings();
        }
    }

    fn lighting_card(&mut self, ui: &mut egui::Ui) {
        self.section_title(ui, "Ray tracing & shadows");
        let accent = self.theme.accent;
        let s = &mut self.s;
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            Self::toggle_row(
                ui,
                accent,
                "Ray tracing",
                "Vulkan hardware RT. Off lights the scene with a flat ambient light instead.",
                &mut s.ray_tracing,
            );
            if !s.ray_tracing {
                ui.label(
                    RichText::new("Ray tracing is off: the ray-traced shadow switches below apply only with it on.")
                        .small()
                        .color(color::CAUTION),
                );
            }
            let g = &mut s.graphics;
            Self::divider(ui);
            Self::toggle_row(ui, accent, "Ray-traced dynamic shadows", "", &mut g.rt_dynamic_shadows);
            Self::divider(ui);
            Self::toggle_row(
                ui,
                accent,
                "Ray-traced LOD light shadows",
                "Shadows from distant lights",
                &mut g.rt_lod_light_shadows,
            );
            Self::divider(ui);
            Self::toggle_row(
                ui,
                accent,
                "Alpha-tinted shadows",
                "Coloured shadows through translucent surfaces",
                &mut g.shadow_alpha_tinted_shadows,
            );
            Self::divider(ui);
            Self::toggle_row(ui, accent, "Long shadows", "", &mut g.shadow_long_shadows);
            Self::divider(ui);
            Self::toggle_row(
                ui,
                accent,
                "Particle shadows",
                "Smoke, sparks and spray cast shadows",
                &mut g.shadow_particle_shadows,
            );
            Self::divider(ui);
            Self::row(ui, "Ambient occlusion samples", "", |ui| {
                egui::ComboBox::from_id_salt("ssro")
                    .width(200.0)
                    .selected_text(match g.ssro_sample_count {
                        0 => "Off".to_owned(),
                        n => format!("{n} samples"),
                    })
                    .show_ui(ui, |ui| {
                        for n in graphics::SSRO_SAMPLES {
                            let label = if n == 0 { "Off".to_owned() } else { format!("{n} samples") };
                            ui.selectable_value(&mut g.ssro_sample_count, n, label);
                        }
                    });
            });
        });
    }

    fn detail_card(&mut self, ui: &mut egui::Ui) {
        self.section_title(ui, "Detail");
        let accent = self.theme.accent;
        let g = &mut self.s.graphics;
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            Self::row(ui, "Grass detail", "", |ui| {
                ui.add(
                    egui::Slider::new(&mut g.grass_lod, graphics::GRASS_LOD)
                        .step_by(0.05)
                        .fixed_decimals(2),
                );
            });
            Self::divider(ui);
            Self::row(
                ui,
                "Level of detail scale",
                "Higher keeps detailed models out to a greater distance",
                |ui| {
                    ui.add(
                        egui::Slider::new(&mut g.lod_scale, graphics::LOD_SCALE)
                            .step_by(0.05)
                            .fixed_decimals(2),
                    );
                },
            );
            Self::divider(ui);
            Self::toggle_row(
                ui,
                accent,
                "Tree tessellation",
                "",
                &mut g.tree_tessellation_enabled,
            );
            Self::divider(ui);
            Self::toggle_row(
                ui,
                accent,
                "Damage models",
                "Vehicles show damage",
                &mut g.damage_models_enabled,
            );
            Self::divider(ui);
            Self::row(
                ui,
                "HD vehicles",
                "How many vehicles are drawn at full detail",
                |ui| {
                    ui.add(egui::Slider::new(
                        &mut g.vehicle_hd_count,
                        graphics::VEHICLE_HD,
                    ));
                },
            );
            Self::divider(ui);
            Self::row(ui, "Decoration resolution", "", |ui| {
                egui::ComboBox::from_id_salt("decoration")
                    .width(200.0)
                    .selected_text(shift_label(g.decoration_resolution_shift))
                    .show_ui(ui, |ui| {
                        for n in graphics::DECORATION_SHIFTS {
                            ui.selectable_value(
                                &mut g.decoration_resolution_shift,
                                n,
                                shift_label(n),
                            );
                        }
                    });
            });
            Self::divider(ui);
            Self::row(
                ui,
                "Anisotropic filtering",
                "Sharpens ground, road and wall textures viewed at shallow angles",
                |ui| {
                    egui::ComboBox::from_id_salt("anisotropic_filtering")
                        .width(200.0)
                        .selected_text(g.anisotropic_filtering.label())
                        .show_ui(ui, |ui| {
                            for af in graphics::AnisotropicFiltering::ALL {
                                ui.selectable_value(&mut g.anisotropic_filtering, af, af.label());
                            }
                        });
                },
            );
            Self::divider(ui);
            Self::row(
                ui,
                "Texture mip bias",
                "Lower is sharper; negative values sharpen, positive blur",
                |ui| {
                    ui.add(
                        egui::Slider::new(&mut g.manual_mip_bias, graphics::MIP_BIAS)
                            .step_by(0.25)
                            .fixed_decimals(2),
                    );
                },
            );
        });
    }

    fn effects_card(&mut self, ui: &mut egui::Ui) {
        self.section_title(ui, "Water & effects");
        let accent = self.theme.accent;
        let g = &mut self.s.graphics;
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            Self::toggle_row(
                ui,
                accent,
                "Screen-space water reflections",
                "",
                &mut g.water_reflection_ssr,
            );
            Self::divider(ui);
            Self::row(ui, "Water reflection resolution", "", |ui| {
                egui::ComboBox::from_id_salt("water-res")
                    .width(200.0)
                    .selected_text(g.water_reflection_res.label())
                    .show_ui(ui, |ui| {
                        for r in WaterReflectionRes::ALL {
                            ui.selectable_value(&mut g.water_reflection_res, r, r.label());
                        }
                    });
            });
            Self::divider(ui);
            Self::toggle_row(
                ui,
                accent,
                "Unclamped volumetrics resolution",
                "Volumetric lighting at its full ray-march resolution",
                &mut g.volumetrics_raymarch_resolution_unclamped,
            );
            Self::divider(ui);
            Self::toggle_row(ui, accent, "Motion blur", "", &mut g.motion_blur);
            Self::divider(ui);
            Self::toggle_row(ui, accent, "Map anti-aliasing (MSAA)", "", &mut g.map_msaa);
        });
    }

    /// Whether the launcher writes the switches into the game's file.
    fn game_file_card(&mut self, ui: &mut egui::Ui) {
        self.section_title(ui, "Game settings file");
        let accent = self.theme.accent;
        let file = launch::data_dir(&self.s)
            .map(|d| game_settings::path(&d))
            .map(|p| p.display().to_string());
        let s = &mut self.s;
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            Self::toggle_row(
                ui,
                accent,
                "Apply graphics settings to settings.xml on launch",
                "Writes the switches above into the game's settings.xml before each launch. Its other settings are kept. Off leaves the file as it is.",
                &mut s.apply_game_settings,
            );
            if let Some(file) = file {
                ui.add(
                    egui::Label::new(RichText::new(file).small().monospace().color(color::TEXT_TERTIARY))
                        .wrap(),
                );
            }
        });
    }

    fn shaders_card(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        self.section_title(ui, "Shader warming");
        let cache = self.cache_dir();
        let list = preset::list_path(&self.s, &self.launcher_dir, cache.as_deref());
        let info = list.as_deref().map(|p| self.counter.get(p));
        let warming = self.warm.is_some();
        let mode = self.warm.as_ref().map_or(self.s.shader_mode, |w| w.mode);
        let stopping = self.warm.as_ref().is_some_and(|w| w.stopping.is_some());
        let check = self.cache_state().cloned();
        let checking = self.check.running();
        let mut start = false;
        let mut stop = false;
        let mut play = false;
        let mut force = false;
        let mut prepare_now = false;
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            let s = &mut self.s;
            // What to run.
            Self::row(
                ui,
                "Mode",
                match s.shader_mode {
                    ShaderMode::Warm => "Compile the list's pipelines now, so the game doesn't stall compiling them",
                    ShaderMode::Full => FULL_HELP,
                    ShaderMode::Translate => TRANSLATE_HELP,
                },
                |ui| {
                    ui.add_enabled_ui(!warming, |ui| {
                        egui::ComboBox::from_id_salt("shader_mode")
                            .width(300.0)
                            .selected_text(s.shader_mode.label())
                            .show_ui(ui, |ui| {
                                for m in ShaderMode::ALL {
                                    ui.selectable_value(&mut s.shader_mode, m, m.label());
                                }
                            })
                            .response
                            .on_hover_text(TRANSLATE_HELP);
                    });
                },
            );
            Self::divider(ui);
            let mut pick = false;
            Self::row(
                ui,
                "Shader list",
                match s.shader_mode {
                    ShaderMode::Warm => "Pipelines to compile before playing",
                    ShaderMode::Full => "Pipelines compiled first, before the rest",
                    ShaderMode::Translate => "Shaders on this list are translated first",
                },
                |ui| {
                    if s.preset == Preset::Custom {
                        let b = self.theme.with_icon(icon::FOLDER, "Choose...");
                        if ui.button(b).clicked() {
                            pick = true;
                        }
                    }
                    ui.add_enabled_ui(!warming, |ui| {
                        egui::ComboBox::from_id_salt("preset")
                            .width(300.0)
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
            let (what, tone) = match (&list, &info) {
                (None, _) => ("No list chosen".to_owned(), color::TEXT_TERTIARY),
                (Some(p), Some(Err(e))) => (
                    format!("{}: {e}", p.display()),
                    if s.preset == Preset::Recorded || s.shader_mode == ShaderMode::Translate {
                        color::TEXT_TERTIARY
                    } else {
                        color::CRITICAL
                    },
                ),
                (Some(_), Some(Ok(i))) => (
                    format!(
                        "{} pipelines; the first {} are the core you can start playing on. The whole game has about {}k: warming an area first is recommended.",
                        group(i.records),
                        group(i.core_records()),
                        preset::FULL_GAME / 1000
                    ),
                    color::TEXT_SECONDARY,
                ),
                (Some(_), None) => (String::new(), color::TEXT_SECONDARY),
            };
            ui.add(egui::Label::new(RichText::new(what).small().color(tone)).wrap());
            let blob = preset::cache_status(cache.as_deref(), SystemTime::now());
            let (line, tone) = match &check {
                Some(st) if st.stale() => (st.line(), color::CAUTION),
                Some(st @ cache_check::Status::Fresh) => (st.line(), color::SUCCESS),
                Some(st) => (st.line(), color::TEXT_TERTIARY),
                None if checking => ("Shader cache: checking...".to_owned(), color::TEXT_TERTIARY),
                None => (String::new(), color::TEXT_TERTIARY),
            };
            if !line.is_empty() {
                ui.add(egui::Label::new(RichText::new(line).small().color(tone)).wrap());
            }
            ui.label(RichText::new(blob).small().color(color::TEXT_TERTIARY));
            Self::divider(ui);
            Self::toggle_row(
                ui,
                self.theme.accent,
                "Prepare shaders before Play",
                "When the cache is not warm for this victory.exe, these settings or a new driver: compile every compute pipeline and the list's core first (Launch Now at the core; safe to stop, it resumes)",
                &mut s.auto_prepare,
            );
            if check.as_ref().is_some_and(cache_check::Status::stale) && !warming {
                ui.horizontal(|ui| {
                    let b = self.theme.with_icon(icon::FLASH, "Prepare Shaders Now");
                    if ui
                        .add_enabled(self.game.is_none(), egui::Button::new(b))
                        .on_hover_text("Every compute pipeline of the game, then the list and the runs' own record, in batches a driver crash cannot end")
                        .clicked()
                    {
                        prepare_now = true;
                    }
                });
            }
            Self::divider(ui);

            let state = self
                .warm
                .as_ref()
                .map(|w| &w.state)
                .or(self.last_warm.as_ref());
            let ready = self.warm.is_some() && state.is_some_and(|j| j.core_ready());
            let play_label = match mode {
                ShaderMode::Warm | ShaderMode::Full => "Stop Warm & Play Now",
                ShaderMode::Translate => "Stop & Play Now",
            };
            ui.horizontal(|ui| {
                if warming {
                    if stopping {
                        ui.add_enabled(
                            false,
                            egui::Button::new("Stopping...").min_size(egui::vec2(120.0, 34.0)),
                        );
                        if ui
                            .button("End now")
                            .on_hover_text("Ends it without waiting for what it is saving")
                            .clicked()
                        {
                            force = true;
                        }
                    } else {
                        let b = self.theme.with_icon(icon::CANCEL, "Cancel");
                        if ui
                            .add(egui::Button::new(b).min_size(egui::vec2(120.0, 34.0)))
                            .on_hover_text("Stops and keeps everything made so far")
                            .clicked()
                        {
                            stop = true;
                        }
                        if ready {
                            let b = RichText::new(self.theme.with_icon(icon::PLAY, play_label))
                                .family(theme::strong());
                            if ui
                                .add(
                                    theme::accent_button(b, self.theme.accent)
                                        .min_size(egui::vec2(200.0, 34.0)),
                                )
                                .on_hover_text("Stops here, keeping everything made so far, and starts the game")
                                .clicked()
                            {
                                play = true;
                            }
                        }
                    }
                } else {
                    let label = match self.s.shader_mode {
                        ShaderMode::Warm => "Warm Shaders",
                        ShaderMode::Full => "Precompile Everything",
                        ShaderMode::Translate => "Pre-translate shaders.rpf",
                    };
                    let b = self.theme.with_icon(icon::FLASH, label);
                    // Only Warm needs a readable list: Full warms what it has.
                    let enabled = self.game.is_none()
                        && (self.s.shader_mode != ShaderMode::Warm
                            || info.as_ref().is_some_and(|c| c.is_ok()));
                    if ui
                        .add_enabled(
                            enabled,
                            theme::accent_button(b, self.theme.accent)
                                .min_size(egui::vec2(200.0, 34.0)),
                        )
                        .on_hover_text(match self.s.shader_mode {
                            ShaderMode::Warm => "Compiles the list's pipelines. Safe to stop early: progress is saved.",
                            ShaderMode::Full => "Compiles every compute pipeline, the list, then every graphics pipeline the game has made. Safe to stop early: progress is saved.",
                            ShaderMode::Translate => TRANSLATE_HELP,
                        })
                        .clicked()
                    {
                        start = true;
                    }
                }
                if let Some(state) = state {
                    ui.vertical(|ui| {
                        let mut bar = egui::ProgressBar::new(state.fraction())
                            .desired_height(8.0)
                            .fill(self.theme.accent)
                            .corner_radius(egui::CornerRadius::same(4));
                        if warming {
                            bar = bar.animate(!state.started());
                        }
                        let resp = ui.add(bar);
                        // The core's end: from there the game can start.
                        if let Some(mark) = state.core_mark() {
                            let r = resp.rect;
                            let x = r.left() + r.width() * mark;
                            let tone = if state.core_ready() || state.fraction() >= mark {
                                color::SUCCESS
                            } else {
                                color::TEXT
                            };
                            ui.painter().line_segment(
                                [egui::pos2(x, r.top() - 3.0), egui::pos2(x, r.bottom() + 3.0)],
                                egui::Stroke::new(2.0, tone),
                            );
                            resp.on_hover_text(
                                "Core shaders: once the bar passes this mark the game can start; the rest only adds to what is ready",
                            );
                        }
                        ui.label(
                            RichText::new(state.status())
                                .small()
                                .color(if ready { color::SUCCESS } else { color::TEXT_SECONDARY }),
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
        if force {
            self.cancel_warm();
        }
        if stop {
            self.request_stop(false);
        }
        if play {
            self.request_stop(true);
        }
        if start {
            self.start_shader_job(ctx);
        }
        if prepare_now {
            self.start_prepare(ctx, false);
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
                        let translate = dir.join("victory-translate-latest.log");
                        let newest = [game, warm, translate]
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
                        self.s.graphics_preset().label(),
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
                    let ready = self
                        .warm
                        .as_ref()
                        .is_some_and(|w| w.stopping.is_none() && w.state.core_ready());
                    let stopping = self.warm.as_ref().is_some_and(|w| w.stopping.is_some());
                    let prepare_first = self.s.auto_prepare
                        && self.cache_state().is_some_and(cache_check::Status::stale);
                    let label = match self.warm.as_ref().map(|w| w.mode) {
                        Some(ShaderMode::Translate) if ready => "Stop & Play Now",
                        Some(_) if ready => "Stop Warm & Play Now",
                        Some(_) if stopping => "Stopping...",
                        None if prepare_first => "Prepare Shaders & Play",
                        _ => "Launch Game",
                    };
                    let b = RichText::new(self.theme.with_icon(icon::PLAY, label))
                        .size(16.0)
                        .family(theme::strong());
                    let r = ui
                        .add_enabled(
                            self.warm.is_none() || ready,
                            theme::accent_button(b, self.theme.accent)
                                .min_size(egui::vec2(240.0, 42.0)),
                        )
                        .on_disabled_hover_text(
                            "Available once the core shaders are ready, or when the shader job ends",
                        );
                    if r.clicked() {
                        if self.warm.is_some() {
                            self.request_stop(true);
                        } else {
                            self.start_game(ctx);
                        }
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

/// What the pre-translation does, in a line.
const TRANSLATE_HELP: &str = "Scans your shaders.rpf and pre-translates its shaders (most common first) so new areas don't hitch on first visit. Safe to stop early: progress is saved.";

/// "Precompile everything" (`warm --all-compute --all-graphics`).
const FULL_HELP: &str = "Compile every pipeline before playing: all compute, the list, and every graphics pipeline the game has made so far. Takes longest; afterwards the game should not stall compiling.";

/// Opens a folder or file with Explorer (its default app for a file).
fn open_path(p: &Path) {
    let _ = std::process::Command::new("explorer.exe").arg(p).spawn();
}

/// Opens a text file in Notepad, else in whatever Windows opens it with.
fn open_in_editor(p: &Path) {
    if std::process::Command::new("notepad.exe")
        .arg(p)
        .spawn()
        .is_err()
    {
        open_path(p);
    }
}

/// A rounded status tag: `text` on a faint wash of `tone`.
fn badge(ui: &mut egui::Ui, text: &str, tone: egui::Color32) {
    egui::Frame::new()
        .fill(tone.gamma_multiply(0.16))
        .stroke(egui::Stroke::new(1.0, tone.gamma_multiply(0.6)))
        .corner_radius(egui::CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.label(RichText::new(text).small().color(tone));
        });
}

/// The Upscaler choice that is DLSS.
const DLSS_LABEL: &str = "NVIDIA DLSS Super Resolution";

const DLAA_NOTE: &str = "DLAA renders at the full output size, so it is the sharpest and the heaviest. On Xbox Series S, and on Series X above a 1440p output, the game falls back to Quality.";

const HID_NOTE: &str =
    "Uncheck if a flight stick, wheel, or joystick interferes with keyboard controls";

const BINDINGS_NOTE: &str = "One `Control = Key, Key` per line.\nShipped: F = Enter Vehicle. Mouse4 and Mouse5 (the side buttons) can be bound to any control, and the wheel too.\nSensitivity sets how fast mouse look turns (shipped 0.135).\nOpens in Notepad; the file is read when the game starts.";

/// Amber, for "not there yet".
const AMBER: egui::Color32 = egui::Color32::from_rgb(0xff, 0xb9, 0x00);

/// The SDK badge's two texts.
fn sdk_badge_text(found: bool) -> String {
    if found {
        format!(
            "NVIDIA Streamline SDK v{} installed",
            dlss::STREAMLINE_VERSION
        )
    } else {
        "NVIDIA DLSS SDK not installed (~70 MB download from NVIDIA GitHub)".to_owned()
    }
}

/// `decorationResolutionShift` as a size.
fn shift_label(shift: u32) -> String {
    match shift {
        0 => "Full (0)".into(),
        1 => "Half (1)".into(),
        2 => "Quarter (2)".into(),
        n => format!("Shift {n}"),
    }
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
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll(ctx);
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
                                self.tab_bar(ui);
                                self.message_bar(ui);
                                match self.tab {
                                    Tab::Play => {
                                        self.summary_card(ui);
                                        self.setup_card(ui);
                                        self.shaders_card(ui, &ctx);
                                        self.output_card(ui);
                                    }
                                    Tab::Settings => {
                                        self.preset_card(ui);
                                        self.display_card(ui, &ctx);
                                        self.controls_card(ui);
                                        self.lighting_card(ui);
                                        self.detail_card(ui);
                                        self.effects_card(ui);
                                        self.game_file_card(ui);
                                        self.advanced_card(ui, &ctx);
                                    }
                                }
                                ui.add_space(12.0);
                            });
                    });
            });
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if self.s != self.saved {
            let _ = self.s.save(&self.settings_path);
        }
        // A warm writes the cache's blob: not left running headless. It is
        // asked to save what it has made first, and ended if it is slow. A
        // game writes its own log file and keeps running.
        if let Some(mut job) = self.warm.take() {
            if job.stopping.is_none() && std::fs::write(&job.stop_file, b"stop").is_ok() {
                let until = Instant::now() + Duration::from_secs(15);
                while job.run.finished().is_none() && Instant::now() < until {
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
            job.run.stop();
            let _ = std::fs::remove_file(&job.stop_file);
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
        assert_eq!(shift_label(0), "Full (0)");
        assert_eq!(shift_label(2), "Quarter (2)");
    }

    #[test]
    fn the_sdk_badge_names_the_version() {
        assert_eq!(
            sdk_badge_text(true),
            "NVIDIA Streamline SDK v2.14.16 installed"
        );
        assert!(sdk_badge_text(false).starts_with("NVIDIA DLSS SDK not installed"));
    }
}
