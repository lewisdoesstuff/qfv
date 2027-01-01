//! The launcher's state and what it does: settings, the shader jobs, the
//! game, the checks. The window (`ui`) reads it and calls into it; nothing
//! here draws.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::time::{Duration, Instant, SystemTime};

use rune::{TextEdit, Tx};
use rune_kit::{NumberFieldState, SelectState};

use crate::bar;
use crate::bindings;
use crate::cache_check;
use crate::config::{self, Settings, ShaderMode};
use crate::dlss::{self, DlssFrameGen};
use crate::game_settings;
use crate::launch;
use crate::lock_pages;
use crate::mods_scan;
use crate::preset;
use crate::process::{self, Output, Running};
use crate::progress;
use crate::stage;

/// Output lines kept for the console.
const LOG_LINES: usize = 4000;

/// Output lines the console shows (the newest).
pub const LOG_SHOWN: usize = 400;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    Info,
    Success,
    Warning,
    Error,
}

pub struct Message {
    pub tone: Tone,
    pub text: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Play,
    Display,
    Graphics,
    Controls,
    Mods,
    Advanced,
}

impl Tab {
    pub const ALL: [Tab; 6] = [
        Tab::Play,
        Tab::Display,
        Tab::Graphics,
        Tab::Controls,
        Tab::Mods,
        Tab::Advanced,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Tab::Play => "Play",
            Tab::Display => "Display",
            Tab::Graphics => "Graphics",
            Tab::Controls => "Controls",
            Tab::Mods => "Mods",
            Tab::Advanced => "Advanced",
        }
    }

    /// The tab's name in element keys.
    pub fn id(self) -> &'static str {
        match self {
            Tab::Play => "play",
            Tab::Display => "display",
            Tab::Graphics => "graphics",
            Tab::Controls => "controls",
            Tab::Mods => "mods",
            Tab::Advanced => "advanced",
        }
    }
}

/// How long a stopped warm or translation gets to save what it has made
/// before it is ended.
const STOP_GRACE: Duration = Duration::from_secs(120);

pub struct WarmJob {
    /// The child (none in a snapshot scene).
    pub run: Option<Running>,
    pub state: progress::Job,
    pub mode: ShaderMode,
    /// The file that asks the child to stop where it is, saving what it has.
    pub stop_file: PathBuf,
    /// A stop was asked and the child is saving.
    pub stopping: Option<Stop>,
    /// Started by Play ("Prepare shaders"): the game starts when it ends
    /// well.
    pub then_play: bool,
    pub started: Instant,
}

pub struct Stop {
    pub at: Instant,
    /// Start the game once the child has ended ("Stop & Play Now").
    pub then_play: bool,
}

/// A started game.
pub struct Game {
    /// The child (none in a snapshot scene).
    pub run: Option<Running>,
    pub started: Instant,
    pub log: PathBuf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PathField {
    Game,
    Victory,
    Cache,
    Data,
    /// The custom shader list (a file).
    List,
}

/// What the window shows that comes from the disk, looked up outside the
/// view (which only reads): the folders' checks, the shader list, the
/// DLSS files.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Facts {
    pub game: config::GameCheck,
    /// `victory.exe` as Play would start it, if found.
    pub victory_exe: Option<PathBuf>,
    pub cache_dir: Option<PathBuf>,
    /// The chosen shader list and what it says of itself.
    pub list: Option<PathBuf>,
    pub list_info: Option<Result<preset::ListInfo, String>>,
    /// Whether a shipped area preset file exists beside the launcher.
    pub has_shipped_preset: bool,
    /// Whether the game has recorded its graphics PSO book (`vk-created.txt`).
    pub has_pso_book: bool,
    /// The pipeline blob's line ("Pipeline cache: 120 MB, 2 h ago").
    pub blob: String,
    /// The folder holding the DLSS files.
    pub sdk: Option<PathBuf>,
    pub sdk_rr: bool,
    pub sdk_fg: bool,
    /// `settings.xml`, when the data folder is known.
    pub settings_xml: Option<String>,
    /// The bindings file in use, and its text.
    pub bindings_path: Option<PathBuf>,
    pub bindings_text: String,
    /// `extra_env` lines that are not `KEY=VALUE`.
    pub env_errors: Vec<String>,
    /// Discovered mods under `<exe_dir>/mods/`, `mods/shvi/plugins/`, `scripts/`, and SDKs.
    pub mods: Vec<mods_scan::DiscoveredMod>,
    /// `<exe_dir>/mods` path shown on the Mods tab.
    pub mods_dir: PathBuf,
}

/// The text fields' editors (Rune keeps a caret and an undo history in
/// each); their text is copied into `Settings` as it changes.
pub struct Fields {
    pub game_dir: TextEdit,
    pub victory_exe: TextEdit,
    pub cache_dir: TextEdit,
    pub data_dir: TextEdit,
    pub extra_env: TextEdit,
    pub custom_width: NumberFieldState,
    pub custom_height: NumberFieldState,
}

impl Fields {
    fn of(s: &Settings) -> Fields {
        Fields {
            game_dir: TextEdit::new(s.game_dir.clone()),
            victory_exe: TextEdit::new(s.victory_exe.clone()),
            cache_dir: TextEdit::new(s.cache_dir.clone()),
            data_dir: TextEdit::new(s.data_dir.clone()),
            extra_env: TextEdit::new(s.extra_env.clone()),
            custom_width: NumberFieldState::new(Some(s.custom_width as f64)),
            custom_height: NumberFieldState::new(Some(s.custom_height as f64)),
        }
    }
}

/// Wakes the window from another thread.
pub type Wake = Arc<dyn Fn() + Send + Sync>;

pub struct App {
    pub tab: Tab,
    pub s: Settings,
    saved: Settings,
    changed_at: Option<Instant>,
    settings_path: PathBuf,
    /// Last observed mtime of `settings_path` (from load or save), used to
    /// detect in-game F1 menu or external edits without clobbering them.
    settings_mtime: Option<SystemTime>,
    pub launcher_dir: PathBuf,
    pub cores: usize,
    pub message: Option<Message>,
    pub warm: Option<WarmJob>,
    /// The last warm's state, kept to show how it ended.
    pub last_warm: Option<progress::Job>,
    pub game: Option<Game>,
    pub log: VecDeque<String>,
    pub log_title: String,
    pub output_open: bool,
    counter: preset::Counter,
    /// The NVIDIA DLSS files' download, written by its thread.
    pub dlss_download: dlss::Shared,
    /// Why the last download failed (shown by its button).
    pub dlss_error: Option<String>,
    /// The Resizable BAR check's verdict, once its thread has answered.
    pub bar: Option<bar::Verdict>,
    bar_rx: Option<Receiver<bar::Verdict>>,
    /// The "Lock pages in memory" right, for the game's 2 MiB pages.
    pub lock_pages: lock_pages::State,
    /// This Windows sign-in (`lock_pages::Token::session`).
    session: String,
    /// The answer of the run as administrator, while it is waited for.
    lock_pages_rx: Option<Receiver<lock_pages::Outcome>>,
    /// `victory warm --status` for the game as Play would start it.
    check: cache_check::Checker,
    /// The check's answer as the window shows it.
    pub cache: Option<cache_check::Status>,
    pub cache_checking: bool,
    /// A check runs or is about to: poll again soon.
    cache_wait: bool,
    /// Play was pressed before the check had answered: decide when it does.
    play_when_checked: bool,
    pub facts: Facts,
    /// The settings `facts` was looked up for, and when.
    facts_for: Option<(Settings, Instant)>,
    pub fields: Fields,
    /// Which menus are open, by their key.
    pub selects: HashMap<&'static str, SelectState>,
    /// "Default Vulkan environment" is unfolded.
    pub defaults_open: bool,
    /// Wakes the window (a child's output, a finished check or dialog).
    wake: Option<Wake>,
    /// File dialogs' answers (each dialog has its own thread).
    picks: (Sender<(PathField, String)>, Receiver<(PathField, String)>),
    /// A snapshot scene or a test: nothing is read from or written to the
    /// disk and no thread is started; `facts` stays as it was set.
    pub fixture: bool,
    /// The lighting and effects are on (`VICTORY_LAUNCHER_FX=0` turns them
    /// off).
    pub fx: bool,
    /// The startup glass + cursive QFV intro is playing (click or wait ~1.6 s
    /// to enter the workspace; `VICTORY_LAUNCHER_NO_INTRO=1` skips it).
    pub intro: bool,
    closed: bool,
}

impl App {
    pub fn new() -> Self {
        let launcher_dir = config::exe_dir();
        let settings_path = launcher_dir.join(config::FILE);
        let (s, message) = match Settings::load(&settings_path) {
            Ok(s) => (s, None),
            Err(e) => (
                Settings::default(),
                Some(Message {
                    tone: Tone::Warning,
                    text: format!("Couldn't read settings, using defaults: {e}"),
                }),
            ),
        };
        let mut app = App::with(s, launcher_dir, settings_path);
        app.message = message;
        let token = lock_pages::read_token();
        app.lock_pages = lock_pages::State::at_start(token.as_ref(), &app.s.lock_pages_session);
        app.session = token.map(|t| t.session).unwrap_or_default();
        if app.message.is_none()
            && let Some(w) = app.lock_pages.warning(app.large_pages_overridden())
        {
            app.say(Tone::Warning, w);
        }
        if !preset::has_shipped_preset(&app.launcher_dir)
            && app.s.preset == config::Preset::PrologueEarlyOpenWorld
        {
            app.s.preset = config::Preset::Recorded;
            app.saved.preset = config::Preset::Recorded;
        }
        // Populate local filesystem facts (game exe/rpf, shader list count,
        // cache blob) before frame 0 so Play never shifts layout on startup.
        app.refresh_facts();
        app
    }

    /// The state for a snapshot scene or a test: default settings, no disk,
    /// no threads.
    pub fn fixture() -> Self {
        let mut app = App::with(
            Settings::default(),
            PathBuf::from(r"C:\Games\QFV"),
            PathBuf::from(r"C:\Games\QFV").join(config::FILE),
        );
        app.fixture = true;
        app.intro = false;
        app.cores = 16;
        app
    }

    fn with(s: Settings, launcher_dir: PathBuf, settings_path: PathBuf) -> Self {
        let fx = std::env::var("VICTORY_LAUNCHER_FX").map_or(true, |v| v.trim() != "0");
        let intro =
            fx && std::env::var("VICTORY_LAUNCHER_NO_INTRO").map_or(true, |v| v.trim() != "1");
        let settings_mtime = file_mtime(&settings_path);
        App {
            tab: Tab::Play,
            saved: s.clone(),
            fields: Fields::of(&s),
            s,
            changed_at: None,
            settings_path,
            settings_mtime,
            launcher_dir,
            cores: std::thread::available_parallelism().map_or(8, |n| n.get()),
            message: None,
            warm: None,
            last_warm: None,
            game: None,
            log: VecDeque::new(),
            log_title: String::new(),
            output_open: false,
            counter: preset::Counter::default(),
            dlss_download: dlss::Shared::default(),
            dlss_error: None,
            bar: None,
            bar_rx: None,
            lock_pages: lock_pages::State::Unknown,
            session: String::new(),
            lock_pages_rx: None,
            check: cache_check::Checker::default(),
            cache: None,
            cache_checking: false,
            cache_wait: false,
            play_when_checked: false,
            facts: Facts::default(),
            facts_for: None,
            selects: HashMap::new(),
            defaults_open: false,
            wake: None,
            picks: channel(),
            fixture: false,
            fx,
            intro,
            closed: false,
        }
    }

    /// Ends the startup intro immediately (on click or Escape).
    pub fn dismiss_intro(&mut self) {
        self.intro = false;
    }

    /// The window is up: `wake` wakes it from other threads. Starts the
    /// Resizable BAR check.
    pub fn attach(&mut self, wake: Wake) {
        self.wake = Some(wake);
        if !self.fixture && self.bar.is_none() && self.bar_rx.is_none() {
            self.bar_rx = Some(self.start_bar_check());
        }
    }

    /// The Resizable BAR / Above 4G Decoding check, on a thread (it loads
    /// Vulkan and asks Windows for the card's resources).
    fn start_bar_check(&self) -> Receiver<bar::Verdict> {
        let (tx, rx) = channel();
        let wake = self.notifier();
        std::thread::spawn(move || {
            let _ = tx.send(bar::check());
            wake();
        });
        rx
    }

    /// "Enable Large Pages (Admin)": Windows asks for an administrator, and
    /// the launcher, started once as one, gives this account the right. The
    /// only way there: nothing does it by itself.
    pub fn enable_large_pages(&mut self) {
        if self.lock_pages != lock_pages::State::Missing {
            return;
        }
        self.lock_pages = lock_pages::State::Asking;
        if self.fixture {
            return;
        }
        let (tx, rx) = channel();
        let (wake, window) = (self.notifier(), lock_pages::foreground());
        std::thread::spawn(move || {
            let _ = tx.send(lock_pages::ask(window));
            wake();
        });
        self.lock_pages_rx = Some(rx);
    }

    /// The run as administrator has answered.
    pub fn finish_large_pages(&mut self, outcome: lock_pages::Outcome) {
        self.lock_pages = outcome.state();
        if outcome == lock_pages::Outcome::Granted {
            // Known at the next start too, until the user has signed out.
            self.s.lock_pages_session = self.session.clone();
            self.save_now();
        }
        if let Some((ok, text)) = outcome.message() {
            self.say(if ok { Tone::Success } else { Tone::Error }, text);
        }
    }

    /// The extra environment turns the game's 2 MiB pages off.
    pub fn large_pages_overridden(&self) -> bool {
        launch::parse_overrides(&self.s.extra_env)
            .0
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case("VICTORY_TITLE_LARGE_PAGES") && v == "0")
    }

    pub fn say(&mut self, tone: Tone, text: impl Into<String>) {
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

    /// Looks up what the window shows from the disk: at once after a
    /// setting changed, else at most every two seconds (the DLSS files and
    /// the game folder can appear while the window is open).
    fn refresh_facts(&mut self) -> bool {
        if self.fixture {
            return false;
        }
        let due = match &self.facts_for {
            Some((s, at)) => *s != self.s || at.elapsed() > Duration::from_secs(2),
            None => true,
        };
        if !due {
            return false;
        }
        let exe_dir = self.exe_dir();
        let cache = self.cache_dir();
        let has_shipped_preset = preset::has_shipped_preset(&self.launcher_dir);
        let has_pso_book = preset::has_pso_book(&exe_dir, cache.as_deref());
        let mut effective = self.s.clone();
        effective.preset = preset::effective_preset(effective.preset, has_shipped_preset);
        let list = preset::list_path(&effective, &self.launcher_dir, cache.as_deref());
        let list_info = list.as_deref().map(|p| self.counter.get(p));
        let sdk = dlss::locate_sdk(&self.s.extra_env, &exe_dir);
        let bindings_path = bindings::local_path().filter(|p| p.is_file()).or_else(|| {
            bindings::shipped_candidates(&[&exe_dir, &self.launcher_dir])
                .into_iter()
                .find(|p| p.is_file())
        });
        let bindings_text = bindings_path
            .as_deref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .unwrap_or_else(|| bindings::TEMPLATE.to_owned());
        let facts = Facts {
            game: config::check_game_dir(&self.s.game_dir),
            victory_exe: self.victory_exe(),
            blob: preset::cache_status(cache.as_deref(), SystemTime::now()),
            cache_dir: cache,
            list,
            list_info,
            has_shipped_preset,
            has_pso_book,
            sdk_rr: sdk.as_deref().is_some_and(dlss::dir_has_rr),
            sdk_fg: sdk.as_deref().is_some_and(dlss::dir_has_fg),
            sdk,
            settings_xml: launch::data_dir(&self.s)
                .map(|d| game_settings::path(&d).display().to_string()),
            bindings_path,
            bindings_text,
            env_errors: launch::parse_overrides(&self.s.extra_env).1,
            mods: mods_scan::scan(&exe_dir),
            mods_dir: exe_dir.join("mods"),
        };
        self.facts_for = Some((self.s.clone(), Instant::now()));
        let changed = facts != self.facts;
        self.facts = facts;
        changed
    }

    /// Looks the facts up again on the next poll (the DLSS files arrived).
    fn forget_facts(&mut self) {
        self.facts_for = None;
    }

    /// "Download NVIDIA DLSS SDK".
    pub fn start_dlss_download(&mut self) {
        let Some(root) = dlss::install_root() else {
            self.say(
                Tone::Error,
                "%LOCALAPPDATA% is not set; can't download the SDK.",
            );
            return;
        };
        self.dlss_error = None;
        if let Err(e) = dlss::start_download(&self.dlss_download, &root, self.notifier()) {
            self.say(Tone::Error, e);
        }
    }

    /// Whether the download runs, and the latest thing it said.
    pub fn dlss_progress(&self) -> (bool, String) {
        self.dlss_download
            .lock()
            .map(|d| (d.phase == dlss::Phase::Running, d.status.clone()))
            .unwrap_or((false, String::new()))
    }

    /// A finished download: say how it went, and look for the files again.
    fn finish_dlss_download(&mut self) -> bool {
        let phase = {
            let Ok(mut d) = self.dlss_download.lock() else {
                return false;
            };
            match d.phase {
                dlss::Phase::Done | dlss::Phase::Failed(_) => {
                    std::mem::replace(&mut d.phase, dlss::Phase::Idle)
                }
                _ => return false,
            }
        };
        self.forget_facts();
        match phase {
            dlss::Phase::Done => {
                self.dlss_error = None;
                self.say(
                    Tone::Success,
                    "NVIDIA DLSS SDK installed. It will be used on the next launch.",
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
        true
    }

    /// "Edit bindings.ini": the user's copy is made first if there is none.
    pub fn edit_bindings(&mut self) {
        if self.fixture {
            return;
        }
        let Some(local) = bindings::local_path() else {
            self.say(Tone::Error, "%LOCALAPPDATA% is not set.");
            return;
        };
        let exe_dir = self.exe_dir();
        let shipped = bindings::shipped_candidates(&[&exe_dir, &self.launcher_dir]);
        match bindings::prepare(&local, &shipped) {
            Ok(made) => {
                open_in_editor(&local);
                let msg = match made {
                    bindings::Prepared::Existing => {
                        format!(
                            "Opened {}. Save your changes before launching the game.",
                            local.display()
                        )
                    }
                    bindings::Prepared::Copied(from) => format!(
                        "Copied {} to {} and opened it. Save your changes before launching the game.",
                        from.display(),
                        local.display()
                    ),
                    bindings::Prepared::Template => format!(
                        "Created {} and opened it. Save your changes before launching the game.",
                        local.display()
                    ),
                };
                self.say(Tone::Info, msg);
                self.forget_facts();
            }
            Err(e) => self.say(Tone::Error, format!("{}: {e}", local.display())),
        }
    }

    fn save_now(&mut self) {
        if self.fixture {
            self.saved = self.s.clone();
            self.changed_at = None;
            return;
        }
        match self.s.save(&self.settings_path) {
            Ok(()) => {
                self.saved = self.s.clone();
                self.settings_mtime = file_mtime(&self.settings_path);
            }
            Err(e) => self.say(Tone::Error, format!("Couldn't save settings: {e}")),
        }
        self.changed_at = None;
    }

    /// Reloads `victory-launcher.toml` if it was modified on disk (for example
    /// by the in-game F1 menu while the game was running) so the launcher UI
    /// reflects those changes and never overwrites them on the next save/launch.
    pub(crate) fn reload_if_changed_on_disk(&mut self) -> bool {
        if self.fixture {
            return false;
        }
        let disk_mtime = file_mtime(&self.settings_path);
        if disk_mtime.is_none() || disk_mtime == self.settings_mtime {
            return false;
        }
        match Settings::load(&self.settings_path) {
            Ok(loaded) => {
                self.s = loaded.clone();
                self.saved = loaded;
                self.fields = Fields::of(&self.s);
                self.changed_at = None;
                self.settings_mtime = disk_mtime;
                self.forget_facts();
                self.check.invalidate();
                true
            }
            Err(e) => {
                self.settings_mtime = disk_mtime;
                self.say(
                    Tone::Warning,
                    format!("Couldn't reload updated settings from disk: {e}"),
                );
                false
            }
        }
    }

    /// Saves a moment after the last change (not on every keystroke). The
    /// time left until then, when a save is waiting.
    fn autosave(&mut self) -> Option<Duration> {
        const AFTER: Duration = Duration::from_millis(800);
        if self.s == self.saved {
            self.changed_at = None;
            return None;
        }
        let at = *self.changed_at.get_or_insert_with(Instant::now);
        if at.elapsed() >= AFTER {
            self.save_now();
            return None;
        }
        Some(AFTER - at.elapsed())
    }

    fn victory_exe(&self) -> Option<PathBuf> {
        launch::victory_exe(&self.s, &self.launcher_dir)
    }

    fn cache_dir(&self) -> Option<PathBuf> {
        launch::cache_dir(&self.s)
    }

    fn logs_dir(&self) -> PathBuf {
        launch::logs_dir(&self.s)
    }

    /// The exe and its folder, checked, with `victory.toml` there in step.
    fn prepare(&mut self) -> Option<(PathBuf, PathBuf)> {
        // Pick up any external / F1-menu edits if the user hasn't made
        // unsaved changes in the launcher window.
        if self.s == self.saved {
            self.reload_if_changed_on_disk();
        }
        let Some(exe) = self.victory_exe().filter(|p| p.is_file()) else {
            self.say(
                Tone::Error,
                "victory.exe not found. Put it next to the launcher or choose it under Advanced.",
            );
            return None;
        };
        let cwd = exe
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| self.launcher_dir.clone());
        if let Err(e) = config::sync_victory_toml(&cwd.join("victory.toml"), &self.s) {
            self.say(Tone::Error, format!("Couldn't update victory.toml: {e}"));
            return None;
        }
        self.save_now();
        Some((exe, cwd))
    }

    /// Wakes the window, for another thread to call.
    fn notifier(&self) -> Wake {
        self.wake.clone().unwrap_or_else(|| Arc::new(|| {}))
    }

    /// Starts what the Shaders card is set to: a warm of the chosen list, or
    /// the pre-translation of `shaders.rpf`.
    pub fn start_shader_job(&mut self) {
        if self.fixture {
            return;
        }
        if self.game.is_some() {
            self.say(Tone::Warning, "Stop the game before warming shaders.");
            return;
        }
        let mode = self.s.shader_mode;
        // "Precompile everything" is "Prepare shaders" with the PSO book.
        if mode == ShaderMode::Full {
            return self.start_prepare(false);
        }
        let cache = self.cache_dir();
        let mut effective = self.s.clone();
        effective.preset = preset::effective_preset(
            effective.preset,
            preset::has_shipped_preset(&self.launcher_dir),
        );
        let list = preset::list_path(&effective, &self.launcher_dir, cache.as_deref());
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
        match process::spawn(&spec, self.notifier()) {
            Ok(run) => {
                self.log.clear();
                self.log_title = title.into();
                self.output_open = true;
                self.message = None;
                self.last_warm = None;
                self.warm = Some(WarmJob {
                    run: Some(run),
                    state: progress::Job::new(mode),
                    mode,
                    stop_file,
                    stopping: None,
                    then_play: false,
                    started: Instant::now(),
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
    pub fn request_stop(&mut self, then_play: bool) {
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
                if let Some(run) = &mut job.run
                    && std::fs::write(&job.stop_file, b"stop").is_err()
                {
                    run.stop();
                }
            }
        }
        self.say(
            Tone::Info,
            if then_play {
                "Saving shader progress before launching the game..."
            } else {
                "Stopping shader build and saving progress..."
            },
        );
    }

    /// Ends the child now. What it saved already stays; the pipelines it was
    /// compiling are lost.
    pub fn cancel_warm(&mut self) {
        if let Some(mut job) = self.warm.take() {
            if let Some(run) = &mut job.run {
                run.stop();
                let _ = std::fs::remove_file(&job.stop_file);
            }
            self.push_log("--- ended ---".into());
            self.say(
                Tone::Warning,
                "Shader build stopped. Saved progress is kept; run it again to finish.",
            );
        }
    }

    /// The lists "Prepare shaders" warms: the chosen one, then the runs'
    /// record.
    fn prepare_lists(&self) -> Vec<PathBuf> {
        let cache = self.cache_dir();
        let mut effective = self.s.clone();
        effective.preset = preset::effective_preset(
            effective.preset,
            preset::has_shipped_preset(&self.launcher_dir),
        );
        let chosen = preset::list_path(&effective, &self.launcher_dir, cache.as_deref());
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

    /// Copies the check's answer for the game as Play would start it now to
    /// where the window reads it. `true` when it changed.
    fn publish_cache(&mut self) -> bool {
        if self.fixture {
            return false;
        }
        let state = self
            .check_key()
            .and_then(|k| self.check.status(&k).or(self.check.last()))
            .cloned();
        let checking = self.check.running();
        let changed = state != self.cache || checking != self.cache_checking;
        self.cache = state;
        self.cache_checking = checking;
        changed
    }

    /// "Prepare shaders": every compute pipeline, the chosen list and the
    /// runs' record, in resumable child batches; `then_play` starts the game
    /// when it ends well ("Launch Now" is offered at the core either way).
    pub fn start_prepare(&mut self, then_play: bool) {
        if self.fixture || self.game.is_some() || self.warm.is_some() {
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
        match process::spawn(&spec, self.notifier()) {
            Ok(run) => {
                self.log.clear();
                self.log_title = "Preparing shaders".into();
                self.output_open = true;
                self.last_warm = None;
                let job_mode = if self.s.shader_mode == ShaderMode::Full {
                    ShaderMode::Full
                } else {
                    ShaderMode::Warm
                };
                let no_graphics = lists.is_empty() && !self.facts.has_pso_book;
                self.say(
                    Tone::Info,
                    if then_play {
                        if no_graphics {
                            "Preparing compute shaders before launch (no saved graphics PSOs yet). The game starts automatically when done."
                        } else {
                            "Preparing shaders before launch. The game starts automatically when done, or click Stop Warm & Play Now once the core shaders finish."
                        }
                    } else if job_mode == ShaderMode::Full {
                        if no_graphics {
                            "Precompiling all compute shaders (no saved graphics PSOs yet — boot to the main menu once, then run again for graphics)..."
                        } else {
                            "Precompiling all compute shaders and recorded graphics pipelines..."
                        }
                    } else if lists.is_empty() {
                        "Preparing compute shaders (no saved graphics list yet)..."
                    } else {
                        "Preparing compute shaders and the selected shader list..."
                    },
                );
                self.warm = Some(WarmJob {
                    run: Some(run),
                    state: progress::Job::new(job_mode),
                    mode: job_mode,
                    stop_file,
                    stopping: None,
                    then_play,
                    started: Instant::now(),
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
    pub fn start_game(&mut self) {
        if self.fixture {
            return;
        }
        if self.warm.is_some() {
            self.say(
                Tone::Warning,
                "Wait for shader compilation to finish, or cancel it first.",
            );
            return;
        }
        if !self.s.auto_prepare {
            return self.launch_game();
        }
        let Some(key) = self.check_key() else {
            // No exe: `launch_game` says so.
            return self.launch_game();
        };
        match self.check.status(&key) {
            Some(cache_check::Status::Stale(_)) => self.start_prepare(true),
            Some(_) => self.launch_game(),
            None => {
                self.play_when_checked = true;
                self.check.tick(&key, Instant::now(), true);
                self.say(Tone::Info, "Checking shader cache...");
            }
        }
    }

    /// Starts the game now.
    fn launch_game(&mut self) {
        if self.warm.is_some() {
            self.say(
                Tone::Warning,
                "Wait for shader compilation to finish, or cancel it first.",
            );
            return;
        }
        let check = config::check_game_dir(&self.s.game_dir);
        if !check.exe {
            self.say(
                Tone::Error,
                format!(
                    "{} not found in the game folder. Choose the game folder under Advanced.",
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
        let mut env = launch::environment(&self.s, self.cores);
        // Pass the exact launcher config path so the in-game F1 menu always
        // writes back to this file even when `victory.exe` lives in another folder.
        if !env
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("VICTORY_LAUNCHER_CONFIG"))
        {
            let cfg_path = std::path::absolute(&self.settings_path)
                .unwrap_or_else(|_| self.settings_path.clone());
            env.push((
                "VICTORY_LAUNCHER_CONFIG".into(),
                cfg_path.to_string_lossy().into_owned(),
            ));
        }
        if !env
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("VICTORY_DATA_DIR"))
            && let Some(dir) = launch::data_dir(&self.s)
        {
            env.push((
                "VICTORY_DATA_DIR".into(),
                dir.to_string_lossy().into_owned(),
            ));
        }
        let args = launch::game_args(&self.s);
        let spec = process::Spec {
            exe: &exe,
            args: &args,
            env: &env,
            cwd: &cwd,
            log: self.logs_dir().join("victory-latest.log"),
            output: Output::File,
        };
        match process::spawn(&spec, self.notifier()) {
            Ok(run) => {
                self.log.clear();
                self.log_title = "Game output".into();
                match xml_note {
                    None if dlss_missing => self.say(
                        Tone::Warning,
                        format!(
                            "Game started without DLSS (SDK not installed; using built-in TAAU). Install it under Display. Log: {}",
                            run.log.display()
                        ),
                    ),
                    Some(e) => self.say(
                        Tone::Warning,
                        format!(
                            "Game started, but couldn't update settings.xml: {e}. Log: {}",
                            run.log.display()
                        ),
                    ),
                    None => self.say(
                        Tone::Info,
                        format!("Game started. Log: {}", run.log.display()),
                    ),
                }
                self.game = Some(Game {
                    started: run.started,
                    log: run.log.clone(),
                    run: Some(run),
                });
            }
            Err(e) => self.say(
                Tone::Error,
                format!("Could not start {}: {e}", exe.display()),
            ),
        }
    }

    /// The GPU fault dump that the game started at `started` has left.
    fn new_fault_dump(&self, started: Instant) -> Option<PathBuf> {
        let file = launch::fault_dump(&self.s);
        let age = file.metadata().ok()?.modified().ok()?.elapsed().ok()?;
        (self.s.fault_dump && age <= started.elapsed()).then_some(file)
    }

    /// The dock's Stop: ends the game.
    pub fn stop_game(&mut self) {
        if let Some(mut game) = self.game.take() {
            if let Some(run) = &mut game.run {
                run.stop();
            }
            self.reload_if_changed_on_disk();
            self.say(Tone::Info, "Game stopped.");
        }
    }

    /// Writes the graphics switches into the game's `settings.xml` (when the
    /// Graphics tab has that on). `Some(why)` if it could not be written:
    /// the game still starts, with the file as it was.
    fn write_game_settings(&self) -> Option<String> {
        if !self.s.apply_game_settings {
            return None;
        }
        let Some(dir) = launch::data_dir(&self.s) else {
            return Some("data folder is not set".into());
        };
        game_settings::apply(&self.s, &dir).err()
    }

    fn push_log(&mut self, line: String) {
        if self.log.len() >= LOG_LINES {
            self.log.pop_front();
        }
        self.log.push_back(line);
    }

    /// Takes the children's new lines and notices when they end. `true`
    /// when something the window shows changed.
    fn poll(&mut self) -> bool {
        let mut changed = false;
        if let Some(rx) = &self.bar_rx
            && let Ok(v) = rx.try_recv()
        {
            self.bar_rx = None;
            if let Some(w) = v.warning() {
                self.say(Tone::Warning, w);
            }
            self.bar = Some(v);
            changed = true;
        }
        if let Some(rx) = &self.lock_pages_rx {
            let answer = match rx.try_recv() {
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => Some(lock_pages::Outcome::NoAnswer),
                Ok(o) => Some(o),
            };
            if let Some(outcome) = answer {
                self.lock_pages_rx = None;
                self.finish_large_pages(outcome);
                changed = true;
            }
        }
        while let Ok((which, path)) = self.picks.1.try_recv() {
            self.set_path(which, path);
            changed = true;
        }
        let mut lines = Vec::new();
        let mut warm_ended = None;
        if let Some(job) = &mut self.warm
            && let Some(run) = &mut job.run
        {
            while let Ok(l) = run.lines.try_recv() {
                job.state.feed(&l);
                lines.push(l);
            }
            // A stopped job that does not end by itself is ended.
            if job
                .stopping
                .as_ref()
                .is_some_and(|s| s.at.elapsed() > STOP_GRACE)
            {
                run.stop();
            }
            if let Some(status) = run.finished() {
                // The last lines may still be in the pipe.
                std::thread::sleep(Duration::from_millis(50));
                while let Ok(l) = run.lines.try_recv() {
                    job.state.feed(&l);
                    lines.push(l);
                }
                warm_ended = Some(status);
            }
        }
        let mut game_ended = None;
        if let Some(game) = &mut self.game
            && let Some(run) = &mut game.run
        {
            while let Ok(l) = run.lines.try_recv() {
                lines.push(l);
            }
            if let Some(status) = run.finished() {
                game_ended = Some(status);
            }
        }
        changed |= !lines.is_empty();
        for l in lines {
            self.push_log(l);
        }
        changed |= self.finish_dlss_download();
        let mut play = false;
        if let Some(status) = warm_ended
            && let Some(job) = self.warm.take()
        {
            changed = true;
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
            let tail = if summary.is_empty() {
                String::new()
            } else {
                format!(" {summary}")
            };
            if status.success() && stopped {
                self.say(
                    Tone::Success,
                    format!("Stopped early; progress saved.{tail}"),
                );
            } else if status.success() && job.state.compute_only_no_psos() {
                self.say(
                    Tone::Warning,
                    format!(
                        "Compute shaders warmed, but no saved graphics PSOs were found. Boot to the main menu once to record graphics PSOs, then run Precompile Everything again for graphics.{tail}"
                    ),
                );
            } else if status.success() {
                self.say(Tone::Success, format!("{what}.{tail}"));
            } else {
                let log = job
                    .run
                    .as_ref()
                    .map(|r| r.log.display().to_string())
                    .unwrap_or_default();
                self.say(
                    Tone::Error,
                    format!("Shader compilation failed ({status}). See Output below or {log}"),
                );
            }
            self.last_warm = Some(job.state);
        }
        if play {
            self.launch_game();
        }
        // The shader cache's check, while nothing runs (a warm changes it,
        // a game holds the folder).
        self.cache_wait = false;
        if !self.fixture
            && self.warm.is_none()
            && self.game.is_none()
            && let Some(key) = self.check_key()
        {
            let came = self
                .check
                .tick(&key, Instant::now(), self.play_when_checked);
            self.cache_wait = self.check.running() || self.check.status(&key).is_none();
            if came && self.play_when_checked && self.check.status(&key).is_some() {
                self.play_when_checked = false;
                self.message = None;
                self.start_game();
                changed = true;
            }
        }
        if let Some(status) = game_ended
            && let Some(game) = self.game.take()
        {
            changed = true;
            // Reload any F1 menu changes saved to victory-launcher.toml while
            // the game was running before the next autosave or launch.
            self.reload_if_changed_on_disk();
            let secs = game.started.elapsed().as_secs();
            if status.success() {
                self.say(Tone::Info, format!("Game closed after {}.", clock(secs)));
            } else {
                let mut text = format!(
                    "Game exited ({status}) after {}. Log: {}",
                    clock(secs),
                    game.log.display()
                );
                if let Some(dump) = self.new_fault_dump(game.started) {
                    text += &format!(" GPU fault dump: {}", dump.display());
                }
                self.say(Tone::Error, text);
            }
        }
        changed |= self.publish_cache();
        changed
    }

    /// One turn of the window's clock: the children, the checks, the save.
    /// Asks to be called again while something is waited for. `true` when
    /// the window has something new to show.
    pub fn tick(&mut self, seconds: f64, tx: &mut Tx) -> bool {
        let mut changed = self.poll();
        changed |= self.refresh_facts();
        let mut again: Option<Duration> = None;
        let mut sooner = |d: Duration| again = Some(again.map_or(d, |a| a.min(d)));
        if self.intro && !self.fixture {
            if seconds >= crate::stage::INTRO_SECONDS {
                self.intro = false;
                changed = true;
            } else {
                let left = (crate::stage::INTRO_SECONDS - seconds).max(0.02);
                sooner(Duration::from_secs_f64(left));
            }
        }
        if let Some(left) = self.autosave() {
            sooner(left + Duration::from_millis(10));
        }
        if self.fixture {
            return changed;
        }
        if self.warm.is_some() || self.game.is_some() {
            // The running clock and the bar.
            sooner(Duration::from_millis(500));
            changed = true;
        }
        if self.cache_wait {
            sooner(Duration::from_millis(250));
        }
        if self.dlss_progress().0 {
            sooner(Duration::from_millis(250));
            changed = true;
        }
        if self.facts_for.is_none() {
            sooner(Duration::from_millis(50));
        }
        if let Some(d) = again {
            tx.wake_after(d);
        }
        changed
    }

    /// A folder or file dialog for `which`, on its own thread (the window
    /// keeps drawing); the answer comes in with the next poll.
    pub fn pick(&mut self, which: PathField) {
        if self.fixture {
            return;
        }
        let current = match which {
            PathField::Game => self.s.game_dir.clone(),
            PathField::Victory => self.s.victory_exe.clone(),
            PathField::Cache => self.s.cache_dir.clone(),
            PathField::Data => self.s.data_dir.clone(),
            PathField::List => self.s.custom_list.clone(),
        };
        let tx = self.picks.0.clone();
        let wake = self.notifier();
        std::thread::spawn(move || {
            let picked = match which {
                PathField::Victory => pick_file(&current, "victory.exe", &["exe"]),
                PathField::List => pick_file(&current, "Shader list", &["txt", "gz"]),
                _ => pick_folder(&current),
            };
            if let Some(p) = picked {
                let _ = tx.send((which, p));
                wake();
            }
        });
    }

    /// Sets a path setting and its text field.
    pub fn set_path(&mut self, which: PathField, path: String) {
        match which {
            PathField::Game => {
                self.fields.game_dir = TextEdit::new(path.clone());
                self.s.game_dir = path;
            }
            PathField::Victory => {
                self.fields.victory_exe = TextEdit::new(path.clone());
                self.s.victory_exe = path;
            }
            PathField::Cache => {
                self.fields.cache_dir = TextEdit::new(path.clone());
                self.s.cache_dir = path;
            }
            PathField::Data => {
                self.fields.data_dir = TextEdit::new(path.clone());
                self.s.data_dir = path;
            }
            PathField::List => self.s.custom_list = path,
        }
    }

    /// Copies the text fields into the settings (a field changed).
    pub fn sync_fields(&mut self) {
        let f = &self.fields;
        let s = &mut self.s;
        for (text, to) in [
            (&f.game_dir.text, &mut s.game_dir),
            (&f.victory_exe.text, &mut s.victory_exe),
            (&f.cache_dir.text, &mut s.cache_dir),
            (&f.data_dir.text, &mut s.data_dir),
            (&f.extra_env.text, &mut s.extra_env),
        ] {
            if text != to {
                to.clone_from(text);
            }
        }
        if self.fixture {
            self.facts.env_errors = launch::parse_overrides(&self.s.extra_env).1;
        }
    }

    /// The hint a path field shows while it is empty.
    pub fn path_hint(&self, which: PathField) -> String {
        if self.fixture {
            // Not this PC's folders in a snapshot.
            return match which {
                PathField::Game => String::from(r"e.g. D:\Games\Title"),
                PathField::Victory => r"auto: C:\Games\QFV\victory.exe".into(),
                PathField::Cache => r"default: C:\Users\player\AppData\Local\victory\cache".into(),
                PathField::Data => r"default: C:\Users\player\AppData\Local\victory\data".into(),
                PathField::List => String::new(),
            };
        }
        match which {
            PathField::Game => String::from(r"e.g. D:\Games\Title"),
            PathField::Victory => self
                .facts
                .victory_exe
                .as_ref()
                .map(|p| format!("auto: {}", p.display()))
                .unwrap_or_else(|| "not found next to launcher".into()),
            PathField::Cache => launch::cache_dir(&Settings::default())
                .map(|p| format!("default: {}", p.display()))
                .unwrap_or_default(),
            PathField::Data => launch::data_dir(&Settings::default())
                .map(|p| format!("default: {}", p.display()))
                .unwrap_or_default(),
            PathField::List => String::new(),
        }
    }

    /// Where the GPU fault dump goes, as the window shows it.
    pub fn fault_dump_shown(&self) -> String {
        if self.fixture {
            // Not this PC's folders in a snapshot.
            return r"C:\Users\player\AppData\Local\victory\data\logs\vk-fault.bin".into();
        }
        launch::fault_dump(&self.s).display().to_string()
    }

    /// "Copy Launch Command": the PowerShell line that starts the game as
    /// Play would.
    pub fn copy_launch_command(&mut self, tx: &mut Tx) {
        let exe = if self.fixture {
            self.facts.victory_exe.clone()
        } else {
            self.victory_exe()
        };
        match exe {
            Some(exe) => {
                let line = launch::powershell_command(
                    &exe,
                    &launch::game_args(&self.s),
                    &launch::environment(&self.s, self.cores),
                );
                tx.copy(line);
                self.say(Tone::Info, "Copied PowerShell launch command.");
            }
            None => self.say(Tone::Error, "victory.exe not found."),
        }
    }

    pub fn open_cache_folder(&mut self) {
        if self.fixture {
            return;
        }
        match self.cache_dir() {
            Some(d) => open_path(&d),
            None => self.say(Tone::Error, "Cache folder is not set."),
        }
    }

    /// "Open Log": the newest of the game's, the warm's and the
    /// translation's.
    pub fn open_log(&mut self) {
        if self.fixture {
            return;
        }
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

    pub fn open_sdk_folder(&mut self) {
        if !self.fixture
            && let Some(dir) = &self.facts.sdk
        {
            open_path(dir);
        }
    }

    /// Creates `<exe_dir>/mods/` if missing and opens it in Explorer.
    pub fn open_mods_folder(&mut self) {
        if self.fixture {
            return;
        }
        let dir = self.exe_dir().join("mods");
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.say(
                Tone::Error,
                format!("Could not create {}: {e}", dir.display()),
            );
            return;
        }
        open_path(&dir);
        self.refresh_mods();
    }

    /// Rescans mod directories on disk immediately.
    pub fn refresh_mods(&mut self) {
        if self.fixture {
            return;
        }
        self.forget_facts();
        self.refresh_facts();
    }

    /// Toggles an individual mod in `Settings::disabled_mods` (autosaves).
    pub fn toggle_mod(&mut self, filename_lower: &str) {
        self.s.toggle_mod_enabled(filename_lower);
    }

    // ---- what the window asks ----

    /// A ticked DLSS feature whose files the installed SDK lacks: the same
    /// download fetches them.
    pub fn rr_missing(&self) -> bool {
        self.s.dlss_rr && self.facts.sdk.is_some() && !self.facts.sdk_rr
    }

    pub fn fg_missing(&self) -> bool {
        self.s.dlss_fg != DlssFrameGen::Off && self.facts.sdk.is_some() && !self.facts.sdk_fg
    }

    /// The job whose progress the window shows: the running one, else how
    /// the last ended.
    pub fn job_state(&self) -> Option<&progress::Job> {
        self.warm
            .as_ref()
            .map(|w| &w.state)
            .or(self.last_warm.as_ref())
    }

    /// The running job's core is made: the game can start now.
    pub fn core_ready(&self) -> bool {
        self.warm
            .as_ref()
            .is_some_and(|w| w.stopping.is_none() && w.state.core_ready())
    }

    pub fn stopping(&self) -> bool {
        self.warm.as_ref().is_some_and(|w| w.stopping.is_some())
    }

    /// Play warms the shaders first.
    pub fn prepare_first(&self) -> bool {
        self.s.auto_prepare && self.cache.as_ref().is_some_and(cache_check::Status::stale)
    }

    /// The Launch button's words.
    pub fn launch_label(&self) -> &'static str {
        let ready = self.core_ready();
        match self.warm.as_ref().map(|w| w.mode) {
            Some(ShaderMode::Translate) if ready => "Stop & Play Now",
            Some(_) if ready => "Stop Warm & Play Now",
            Some(_) if self.stopping() => "Stopping...",
            None if self.prepare_first() => "Warm Shaders & Launch",
            _ => "Launch Game",
        }
    }

    /// The Launch button can be pressed.
    pub fn launch_enabled(&self) -> bool {
        self.game.is_none() && (self.warm.is_none() || self.core_ready())
    }

    /// A press would start the game (or the warm before it): the button
    /// wears the accent. Without the game or victory.exe a press only says
    /// what is missing, and the accent goes to what fixes that.
    pub fn launch_ready(&self) -> bool {
        self.launch_enabled() && self.facts.game.exe && self.facts.victory_exe.is_some()
    }

    /// The Launch button's press.
    pub fn launch_pressed(&mut self) {
        if !self.launch_enabled() {
            return;
        }
        if self.warm.is_some() {
            self.request_stop(true);
        } else {
            self.start_game();
        }
    }

    /// The dock's line.
    pub fn dock_line(&self) -> String {
        match &self.game {
            Some(game) => format!("Running for {}", clock(game.started.elapsed().as_secs())),
            None => self.s.graphics_summary().replace("  \u{b7}  ", ", "),
        }
    }

    /// The window closes: the settings are saved; a warm is asked to save
    /// what it has made and ended if it is slow (it writes the cache's
    /// blob: not left running headless). A game writes its own log file and
    /// keeps running.
    pub fn close(&mut self) {
        if std::mem::replace(&mut self.closed, true) || self.fixture {
            return;
        }
        if self.s != self.saved {
            let _ = self.s.save(&self.settings_path);
        }
        if let Some(mut job) = self.warm.take()
            && let Some(mut run) = job.run.take()
        {
            if job.stopping.is_none() && std::fs::write(&job.stop_file, b"stop").is_ok() {
                let until = Instant::now() + Duration::from_secs(15);
                while run.finished().is_none() && Instant::now() < until {
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
            run.stop();
            let _ = std::fs::remove_file(&job.stop_file);
        }
    }
}

impl stage::Staged for App {
    fn cues(&self) -> stage::Cues {
        stage::Cues {
            calm: self.game.is_some(),
            cta_ready: self.launch_ready(),
            warming: self.warm.is_some(),
            plain: !self.fx,
            intro: self.intro && self.fx,
        }
    }
}

fn file_mtime(path: &Path) -> Option<SystemTime> {
    path.metadata().ok()?.modified().ok()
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

pub const TRANSLATE_HELP: &str =
    "Translates every shader in shaders.rpf to SPIR-V. Saves progress if you cancel.";

pub const FULL_HELP: &str = "Compiles all compute shaders and every recorded graphics pipeline. Avoids most in-game shader stutters once graphics PSOs are recorded.";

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

/// The Upscaler choice that is DLSS.
pub const DLSS_LABEL: &str = "NVIDIA DLSS Super Resolution";

pub const DLAA_NOTE: &str = "Native 100% scale. At 4K, overflows 16 GB VRAM over PCIe (~6-7 FPS); 24 GB+ VRAM required. Falls back to Quality on Series S and above 4K.";

pub const RR_NOTE: &str =
    "Denoises and upscales in one pass. Falls back to Super Resolution where unsupported.";

pub const RR_RAW_NOTE: &str = "Traces reflections at full render resolution without the title's spatial/temporal/SSR filter, for DLSS Ray Reconstruction to denoise directly (higher GPU and VRAM cost).";

pub const RR_MISSING: &str =
    "Ray Reconstruction files are missing, so Super Resolution will be used.";
pub const FG_MISSING: &str =
    "Frame Generation files are missing, so frame generation will stay off.";
pub const FG_NOTE: &str = "Generates 2x, 3x, or 4x frames (3x and 4x require an RTX 50 card). Works in SDR and HDR10; best with VRR and adds slight latency.";
pub const FG_PACING_NOTE: &str = "CPU spacing delivers steadier frame intervals and lower p99 stutter (recommended); Driver uses NVIDIA Vulkan present metering.";

pub const BINDINGS_NOTE: &str = "Format: Control = Key, Key (one per line).\nSupports Mouse4, Mouse5, scroll wheel, and look Sensitivity (default 0.135).";

/// The SDK badge's two texts.
pub fn sdk_badge_text(found: bool) -> String {
    if found {
        format!(
            "NVIDIA Streamline SDK v{} installed",
            dlss::STREAMLINE_VERSION
        )
    } else {
        "NVIDIA DLSS SDK not installed (~70 MB download)".to_owned()
    }
}

/// `decorationResolutionShift` as a size.
pub fn shift_label(shift: u32) -> String {
    match shift {
        0 => "Full (0)".into(),
        1 => "Half (1)".into(),
        2 => "Quarter (2)".into(),
        n => format!("Shift {n}"),
    }
}

/// `1:02:03` / `2:03`.
pub fn clock(secs: u64) -> String {
    let (h, m, s) = (secs / 3600, (secs % 3600) / 60, secs % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::group;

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

    #[test]
    fn the_launch_button_follows_the_job() {
        let mut app = App::fixture();
        assert_eq!(app.launch_label(), "Launch Game");
        assert!(app.launch_enabled());
        app.cache = Some(cache_check::Status::Stale(vec![]));
        assert_eq!(app.launch_label(), "Warm Shaders & Launch");
        app.s.auto_prepare = false;
        assert_eq!(app.launch_label(), "Launch Game");

        let mut state = progress::Job::new(ShaderMode::Warm);
        state.feed("vk made      1000/5585 made, core 1000/2793");
        app.warm = Some(WarmJob {
            run: None,
            state,
            mode: ShaderMode::Warm,
            stop_file: PathBuf::new(),
            stopping: None,
            then_play: false,
            started: Instant::now(),
        });
        // Before the core is made the button waits.
        assert!(!app.launch_enabled());
        assert_eq!(app.launch_label(), "Launch Game");
        if let Some(w) = &mut app.warm {
            w.state.feed("vk made      2840/5585 made, core 2793/2793");
        }
        assert!(app.launch_enabled());
        assert_eq!(app.launch_label(), "Stop Warm & Play Now");
        app.launch_pressed();
        assert!(app.stopping());
        assert!(
            app.warm
                .as_ref()
                .is_some_and(|w| { w.stopping.as_ref().is_some_and(|s| s.then_play) })
        );
        assert_eq!(app.launch_label(), "Stopping...");
        assert!(!app.launch_enabled());
    }

    #[test]
    fn a_grant_is_kept_until_the_next_sign_in() {
        use lock_pages::{Outcome, State};
        let mut app = App::fixture();
        app.session = "0:1".into();
        // Nothing to ask for unless the right is known to be missing.
        for state in [State::Unknown, State::Held, State::SignOut] {
            app.lock_pages = state;
            app.enable_large_pages();
            assert_eq!(app.lock_pages, state);
        }
        // Said no, or it failed: the button is back.
        for (outcome, says) in [(Outcome::Declined, false), (Outcome::Windows(5), true)] {
            app.lock_pages = State::Missing;
            app.message = None;
            app.enable_large_pages();
            assert_eq!(app.lock_pages, State::Asking);
            assert!(app.lock_pages_rx.is_none(), "a fixture starts nothing");
            app.finish_large_pages(outcome);
            assert_eq!(app.lock_pages, State::Missing);
            assert_eq!(app.s.lock_pages_session, "");
            assert_eq!(app.message.is_some(), says);
        }
        app.enable_large_pages();
        app.finish_large_pages(Outcome::Granted);
        assert_eq!(app.lock_pages, State::SignOut);
        assert_eq!(app.s.lock_pages_session, "0:1");
        assert!(
            app.message
                .as_ref()
                .is_some_and(|m| m.tone == Tone::Success)
        );
    }

    #[test]
    fn the_extra_environment_can_turn_large_pages_off() {
        let mut app = App::fixture();
        for (text, off) in [
            ("", false),
            ("VICTORY_TITLE_LARGE_PAGES=1", false),
            ("# VICTORY_TITLE_LARGE_PAGES=0", false),
            ("VICTORY_TITLE_LARGE_PAGES=0", true),
        ] {
            app.s.extra_env = text.into();
            assert_eq!(app.large_pages_overridden(), off, "{text}");
        }
    }

    #[test]
    fn text_fields_reach_the_settings() {
        let mut app = App::fixture();
        app.fields.game_dir = TextEdit::new(r"D:\Games\Title");
        app.fields.extra_env = TextEdit::new("A=1\nnot a pair");
        app.sync_fields();
        assert_eq!(app.s.game_dir, r"D:\Games\Title");
        assert_eq!(app.s.extra_env, "A=1\nnot a pair");
        assert_eq!(app.facts.env_errors.len(), 1);
        app.set_path(PathField::Cache, r"E:\cache".into());
        assert_eq!(app.s.cache_dir, r"E:\cache");
        assert_eq!(app.fields.cache_dir.text, r"E:\cache");
    }

    #[test]
    fn reload_if_changed_on_disk_preserves_f1_edits_across_save() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(config::FILE);
        let initial = Settings::default();
        initial.save(&path).unwrap();

        let mut app = App::with(
            Settings::load(&path).unwrap(),
            dir.path().to_path_buf(),
            path.clone(),
        );
        // Simulate an in-game F1 menu write to victory-launcher.toml while the
        // game is running (with a distinct mtime).
        std::thread::sleep(Duration::from_millis(25));
        let mut updated = Settings::load(&path).unwrap();
        updated.stats_corner = config::StatsCorner::Br;
        updated.stats_level = Some(2);
        updated.borderless = false;
        updated.fps_limit = config::FpsLimit::Fps144;
        updated.save(&path).unwrap();

        // Reload picks up the F1 edits; a subsequent save_now() does not clobber them.
        assert!(app.reload_if_changed_on_disk());
        assert_eq!(app.s.stats_corner, config::StatsCorner::Br);
        assert_eq!(app.s.stats_level, Some(2));
        assert!(!app.s.borderless);
        assert_eq!(app.s.fps_limit, config::FpsLimit::Fps144);
        assert!(!app.reload_if_changed_on_disk(), "no change since reload");

        app.save_now();
        let on_disk = Settings::load(&path).unwrap();
        assert_eq!(on_disk.stats_corner, config::StatsCorner::Br);
        assert_eq!(on_disk.stats_level, Some(2));
        assert!(!on_disk.borderless);
        assert_eq!(on_disk.fps_limit, config::FpsLimit::Fps144);
    }
}
