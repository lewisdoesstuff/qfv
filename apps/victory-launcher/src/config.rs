//! The launcher's settings (`victory-launcher.toml` beside the exe) and the
//! `[paths]` it keeps in step in `victory.toml` (beside `victory.exe`, the
//! folder the launcher starts it in).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// The settings file's name, beside the launcher.
pub const FILE: &str = "victory-launcher.toml";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Console {
    #[default]
    SeriesX,
    SeriesS,
}

impl Console {
    pub const ALL: [Console; 2] = [Console::SeriesX, Console::SeriesS];
    /// `victory run --console`'s value.
    pub fn arg(self) -> &'static str {
        match self {
            Console::SeriesX => "series-x",
            Console::SeriesS => "series-s",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Console::SeriesX => "Xbox Series X",
            Console::SeriesS => "Xbox Series S",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Resolution {
    R720,
    #[default]
    R1080,
    R1440,
    R2160,
    Custom,
}

impl Resolution {
    pub const ALL: [Resolution; 5] = [
        Resolution::R720,
        Resolution::R1080,
        Resolution::R1440,
        Resolution::R2160,
        Resolution::Custom,
    ];
    pub fn size(self) -> Option<(u32, u32)> {
        match self {
            Resolution::R720 => Some((1280, 720)),
            Resolution::R1080 => Some((1920, 1080)),
            Resolution::R1440 => Some((2560, 1440)),
            Resolution::R2160 => Some((3840, 2160)),
            Resolution::Custom => None,
        }
    }
    pub fn label(self) -> String {
        match self.size() {
            Some((w, h)) => format!("{w} x {h}"),
            None => "Custom".into(),
        }
    }
}

/// The sizes `victory` accepts for `VICTORY_DISPLAY_MODE` (`dxgi.rs`).
pub const WIDTHS: std::ops::RangeInclusive<u32> = 640..=7680;
pub const HEIGHTS: std::ops::RangeInclusive<u32> = 360..=4320;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FpsCap {
    Fps30,
    #[default]
    Fps60,
    Fps120,
    Unlimited,
}

impl FpsCap {
    pub const ALL: [FpsCap; 4] = [
        FpsCap::Fps30,
        FpsCap::Fps60,
        FpsCap::Fps120,
        FpsCap::Unlimited,
    ];
    /// `VICTORY_FPS`'s value.
    pub fn env(self) -> &'static str {
        match self {
            FpsCap::Fps30 => "30",
            FpsCap::Fps60 => "60",
            FpsCap::Fps120 => "120",
            FpsCap::Unlimited => "unlimited",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            FpsCap::Fps30 => "30",
            FpsCap::Fps60 => "60",
            FpsCap::Fps120 => "120",
            FpsCap::Unlimited => "Unlimited",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PresentMode {
    #[default]
    Immediate,
    Fifo,
    Mailbox,
}

impl PresentMode {
    pub const ALL: [PresentMode; 3] = [
        PresentMode::Immediate,
        PresentMode::Fifo,
        PresentMode::Mailbox,
    ];
    /// `VICTORY_VK_PRESENT_MODE`'s value.
    pub fn env(self) -> &'static str {
        match self {
            PresentMode::Immediate => "immediate",
            PresentMode::Fifo => "fifo",
            PresentMode::Mailbox => "mailbox",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            PresentMode::Immediate => "Off (Immediate)",
            PresentMode::Fifo => "VSync (FIFO)",
            PresentMode::Mailbox => "Mailbox",
        }
    }
}

/// Which pipeline list "Warm Shaders" compiles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Preset {
    #[default]
    IntroCanal,
    Recorded,
    Custom,
}

impl Preset {
    pub const ALL: [Preset; 3] = [Preset::IntroCanal, Preset::Recorded, Preset::Custom];
    pub fn label(self) -> &'static str {
        match self {
            Preset::IntroCanal => "Intro & Canal (recommended)",
            Preset::Recorded => "Recorded cache (vk-warm.txt)",
            Preset::Custom => "Custom shader list...",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// The game's folder (`game_scarlett_master.exe`, `shaders.rpf`).
    pub game_dir: String,
    /// `VICTORY_CACHE_DIR` (empty: victory's default).
    pub cache_dir: String,
    /// Saves and logs (`data_dir`; empty: victory's default).
    pub data_dir: String,
    /// `victory.exe` (empty: found beside the launcher).
    pub victory_exe: String,
    pub console: Console,
    pub resolution: Resolution,
    pub custom_width: u32,
    pub custom_height: u32,
    pub fps: FpsCap,
    pub present: PresentMode,
    pub ray_tracing: bool,
    pub fps_overlay: bool,
    /// Vulkan compile threads; 0 = automatic.
    pub compile_threads: u32,
    /// `KEY=VALUE` lines applied last (they win over every default).
    pub extra_env: String,
    pub preset: Preset,
    /// The list for [`Preset::Custom`].
    pub custom_list: String,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            game_dir: String::new(),
            cache_dir: String::new(),
            data_dir: String::new(),
            victory_exe: String::new(),
            console: Console::SeriesX,
            resolution: Resolution::R1080,
            custom_width: 1920,
            custom_height: 1080,
            fps: FpsCap::Fps60,
            present: PresentMode::Immediate,
            ray_tracing: true,
            fps_overlay: true,
            compile_threads: 0,
            extra_env: String::new(),
            preset: Preset::IntroCanal,
            custom_list: String::new(),
        }
    }
}

impl Settings {
    /// The display size `VICTORY_DISPLAY_MODE` gets, kept in victory's range.
    pub fn display_size(&self) -> (u32, u32) {
        self.resolution.size().unwrap_or((
            self.custom_width.clamp(*WIDTHS.start(), *WIDTHS.end()),
            self.custom_height.clamp(*HEIGHTS.start(), *HEIGHTS.end()),
        ))
    }

    /// Reads `path`; defaults if it is missing. An unreadable file is an
    /// error (the caller keeps defaults and says so, without overwriting
    /// it until the user saves).
    pub fn load(path: &Path) -> Result<Settings, String> {
        match std::fs::read_to_string(path) {
            Ok(text) => toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Settings::default()),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let text = toml::to_string_pretty(self).map_err(|e| e.to_string())?;
        let text = format!("# VIctory launcher settings (written by victory-launcher).\n{text}");
        write_atomically(path, text.as_bytes()).map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// Writes `path` through a temporary file beside it.
pub fn write_atomically(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp-launcher");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// Sets `[paths]` `game_dir`, `cache_dir` and `data_dir` in the
/// `victory.toml` at `path` (an empty value removes the key, so victory's
/// default applies), keeping every other key the file has. A file that does
/// not parse is kept as `victory.toml.bak` and replaced.
pub fn sync_victory_toml(path: &Path, s: &Settings) -> Result<(), String> {
    let mut doc = match std::fs::read_to_string(path) {
        Ok(text) => match text.parse::<toml::Table>() {
            Ok(t) => t,
            Err(_) => {
                let _ = std::fs::copy(path, path.with_extension("toml.bak"));
                toml::Table::new()
            }
        },
        Err(_) => toml::Table::new(),
    };
    let paths = doc
        .entry("paths")
        .or_insert_with(|| toml::Value::Table(toml::Table::new()));
    if !paths.is_table() {
        *paths = toml::Value::Table(toml::Table::new());
    }
    let toml::Value::Table(paths) = paths else {
        unreachable!()
    };
    for (key, value) in [
        ("game_dir", &s.game_dir),
        ("cache_dir", &s.cache_dir),
        ("data_dir", &s.data_dir),
    ] {
        let value = value.trim();
        if value.is_empty() {
            paths.remove(key);
        } else {
            paths.insert(key.into(), toml::Value::String(value.into()));
        }
    }
    let text = toml::to_string_pretty(&doc).map_err(|e| e.to_string())?;
    let text =
        format!("# Paths for victory.exe; [paths] is kept in step by victory-launcher.\n{text}");
    write_atomically(path, text.as_bytes()).map_err(|e| format!("{}: {e}", path.display()))
}

/// The folder the launcher's exe is in (the current folder if unknown).
pub fn exe_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

/// `victory.exe` beside the launcher: `victory.exe`, else the newest
/// `*-release*.exe` (a build named for its branch).
pub fn find_victory(dir: &Path) -> Option<PathBuf> {
    let plain = dir.join("victory.exe");
    if plain.is_file() {
        return Some(plain);
    }
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .filter(|e| {
            let name = e.file_name().to_string_lossy().to_ascii_lowercase();
            name.ends_with(".exe") && name.contains("-release")
        })
        .max_by_key(|e| e.metadata().and_then(|m| m.modified()).ok())
        .map(|e| e.path())
}

/// What a game folder holds of what the launcher needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GameCheck {
    pub exe: bool,
    pub rpf: bool,
}

pub const GAME_EXE: &str = "game_scarlett_master.exe";

pub fn check_game_dir(dir: &str) -> GameCheck {
    let dir = Path::new(dir.trim());
    if dir.as_os_str().is_empty() {
        return GameCheck::default();
    }
    GameCheck {
        exe: dir.join(GAME_EXE).is_file(),
        rpf: dir.join("shaders.rpf").is_file(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE);
        assert_eq!(Settings::load(&path).unwrap(), Settings::default());
        let s = Settings {
            game_dir: r"D:\Games\Title".into(),
            cache_dir: r"D:\victory\cache".into(),
            data_dir: r"D:\victory\data".into(),
            victory_exe: r"C:\v\victory.exe".into(),
            console: Console::SeriesS,
            resolution: Resolution::Custom,
            custom_width: 3440,
            custom_height: 1440,
            fps: FpsCap::Unlimited,
            present: PresentMode::Mailbox,
            ray_tracing: false,
            fps_overlay: false,
            compile_threads: 7,
            extra_env: "VICTORY_X=1\n# note\nVICTORY_Y = two words\n".into(),
            preset: Preset::Custom,
            custom_list: r"C:\lists\mine.txt.gz".into(),
        };
        s.save(&path).unwrap();
        assert_eq!(Settings::load(&path).unwrap(), s);
        assert_eq!(s.display_size(), (3440, 1440));
    }

    #[test]
    fn settings_tolerate_missing_keys_and_reject_garbage() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE);
        std::fs::write(&path, "console = \"series-s\"\n").unwrap();
        let s = Settings::load(&path).unwrap();
        assert_eq!(s.console, Console::SeriesS);
        assert_eq!(s.fps, FpsCap::Fps60);
        std::fs::write(&path, "console = \"switch\"\n").unwrap();
        assert!(Settings::load(&path).is_err());
    }

    #[test]
    fn custom_size_is_clamped_to_victorys_range() {
        let s = Settings {
            resolution: Resolution::Custom,
            custom_width: 100,
            custom_height: 99999,
            ..Settings::default()
        };
        assert_eq!(s.display_size(), (640, 4320));
        let s = Settings {
            resolution: Resolution::R1440,
            custom_width: 100,
            ..Settings::default()
        };
        assert_eq!(s.display_size(), (2560, 1440));
    }

    #[test]
    fn victory_toml_paths_are_synced_and_other_keys_kept() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("victory.toml");
        std::fs::write(
            &path,
            "[paths]\ngame_dir = 'X:\\old'\ndata_dir = 'X:\\data'\ntest_titles = ['X:\\t1']\n",
        )
        .unwrap();
        let s = Settings {
            game_dir: r"D:\Games\Title".into(),
            cache_dir: r"D:\cache".into(),
            data_dir: String::new(),
            ..Settings::default()
        };
        sync_victory_toml(&path, &s).unwrap();
        let t: toml::Table = std::fs::read_to_string(&path).unwrap().parse().unwrap();
        let p = t["paths"].as_table().unwrap();
        assert_eq!(p["game_dir"].as_str(), Some(r"D:\Games\Title"));
        assert_eq!(p["cache_dir"].as_str(), Some(r"D:\cache"));
        assert!(p.get("data_dir").is_none(), "empty removes the key");
        assert_eq!(p["test_titles"].as_array().unwrap().len(), 1);
        // Only keys victory.toml knows (it denies unknown ones).
        assert_eq!(t.len(), 1);

        // Missing file: made. Garbage: kept aside and replaced.
        let fresh = dir.path().join("fresh.toml");
        sync_victory_toml(&fresh, &s).unwrap();
        assert!(fresh.is_file());
        std::fs::write(&path, "this is [ not toml").unwrap();
        sync_victory_toml(&path, &s).unwrap();
        assert!(path.with_extension("toml.bak").is_file());
        let t: toml::Table = std::fs::read_to_string(&path).unwrap().parse().unwrap();
        assert_eq!(t["paths"]["game_dir"].as_str(), Some(r"D:\Games\Title"));
    }

    #[test]
    fn finds_victory_beside_the_launcher() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(find_victory(dir.path()), None);
        std::fs::write(dir.path().join("vk-main-release.exe"), b"").unwrap();
        std::fs::write(dir.path().join("notes.txt"), b"").unwrap();
        assert_eq!(
            find_victory(dir.path()),
            Some(dir.path().join("vk-main-release.exe"))
        );
        std::fs::write(dir.path().join("victory.exe"), b"").unwrap();
        assert_eq!(
            find_victory(dir.path()),
            Some(dir.path().join("victory.exe"))
        );
    }

    #[test]
    fn game_dir_check() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path().to_string_lossy().into_owned();
        assert_eq!(check_game_dir(""), GameCheck::default());
        assert_eq!(check_game_dir(&d), GameCheck::default());
        std::fs::write(dir.path().join(GAME_EXE), b"").unwrap();
        std::fs::write(dir.path().join("shaders.rpf"), b"").unwrap();
        assert_eq!(
            check_game_dir(&d),
            GameCheck {
                exe: true,
                rpf: true
            }
        );
    }
}
