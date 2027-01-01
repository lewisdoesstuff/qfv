//! The launcher's settings (`victory-launcher.toml` beside the exe) and the
//! `[paths]` it keeps in step in `victory.toml` (beside `victory.exe`, the
//! folder the launcher starts it in).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::dlss::{DlssFgPacing, DlssFrameGen, DlssMode, DlssPreset, DlssRrPreset};
use crate::graphics::{
    AiTier, DEFAULT_POPULATION_PCT, DEFAULT_RENDER_SCALE_PCT, Graphics, GraphicsPreset,
    POPULATION_PCT, RENDER_SCALE_PCT, Upscaler,
};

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
    /// 21:9 and 32:9.
    W2560x1080,
    W3440x1440,
    W3840x1600,
    W5120x1440,
    /// The main monitor's own size ([`crate::monitor`]).
    Monitor,
    Custom,
}

impl Resolution {
    pub const ALL: [Resolution; 10] = [
        Resolution::Monitor,
        Resolution::R720,
        Resolution::R1080,
        Resolution::R1440,
        Resolution::R2160,
        Resolution::W2560x1080,
        Resolution::W3440x1440,
        Resolution::W3840x1600,
        Resolution::W5120x1440,
        Resolution::Custom,
    ];
    pub fn size(self) -> Option<(u32, u32)> {
        match self {
            Resolution::R720 => Some((1280, 720)),
            Resolution::R1080 => Some((1920, 1080)),
            Resolution::R1440 => Some((2560, 1440)),
            Resolution::R2160 => Some((3840, 2160)),
            Resolution::W2560x1080 => Some((2560, 1080)),
            Resolution::W3440x1440 => Some((3440, 1440)),
            Resolution::W3840x1600 => Some((3840, 1600)),
            Resolution::W5120x1440 => Some((5120, 1440)),
            Resolution::Monitor => crate::monitor::size(),
            Resolution::Custom => None,
        }
    }
    pub fn label(self) -> String {
        match (self, self.size()) {
            (Resolution::Monitor, _) => "Match monitor".into(),
            (_, Some((w, h))) => format!("{w} x {h}"),
            (_, None) => "Custom".into(),
        }
    }
}

/// The sizes `victory` accepts for `VICTORY_DISPLAY_MODE` (`dxgi.rs`).
pub const WIDTHS: std::ops::RangeInclusive<u32> = 640..=7680;
pub const HEIGHTS: std::ops::RangeInclusive<u32> = 360..=4320;

/// The output sizes the title has a display mode for (`victory-loader`'s
/// `resolution::MODES`), smallest first.
pub const OUTPUT_MODES: [(u32, u32); 5] = [
    (1280, 720),
    (1664, 936),
    (1920, 1080),
    (2560, 1440),
    (3840, 2160),
];

/// The sizes `VICTORY_OUTPUT` accepts (`victory-loader`'s
/// `ultrawide::parse_size`, the same rules; [`OUTPUT_MODES`] are among them):
/// a shape between 5:4 and 4:1, both sizes even, 1280..=7680 by 720..=4320.
pub fn is_output(w: u32, h: u32) -> bool {
    (1280..=7680).contains(&w)
        && (720..=4320).contains(&h)
        && w % 2 == 0
        && h % 2 == 0
        && (1.25..=4.0).contains(&(f64::from(w) / f64::from(h)))
}

/// The largest scene the title's own memory takes. Above it `victory` grows
/// the title's render pools (`VICTORY_LARGE_RENDER_POOLS`), which costs video
/// memory.
pub const SCENE_MAX: (u32, u32) = (2560, 1440);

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

/// `VICTORY_FPS_LIMIT`: the cap on presented frames (the flip's pacer).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FpsLimit {
    /// No cap: the variable is left unset.
    #[default]
    Uncapped,
    Fps30,
    Fps40,
    Fps48,
    Fps60,
    Fps90,
    Fps120,
    Fps144,
}

impl FpsLimit {
    pub const ALL: [FpsLimit; 8] = [
        FpsLimit::Uncapped,
        FpsLimit::Fps30,
        FpsLimit::Fps40,
        FpsLimit::Fps48,
        FpsLimit::Fps60,
        FpsLimit::Fps90,
        FpsLimit::Fps120,
        FpsLimit::Fps144,
    ];
    /// The cap in frames per second; `None` when uncapped.
    pub fn fps(self) -> Option<u32> {
        match self {
            FpsLimit::Uncapped => None,
            FpsLimit::Fps30 => Some(30),
            FpsLimit::Fps40 => Some(40),
            FpsLimit::Fps48 => Some(48),
            FpsLimit::Fps60 => Some(60),
            FpsLimit::Fps90 => Some(90),
            FpsLimit::Fps120 => Some(120),
            FpsLimit::Fps144 => Some(144),
        }
    }
    pub fn label(self) -> String {
        match self.fps() {
            Some(n) => format!("{n} FPS"),
            None => "Uncapped".into(),
        }
    }
}

/// `VICTORY_STATS_CORNER`: screen corner for the performance HUD.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StatsCorner {
    #[default]
    Tl,
    Tr,
    Bl,
    Br,
}

impl StatsCorner {
    /// `VICTORY_STATS_CORNER`'s value.
    pub fn env(self) -> &'static str {
        match self {
            StatsCorner::Tl => "tl",
            StatsCorner::Tr => "tr",
            StatsCorner::Bl => "bl",
            StatsCorner::Br => "br",
        }
    }
}

/// `VICTORY_MNK`: mouse-look camera mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MnkMode {
    Off,
    #[default]
    Auto,
    On,
}

impl MnkMode {
    /// `VICTORY_MNK`'s value (`None` for the engine default `auto`).
    pub fn env(self) -> Option<&'static str> {
        match self {
            MnkMode::Off => Some("0"),
            MnkMode::Auto => None,
            MnkMode::On => Some("1"),
        }
    }
}

fn default_hdr_paper_white() -> u32 {
    150
}

fn yes() -> bool {
    true
}

fn full_population() -> u32 {
    DEFAULT_POPULATION_PCT
}

/// How finished frames reach the display (`VICTORY_VK_PRESENT_MODE`). The one
/// control for vertical sync: the older files' `vsync = true` loads as
/// [`PresentMode::Fifo`] ([`Settings::load`]).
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
        PresentMode::Fifo,
        PresentMode::Mailbox,
        PresentMode::Immediate,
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
            PresentMode::Immediate => "Immediate",
            PresentMode::Fifo => "VSync (FIFO)",
            PresentMode::Mailbox => "Mailbox",
        }
    }
    /// What the mode does, for the line under the control.
    pub fn note(self) -> &'static str {
        match self {
            PresentMode::Immediate => "Shows each frame at once. Can tear.",
            PresentMode::Fifo => "Shows every frame in order. No tearing.",
            PresentMode::Mailbox => "Shows the newest frame and drops older ones. No tearing.",
        }
    }
}

/// The button prompts the title shows (`VICTORY_PROMPTS`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PromptGlyphs {
    /// PlayStation prompts with a PlayStation pad connected, else Xbox.
    #[default]
    Auto,
    /// The title's own prompts.
    Xbox,
    /// PlayStation prompts, whatever is connected.
    #[serde(rename = "playstation")]
    PlayStation,
}

impl PromptGlyphs {
    pub const ALL: [PromptGlyphs; 3] = [
        PromptGlyphs::Auto,
        PromptGlyphs::Xbox,
        PromptGlyphs::PlayStation,
    ];
    /// `VICTORY_PROMPTS`'s value; `None` for the engine's default (auto).
    pub fn env(self) -> Option<&'static str> {
        match self {
            PromptGlyphs::Auto => None,
            PromptGlyphs::Xbox => Some("xbox"),
            PromptGlyphs::PlayStation => Some("playstation"),
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            PromptGlyphs::Auto => "Automatic",
            PromptGlyphs::Xbox => "Xbox",
            PromptGlyphs::PlayStation => "PlayStation",
        }
    }
}

/// HDR10 output (`VICTORY_HDR`): native HDR10 (ST.2084 PQ) on an HDR
/// desktop by default, SDR otherwise.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HdrMode {
    /// HDR10 while the Windows desktop is in HDR, SDR otherwise.
    #[default]
    Auto,
    /// HDR10 whatever the desktop's mode.
    On,
    /// SDR.
    Off,
}

impl HdrMode {
    pub const ALL: [HdrMode; 3] = [HdrMode::Auto, HdrMode::On, HdrMode::Off];
    /// `VICTORY_HDR`'s value.
    pub fn env(self) -> &'static str {
        match self {
            HdrMode::Auto => "auto",
            HdrMode::On => "1",
            HdrMode::Off => "0",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            HdrMode::Auto => "Auto (follow Windows HDR)",
            HdrMode::On => "On (HDR10)",
            HdrMode::Off => "Off (SDR)",
        }
    }
}

/// Which pipeline list "Warm Shaders" compiles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Preset {
    /// The prologue and the early open world (the older "Intro & Canal",
    /// which a settings file from before still names: it loads as this).
    #[default]
    #[serde(rename = "prologue-early-openworld", alias = "intro-canal")]
    PrologueEarlyOpenWorld,
    Recorded,
    Custom,
}

impl Preset {
    pub const ALL: [Preset; 3] = [
        Preset::PrologueEarlyOpenWorld,
        Preset::Recorded,
        Preset::Custom,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Preset::PrologueEarlyOpenWorld => "Prologue + Early Open World (recommended)",
            Preset::Recorded => "Recorded cache (vk-warm.txt)",
            Preset::Custom => "Custom shader list...",
        }
    }
}

/// What the Shaders card runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ShaderMode {
    /// Compile the pipelines of the chosen list (`victory warm`).
    #[default]
    Warm,
    /// Translate every shader of `shaders.rpf`, the commonest first
    /// (`victory translate --warm all`).
    Translate,
    /// Everything: every compute pipeline, the list, the runs' record and
    /// the shader libraries of every graphics PSO the game has created
    /// (`victory warm --all-compute --all-graphics`, the PSO book).
    Full,
}

impl ShaderMode {
    pub const ALL: [ShaderMode; 3] = [ShaderMode::Warm, ShaderMode::Full, ShaderMode::Translate];
    pub fn label(self) -> &'static str {
        match self {
            ShaderMode::Warm => "Warm Pipelines",
            ShaderMode::Translate => "Pre-translate shaders.rpf (all shaders)",
            ShaderMode::Full => "Precompile everything",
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
    /// The render size as a share of the output size, 50 to 100 per cent;
    /// 67 is the title's own 2/3 (`VICTORY_RENDER_SCALE` is left unset).
    pub render_scale_pct: u32,
    /// Written by a launcher whose render scale and DLAA go above
    /// [`SCENE_MAX`]. In an older file such a choice did nothing (or stopped
    /// the game), so [`Settings::load`] puts it back to what ran.
    #[serde(default)]
    pub large_scenes: bool,
    /// `VICTORY_UPSCALER`.
    pub upscaler: Upscaler,
    /// Write the graphics switches to the game's `settings.xml` before a
    /// launch (off: the file is left as it is).
    pub apply_game_settings: bool,
    pub fps_overlay: bool,
    /// Upscale with NVIDIA DLSS Super Resolution (`VICTORY_DLSS=1`) instead
    /// of the title's own upscaler. Needs NVIDIA's Streamline files
    /// ([`crate::dlss`]); without them the game says so in its log and
    /// upscales as before.
    #[serde(default)]
    pub dlss: bool,
    /// `VICTORY_DLSS_MODE`.
    #[serde(default)]
    pub dlss_mode: DlssMode,
    /// `VICTORY_DLSS_PRESET` (defaults to Preset K).
    #[serde(default)]
    pub dlss_preset: DlssPreset,
    /// `VICTORY_DLSS_RR=1`: DLSS Ray Reconstruction (denoises and
    /// upscales together) where the frame allows it, Super Resolution
    /// where not. Only with [`Settings::dlss`]; off by default.
    #[serde(default)]
    pub dlss_rr: bool,
    /// `VICTORY_DLSS_RR_RAW=1`: Beer RR raw reflections (traces at full
    /// render resolution without title spatial/temporal/SSR filtering).
    /// Only with [`Settings::dlss`] and [`Settings::dlss_rr`]; off by default.
    #[serde(default)]
    pub dlss_rr_raw: bool,
    /// `VICTORY_DLSS_RR_PRESET`: DLSS Ray Reconstruction model variant.
    #[serde(default)]
    pub dlss_rr_preset: DlssRrPreset,
    /// `VICTORY_DLSS_G`: DLSS Frame Generation (frames shown per frame the
    /// game makes). Only with [`Settings::dlss`]; off by default.
    #[serde(default)]
    pub dlss_fg: DlssFrameGen,
    /// `VICTORY_DLSS_G_METER`: CPU spacing (default) or driver present
    /// metering (`VK_NV_present_metering`). Only with [`Settings::dlss_fg`].
    #[serde(default)]
    pub dlss_fg_pacing: DlssFgPacing,
    /// `VICTORY_HDR`: HDR10 output (auto: follow the desktop's HDR mode).
    #[serde(default)]
    pub hdr: HdrMode,
    /// `VICTORY_HDR_PAPER_WHITE`: SDR UI / overlay paper white in nits (80..=500).
    #[serde(default = "default_hdr_paper_white")]
    pub hdr_paper_white: u32,
    /// `VICTORY_FPS_LIMIT`.
    #[serde(default)]
    pub fps_limit: FpsLimit,
    /// `VICTORY_STATS`: explicit overlay detail level (`0..=3`); `None` falls
    /// back to `fps_overlay` (`3` if true, `0` if false).
    #[serde(default)]
    pub stats_level: Option<u8>,
    /// `VICTORY_STATS_CORNER`: screen corner for the performance HUD.
    #[serde(default)]
    pub stats_corner: StatsCorner,
    /// `VICTORY_COMPILE_BANNER`: top-center shader compile pill when HUD hidden.
    #[serde(default = "yes")]
    pub compile_banner: bool,
    /// `VICTORY_DISPLAY=windowed` when `false` (default `true` = borderless).
    #[serde(default = "yes")]
    pub borderless: bool,
    /// `VICTORY_MNK`: mouse-look camera mode.
    #[serde(default)]
    pub mnk_mode: MnkMode,
    /// `VICTORY_MOUSE_SENS`: mouse-look sensitivity multiplier (`None` = `bindings.ini` / 1.0).
    #[serde(default)]
    pub mouse_sens: Option<f32>,
    /// `VICTORY_MOUSE_INVERT_Y=1` when `true`.
    #[serde(default)]
    pub mouse_invert_y: bool,
    /// Read HID joysticks, wheels and pads XInput does not list
    /// (`VICTORY_GENERIC_PADS=0` turns it off).
    #[serde(default = "yes")]
    pub generic_hid_pads: bool,
    /// `VICTORY_PROMPTS`: the button prompts shown (auto: by the pad
    /// connected).
    #[serde(default)]
    pub prompt_glyphs: PromptGlyphs,
    /// `VICTORY_HOOK_STREAM_LATE=1`: the title's streaming thread is not left
    /// waiting behind its other work. Off by default: on six cores it costs
    /// frame rate.
    pub stream_boost: bool,
    /// `VICTORY_PATCH_POPULATION`: ambient traffic, parked cars, and pedestrian
    /// density in percent (25..=100; 100 leaves the switch unset).
    #[serde(default = "full_population")]
    pub population_pct: u32,
    /// `VICTORY_PATCH_SERIES_S_LOD=1`: uses Series S LOD distances for shadow
    /// and ray-tracing views on Series X while keeping full player-view detail.
    #[serde(default)]
    pub series_s_lod: bool,
    /// `VICTORY_HOOK_SETTINGS_TIER=ai:...`: NPC AI simulation tick rate.
    #[serde(default)]
    pub ai_tier: AiTier,
    /// `VICTORY_VK_FAULT_DUMP`: the driver's report of a GPU crash, saved in
    /// the logs folder. On by default: it costs nothing until a crash.
    #[serde(default = "yes")]
    pub fault_dump: bool,
    /// The sign-in in which the launcher gave the account the "Lock pages in
    /// memory" right (`lock_pages`); empty: never.
    pub lock_pages_session: String,
    /// Vulkan compile threads; 0 = automatic.
    pub compile_threads: u32,
    /// `KEY=VALUE` lines applied last (they win over every default).
    pub extra_env: String,
    /// Before Play, when `victory warm --status` says the shader cache is
    /// not warm for this exe and these settings, prepare it first (every
    /// compute pipeline, the list's core and the runs' record; Launch Now
    /// at the core). Off: `VICTORY_PREWARM=0` too, so the game does not do
    /// it either.
    #[serde(default = "yes")]
    pub auto_prepare: bool,
    pub preset: Preset,
    /// The list for [`Preset::Custom`].
    pub custom_list: String,
    /// Warm pipelines, or pre-translate `shaders.rpf`.
    pub shader_mode: ShaderMode,
    /// Enable native DLL (`mods/*.dll`) and `.asi` script mods (`VICTORY_MODS=0` when false).
    #[serde(default = "yes")]
    pub mods_enabled: bool,
    /// Lowercase filenames of individual mods skipped via `VICTORY_MODS_DISABLED`.
    #[serde(default)]
    pub disabled_mods: Vec<String>,
    /// The game's own graphics switches (`settings.xml`). Last: a TOML table.
    pub graphics: Graphics,
}

impl Default for Settings {
    /// The Series X preset ([`GraphicsPreset::SeriesX`]) and nothing else
    /// chosen.
    fn default() -> Self {
        let mut s = Settings {
            game_dir: String::new(),
            cache_dir: String::new(),
            data_dir: String::new(),
            victory_exe: String::new(),
            console: Console::SeriesX,
            resolution: Resolution::R2160,
            custom_width: 1920,
            custom_height: 1080,
            fps: FpsCap::Fps60,
            present: PresentMode::Immediate,
            ray_tracing: true,
            render_scale_pct: DEFAULT_RENDER_SCALE_PCT,
            large_scenes: true,
            upscaler: Upscaler::default(),
            apply_game_settings: true,
            fps_overlay: true,
            dlss: false,
            dlss_mode: DlssMode::default(),
            dlss_preset: DlssPreset::default(),
            dlss_rr: false,
            dlss_rr_raw: false,
            dlss_rr_preset: DlssRrPreset::default(),
            dlss_fg: DlssFrameGen::Off,
            dlss_fg_pacing: DlssFgPacing::Cpu,
            hdr: HdrMode::Auto,
            hdr_paper_white: default_hdr_paper_white(),
            fps_limit: FpsLimit::default(),
            stats_level: None,
            stats_corner: StatsCorner::default(),
            compile_banner: true,
            borderless: true,
            mnk_mode: MnkMode::default(),
            mouse_sens: None,
            mouse_invert_y: false,
            generic_hid_pads: true,
            prompt_glyphs: PromptGlyphs::Auto,
            stream_boost: false,
            population_pct: DEFAULT_POPULATION_PCT,
            series_s_lod: false,
            ai_tier: AiTier::Default,
            fault_dump: true,
            lock_pages_session: String::new(),
            compile_threads: 0,
            extra_env: String::new(),
            auto_prepare: true,
            preset: Preset::default(),
            custom_list: String::new(),
            shader_mode: ShaderMode::default(),
            mods_enabled: true,
            disabled_mods: Vec::new(),
            graphics: Graphics::default(),
        };
        GraphicsPreset::SeriesX.apply(&mut s);
        s
    }
}

/// Keys older files have and [`Settings`] no longer does.
#[derive(Default, Deserialize)]
#[serde(default)]
struct Retired {
    /// The VSync switch: it forced FIFO whatever the present mode said.
    vsync: bool,
}

impl Settings {
    /// Effective stats overlay level (`0..=3`), honoring `stats_level` when set
    /// and falling back to `fps_overlay` (`3` if true, `0` if false).
    pub fn effective_stats_level(&self) -> u8 {
        self.stats_level
            .map(|v| v.min(3))
            .unwrap_or(if self.fps_overlay { 3 } else { 0 })
    }

    /// Whether `filename` (case-insensitive) is in [`Self::disabled_mods`].
    pub fn is_mod_disabled(&self, filename: &str) -> bool {
        let lower = filename.trim().to_ascii_lowercase();
        self.disabled_mods
            .iter()
            .any(|d| d.trim().eq_ignore_ascii_case(&lower))
    }

    /// Toggles `filename` in [`Self::disabled_mods`], keeping entries lowercase,
    /// sorted, and deduplicated.
    pub fn toggle_mod_enabled(&mut self, filename: &str) {
        let lower = filename.trim().to_ascii_lowercase();
        if lower.is_empty() {
            return;
        }
        if self.is_mod_disabled(&lower) {
            self.disabled_mods
                .retain(|d| !d.trim().eq_ignore_ascii_case(&lower));
        } else {
            self.disabled_mods.push(lower);
            for d in &mut self.disabled_mods {
                *d = d.trim().to_ascii_lowercase();
            }
            self.disabled_mods.retain(|d| !d.is_empty());
            self.disabled_mods.sort();
            self.disabled_mods.dedup();
        }
    }

    /// The display size `VICTORY_DISPLAY_MODE` gets, kept in victory's range.
    pub fn display_size(&self) -> (u32, u32) {
        self.resolution.size().unwrap_or((
            self.custom_width.clamp(*WIDTHS.start(), *WIDTHS.end()),
            self.custom_height.clamp(*HEIGHTS.start(), *HEIGHTS.end()),
        ))
    }

    /// `VICTORY_OUTPUT`'s size: the display size when the title has a
    /// display mode for it.
    pub fn output_mode(&self) -> Option<(u32, u32)> {
        Some(self.display_size()).filter(|size| OUTPUT_MODES.contains(size))
    }

    /// The size `VICTORY_OUTPUT` gets: the display size on even sides where
    /// the loader takes it ([`is_output`]), else the largest of the title's
    /// own that fits it, or the smallest. Never none: the title would then
    /// start at whatever size it saved last.
    pub fn output_size(&self) -> (u32, u32) {
        let (w, h) = self.display_size();
        let (w, h) = (w & !1, h & !1);
        if is_output(w, h) {
            return (w, h);
        }
        let fits = OUTPUT_MODES.iter().rev().find(|m| m.0 <= w && m.1 <= h);
        *fits.unwrap_or(&OUTPUT_MODES[0])
    }

    /// Whether `victory` makes room for a full-size scene at this output: up
    /// to 3840 x 2160's pixels, `VICTORY_LARGE_RENDER_POOLS` not turned off.
    pub fn large_pools(&self) -> bool {
        let (w, h) = self.output_size();
        let off = crate::dlss::extra_env_value(&self.extra_env, "VICTORY_LARGE_RENDER_POOLS")
            .is_some_and(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "off" | "false" | "no"
                )
            });
        w * h <= 3840 * 2160 && !off
    }

    /// The highest render scale the game takes at this output, within
    /// [`RENDER_SCALE_PCT`].
    pub fn render_scale_pct_max(&self) -> u32 {
        if self.dlss || self.large_pools() {
            *RENDER_SCALE_PCT.end()
        } else {
            self.stock_scale_pct_max()
        }
    }

    /// Ambient population density clamped to [`POPULATION_PCT`] (`25..=100`).
    pub fn population_pct(&self) -> u32 {
        self.population_pct
            .clamp(*POPULATION_PCT.start(), *POPULATION_PCT.end())
    }

    /// The highest render scale the title's own memory takes at this output
    /// (its scene inside [`SCENE_MAX`]); 67 is 2/3, which fits at 3840 x 2160.
    pub fn stock_scale_pct_max(&self) -> u32 {
        let (w, h) = self.output_size();
        let fit = (f64::from(SCENE_MAX.0) / f64::from(w))
            .min(f64::from(SCENE_MAX.1) / f64::from(h))
            .min(1.0);
        let pct = (fit * 100.0 + 1e-9).floor() as u32;
        let pct = if fit + 1e-9 >= 2.0 / 3.0 {
            pct.max(DEFAULT_RENDER_SCALE_PCT)
        } else {
            pct
        };
        pct.clamp(*RENDER_SCALE_PCT.start(), *RENDER_SCALE_PCT.end())
    }

    /// The render scale in per cent, kept in what the title takes here.
    pub fn render_scale_pct(&self) -> u32 {
        self.render_scale_pct
            .clamp(*RENDER_SCALE_PCT.start(), self.render_scale_pct_max())
    }

    /// The render scale (67 per cent is 2/3).
    pub fn render_scale(&self) -> f64 {
        let pct = self.render_scale_pct();
        if pct == DEFAULT_RENDER_SCALE_PCT {
            2.0 / 3.0
        } else {
            f64::from(pct) / 100.0
        }
    }

    /// The size the game renders at, before upscaling to the display size.
    pub fn internal_size(&self) -> (u32, u32) {
        let (w, h) = self.display_size();
        let scale = self.render_scale();
        (
            (f64::from(w) * scale).round() as u32,
            (f64::from(h) * scale).round() as u32,
        )
    }

    /// The graphics preset these settings hold (Custom when none).
    pub fn graphics_preset(&self) -> GraphicsPreset {
        GraphicsPreset::detect(self)
    }

    /// One line on the display and graphics choices ("Play" tab).
    pub fn graphics_summary(&self) -> String {
        let (w, h) = self.display_size();
        let (iw, ih) = self.internal_size();
        format!(
            "{w} x {h} output, rendered at {iw} x {ih}  ·  {}  ·  ray tracing {}",
            self.console.label(),
            if self.ray_tracing { "on" } else { "off" }
        )
    }

    /// Reads `path`; defaults if it is missing. An unreadable file is an
    /// error (the caller keeps defaults and says so, without overwriting
    /// it until the user saves).
    pub fn load(path: &Path) -> Result<Settings, String> {
        match std::fs::read_to_string(path) {
            Ok(text) => {
                let mut s: Settings =
                    toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
                if toml::from_str::<Retired>(&text).unwrap_or_default().vsync {
                    s.present = PresentMode::Fifo;
                }
                if !s.large_scenes {
                    let stock = s.stock_scale_pct_max();
                    s.render_scale_pct = s.render_scale_pct.min(stock);
                    if stock < *RENDER_SCALE_PCT.end() && s.dlss_mode == DlssMode::Dlaa {
                        s.dlss_mode = DlssMode::Quality;
                    }
                    s.large_scenes = true;
                }
                Ok(s)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Settings::default()),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let text = toml::to_string_pretty(self).map_err(|e| e.to_string())?;
        let text = format!("# QFV launcher settings (written by victory-launcher).\n{text}");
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
    let text = format!("# Paths for victory.exe; [paths] is managed by victory-launcher.\n{text}");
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
            render_scale_pct: 80,
            large_scenes: true,
            upscaler: Upscaler::FidelityFx,
            apply_game_settings: false,
            fps_overlay: false,
            dlss: true,
            dlss_mode: DlssMode::Performance,
            dlss_preset: DlssPreset::K,
            dlss_rr: true,
            dlss_rr_raw: true,
            dlss_rr_preset: DlssRrPreset::F,
            dlss_fg: DlssFrameGen::X4,
            dlss_fg_pacing: DlssFgPacing::Driver,
            hdr: HdrMode::Off,
            hdr_paper_white: 240,
            fps_limit: FpsLimit::Fps90,
            stats_level: Some(2),
            stats_corner: StatsCorner::Br,
            compile_banner: false,
            borderless: false,
            mnk_mode: MnkMode::On,
            mouse_sens: Some(1.35),
            mouse_invert_y: true,
            generic_hid_pads: false,
            prompt_glyphs: PromptGlyphs::PlayStation,
            stream_boost: true,
            population_pct: 70,
            series_s_lod: true,
            ai_tier: AiTier::Low,
            fault_dump: false,
            lock_pages_session: "0:3e7a1".into(),
            compile_threads: 7,
            extra_env: "VICTORY_X=1\n# note\nVICTORY_Y = two words\n".into(),
            auto_prepare: false,
            preset: Preset::Custom,
            custom_list: r"C:\lists\mine.txt.gz".into(),
            shader_mode: ShaderMode::Translate,
            mods_enabled: false,
            disabled_mods: vec!["kerosene.asi".into()],
            graphics: Graphics {
                grass_lod: 0.85,
                manual_mip_bias: -0.75,
                water_reflection_res: crate::graphics::WaterReflectionRes::R1024,
                map_msaa: true,
                ..Graphics::default()
            },
        };
        s.save(&path).unwrap();
        assert_eq!(Settings::load(&path).unwrap(), s);
        assert_eq!(s.display_size(), (3440, 1440));
        assert_eq!(s.graphics_preset(), GraphicsPreset::Custom);
        // The file reads as plain TOML: the switches are a `[graphics]` table.
        let text = std::fs::read_to_string(&path).unwrap();
        let t: toml::Table = text.parse().unwrap();
        assert_eq!(t["upscaler"].as_str(), Some("fidelity-fx"));
        assert_eq!(t["dlss_mode"].as_str(), Some("performance"));
        assert_eq!(t["dlss_preset"].as_str(), Some("k"));
        assert_eq!(t["dlss_rr"].as_bool(), Some(true));
        assert_eq!(t["dlss_rr_raw"].as_bool(), Some(true));
        assert_eq!(t["dlss_fg"].as_str(), Some("4x"));
        assert_eq!(t["dlss_fg_pacing"].as_str(), Some("driver"));
        assert_eq!(t["fps_limit"].as_str(), Some("fps90"));
        assert_eq!(t["graphics"]["grass_lod"].as_float(), Some(0.85));
        assert_eq!(
            t["graphics"]["water_reflection_res"].as_str(),
            Some("1024x512")
        );
    }

    /// A `victory-launcher.toml` written before the graphics settings (every
    /// key then written, none of the new ones) still loads, keeps what it
    /// says, and takes the new settings' defaults.
    #[test]
    fn an_old_settings_file_loads_with_the_new_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE);
        std::fs::write(
            &path,
            "# VIctory launcher settings (written by victory-launcher).\n\
             game_dir = 'D:\\Games\\Title'\n\
             cache_dir = ''\n\
             data_dir = 'D:\\victory-data\\data'\n\
             victory_exe = ''\n\
             console = 'series-s'\n\
             resolution = 'r1080'\n\
             custom_width = 1920\n\
             custom_height = 1080\n\
             fps = 'fps60'\n\
             present = 'immediate'\n\
             ray_tracing = false\n\
             fps_overlay = true\n\
             compile_threads = 0\n\
             extra_env = 'VICTORY_X=1'\n\
             preset = 'intro-canal'\n\
             custom_list = ''\n",
        )
        .unwrap();
        let s = Settings::load(&path).unwrap();
        // What the file says.
        assert_eq!(s.game_dir, r"D:\Games\Title");
        assert_eq!(s.console, Console::SeriesS);
        assert_eq!(s.resolution, Resolution::R1080);
        assert!(!s.ray_tracing);
        assert_eq!(s.extra_env, "VICTORY_X=1");
        // What it never had.
        assert_eq!(s.render_scale_pct, DEFAULT_RENDER_SCALE_PCT);
        assert_eq!(s.upscaler, Upscaler::Title);
        assert!(s.apply_game_settings);
        // The DLSS and presentation choices it never had: off, quality,
        // uncapped, and the engine's own default of reading generic pads.
        assert!(!s.dlss);
        assert_eq!(s.dlss_mode, DlssMode::Quality);
        assert_eq!(s.dlss_preset, DlssPreset::K);
        assert!(!s.dlss_rr);
        assert_eq!(s.dlss_fg, DlssFrameGen::Off);
        assert_eq!(s.dlss_fg_pacing, DlssFgPacing::Cpu);
        assert_eq!(s.present, PresentMode::Immediate);
        assert_eq!(s.fps_limit, FpsLimit::Uncapped);
        assert!(s.generic_hid_pads);
        // v0.4.0's switches: the streaming boost is an opt-in, the GPU fault
        // dump is on.
        assert!(!s.stream_boost && s.fault_dump);
        assert_eq!(s.lock_pages_session, "");
        // Shaders are prepared before Play unless turned off.
        assert!(s.auto_prepare);
        assert_eq!(s.graphics, Graphics::default());
        // 1080p with RT off matches no preset: shown as Custom, nothing lost.
        assert_eq!(s.graphics_preset(), GraphicsPreset::Custom);
        // The older "Intro & Canal" choice is the upgraded preset now, and
        // the shader mode it never had is Warm.
        assert_eq!(s.preset, Preset::PrologueEarlyOpenWorld);
        assert_eq!(s.shader_mode, ShaderMode::Warm);
        // Saving it keeps the choices and adds the new keys.
        s.save(&path).unwrap();
        assert_eq!(Settings::load(&path).unwrap(), s);
        let saved = std::fs::read_to_string(&path).unwrap();
        assert!(
            saved.contains("preset = \"prologue-early-openworld\""),
            "{saved}"
        );
    }

    #[test]
    fn every_preset_name_ever_written_loads() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE);
        for (name, preset) in [
            ("intro-canal", Preset::PrologueEarlyOpenWorld),
            ("prologue-early-openworld", Preset::PrologueEarlyOpenWorld),
            ("recorded", Preset::Recorded),
            ("custom", Preset::Custom),
        ] {
            std::fs::write(&path, format!("preset = \"{name}\"\n")).unwrap();
            assert_eq!(Settings::load(&path).unwrap().preset, preset, "{name}");
        }
        // Nothing said: the recommended one.
        std::fs::write(&path, "").unwrap();
        assert_eq!(
            Settings::load(&path).unwrap().preset,
            Preset::PrologueEarlyOpenWorld
        );
        std::fs::write(&path, "shader_mode = \"translate\"\n").unwrap();
        assert_eq!(
            Settings::load(&path).unwrap().shader_mode,
            ShaderMode::Translate
        );
        // "Precompile everything" is `full` in the file, and round-trips.
        std::fs::write(&path, "shader_mode = \"full\"\n").unwrap();
        let s = Settings::load(&path).unwrap();
        assert_eq!(s.shader_mode, ShaderMode::Full);
        assert_eq!(s.shader_mode.label(), "Precompile everything");
        s.save(&path).unwrap();
        assert!(
            std::fs::read_to_string(&path)
                .unwrap()
                .contains("shader_mode = \"full\"")
        );
        assert!(ShaderMode::ALL.contains(&ShaderMode::Full));
    }

    #[test]
    fn a_partial_graphics_table_keeps_the_rest_at_series_x() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE);
        std::fs::write(&path, "[graphics]\ngrass_lod = 0.5\n").unwrap();
        let s = Settings::load(&path).unwrap();
        assert_eq!(s.graphics.grass_lod, 0.5);
        assert_eq!(s.graphics.lod_scale, Graphics::default().lod_scale,);
        assert_eq!(s.graphics.vehicle_hd_count, 2);
        std::fs::write(&path, "upscaler = \"dlss\"\n").unwrap();
        assert!(Settings::load(&path).is_err());
        std::fs::write(&path, "render_scale_pct = 80\nlarge_scenes = true\n").unwrap();
        assert_eq!(Settings::load(&path).unwrap().render_scale_pct, 80);
    }

    /// An older launcher's Ultra preset saved 100% at 4K, and DLAA there ran
    /// at Quality's size: neither starts to cost video memory by itself.
    #[test]
    fn an_older_files_native_4k_loads_as_what_it_ran() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE);
        let load = |text: &str| {
            std::fs::write(&path, text).unwrap();
            Settings::load(&path).unwrap()
        };
        let old = "render_scale_pct = 100\ndlss_mode = \"dlaa\"\n";
        let s = load(old);
        assert_eq!((s.render_scale_pct, s.dlss_mode), (67, DlssMode::Quality));
        assert!(s.large_scenes);
        // It fits at 1440p, and a newer file means it.
        let s = load(&format!("resolution = \"r1440\"\n{old}"));
        assert_eq!((s.render_scale_pct, s.dlss_mode), (100, DlssMode::Dlaa));
        let s = load(&format!("large_scenes = true\n{old}"));
        assert_eq!((s.render_scale_pct, s.dlss_mode), (100, DlssMode::Dlaa));
    }

    #[test]
    fn the_new_choices_load_one_at_a_time() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE);
        std::fs::write(
            &path,
            "dlss = true\ndlss_mode = \"ultra-performance\"\nfps_limit = \"fps48\"\ngeneric_hid_pads = false\n",
        )
        .unwrap();
        let s = Settings::load(&path).unwrap();
        assert!(s.dlss && !s.generic_hid_pads);
        assert_eq!(s.dlss_mode, DlssMode::UltraPerformance);
        assert_eq!(s.fps_limit.fps(), Some(48));
        // What the file leaves out keeps its default, the pads included.
        assert_eq!(s.present, PresentMode::Immediate);
        assert_eq!(s.dlss_preset, DlssPreset::K);
        std::fs::write(&path, "present = \"mailbox\"\n").unwrap();
        let s = Settings::load(&path).unwrap();
        assert!(s.generic_hid_pads && !s.dlss);
        assert_eq!(s.present, PresentMode::Mailbox);
        assert_eq!(s.fps_limit, FpsLimit::Uncapped);
        assert_eq!(FpsLimit::Uncapped.label(), "Uncapped");
        assert_eq!(FpsLimit::Fps120.label(), "120 FPS");
    }

    /// Files written while VSync was a switch of its own: on, it won over
    /// the present mode; off, the present mode stood.
    #[test]
    fn the_old_vsync_switch_becomes_the_present_mode() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE);
        for (text, want) in [
            ("vsync = true\n", PresentMode::Fifo),
            ("present = \"immediate\"\nvsync = true\n", PresentMode::Fifo),
            ("present = \"mailbox\"\nvsync = true\n", PresentMode::Fifo),
            ("present = \"fifo\"\nvsync = true\n", PresentMode::Fifo),
            (
                "present = \"immediate\"\nvsync = false\n",
                PresentMode::Immediate,
            ),
            (
                "present = \"mailbox\"\nvsync = false\n",
                PresentMode::Mailbox,
            ),
            ("present = \"fifo\"\nvsync = false\n", PresentMode::Fifo),
            ("vsync = false\n", PresentMode::Immediate),
            ("", PresentMode::Immediate),
        ] {
            std::fs::write(&path, text).unwrap();
            let s = Settings::load(&path).unwrap();
            assert_eq!(s.present, want, "{text:?}");
            // Saved, the old key is gone and the choice stays.
            s.save(&path).unwrap();
            let saved: toml::Table = std::fs::read_to_string(&path).unwrap().parse().unwrap();
            assert!(!saved.contains_key("vsync"), "{text:?}");
            assert_eq!(Settings::load(&path).unwrap(), s, "{text:?}");
        }
        // A later change of the mode is not undone by the old key.
        std::fs::write(&path, "vsync = true\n").unwrap();
        let mut s = Settings::load(&path).unwrap();
        s.present = PresentMode::Immediate;
        s.save(&path).unwrap();
        assert_eq!(
            Settings::load(&path).unwrap().present,
            PresentMode::Immediate
        );
    }

    #[test]
    fn the_summary_names_the_sizes() {
        let mut s = Settings::default();
        assert_eq!(
            s.graphics_summary(),
            "3840 x 2160 output, rendered at 2560 x 1440  ·  Xbox Series X  ·  ray tracing on"
        );
        GraphicsPreset::Lowest.apply(&mut s);
        assert_eq!(
            s.graphics_summary(),
            "1280 x 720 output, rendered at 853 x 480  ·  Xbox Series S  ·  ray tracing off"
        );
    }

    #[test]
    fn render_scale_and_output_mode() {
        let s = Settings::default();
        assert_eq!(s.render_scale(), 2.0 / 3.0);
        assert_eq!(s.internal_size(), (2560, 1440));
        assert_eq!(s.output_mode(), Some((3840, 2160)));
        let s = Settings {
            render_scale_pct: 50,
            resolution: Resolution::R1080,
            ..Settings::default()
        };
        assert_eq!(s.render_scale(), 0.5);
        assert_eq!(s.internal_size(), (960, 540));
        // Out of range: kept in it.
        let s = Settings {
            render_scale_pct: 300,
            resolution: Resolution::R1440,
            ..Settings::default()
        };
        assert_eq!(s.render_scale(), 1.0);
        // A custom size the title has no mode for.
        let s = Settings {
            resolution: Resolution::Custom,
            custom_width: 3440,
            custom_height: 1440,
            ..Settings::default()
        };
        assert_eq!(s.output_mode(), None);
        // ... is `VICTORY_OUTPUT`'s all the same (the loader's ultrawide).
        assert_eq!(s.output_size(), (3440, 1440));
        let s = Settings {
            resolution: Resolution::Custom,
            custom_width: 1664,
            custom_height: 936,
            ..Settings::default()
        };
        assert_eq!(s.output_mode(), Some((1664, 936)));
        assert_eq!(s.output_size(), (1664, 936));
    }

    /// Whatever the display size, `VICTORY_OUTPUT` gets one the loader takes.
    #[test]
    fn every_display_size_has_an_output() {
        let output = |w, h| {
            Settings {
                resolution: Resolution::Custom,
                custom_width: w,
                custom_height: h,
                ..Settings::default()
            }
            .output_size()
        };
        assert_eq!(output(1600, 900), (1600, 900));
        assert_eq!(output(3441, 1441), (3440, 1440));
        // Not taken: the largest of the title's own that fits, or 720p.
        assert_eq!(output(1080, 1920), (1280, 720));
        assert_eq!(output(1440, 2560), (1280, 720));
        assert_eq!(output(2160, 3840), (1920, 1080));
        assert_eq!(output(640, 360), (1280, 720));
        for w in (640..=7680).step_by(130) {
            for h in (360..=4320).step_by(77) {
                let (ow, oh) = output(w, h);
                assert!(is_output(ow, oh), "{w}x{h}: {ow}x{oh}");
            }
        }
        for r in Resolution::ALL {
            let s = Settings {
                resolution: r,
                ..Settings::default()
            };
            let (w, h) = s.output_size();
            assert!(is_output(w, h), "{r:?}");
        }
    }

    /// The slider goes to 100% where `victory` grows the title's memory, and
    /// elsewhere no position gives a scene there is no memory for; with DLSS
    /// it does nothing and is left alone.
    #[test]
    fn the_render_scale_stops_where_the_titles_memory_does() {
        for (r, max) in [
            (Resolution::R1080, 100),
            (Resolution::R1440, 100),
            (Resolution::R2160, 67),
            (Resolution::W2560x1080, 100),
            (Resolution::W3440x1440, 74),
            (Resolution::W3840x1600, 67),
            (Resolution::W5120x1440, 50),
        ] {
            let mut s = Settings {
                resolution: r,
                render_scale_pct: 100,
                ..Settings::default()
            };
            assert_eq!(s.stock_scale_pct_max(), max, "{r:?}");
            assert_eq!(s.render_scale_pct_max(), 100, "{r:?}");
            assert_eq!(s.internal_size(), s.output_size(), "{r:?}");
            s.extra_env = "VICTORY_LARGE_RENDER_POOLS=0".into();
            assert_eq!(s.render_scale_pct_max(), max, "{r:?}");
            assert_eq!(s.render_scale_pct(), max, "{r:?}");
            let (w, h) = s.internal_size();
            assert!(w <= SCENE_MAX.0 && h <= SCENE_MAX.1, "{r:?}: {w}x{h}");
            s.dlss = true;
            assert_eq!(s.render_scale_pct_max(), 100);
        }
        // Above 4K the title's memory is not grown for the scene.
        let s = Settings {
            resolution: Resolution::Custom,
            custom_width: 5120,
            custom_height: 2160,
            ..Settings::default()
        };
        assert_eq!(s.render_scale_pct_max(), 50);
    }

    #[test]
    fn outputs_follow_the_loaders_rules() {
        for (w, h) in [
            (3440, 1440),
            (5120, 1440),
            (2560, 1080),
            (3840, 1600),
            (5120, 2160),
            (2560, 1600),
            (1600, 900),
            (2194, 1234),
        ] {
            assert!(is_output(w, h), "{w}x{h}");
        }
        for (w, h) in [
            (3441, 1440),
            (3440, 1441),
            (1200, 720),
            (3440, 600),
            (9000, 1440),
            (3440, 0),
        ] {
            assert!(!is_output(w, h), "{w}x{h}");
        }
        assert!(OUTPUT_MODES.iter().all(|&(w, h)| is_output(w, h)));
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
    fn f1_menu_keys_and_legacy_aliases_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE);
        // Legacy broken values written by older F1 menu builds must still load
        // cleanly without resetting the rest of the user's config.
        std::fs::write(
            &path,
            "game_dir = 'D:\\Games\\GTA6'\n\
             dlss = true\n\
             dlss_mode = \"ultraperformance\"\n\
             dlss_fg = \"x3\"\n\
             dlss_preset = \"e\"\n\
             dlss_rr = true\n\
             dlss_rr_preset = \"f\"\n\
             fps_limit = \"fps144\"\n\
             stats_corner = \"tr\"\n\
             stats_level = 1\n\
             fps_overlay = true\n\
             compile_banner = false\n\
             borderless = false\n\
             hdr_paper_white = 280\n\
             mnk_mode = \"off\"\n\
             mouse_sens = 1.45\n\
             mouse_invert_y = true\n",
        )
        .unwrap();
        let s = Settings::load(&path).unwrap();
        assert_eq!(s.game_dir, r"D:\Games\GTA6");
        assert!(s.dlss);
        assert_eq!(s.dlss_mode, DlssMode::UltraPerformance);
        assert_eq!(s.dlss_fg, DlssFrameGen::X3);
        assert_eq!(s.dlss_preset, DlssPreset::E);
        assert_eq!(s.dlss_rr_preset, DlssRrPreset::F);
        assert_eq!(s.fps_limit, FpsLimit::Fps144);
        assert_eq!(s.fps_limit.fps(), Some(144));
        assert_eq!(s.stats_corner, StatsCorner::Tr);
        assert_eq!(s.stats_level, Some(1));
        assert_eq!(s.effective_stats_level(), 1);
        assert!(!s.compile_banner);
        assert!(!s.borderless);
        assert_eq!(s.hdr_paper_white, 280);
        assert_eq!(s.mnk_mode, MnkMode::Off);
        assert_eq!(s.mouse_sens, Some(1.45));
        assert!(s.mouse_invert_y);

        // Saving migrates legacy aliases to canonical schema.
        s.save(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("dlss_mode = \"ultra-performance\""));
        assert!(text.contains("dlss_fg = \"3x\""));
        assert!(text.contains("dlss_preset = \"e\""));
        assert!(text.contains("fps_limit = \"fps144\""));
        assert_eq!(Settings::load(&path).unwrap(), s);

        // Also test x2/x4 aliases and Preset F.
        for (raw_fg, want_fg) in [
            ("x2", DlssFrameGen::X2),
            ("2x", DlssFrameGen::X2),
            ("x4", DlssFrameGen::X4),
            ("4x", DlssFrameGen::X4),
        ] {
            std::fs::write(
                &path,
                format!("dlss_fg = \"{raw_fg}\"\ndlss_preset = \"f\"\n"),
            )
            .unwrap();
            let s = Settings::load(&path).unwrap();
            assert_eq!(s.dlss_fg, want_fg);
            assert_eq!(s.dlss_preset, DlssPreset::F);
        }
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

    #[test]
    fn mods_settings_default_and_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(FILE);

        // Older config files without mods keys deserialize cleanly with defaults.
        std::fs::write(&path, "game_dir = 'D:\\Games\\Title'\n").unwrap();
        let loaded = Settings::load(&path).unwrap();
        assert!(loaded.mods_enabled);
        assert!(loaded.disabled_mods.is_empty());

        // Toggle helpers keep disabled_mods lowercase, sorted, and deduplicated.
        let mut s = loaded;
        s.toggle_mod_enabled("Kerosene.asi");
        s.toggle_mod_enabled("Native_Input.DLL");
        assert_eq!(s.disabled_mods, vec!["kerosene.asi", "native_input.dll"]);
        assert!(s.is_mod_disabled("NATIVE_INPUT.dll"));
        s.toggle_mod_enabled("kerosene.asi");
        assert_eq!(s.disabled_mods, vec!["native_input.dll"]);

        s.mods_enabled = false;
        s.save(&path).unwrap();
        let reloaded = Settings::load(&path).unwrap();
        assert!(!reloaded.mods_enabled);
        assert_eq!(reloaded.disabled_mods, vec!["native_input.dll"]);
    }
}
