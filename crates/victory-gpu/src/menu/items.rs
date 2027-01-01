//! Settings catalog for the in-game menu: four tabs
//! (`UPSCALING`, `DISPLAY`, `GRAPHICS`, `INPUT`), live runtime getters/setters,
//! optional live RAGE9 memory hooks, and launcher / `settings.xml` persistence.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering::Relaxed};

use victory_vk::backend::Mode;

use super::persist;

/// The four top-level tabs shown as slanted parallelograms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tab {
    Upscaling,
    Display,
    Graphics,
    Input,
}

impl Tab {
    pub(crate) const ALL: [Tab; 4] = [Tab::Upscaling, Tab::Display, Tab::Graphics, Tab::Input];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Tab::Upscaling => "UPSCALING",
            Tab::Display => "DISPLAY",
            Tab::Graphics => "GRAPHICS",
            Tab::Input => "INPUT",
        }
    }

    pub(crate) fn index(self) -> usize {
        match self {
            Tab::Upscaling => 0,
            Tab::Display => 1,
            Tab::Graphics => 2,
            Tab::Input => 3,
        }
    }

    pub(crate) fn from_index(i: usize) -> Tab {
        Self::ALL[i % Self::ALL.len()]
    }
}

/// How an item behaves when adjusted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Availability {
    /// Applies immediately on the next frame/flip.
    Live,
    /// Saved to `victory-launcher.toml` / `settings.xml`; applies on next launch.
    Restart,
    /// Cannot change live right now (e.g. FG in HDR10, or DLSS off at launch).
    Unavailable,
}

/// Visual widget style on the right half of a row.
#[derive(Clone, Debug)]
pub(crate) enum ControlView {
    /// `< value >` discrete stepper.
    Stepper { text: String },
    /// Continuous bar + value readout (`0.0..=1.0`).
    Slider { text: String, fraction: f32 },
    /// Read-only informational label.
    Info { text: String },
}

/// Snapshot of one row for rendering and hit-testing.
#[derive(Clone, Debug)]
pub(crate) struct RowView {
    pub(crate) id: ItemId,
    pub(crate) label: &'static str,
    pub(crate) description: &'static str,
    pub(crate) availability: Availability,
    pub(crate) control: ControlView,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ItemId {
    // Upscaling
    DlssSr,
    DlssSrPreset,
    DlssRr,
    DlssRrPreset,
    DlssFg,
    DlssScale,
    // Display
    FpsLimit,
    PresentMode,
    DisplayMode,
    HdrPaperWhite,
    StatsLevel,
    StatsCorner,
    CompileBanner,
    OutputRes,
    // Graphics
    MotionBlurScale,
    SharpenEnabled,
    SharpenIntensity,
    LodScale,
    TexLodGlobal,
    VehicleLodBias,
    SmallCull,
    MaxTexUpgrades,
    MotionBlur,
    GrassLod,
    ManualMipBias,
    Anisotropic,
    RtDynamicShadows,
    RtLodLightShadows,
    LongShadows,
    WaterSsr,
    WaterRes,
    TreeTessellation,
    UnclampedVolumetrics,
    SsroSamples,
    DamageModels,
    // Input
    MouseLook,
    MouseSens,
    MouseInvertY,
    ControlsHint,
}

/// Live-overrideable mouse-look parameters read by `victory-hle::modules::gameinput::mouse`.
static MNK_LIVE_MODE: AtomicU8 = AtomicU8::new(0xFF); // 0=Off, 1=Auto, 2=On, 0xFF=env
static MOUSE_SENS_BITS: AtomicU32 = AtomicU32::new(u32::MAX);
static DEFAULT_MOUSE_SENS_BITS: AtomicU32 = AtomicU32::new(u32::MAX);
static MOUSE_INVERT_Y: AtomicU8 = AtomicU8::new(0xFF); // 0=Off, 1=On, 0xFF=env

/// `0` = Off, `1` = Auto, `2` = On.
pub fn live_mnk_mode() -> Option<u8> {
    match MNK_LIVE_MODE.load(Relaxed) {
        0 => Some(0),
        1 => Some(1),
        2 => Some(2),
        _ => None,
    }
}

pub fn set_live_mnk_mode(mode: u8) {
    MNK_LIVE_MODE.store(mode.min(2), Relaxed);
}

pub fn live_mouse_sens() -> Option<f32> {
    let bits = MOUSE_SENS_BITS.load(Relaxed);
    (bits != u32::MAX).then(|| f32::from_bits(bits))
}

pub fn set_live_mouse_sens(sens: f32) {
    if sens.is_finite() {
        MOUSE_SENS_BITS.store(sens.clamp(0.1, 5.0).to_bits(), Relaxed);
    }
}

/// Seeds the default mouse sensitivity (e.g. from `bindings.ini`) shown in
/// the F1 menu when `VICTORY_MOUSE_SENS` is unset.
pub fn set_default_mouse_sens(sens: f32) {
    if sens.is_finite() {
        DEFAULT_MOUSE_SENS_BITS.store(sens.clamp(0.05, 20.0).to_bits(), Relaxed);
    }
}

fn default_mouse_sens() -> Option<f32> {
    let bits = DEFAULT_MOUSE_SENS_BITS.load(Relaxed);
    (bits != u32::MAX).then(|| f32::from_bits(bits))
}

pub fn live_mouse_invert_y() -> Option<bool> {
    match MOUSE_INVERT_Y.load(Relaxed) {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

pub fn set_live_mouse_invert_y(inv: bool) {
    MOUSE_INVERT_Y.store(u8::from(inv), Relaxed);
}

/// Optional live RAGE9 settings hook table registered by `victory-loader` /
/// `victory-hle` when the loaded title build matches its BLAKE3 anchor.
#[derive(Clone, Copy)]
pub struct RageLiveHooks {
    pub read_bool: fn(RageField) -> Option<bool>,
    pub write_bool: fn(RageField, bool) -> bool,
    pub read_f32: fn(RageField) -> Option<f32>,
    pub write_f32: fn(RageField, f32) -> bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RageField {
    SharpenEnabled,
    MotionBlurScale,
    SharpenIntensity,
    LodScale,
    TexLodGlobal,
    VehicleLodBias,
    SmallCull,
    MaxTexUpgrades,
}

static RAGE_HOOKS: std::sync::OnceLock<RageLiveHooks> = std::sync::OnceLock::new();

/// Registers verified live RAGE9 settings hooks for the current title image.
pub fn register_rage_hooks(hooks: RageLiveHooks) {
    let _ = RAGE_HOOKS.set(hooks);
}

fn rage_bool_live(field: RageField) -> Option<bool> {
    (RAGE_HOOKS.get()?.read_bool)(field)
}

fn rage_f32_live(field: RageField) -> Option<f32> {
    (RAGE_HOOKS.get()?.read_f32)(field)
}

fn rage_write_bool(field: RageField, val: bool) -> bool {
    RAGE_HOOKS.get().is_some_and(|h| (h.write_bool)(field, val))
}

fn rage_write_f32(field: RageField, val: f32) -> bool {
    RAGE_HOOKS.get().is_some_and(|h| (h.write_f32)(field, val))
}

/// Cached values for restart-only / persisted settings so the menu reflects
/// edits immediately without re-reading disk every frame.
pub(crate) struct CachedSettings {
    pub(crate) dlss_desired: bool,
    pub(crate) dlss_sr_preset_idx: usize,
    pub(crate) dlss_scale_idx: usize,
    pub(crate) output_res_idx: usize,
    pub(crate) output_res_custom: Option<(u32, u32)>,
    pub(crate) motion_blur: bool,
    pub(crate) motion_blur_scale: f32,
    pub(crate) sharpen_enabled: bool,
    pub(crate) sharpen_intensity: f32,
    pub(crate) lod_scale: f32,
    pub(crate) tex_lod_global: f32,
    pub(crate) grass_lod: f32,
    pub(crate) vehicle_lod_bias: f32,
    pub(crate) small_cull: f32,
    pub(crate) max_tex_upgrades: u32,
    pub(crate) af_idx: usize,
    pub(crate) rt_dynamic_shadows: bool,
    pub(crate) rt_lod_light_shadows: bool,
    pub(crate) long_shadows: bool,
    pub(crate) water_ssr: bool,
    pub(crate) water_res_idx: usize,
    pub(crate) tree_tessellation: bool,
    pub(crate) unclamped_volumetrics: bool,
    pub(crate) ssro_samples: u32,
    pub(crate) damage_models: bool,
    pub(crate) manual_mip_bias: f32,
    pub(crate) borderless: bool,
    pub(crate) mnk_mode: u8,
    pub(crate) mouse_sens: f32,
    pub(crate) mouse_invert_y: bool,
}

const DLSS_SCALES: [(&str, &str); 5] = [
    ("dlaa", "DLAA (100%)"),
    ("quality", "Quality (67%)"),
    ("balanced", "Balanced (58%)"),
    ("performance", "Performance (50%)"),
    ("ultra-performance", "Ultra Perf (33%)"),
];

const SSRO_SAMPLES_LIST: [u32; 3] = [0, 2, 4];

const SR_PRESETS: [(u32, &str, &str); 8] = [
    (0, "default", "Default"),
    (crate::streamline::plan::AUTO, "auto", "Auto (Latest)"),
    (5, "e", "Preset E (CNN)"),
    (6, "f", "Preset F"),
    (10, "j", "Preset J (Transformer)"),
    (11, "k", "Preset K (Transformer)"),
    (12, "l", "Preset L"),
    (13, "m", "Preset M"),
];

const RR_PRESETS: [(u32, &str, &str); 4] = [
    (
        crate::streamline::abi::rr_preset::DEFAULT,
        "default",
        "Default",
    ),
    (crate::streamline::abi::rr_preset::D, "d", "Preset D"),
    (crate::streamline::abi::rr_preset::E, "e", "Preset E"),
    (crate::streamline::abi::rr_preset::F, "f", "Preset F"),
];

/// The present mode's label and what it does (the launcher's words).
fn present_mode_words(mode: Mode) -> (&'static str, &'static str) {
    match mode {
        Mode::Fifo => ("VSync (FIFO)", "Shows every frame in order. No tearing."),
        Mode::Mailbox => (
            "Mailbox",
            "Shows the newest frame and drops older ones. No tearing.",
        ),
        Mode::Immediate => ("Immediate", "Shows each frame at once. Can tear."),
    }
}

const FPS_CAPS: [(u32, &str, &str); 8] = [
    (0, "uncapped", "Uncapped"),
    (30, "fps30", "30 FPS"),
    (40, "fps40", "40 FPS"),
    (48, "fps48", "48 FPS"),
    (60, "fps60", "60 FPS"),
    (90, "fps90", "90 FPS"),
    (120, "fps120", "120 FPS"),
    (144, "fps144", "144 FPS"),
];

const OUTPUT_RES: [(&str, &str, u32, u32); 4] = [
    ("r720", "1280 x 720", 1280, 720),
    ("r1080", "1920 x 1080", 1920, 1080),
    ("r1440", "2560 x 1440", 2560, 1440),
    ("r2160", "3840 x 2160 (4K)", 3840, 2160),
];

const AF_LEVELS: [(&str, u32, &str); 5] = [
    ("off", 0, "Off"),
    ("2x", 2, "2x"),
    ("4x", 4, "4x"),
    ("8x", 8, "8x"),
    ("16x", 16, "16x"),
];

const WATER_RES: [(&str, u32, u32, &str); 3] = [
    ("256x128", 256, 128, "256 x 128"),
    ("512x256", 512, 256, "512 x 256"),
    ("1024x512", 1024, 512, "1024 x 512"),
];

const STATS_LEVELS: [&str; 4] = ["Off", "Pill", "Card", "Full"];
const MNK_LABELS: [&str; 3] = ["Off (Pad Only)", "Auto", "On"];

/// Matches `VICTORY_DLSS_MODE` or `victory-launcher.toml`'s `dlss_mode`
/// (tolerating both `"ultra-performance"` and legacy `"ultraperformance"`).
pub(crate) fn parse_dlss_scale_idx(name: &str) -> usize {
    let norm: String = name
        .trim()
        .to_ascii_lowercase()
        .chars()
        .filter(|c| *c != '-' && *c != '_')
        .collect();
    DLSS_SCALES
        .iter()
        .position(|(k, _)| {
            let kn: String = k.chars().filter(|c| *c != '-' && *c != '_').collect();
            kn == norm
        })
        .unwrap_or(1)
}

/// Parses `VICTORY_OUTPUT` (`WxH`) or `victory-launcher.toml`'s `resolution`
/// into an index in [`OUTPUT_RES`] and an optional ultrawide/custom `(w, h)`.
pub(crate) fn parse_output_res(env_out: &str, toml_res: &str) -> (usize, Option<(u32, u32)>) {
    let trimmed = env_out.trim();
    if let Some((ws, hs)) = trimmed.split_once(['x', 'X'])
        && let (Ok(w), Ok(h)) = (ws.trim().parse::<u32>(), hs.trim().parse::<u32>())
        && w > 0
        && h > 0
    {
        if let Some(idx) = OUTPUT_RES
            .iter()
            .position(|(_, _, ow, oh)| *ow == w && *oh == h)
        {
            return (idx, None);
        }
        return (3, Some((w, h)));
    }
    if let Some(idx) = OUTPUT_RES
        .iter()
        .position(|(k, _, _, _)| k.eq_ignore_ascii_case(toml_res.trim()))
    {
        return (idx, None);
    }
    match toml_res.trim().to_ascii_lowercase().as_str() {
        "w2560x1080" => (3, Some((2560, 1080))),
        "w3440x1440" => (3, Some((3440, 1440))),
        "w3840x1600" => (3, Some((3840, 1600))),
        "w5120x1440" => (3, Some((5120, 1440))),
        // Series X default is 4K (index 3).
        _ => (3, None),
    }
}

pub(crate) fn parse_sr_preset_idx(name: &str) -> Option<usize> {
    let n = name.trim();
    SR_PRESETS
        .iter()
        .position(|(_, k, _)| k.eq_ignore_ascii_case(n))
}

impl CachedSettings {
    pub(crate) fn load() -> Self {
        let toml = persist::launcher_toml_path()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .unwrap_or_default();
        let read_xml_bool = |sec: &str, tag: &str, def: bool| {
            persist::read_settings_xml_value(sec, tag)
                .map(|v| v.eq_ignore_ascii_case("true"))
                .unwrap_or(def)
        };
        let read_xml_f32 = |sec: &str, tag: &str, def: f32| {
            persist::read_settings_xml_value(sec, tag)
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite())
                .unwrap_or(def)
        };
        let read_xml_u32 = |sec: &str, tag: &str, def: u32| {
            persist::read_settings_xml_value(sec, tag)
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(def)
        };

        let dlss_desired = persist::read_toml_raw(&toml, None, "dlss")
            .is_some_and(|v| v.eq_ignore_ascii_case("true"));
        let dlss_sr_preset_idx = std::env::var("VICTORY_DLSS_PRESET")
            .ok()
            .and_then(|v| parse_sr_preset_idx(&v))
            .or_else(|| {
                persist::read_toml_string(&toml, None, "dlss_preset")
                    .and_then(|v| parse_sr_preset_idx(&v))
            })
            .unwrap_or(5); // Preset K

        let env_mode = std::env::var("VICTORY_DLSS_MODE").ok();
        let dlss_mode_str = env_mode
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| persist::read_toml_string(&toml, None, "dlss_mode"))
            .unwrap_or_else(|| "quality".into());
        let dlss_scale_idx = parse_dlss_scale_idx(&dlss_mode_str);

        let env_out = std::env::var("VICTORY_OUTPUT").ok().unwrap_or_default();
        let toml_res = persist::read_toml_string(&toml, None, "resolution").unwrap_or_default();
        let (output_res_idx, output_res_custom) = parse_output_res(&env_out, &toml_res);

        let af_val = std::env::var("VICTORY_VK_FORCE_AF")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or_else(|| read_xml_u32("graphics", "anisotropicFiltering", 16));
        let af_idx = AF_LEVELS
            .iter()
            .position(|(_, lvl, _)| *lvl == af_val)
            .unwrap_or(4);

        let wx = read_xml_u32("advancedGraphics", "waterReflectionResX", 512);
        let water_res_idx = WATER_RES
            .iter()
            .position(|(_, x, _, _)| *x == wx)
            .unwrap_or(1);

        let env_windowed = std::env::var("VICTORY_DISPLAY")
            .is_ok_and(|v| v.trim().eq_ignore_ascii_case("windowed"))
            || ["VICTORY_BORDERLESS", "VICTORY_VK_BORDERLESS"]
                .iter()
                .any(|k| std::env::var_os(k).is_some_and(|v| v == "0"));
        #[cfg(windows)]
        let borderless = crate::vklist::flip::flip_hwnd()
            .map(crate::window_mode::is_borderless)
            .unwrap_or(!env_windowed);
        #[cfg(not(windows))]
        let borderless = !env_windowed;

        let mnk_mode = match std::env::var("VICTORY_MNK")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("0" | "off" | "pad") => 0,
            Some("1" | "on" | "mnk") => 2,
            _ => 1,
        };
        let mouse_sens = std::env::var("VICTORY_MOUSE_SENS")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .or_else(default_mouse_sens)
            .unwrap_or(1.0)
            .clamp(0.2, 3.0);
        let mouse_invert_y = std::env::var_os("VICTORY_MOUSE_INVERT_Y").is_some_and(|v| v == "1");

        CachedSettings {
            dlss_desired,
            dlss_sr_preset_idx,
            dlss_scale_idx,
            output_res_idx,
            output_res_custom,
            motion_blur: read_xml_bool("advancedGraphics", "motionBlur", true),
            motion_blur_scale: read_xml_f32("advancedGraphics", "motionBlurScale", 1.0)
                .clamp(0.0, 2.0),
            sharpen_enabled: read_xml_bool("advancedGraphics", "sharpenEnabled", true),
            sharpen_intensity: read_xml_f32("advancedGraphics", "sharpenIntensity", 1.0)
                .clamp(0.0, 2.0),
            lod_scale: read_xml_f32("advancedGraphics", "lodScale", 1.0).clamp(0.15, 1.5),
            tex_lod_global: read_xml_f32("advancedGraphics", "texLodScale_Global", 1.0)
                .clamp(0.25, 2.0),
            grass_lod: read_xml_f32("advancedGraphics", "grassLod", 1.0).clamp(0.25, 2.0),
            vehicle_lod_bias: read_xml_f32("advancedGraphics", "vehicleLodBias", 0.0)
                .clamp(-1.0, 1.0),
            small_cull: read_xml_f32("advancedGraphics", "smallCullThreshold", 1.0).clamp(0.5, 4.5),
            max_tex_upgrades: read_xml_u32("advancedGraphics", "maxTexUpgradesPerFrame", 5)
                .clamp(1, 20),
            af_idx,
            rt_dynamic_shadows: read_xml_bool("advancedGraphics", "rtDynamicShadows", true),
            rt_lod_light_shadows: read_xml_bool("advancedGraphics", "rtLODLightShadows", false),
            long_shadows: read_xml_bool("advancedGraphics", "shadowLongShadows", false),
            water_ssr: read_xml_bool("advancedGraphics", "waterReflectionSSR", true),
            water_res_idx,
            tree_tessellation: read_xml_bool("advancedGraphics", "treeTessellationEnabled", false),
            unclamped_volumetrics: read_xml_bool(
                "advancedGraphics",
                "volumetricsRaymarchResolutionUnclamped",
                false,
            ),
            ssro_samples: read_xml_u32("advancedGraphics", "ssroSampleCount", 2).min(4),
            damage_models: read_xml_bool("advancedGraphics", "damageModelsEnabled", true),
            manual_mip_bias: read_xml_f32("advancedGraphics", "manualMipBias", 0.0)
                .clamp(-2.0, 2.0),
            borderless,
            mnk_mode,
            mouse_sens,
            mouse_invert_y,
        }
    }
}

/// Builds the live row list for `tab`.
pub(crate) fn rows_for(tab: Tab, cached: &CachedSettings) -> Vec<RowView> {
    let hdr10 = crate::backend::vk_if_made().is_some_and(|b| b.is_hdr10());
    match tab {
        Tab::Upscaling => {
            let sr_ready = crate::streamline::sr_ready();
            let sr_on = crate::streamline::sr_live_enabled();
            let sr_preset_label = if sr_ready {
                let sr_preset = crate::streamline::sr_preset_live();
                SR_PRESETS
                    .iter()
                    .find(|(p, _, _)| *p == sr_preset)
                    .map_or("Default", |(_, _, l)| *l)
            } else {
                SR_PRESETS[cached.dlss_sr_preset_idx].2
            };

            let rr_ready = crate::streamline::rr_ready();
            let rr_on = crate::streamline::Asked::rr_now();
            let rr_preset = crate::streamline::rr_preset_live();
            let rr_preset_label = RR_PRESETS
                .iter()
                .find(|(p, _, _)| *p == rr_preset)
                .map_or("Default", |(_, _, l)| *l);

            let (fg_avail, fg_text) = {
                if !crate::streamline::fg::ready() {
                    (
                        Availability::Unavailable,
                        if sr_ready {
                            "Unavailable".to_owned()
                        } else {
                            "Needs DLSS at launch".to_owned()
                        },
                    )
                } else {
                    let m = crate::streamline::fg::current_multiplier();
                    let t = match m {
                        0 => "Off (1x)",
                        2 => "2x",
                        3 => "3x",
                        4 => "4x",
                        _ => "Off (1x)",
                    };
                    (Availability::Live, t.to_owned())
                }
            };

            vec![
                RowView {
                    id: ItemId::DlssSr,
                    label: "DLSS Super Resolution",
                    description: if sr_ready {
                        "Toggle NVIDIA DLSS Super Resolution live against the fallback upscaler."
                    } else {
                        "DLSS was off at launch. Enable here and restart to initialize Streamline."
                    },
                    availability: if sr_ready {
                        Availability::Live
                    } else {
                        Availability::Restart
                    },
                    control: ControlView::Stepper {
                        text: if sr_ready {
                            if sr_on { "On" } else { "Off" }.into()
                        } else if cached.dlss_desired {
                            "On (Restart)".into()
                        } else {
                            "Off (Restart)".into()
                        },
                    },
                },
                RowView {
                    id: ItemId::DlssSrPreset,
                    label: "DLSS Model Preset",
                    description: "Switch DLSS SR neural model preset live (K/J use Transformer; E uses CNN).",
                    availability: if sr_ready {
                        Availability::Live
                    } else {
                        Availability::Restart
                    },
                    control: ControlView::Stepper {
                        text: sr_preset_label.into(),
                    },
                },
                RowView {
                    id: ItemId::DlssRr,
                    label: "DLSS Ray Reconstruction",
                    description: if rr_ready && rr_on && crate::streamline::rr_refused() {
                        "Super Resolution runs instead: Ray Reconstruction could not start, usually for lack of video memory. Turn it off and on to retry."
                    } else if rr_ready {
                        "AI-denoised ray-traced reflections and GI. Toggles live between RR and SR."
                    } else {
                        "Requires DLSS enabled at launch and signed sl.dlss_d.dll + nvngx_dlssd.dll."
                    },
                    availability: if rr_ready {
                        Availability::Live
                    } else {
                        Availability::Unavailable
                    },
                    control: ControlView::Stepper {
                        text: if rr_ready {
                            match (rr_on, crate::streamline::rr_refused()) {
                                (true, true) => "Not started",
                                (true, false) => "On",
                                (false, _) => "Off",
                            }
                            .into()
                        } else {
                            "Unavailable".into()
                        },
                    },
                },
                RowView {
                    id: ItemId::DlssRrPreset,
                    label: "Ray Reconstruction Preset",
                    description: "Select the DLSS Ray Reconstruction model variant live.",
                    availability: if rr_ready {
                        Availability::Live
                    } else {
                        Availability::Unavailable
                    },
                    control: ControlView::Stepper {
                        text: rr_preset_label.into(),
                    },
                },
                RowView {
                    id: ItemId::DlssFg,
                    label: "DLSS Frame Generation",
                    description: "Insert 1-3 AI-generated frames between title frames live (2x/3x/4x on RTX 50; SDR and HDR10).",
                    availability: fg_avail,
                    control: ControlView::Stepper { text: fg_text },
                },
                RowView {
                    id: ItemId::DlssScale,
                    label: "DLSS Render Scale",
                    description: "Internal scene resolution scale. Saved to launcher; takes effect on next launch.",
                    availability: Availability::Restart,
                    control: ControlView::Stepper {
                        text: DLSS_SCALES[cached.dlss_scale_idx].1.into(),
                    },
                },
            ]
        }
        Tab::Display => {
            let cur_fps = crate::vklist::flip::current_fps_limit();
            let fps_label = FPS_CAPS
                .iter()
                .find(|(f, _, _)| *f == cur_fps)
                .map(|(_, _, l)| (*l).to_owned())
                .unwrap_or_else(|| format!("{cur_fps} FPS"));
            let mode =
                crate::backend::vk_if_made().map_or_else(Mode::from_env, |b| b.present_mode());
            let paper = victory_vk::hdr::paper_white();
            let paper_frac = ((paper - 80.0) / (500.0 - 80.0)).clamp(0.0, 1.0);
            let stats_lvl = crate::stats::level().min(3) as usize;
            let corner = crate::stats_draw::live_corner();
            let banner = crate::stats_draw::banner::enabled_setting();

            #[cfg(windows)]
            let borderless_now = crate::vklist::flip::flip_hwnd()
                .map(crate::window_mode::is_borderless)
                .unwrap_or(cached.borderless);
            #[cfg(not(windows))]
            let borderless_now = cached.borderless;
            let output_res_text = match cached.output_res_custom {
                Some((w, h)) => format!("{w} x {h}"),
                None => OUTPUT_RES[cached.output_res_idx].1.into(),
            };

            vec![
                RowView {
                    id: ItemId::FpsLimit,
                    label: "Frame Rate Cap",
                    description: "Cap presented frames per second live with microsecond hybrid pacing.",
                    availability: Availability::Live,
                    control: ControlView::Stepper { text: fps_label },
                },
                RowView {
                    id: ItemId::PresentMode,
                    label: "Present Mode",
                    description: present_mode_words(mode).1,
                    availability: Availability::Live,
                    control: ControlView::Stepper {
                        text: present_mode_words(mode).0.into(),
                    },
                },
                RowView {
                    id: ItemId::DisplayMode,
                    label: "Display Mode",
                    description: "Switch between borderless full-screen and a framed window live (same as Alt+Enter).",
                    availability: Availability::Live,
                    control: ControlView::Stepper {
                        text: if borderless_now {
                            "Borderless"
                        } else {
                            "Windowed"
                        }
                        .into(),
                    },
                },
                RowView {
                    id: ItemId::HdrPaperWhite,
                    label: "HDR Paper White",
                    description: if hdr10 {
                        "SDR UI and menu luminance on HDR10 displays (80 to 500 nits), applied live."
                    } else {
                        "Currently in SDR output. Applies live whenever HDR10 output is active."
                    },
                    availability: if hdr10 {
                        Availability::Live
                    } else {
                        Availability::Unavailable
                    },
                    control: ControlView::Slider {
                        text: format!("{} nits", paper.round() as u32),
                        fraction: paper_frac,
                    },
                },
                RowView {
                    id: ItemId::StatsLevel,
                    label: "Performance Overlay",
                    description: "Adjust the live FPS and frame-time HUD tier (same as F8 / Shift+F8).",
                    availability: Availability::Live,
                    control: ControlView::Stepper {
                        text: STATS_LEVELS[stats_lvl].into(),
                    },
                },
                RowView {
                    id: ItemId::StatsCorner,
                    label: "Overlay Corner",
                    description: "Move the performance HUD between screen corners live.",
                    availability: Availability::Live,
                    control: ControlView::Stepper {
                        text: corner.label().into(),
                    },
                },
                RowView {
                    id: ItemId::CompileBanner,
                    label: "Shader Compile Banner",
                    description: "Show the top-center shader compilation pill when the stats HUD is hidden.",
                    availability: Availability::Live,
                    control: ControlView::Stepper {
                        text: if banner { "On" } else { "Off" }.into(),
                    },
                },
                RowView {
                    id: ItemId::OutputRes,
                    label: "Output Resolution",
                    description: "Display resolution written to launcher and settings.xml; takes effect on restart.",
                    availability: Availability::Restart,
                    control: ControlView::Stepper {
                        text: output_res_text,
                    },
                },
            ]
        }
        Tab::Graphics => {
            let live_or_restart_b = |field: RageField, fallback: bool| -> (Availability, bool) {
                match rage_bool_live(field) {
                    Some(v) => (Availability::Live, v),
                    None => (Availability::Restart, fallback),
                }
            };
            let live_or_restart_f = |field: RageField, fallback: f32| -> (Availability, f32) {
                match rage_f32_live(field) {
                    Some(v) => (Availability::Live, v),
                    None => (Availability::Restart, fallback),
                }
            };
            let (mbs_av, mbs_val) =
                live_or_restart_f(RageField::MotionBlurScale, cached.motion_blur_scale);
            let (she_av, she_val) =
                live_or_restart_b(RageField::SharpenEnabled, cached.sharpen_enabled);
            let (sh_av, sh_val) =
                live_or_restart_f(RageField::SharpenIntensity, cached.sharpen_intensity);
            let (lod_av, lod_val) = live_or_restart_f(RageField::LodScale, cached.lod_scale);
            let (tlod_av, tlod_val) =
                live_or_restart_f(RageField::TexLodGlobal, cached.tex_lod_global);
            let (vl_av, vl_val) =
                live_or_restart_f(RageField::VehicleLodBias, cached.vehicle_lod_bias);
            let (sc_av, sc_val) = live_or_restart_f(RageField::SmallCull, cached.small_cull);
            let (mtu_av, mtu_val) =
                live_or_restart_f(RageField::MaxTexUpgrades, cached.max_tex_upgrades as f32);

            vec![
                RowView {
                    id: ItemId::MotionBlurScale,
                    label: "Motion Blur Strength",
                    description: "Adjust camera & object motion blur live (0.00 disables motion blur cleanly).",
                    availability: mbs_av,
                    control: ControlView::Slider {
                        text: if mbs_val <= 0.01 {
                            "Off".into()
                        } else {
                            format!("{mbs_val:.2}x")
                        },
                        fraction: (mbs_val / 2.0).clamp(0.0, 1.0),
                    },
                },
                RowView {
                    id: ItemId::SharpenEnabled,
                    label: "Post-FX Sharpen",
                    description: "Enable or bypass the title's post-process sharpen pass live.",
                    availability: she_av,
                    control: ControlView::Stepper {
                        text: if she_val { "On" } else { "Off" }.into(),
                    },
                },
                RowView {
                    id: ItemId::SharpenIntensity,
                    label: "Sharpen Strength",
                    description: "Post-process sharpen pass strength live (0.00 to 2.00).",
                    availability: sh_av,
                    control: ControlView::Slider {
                        text: format!("{sh_val:.2}"),
                        fraction: (sh_val / 2.0).clamp(0.0, 1.0),
                    },
                },
                RowView {
                    id: ItemId::LodScale,
                    label: "World LOD Scale",
                    description: "Geometry detail distance multiplier live (higher = sharper distant world).",
                    availability: lod_av,
                    control: ControlView::Slider {
                        text: format!("{lod_val:.2}"),
                        fraction: ((lod_val - 0.15) / (1.50 - 0.15)).clamp(0.0, 1.0),
                    },
                },
                RowView {
                    id: ItemId::TexLodGlobal,
                    label: "Texture Distance Scale",
                    description: "Global texture streaming LOD distance multiplier live (0.25 to 2.00).",
                    availability: tlod_av,
                    control: ControlView::Slider {
                        text: format!("{tlod_val:.2}"),
                        fraction: ((tlod_val - 0.25) / (2.00 - 0.25)).clamp(0.0, 1.0),
                    },
                },
                RowView {
                    id: ItemId::VehicleLodBias,
                    label: "Vehicle LOD Bias",
                    description: "Live vehicle detail bias (negative keeps HD meshes longer; positive boosts FPS).",
                    availability: vl_av,
                    control: ControlView::Slider {
                        text: format!("{vl_val:+.2}"),
                        fraction: ((vl_val + 1.0) / 2.0).clamp(0.0, 1.0),
                    },
                },
                RowView {
                    id: ItemId::SmallCull,
                    label: "Small-Object Cull",
                    description: "Live culling threshold (higher values cull tiny distant props sooner).",
                    availability: sc_av,
                    control: ControlView::Slider {
                        text: format!("{sc_val:.2}"),
                        fraction: ((sc_val - 0.5) / 4.0).clamp(0.0, 1.0),
                    },
                },
                RowView {
                    id: ItemId::MaxTexUpgrades,
                    label: "Tex Upgrades / Frame",
                    description: "Maximum texture mip upgrades streamed per frame live (1 to 20).",
                    availability: mtu_av,
                    control: ControlView::Stepper {
                        text: (mtu_val.round() as i32).clamp(1, 20).to_string(),
                    },
                },
                RowView {
                    id: ItemId::MotionBlur,
                    label: "Motion Blur Pipeline",
                    description: "Boot-time motion blur pass allocation (applied on next launch).",
                    availability: Availability::Restart,
                    control: ControlView::Stepper {
                        text: if cached.motion_blur { "On" } else { "Off" }.into(),
                    },
                },
                RowView {
                    id: ItemId::GrassLod,
                    label: "Grass Density / LOD",
                    description: "Foliage and grass draw distance scale (applied on next launch).",
                    availability: Availability::Restart,
                    control: ControlView::Slider {
                        text: format!("{:.2}", cached.grass_lod),
                        fraction: ((cached.grass_lod - 0.25) / (2.00 - 0.25)).clamp(0.0, 1.0),
                    },
                },
                RowView {
                    id: ItemId::ManualMipBias,
                    label: "Texture Mip Bias",
                    description: "Texture mip LOD bias (-2.0 sharper to +2.0 softer; applied on next launch).",
                    availability: Availability::Restart,
                    control: ControlView::Slider {
                        text: format!("{:+.2}", cached.manual_mip_bias),
                        fraction: ((cached.manual_mip_bias + 2.0) / 4.0).clamp(0.0, 1.0),
                    },
                },
                RowView {
                    id: ItemId::Anisotropic,
                    label: "Anisotropic Filtering",
                    description: "Texture filtering quality at oblique angles (applied on next launch).",
                    availability: Availability::Restart,
                    control: ControlView::Stepper {
                        text: AF_LEVELS[cached.af_idx].2.into(),
                    },
                },
                RowView {
                    id: ItemId::RtDynamicShadows,
                    label: "RT Dynamic Shadows",
                    description: "Ray-traced shadows for dynamic objects (applied on next launch).",
                    availability: Availability::Restart,
                    control: ControlView::Stepper {
                        text: if cached.rt_dynamic_shadows {
                            "On"
                        } else {
                            "Off"
                        }
                        .into(),
                    },
                },
                RowView {
                    id: ItemId::RtLodLightShadows,
                    label: "RT LOD Light Shadows",
                    description: "Ray-traced shadows from distant lights (applied on next launch).",
                    availability: Availability::Restart,
                    control: ControlView::Stepper {
                        text: if cached.rt_lod_light_shadows {
                            "On"
                        } else {
                            "Off"
                        }
                        .into(),
                    },
                },
                RowView {
                    id: ItemId::LongShadows,
                    label: "Long Shadows",
                    description: "Extended sunrise/sunset shadow projections (applied on next launch).",
                    availability: Availability::Restart,
                    control: ControlView::Stepper {
                        text: if cached.long_shadows { "On" } else { "Off" }.into(),
                    },
                },
                RowView {
                    id: ItemId::WaterSsr,
                    label: "Water Reflections (SSR)",
                    description: "Screen-space reflections on water surfaces (applied on next launch).",
                    availability: Availability::Restart,
                    control: ControlView::Stepper {
                        text: if cached.water_ssr { "On" } else { "Off" }.into(),
                    },
                },
                RowView {
                    id: ItemId::WaterRes,
                    label: "Water Reflection Res",
                    description: "Resolution of planar water reflection buffer (applied on next launch).",
                    availability: Availability::Restart,
                    control: ControlView::Stepper {
                        text: WATER_RES[cached.water_res_idx].3.into(),
                    },
                },
                RowView {
                    id: ItemId::TreeTessellation,
                    label: "Tree Tessellation",
                    description: "Hardware tessellation on tree trunks and branches (applied on next launch).",
                    availability: Availability::Restart,
                    control: ControlView::Stepper {
                        text: if cached.tree_tessellation {
                            "On"
                        } else {
                            "Off"
                        }
                        .into(),
                    },
                },
                RowView {
                    id: ItemId::UnclampedVolumetrics,
                    label: "Unclamped Volumetrics",
                    description: "Allow full-resolution volumetric fog raymarch (applied on next launch).",
                    availability: Availability::Restart,
                    control: ControlView::Stepper {
                        text: if cached.unclamped_volumetrics {
                            "On"
                        } else {
                            "Off"
                        }
                        .into(),
                    },
                },
                RowView {
                    id: ItemId::SsroSamples,
                    label: "SSRO Sample Count",
                    description: "Screen-space reflection/occlusion samples (0-4, applied on next launch).",
                    availability: Availability::Restart,
                    control: ControlView::Stepper {
                        text: cached.ssro_samples.to_string(),
                    },
                },
                RowView {
                    id: ItemId::DamageModels,
                    label: "Vehicle Damage Models",
                    description: "Detailed mesh deformation on vehicles (applied on next launch).",
                    availability: Availability::Restart,
                    control: ControlView::Stepper {
                        text: if cached.damage_models { "On" } else { "Off" }.into(),
                    },
                },
            ]
        }
        Tab::Input => {
            let mnk = live_mnk_mode().unwrap_or(cached.mnk_mode) as usize;
            let sens = live_mouse_sens().unwrap_or(cached.mouse_sens);
            let inv = live_mouse_invert_y().unwrap_or(cached.mouse_invert_y);
            vec![
                RowView {
                    id: ItemId::MouseLook,
                    label: "Mouse Look",
                    description: "Click game window to capture mouse camera; F10 or Alt+Tab releases.",
                    availability: Availability::Live,
                    control: ControlView::Stepper {
                        text: MNK_LABELS[mnk.min(2)].into(),
                    },
                },
                RowView {
                    id: ItemId::MouseSens,
                    label: "Mouse Sensitivity",
                    description: "Adjust mouse-look turn speed live (0.20x to 3.00x).",
                    availability: Availability::Live,
                    control: ControlView::Slider {
                        text: format!("{sens:.2}x"),
                        fraction: ((sens - 0.2) / (3.0 - 0.2)).clamp(0.0, 1.0),
                    },
                },
                RowView {
                    id: ItemId::MouseInvertY,
                    label: "Invert Mouse Y",
                    description: "Invert vertical mouse-look axis live.",
                    availability: Availability::Live,
                    control: ControlView::Stepper {
                        text: if inv { "On" } else { "Off" }.into(),
                    },
                },
                RowView {
                    id: ItemId::ControlsHint,
                    label: "Menu Controls",
                    description: "While open, game input is paused so keys, clicks, and gamepad steer this menu.",
                    availability: Availability::Live,
                    control: ControlView::Info {
                        text: "F1 Open/Close · Q/E or LB/RB Tabs".into(),
                    },
                },
            ]
        }
    }
}

/// Applies a step (`delta`: `-1` left, `+1` right / activate) or direct slider
/// fraction (`0.0..=1.0`) to `id`. Returns an optional short status toast.
pub(crate) fn adjust(
    id: ItemId,
    delta: i32,
    slider_fraction: Option<f32>,
    cached: &mut CachedSettings,
) -> Option<String> {
    let step_wrap = |cur: usize, len: usize, d: i32| -> usize {
        ((cur as isize + d as isize).rem_euclid(len as isize)) as usize
    };
    let step_clamp = |cur: usize, len: usize, d: i32| -> usize {
        (cur as isize + d as isize).clamp(0, len.saturating_sub(1) as isize) as usize
    };

    match id {
        ItemId::DlssSr => {
            if crate::streamline::sr_ready() {
                let next = !crate::streamline::sr_live_enabled();
                crate::streamline::set_sr_live_enabled(next);
                cached.dlss_desired = next;
                let _ =
                    persist::save_launcher_key(None, "dlss", if next { "true" } else { "false" });
                Some(
                    if next {
                        "DLSS SR enabled"
                    } else {
                        "DLSS SR bypassed"
                    }
                    .into(),
                )
            } else {
                cached.dlss_desired = !cached.dlss_desired;
                let next = cached.dlss_desired;
                let _ =
                    persist::save_launcher_key(None, "dlss", if next { "true" } else { "false" });
                Some(
                    if next {
                        "Saved: DLSS enabled for next launch"
                    } else {
                        "Saved: DLSS disabled for next launch"
                    }
                    .into(),
                )
            }
        }
        ItemId::DlssSrPreset => {
            let idx = if crate::streamline::sr_ready() {
                let cur = crate::streamline::sr_preset_live();
                SR_PRESETS
                    .iter()
                    .position(|(p, _, _)| *p == cur)
                    .unwrap_or(cached.dlss_sr_preset_idx)
            } else {
                cached.dlss_sr_preset_idx
            };
            let next = step_wrap(idx, SR_PRESETS.len(), delta);
            cached.dlss_sr_preset_idx = next;
            let (code, toml_k, label) = SR_PRESETS[next];
            crate::streamline::set_sr_preset_live(code);
            let _ = persist::save_launcher_key(None, "dlss_preset", &format!("\"{toml_k}\""));
            Some(format!("DLSS preset: {label}"))
        }
        ItemId::DlssRr => {
            if !crate::streamline::rr_ready() {
                return Some("DLSS RR unavailable in this session".into());
            }
            let next = !crate::streamline::Asked::rr_now();
            crate::streamline::set_rr_live_enabled(next);
            let _ =
                persist::save_launcher_key(None, "dlss_rr", if next { "true" } else { "false" });
            Some(
                if next {
                    "Ray Reconstruction on"
                } else {
                    "Ray Reconstruction off"
                }
                .into(),
            )
        }
        ItemId::DlssRrPreset => {
            if !crate::streamline::rr_ready() {
                return None;
            }
            let cur = crate::streamline::rr_preset_live();
            let idx = RR_PRESETS
                .iter()
                .position(|(p, _, _)| *p == cur)
                .unwrap_or(0);
            let next = step_wrap(idx, RR_PRESETS.len(), delta);
            let (code, toml_k, label) = RR_PRESETS[next];
            crate::streamline::set_rr_preset_live(code);
            let _ = persist::save_launcher_key(None, "dlss_rr_preset", &format!("\"{toml_k}\""));
            Some(format!("RR preset: {label}"))
        }
        ItemId::DlssFg => {
            if !crate::streamline::fg::ready() {
                return Some("Frame Gen needs DLSS at launch".into());
            }
            let max_m = crate::streamline::fg::max_multiplier();
            let mut opts: Vec<u32> = vec![0, 2];
            if max_m >= 3 {
                opts.push(3);
            }
            if max_m >= 4 {
                opts.push(4);
            }
            let cur = crate::streamline::fg::current_multiplier();
            let idx = opts.iter().position(|&m| m == cur).unwrap_or(0);
            let next = opts[step_wrap(idx, opts.len(), delta)];
            crate::streamline::fg::set_live_multiplier(next);
            let toml_v = match next {
                2 => "\"2x\"",
                3 => "\"3x\"",
                4 => "\"4x\"",
                _ => "\"off\"",
            };
            let _ = persist::save_launcher_key(None, "dlss_fg", toml_v);
            Some(if next == 0 {
                "Frame Generation off".into()
            } else {
                format!("Frame Generation {next}x")
            })
        }
        ItemId::DlssScale => {
            cached.dlss_scale_idx = step_wrap(cached.dlss_scale_idx, DLSS_SCALES.len(), delta);
            let (k, label) = DLSS_SCALES[cached.dlss_scale_idx];
            let _ = persist::save_launcher_key(None, "dlss_mode", &format!("\"{k}\""));
            Some(format!("Saved {label} (applies on restart)"))
        }
        ItemId::FpsLimit => {
            let cur = crate::vklist::flip::current_fps_limit();
            let idx = FPS_CAPS.iter().position(|(f, _, _)| *f == cur).unwrap_or(0);
            let next = step_wrap(idx, FPS_CAPS.len(), delta);
            let (fps, toml_k, label) = FPS_CAPS[next];
            crate::vklist::flip::set_fps_limit(fps);
            let _ = persist::save_launcher_key(None, "fps_limit", &format!("\"{toml_k}\""));
            Some(format!("Frame cap: {label}"))
        }
        ItemId::PresentMode => {
            let b = crate::backend::vk_if_made()?;
            let now = b.present_mode();
            let idx = Mode::ALL.iter().position(|m| *m == now).unwrap_or(0);
            let next = Mode::ALL[step_wrap(idx, Mode::ALL.len(), delta)];
            b.set_present_mode(next);
            let _ = persist::save_present_mode(next.name());
            Some(format!("Present mode: {}", present_mode_words(next).0))
        }
        ItemId::DisplayMode => {
            if let Some(hwnd) = crate::vklist::flip::flip_hwnd() {
                #[cfg(windows)]
                {
                    crate::window_mode::toggle(hwnd);
                    cached.borderless = crate::window_mode::is_borderless(hwnd);
                }
                #[cfg(not(windows))]
                {
                    let _ = hwnd;
                    cached.borderless = !cached.borderless;
                    let _ = persist::save_borderless(cached.borderless);
                }
                Some(
                    if cached.borderless {
                        "Borderless full-screen"
                    } else {
                        "Windowed"
                    }
                    .into(),
                )
            } else {
                None
            }
        }
        ItemId::HdrPaperWhite => {
            let hdr10 = crate::backend::vk_if_made().is_some_and(|b| b.is_hdr10());
            if !hdr10 {
                return Some("HDR10 not active".into());
            }
            let cur = victory_vk::hdr::paper_white();
            let next = if let Some(f) = slider_fraction {
                ((80.0 + f.clamp(0.0, 1.0) * 420.0) / 10.0).round() * 10.0
            } else {
                (cur + delta as f32 * 10.0).clamp(80.0, 500.0)
            };
            victory_vk::hdr::set_paper_white(next);
            let nits = next.round() as u32;
            let _ = persist::save_launcher_key(None, "hdr_paper_white", &nits.to_string());
            Some(format!("HDR paper white: {nits} nits"))
        }
        ItemId::StatsLevel => {
            let cur = crate::stats::level().min(3) as usize;
            let next = step_wrap(cur, STATS_LEVELS.len(), delta);
            crate::stats::set_level(next as u8);
            let _ = persist::save_stats_level(next as u8);
            Some(format!("Overlay: {}", STATS_LEVELS[next]))
        }
        ItemId::StatsCorner => {
            let cur = crate::stats_draw::live_corner().as_u8() as usize;
            let next = crate::stats_draw::Corner::from_u8(step_wrap(cur, 4, delta) as u8);
            crate::stats_draw::set_live_corner(next);
            let _ = persist::save_launcher_key(
                None,
                "stats_corner",
                &format!("\"{}\"", next.toml_key()),
            );
            Some(format!("Overlay corner: {}", next.label()))
        }
        ItemId::CompileBanner => {
            let next = !crate::stats_draw::banner::enabled_setting();
            crate::stats_draw::banner::set_enabled(next);
            let _ = persist::save_launcher_key(
                None,
                "compile_banner",
                if next { "true" } else { "false" },
            );
            Some(
                if next {
                    "Compile banner on"
                } else {
                    "Compile banner off"
                }
                .into(),
            )
        }
        ItemId::OutputRes => {
            cached.output_res_custom = None;
            cached.output_res_idx = step_wrap(cached.output_res_idx, OUTPUT_RES.len(), delta);
            let (k, label, w, h) = OUTPUT_RES[cached.output_res_idx];
            let _ = persist::save_launcher_key(None, "resolution", &format!("\"{k}\""));
            let _ = persist::save_settings_xml(&[
                ("video/resolutionFullscreen/width", w.to_string()),
                ("video/resolutionFullscreen/height", h.to_string()),
            ]);
            Some(format!("Saved {label} (applies on restart)"))
        }
        ItemId::MotionBlurScale => {
            let cur = rage_f32_live(RageField::MotionBlurScale).unwrap_or(cached.motion_blur_scale);
            let next = if let Some(f) = slider_fraction {
                ((f.clamp(0.0, 1.0) * 2.0) * 10.0).round() / 10.0
            } else {
                ((cur + delta as f32 * 0.10) * 10.0).round() / 10.0
            }
            .clamp(0.0, 2.0);
            cached.motion_blur_scale = next;
            let live = rage_write_f32(RageField::MotionBlurScale, next);
            let _ = persist::save_settings_xml(&[(
                "advancedGraphics/motionBlurScale",
                format!("{next:.6}"),
            )]);
            Some(if live {
                if next <= 0.01 {
                    "Motion Blur: Off (live)".into()
                } else {
                    format!("Motion Blur Strength: {next:.2}x")
                }
            } else {
                format!("Saved Motion Blur {next:.2}x (restart)")
            })
        }
        ItemId::SharpenEnabled => {
            let cur = rage_bool_live(RageField::SharpenEnabled).unwrap_or(cached.sharpen_enabled);
            let next = !cur;
            cached.sharpen_enabled = next;
            let live = rage_write_bool(RageField::SharpenEnabled, next);
            let _ = persist::save_settings_xml(&[(
                "advancedGraphics/sharpenEnabled",
                next.to_string(),
            )]);
            Some(if live {
                format!("Post-FX Sharpen: {}", if next { "On" } else { "Off" })
            } else {
                format!(
                    "Saved Post-FX Sharpen {} (restart)",
                    if next { "On" } else { "Off" }
                )
            })
        }
        ItemId::TexLodGlobal => {
            let cur = rage_f32_live(RageField::TexLodGlobal).unwrap_or(cached.tex_lod_global);
            let next = if let Some(f) = slider_fraction {
                ((0.25 + f.clamp(0.0, 1.0) * 1.75) * 20.0).round() / 20.0
            } else {
                ((cur + delta as f32 * 0.05) * 20.0).round() / 20.0
            }
            .clamp(0.25, 2.0);
            cached.tex_lod_global = next;
            let live = rage_write_f32(RageField::TexLodGlobal, next);
            let _ = persist::save_settings_xml(&[(
                "advancedGraphics/texLodScale_Global",
                format!("{next:.6}"),
            )]);
            Some(if live {
                format!("Texture Distance Scale: {next:.2}")
            } else {
                format!("Saved Texture Distance {next:.2} (restart)")
            })
        }
        ItemId::MaxTexUpgrades => {
            let cur = rage_f32_live(RageField::MaxTexUpgrades)
                .map_or(cached.max_tex_upgrades as i32, |v| v.round() as i32);
            let next = (cur + delta).clamp(1, 20) as u32;
            cached.max_tex_upgrades = next;
            let live = rage_write_f32(RageField::MaxTexUpgrades, next as f32);
            let _ = persist::save_settings_xml(&[(
                "advancedGraphics/maxTexUpgradesPerFrame",
                next.to_string(),
            )]);
            Some(if live {
                format!("Tex Upgrades / Frame: {next}")
            } else {
                format!("Saved Tex Upgrades {next} (restart)")
            })
        }
        ItemId::MotionBlur => {
            cached.motion_blur = !cached.motion_blur;
            let next = cached.motion_blur;
            let _ = persist::save_launcher_key(
                Some("graphics"),
                "motion_blur",
                if next { "true" } else { "false" },
            );
            let _ =
                persist::save_settings_xml(&[("advancedGraphics/motionBlur", next.to_string())]);
            Some("Saved Motion Blur pipeline (applies on restart)".into())
        }
        ItemId::SharpenIntensity => {
            let cur =
                rage_f32_live(RageField::SharpenIntensity).unwrap_or(cached.sharpen_intensity);
            let next = if let Some(f) = slider_fraction {
                ((f.clamp(0.0, 1.0) * 2.0) * 10.0).round() / 10.0
            } else {
                ((cur + delta as f32 * 0.10) * 10.0).round() / 10.0
            }
            .clamp(0.0, 2.0);
            cached.sharpen_intensity = next;
            let live = rage_write_f32(RageField::SharpenIntensity, next);
            let _ = persist::save_settings_xml(&[(
                "advancedGraphics/sharpenIntensity",
                format!("{next:.6}"),
            )]);
            Some(if live {
                format!("Sharpening: {next:.2}")
            } else {
                format!("Saved Sharpening {next:.2} (restart)")
            })
        }
        ItemId::LodScale => {
            let cur = rage_f32_live(RageField::LodScale).unwrap_or(cached.lod_scale);
            let next = if let Some(f) = slider_fraction {
                ((0.15 + f.clamp(0.0, 1.0) * 1.35) * 20.0).round() / 20.0
            } else {
                ((cur + delta as f32 * 0.05) * 20.0).round() / 20.0
            }
            .clamp(0.15, 1.50);
            cached.lod_scale = next;
            let live = rage_write_f32(RageField::LodScale, next);
            let _ =
                persist::save_launcher_key(Some("graphics"), "lod_scale", &format!("{next:.2}"));
            let _ =
                persist::save_settings_xml(&[("advancedGraphics/lodScale", format!("{next:.6}"))]);
            Some(if live {
                format!("World LOD Scale: {next:.2}")
            } else {
                format!("Saved LOD Scale {next:.2} (restart)")
            })
        }
        ItemId::GrassLod => {
            let cur = cached.grass_lod;
            let next = if let Some(f) = slider_fraction {
                ((0.25 + f.clamp(0.0, 1.0) * 1.75) * 20.0).round() / 20.0
            } else {
                ((cur + delta as f32 * 0.05) * 20.0).round() / 20.0
            }
            .clamp(0.25, 2.00);
            cached.grass_lod = next;
            let _ =
                persist::save_launcher_key(Some("graphics"), "grass_lod", &format!("{next:.2}"));
            let _ =
                persist::save_settings_xml(&[("advancedGraphics/grassLod", format!("{next:.6}"))]);
            Some(format!("Saved Grass LOD {next:.2} (restart)"))
        }
        ItemId::VehicleLodBias => {
            let cur = rage_f32_live(RageField::VehicleLodBias).unwrap_or(cached.vehicle_lod_bias);
            let next = if let Some(f) = slider_fraction {
                ((-1.0 + f.clamp(0.0, 1.0) * 2.0) * 10.0).round() / 10.0
            } else {
                ((cur + delta as f32 * 0.10) * 10.0).round() / 10.0
            }
            .clamp(-1.0, 1.0);
            cached.vehicle_lod_bias = next;
            let live = rage_write_f32(RageField::VehicleLodBias, next);
            let _ = persist::save_settings_xml(&[(
                "advancedGraphics/vehicleLodBias",
                format!("{next:.6}"),
            )]);
            Some(if live {
                format!("Vehicle LOD Bias: {next:+.2}")
            } else {
                format!("Saved Vehicle LOD Bias {next:+.2} (restart)")
            })
        }
        ItemId::SmallCull => {
            let cur = rage_f32_live(RageField::SmallCull).unwrap_or(cached.small_cull);
            let next = if let Some(f) = slider_fraction {
                ((0.5 + f.clamp(0.0, 1.0) * 4.0) * 4.0).round() / 4.0
            } else {
                ((cur + delta as f32 * 0.25) * 4.0).round() / 4.0
            }
            .clamp(0.5, 4.5);
            cached.small_cull = next;
            let live = rage_write_f32(RageField::SmallCull, next);
            let _ = persist::save_settings_xml(&[(
                "advancedGraphics/smallCullThreshold",
                format!("{next:.6}"),
            )]);
            Some(if live {
                format!("Small-Object Cull: {next:.2}")
            } else {
                format!("Saved Small Cull {next:.2} (restart)")
            })
        }
        ItemId::ManualMipBias => {
            let cur = cached.manual_mip_bias;
            let next = if let Some(f) = slider_fraction {
                ((-2.0 + f.clamp(0.0, 1.0) * 4.0) * 4.0).round() / 4.0
            } else {
                ((cur + delta as f32 * 0.25) * 4.0).round() / 4.0
            }
            .clamp(-2.0, 2.0);
            cached.manual_mip_bias = next;
            let _ = persist::save_launcher_key(
                Some("graphics"),
                "manual_mip_bias",
                &format!("{next:.2}"),
            );
            let _ = persist::save_settings_xml(&[(
                "advancedGraphics/manualMipBias",
                format!("{next:.6}"),
            )]);
            Some(format!("Saved Mip Bias {next:+.2} (restart)"))
        }
        ItemId::Anisotropic => {
            cached.af_idx = step_wrap(cached.af_idx, AF_LEVELS.len(), delta);
            let (k, lvl, label) = AF_LEVELS[cached.af_idx];
            let _ = persist::save_launcher_key(
                Some("graphics"),
                "anisotropic_filtering",
                &format!("\"{k}\""),
            );
            let _ =
                persist::save_settings_xml(&[("graphics/anisotropicFiltering", lvl.to_string())]);
            Some(format!("Saved AF {label} (applies on restart)"))
        }
        ItemId::RtDynamicShadows => {
            cached.rt_dynamic_shadows = !cached.rt_dynamic_shadows;
            let v = cached.rt_dynamic_shadows;
            let _ = persist::save_launcher_key(
                Some("graphics"),
                "rt_dynamic_shadows",
                if v { "true" } else { "false" },
            );
            let _ =
                persist::save_settings_xml(&[("advancedGraphics/rtDynamicShadows", v.to_string())]);
            Some("Saved RT Dynamic Shadows (restart)".into())
        }
        ItemId::RtLodLightShadows => {
            cached.rt_lod_light_shadows = !cached.rt_lod_light_shadows;
            let v = cached.rt_lod_light_shadows;
            let _ = persist::save_launcher_key(
                Some("graphics"),
                "rt_lod_light_shadows",
                if v { "true" } else { "false" },
            );
            let _ = persist::save_settings_xml(&[(
                "advancedGraphics/rtLODLightShadows",
                v.to_string(),
            )]);
            Some("Saved RT LOD Light Shadows (restart)".into())
        }
        ItemId::LongShadows => {
            cached.long_shadows = !cached.long_shadows;
            let v = cached.long_shadows;
            let _ = persist::save_launcher_key(
                Some("graphics"),
                "shadow_long_shadows",
                if v { "true" } else { "false" },
            );
            let _ = persist::save_settings_xml(&[(
                "advancedGraphics/shadowLongShadows",
                v.to_string(),
            )]);
            Some("Saved Long Shadows (restart)".into())
        }
        ItemId::WaterSsr => {
            cached.water_ssr = !cached.water_ssr;
            let v = cached.water_ssr;
            let _ = persist::save_launcher_key(
                Some("graphics"),
                "water_reflection_ssr",
                if v { "true" } else { "false" },
            );
            let _ = persist::save_settings_xml(&[(
                "advancedGraphics/waterReflectionSSR",
                v.to_string(),
            )]);
            Some("Saved Water SSR (restart)".into())
        }
        ItemId::WaterRes => {
            cached.water_res_idx = step_wrap(cached.water_res_idx, WATER_RES.len(), delta);
            let (k, x, y, label) = WATER_RES[cached.water_res_idx];
            let _ = persist::save_launcher_key(
                Some("graphics"),
                "water_reflection_res",
                &format!("\"{k}\""),
            );
            let _ = persist::save_settings_xml(&[
                ("advancedGraphics/waterReflectionResX", x.to_string()),
                ("advancedGraphics/waterReflectionResY", y.to_string()),
            ]);
            Some(format!("Saved Water Res {label} (restart)"))
        }
        ItemId::TreeTessellation => {
            cached.tree_tessellation = !cached.tree_tessellation;
            let v = cached.tree_tessellation;
            let _ = persist::save_launcher_key(
                Some("graphics"),
                "tree_tessellation_enabled",
                if v { "true" } else { "false" },
            );
            let _ = persist::save_settings_xml(&[(
                "advancedGraphics/treeTessellationEnabled",
                v.to_string(),
            )]);
            Some("Saved Tree Tessellation (restart)".into())
        }
        ItemId::UnclampedVolumetrics => {
            cached.unclamped_volumetrics = !cached.unclamped_volumetrics;
            let v = cached.unclamped_volumetrics;
            let _ = persist::save_launcher_key(
                Some("graphics"),
                "volumetrics_raymarch_resolution_unclamped",
                if v { "true" } else { "false" },
            );
            let _ = persist::save_settings_xml(&[(
                "advancedGraphics/volumetricsRaymarchResolutionUnclamped",
                v.to_string(),
            )]);
            Some("Saved Unclamped Volumetrics (restart)".into())
        }
        ItemId::SsroSamples => {
            let cur_idx = SSRO_SAMPLES_LIST
                .iter()
                .position(|&n| n == cached.ssro_samples)
                .unwrap_or_else(|| {
                    SSRO_SAMPLES_LIST
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, n)| n.abs_diff(cached.ssro_samples))
                        .map_or(1, |(i, _)| i)
                });
            let next_idx = step_clamp(cur_idx, SSRO_SAMPLES_LIST.len(), delta);
            let next = SSRO_SAMPLES_LIST[next_idx];
            cached.ssro_samples = next;
            let _ = persist::save_launcher_key(
                Some("graphics"),
                "ssro_sample_count",
                &next.to_string(),
            );
            let _ = persist::save_settings_xml(&[(
                "advancedGraphics/ssroSampleCount",
                next.to_string(),
            )]);
            Some(format!("Saved SSRO Samples {next} (restart)"))
        }
        ItemId::DamageModels => {
            cached.damage_models = !cached.damage_models;
            let v = cached.damage_models;
            let _ = persist::save_launcher_key(
                Some("graphics"),
                "damage_models_enabled",
                if v { "true" } else { "false" },
            );
            let _ = persist::save_settings_xml(&[(
                "advancedGraphics/damageModelsEnabled",
                v.to_string(),
            )]);
            Some("Saved Damage Models (restart)".into())
        }
        ItemId::MouseLook => {
            let cur = live_mnk_mode().unwrap_or(cached.mnk_mode) as usize;
            let next = step_wrap(cur, 3, delta) as u8;
            cached.mnk_mode = next;
            set_live_mnk_mode(next);
            let toml_v = match next {
                0 => "\"off\"",
                2 => "\"on\"",
                _ => "\"auto\"",
            };
            let _ = persist::save_launcher_key(None, "mnk_mode", toml_v);
            Some(format!("Mouse Look: {}", MNK_LABELS[next as usize]))
        }
        ItemId::MouseSens => {
            let cur = live_mouse_sens().unwrap_or(cached.mouse_sens);
            let next = if let Some(f) = slider_fraction {
                ((0.2 + f.clamp(0.0, 1.0) * 2.8) * 20.0).round() / 20.0
            } else {
                ((cur + delta as f32 * 0.05) * 20.0).round() / 20.0
            }
            .clamp(0.2, 3.0);
            cached.mouse_sens = next;
            set_live_mouse_sens(next);
            let _ = persist::save_launcher_key(None, "mouse_sens", &format!("{next:.2}"));
            Some(format!("Mouse Sensitivity: {next:.2}x"))
        }
        ItemId::MouseInvertY => {
            let cur = live_mouse_invert_y().unwrap_or(cached.mouse_invert_y);
            let next = !cur;
            cached.mouse_invert_y = next;
            set_live_mouse_invert_y(next);
            let _ = persist::save_launcher_key(
                None,
                "mouse_invert_y",
                if next { "true" } else { "false" },
            );
            Some(
                if next {
                    "Invert Y: On"
                } else {
                    "Invert Y: Off"
                }
                .into(),
            )
        }
        ItemId::ControlsHint => None,
    }
}

/// Compact live status line displayed in the menu header (e.g. `42 FPS · 23.8 ms · 4K · HDR10`).
pub(crate) fn header_telemetry(extent: (u32, u32)) -> String {
    let mut parts = Vec::with_capacity(4);
    if let Some(fps) = live_fps_estimate() {
        parts.push(format!("{fps:.0} FPS"));
    }
    let res = match extent {
        (3840, 2160) => "4K".to_owned(),
        (2560, 1440) => "1440P".to_owned(),
        (1920, 1080) => "1080P".to_owned(),
        (w, h) => format!("{w}x{h}"),
    };
    parts.push(res);
    let hdr10 = crate::backend::vk_if_made().is_some_and(|b| b.is_hdr10());
    parts.push(if hdr10 { "HDR10" } else { "SDR" }.to_owned());
    if crate::streamline::fg::ready() {
        let m = crate::streamline::fg::current_multiplier();
        if m >= 2 {
            parts.push(format!("FG {m}X"));
        }
    }
    parts.join("  ·  ")
}

static LAST_FRAME_US: AtomicU32 = AtomicU32::new(0);
static LAST_FRAME_VALID: AtomicBool = AtomicBool::new(false);

pub(crate) fn note_frame_us(us: u32) {
    if us > 0 {
        LAST_FRAME_US.store(us, Relaxed);
        LAST_FRAME_VALID.store(true, Relaxed);
    }
}

fn live_fps_estimate() -> Option<f32> {
    if !LAST_FRAME_VALID.load(Relaxed) {
        return None;
    }
    let us = LAST_FRAME_US.load(Relaxed);
    (us >= 500).then(|| 1_000_000.0 / us as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_res_parses_exact_and_ultrawide_without_misdetection() {
        // Exact standard 16:9 modes.
        assert_eq!(parse_output_res("1280x720", ""), (0, None));
        assert_eq!(parse_output_res("1920x1080", ""), (1, None));
        assert_eq!(parse_output_res("2560x1440", ""), (2, None));
        assert_eq!(parse_output_res("3840x2160", ""), (3, None));

        // Ultrawide modes must NOT be misclassified as 4K / 1440p / 1080p!
        assert_eq!(parse_output_res("3840x1600", ""), (3, Some((3840, 1600))));
        assert_eq!(parse_output_res("2560x1080", ""), (3, Some((2560, 1080))));
        assert_eq!(parse_output_res("3440x1440", ""), (3, Some((3440, 1440))));
        assert_eq!(parse_output_res("5120x1440", ""), (3, Some((5120, 1440))));

        // Fallback to TOML resolution, and Series X 4K default when empty.
        assert_eq!(parse_output_res("", "r1440"), (2, None));
        assert_eq!(parse_output_res("", "w3440x1440"), (3, Some((3440, 1440))));
        assert_eq!(parse_output_res("", ""), (3, None));
    }

    #[test]
    fn dlss_scale_parses_both_hyphenated_and_legacy_names() {
        assert_eq!(parse_dlss_scale_idx("dlaa"), 0);
        assert_eq!(parse_dlss_scale_idx("quality"), 1);
        assert_eq!(parse_dlss_scale_idx("balanced"), 2);
        assert_eq!(parse_dlss_scale_idx("performance"), 3);
        assert_eq!(parse_dlss_scale_idx("ultra-performance"), 4);
        assert_eq!(parse_dlss_scale_idx("ultraperformance"), 4);
        assert_eq!(DLSS_SCALES[4].0, "ultra-performance");
    }
}
