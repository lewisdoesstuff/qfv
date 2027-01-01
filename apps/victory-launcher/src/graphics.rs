//! The graphics choices: the console presets and the individual switches
//! they set.
//!
//! A preset is a name for one set of values (output size, render scale,
//! upscaler, console model, hardware RT and the [`Graphics`] switches); the
//! window shows [`GraphicsPreset::Custom`] when the values match none of them,
//! so editing any control moves the preset to Custom without a flag to keep
//! in step. Series S and Series X are what the title chose for those consoles
//! (the fair-test profiles `series-s.ini` and `series-x.ini`), except the
//! upscaler: the title's FidelityFX default on Series S renders black, so
//! every preset uses the title's own (6).

use std::ops::RangeInclusive;

use serde::{Deserialize, Serialize};

use crate::config::{Console, Resolution, Settings};

/// The render scale the title uses without `VICTORY_RENDER_SCALE`: 2/3,
/// held as 67 per cent (no variable is set for it).
pub const DEFAULT_RENDER_SCALE_PCT: u32 = 67;
/// What `VICTORY_RENDER_SCALE` accepts (0.5 to 1.0).
pub const RENDER_SCALE_PCT: RangeInclusive<u32> = 50..=100;

/// `VICTORY_UPSCALER`: which upscaler the title picks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Upscaler {
    /// The title's own (6). Works on every console model.
    #[default]
    Title,
    /// AMD FidelityFX (7): the Series S default, black in current builds.
    FidelityFx,
}

impl Upscaler {
    pub const ALL: [Upscaler; 2] = [Upscaler::Title, Upscaler::FidelityFx];
    /// `VICTORY_UPSCALER`'s value.
    pub fn env(self) -> &'static str {
        match self {
            Upscaler::Title => "6",
            Upscaler::FidelityFx => "7",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Upscaler::Title => "Built-in TAAU",
            Upscaler::FidelityFx => "AMD FidelityFX",
        }
    }
}

/// `waterReflectionResX` x `waterReflectionResY` (always 2:1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum WaterReflectionRes {
    #[serde(rename = "256x128")]
    R256,
    #[default]
    #[serde(rename = "512x256")]
    R512,
    #[serde(rename = "1024x512")]
    R1024,
}

impl WaterReflectionRes {
    pub const ALL: [WaterReflectionRes; 3] = [
        WaterReflectionRes::R256,
        WaterReflectionRes::R512,
        WaterReflectionRes::R1024,
    ];
    pub fn size(self) -> (u32, u32) {
        match self {
            WaterReflectionRes::R256 => (256, 128),
            WaterReflectionRes::R512 => (512, 256),
            WaterReflectionRes::R1024 => (1024, 512),
        }
    }
    pub fn label(self) -> String {
        let (x, y) = self.size();
        format!("{x} x {y}")
    }
}

/// Anisotropic filtering level (`settings.xml` `<anisotropicFiltering>` and
/// `VICTORY_VK_FORCE_AF` floor on linear mip-mapped samplers).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AnisotropicFiltering {
    #[serde(rename = "off")]
    Off,
    #[serde(rename = "2x")]
    X2,
    #[serde(rename = "4x")]
    X4,
    #[serde(rename = "8x")]
    X8,
    #[default]
    #[serde(rename = "16x")]
    X16,
}

impl AnisotropicFiltering {
    pub const ALL: [AnisotropicFiltering; 5] = [
        AnisotropicFiltering::Off,
        AnisotropicFiltering::X2,
        AnisotropicFiltering::X4,
        AnisotropicFiltering::X8,
        AnisotropicFiltering::X16,
    ];
    pub fn level(self) -> u32 {
        match self {
            AnisotropicFiltering::Off => 0,
            AnisotropicFiltering::X2 => 2,
            AnisotropicFiltering::X4 => 4,
            AnisotropicFiltering::X8 => 8,
            AnisotropicFiltering::X16 => 16,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            AnisotropicFiltering::Off => "Off (title default)",
            AnisotropicFiltering::X2 => "2x",
            AnisotropicFiltering::X4 => "4x",
            AnisotropicFiltering::X8 => "8x",
            AnisotropicFiltering::X16 => "16x",
        }
    }
}

/// `decorationResolutionShift`'s range (0 full, 2 quarter).
pub const DECORATION_SHIFTS: RangeInclusive<u32> = 0..=2;
pub const SSRO_SAMPLES: [u32; 3] = [0, 2, 4];
pub const GRASS_LOD: RangeInclusive<f64> = 0.25..=2.0;
pub const LOD_SCALE: RangeInclusive<f64> = 0.15..=1.5;
pub const MIP_BIAS: RangeInclusive<f64> = -2.0..=2.0;
pub const VEHICLE_HD: RangeInclusive<u32> = 0..=4;
/// `VICTORY_PATCH_POPULATION` scale range in percent (25%..=100%; 100% leaves the switch unset).
pub const POPULATION_PCT: RangeInclusive<u32> = 25..=100;
pub const DEFAULT_POPULATION_PCT: u32 = 100;

/// AI update rate override (`VICTORY_HOOK_SETTINGS_TIER=ai:...`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AiTier {
    #[default]
    Default,
    Medium,
    Low,
}

impl AiTier {
    pub const ALL: [AiTier; 3] = [AiTier::Default, AiTier::Medium, AiTier::Low];
    pub fn label(self) -> &'static str {
        match self {
            AiTier::Default => "Default (25 Hz)",
            AiTier::Medium => "Medium (20 Hz)",
            AiTier::Low => "Low (10 Hz)",
        }
    }
    pub fn tier_part(self) -> Option<&'static str> {
        match self {
            AiTier::Default => None,
            AiTier::Medium => Some("ai:medium"),
            AiTier::Low => Some("ai:low"),
        }
    }
}

/// Global illumination tier override (`VICTORY_HOOK_SETTINGS_TIER=gi:low`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GiTier {
    #[default]
    Default,
    Low,
}

impl GiTier {
    pub const ALL: [GiTier; 2] = [GiTier::Default, GiTier::Low];
    pub fn label(self) -> &'static str {
        match self {
            GiTier::Default => "Preset default",
            GiTier::Low => "Low",
        }
    }
    pub fn tier_part(self) -> Option<&'static str> {
        match self {
            GiTier::Default => None,
            GiTier::Low => Some("gi:low"),
        }
    }
}

/// Ray tracing scene detail override (`VICTORY_HOOK_SETTINGS_TIER=rt:...`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RtTier {
    #[default]
    Default,
    Medium,
    Low,
}

impl RtTier {
    pub const ALL: [RtTier; 3] = [RtTier::Default, RtTier::Medium, RtTier::Low];
    pub fn label(self) -> &'static str {
        match self {
            RtTier::Default => "Preset default",
            RtTier::Medium => "Medium",
            RtTier::Low => "Low",
        }
    }
    pub fn tier_part(self) -> Option<&'static str> {
        match self {
            RtTier::Default => None,
            RtTier::Medium => Some("rt:medium"),
            RtTier::Low => Some("rt:low"),
        }
    }
}

/// Engine shadow map & filter tier override (`VICTORY_HOOK_SETTINGS_TIER`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ShadowTier {
    #[default]
    Default,
    Low,
}

impl ShadowTier {
    pub const ALL: [ShadowTier; 2] = [ShadowTier::Default, ShadowTier::Low];
    pub fn label(self) -> &'static str {
        match self {
            ShadowTier::Default => "Preset default",
            ShadowTier::Low => "Low",
        }
    }
    pub fn tier_part(self) -> Option<&'static str> {
        match self {
            ShadowTier::Default => None,
            ShadowTier::Low => Some("sun:medium,lamps:low,soft:low,grass-shadows:low"),
        }
    }
}

/// Volumetric lighting & ambient tier override (`VICTORY_HOOK_SETTINGS_TIER`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FogTier {
    #[default]
    Default,
    Low,
}

impl FogTier {
    pub const ALL: [FogTier; 2] = [FogTier::Default, FogTier::Low];
    pub fn label(self) -> &'static str {
        match self {
            FogTier::Default => "Preset default",
            FogTier::Low => "Low",
        }
    }
    pub fn tier_part(self) -> Option<&'static str> {
        match self {
            FogTier::Default => None,
            FogTier::Low => Some("fog-light:low,fog-march:low,ambient:low"),
        }
    }
}

/// Light probe & far light distance scale (`VICTORY_HOOK_VISUAL_TIER`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VisualTierScale {
    #[default]
    Default,
    #[serde(rename = "75")]
    Scale75,
    #[serde(rename = "50")]
    Scale50,
}

impl VisualTierScale {
    pub const ALL: [VisualTierScale; 3] = [
        VisualTierScale::Default,
        VisualTierScale::Scale75,
        VisualTierScale::Scale50,
    ];
    pub fn label(self) -> &'static str {
        match self {
            VisualTierScale::Default => "100%",
            VisualTierScale::Scale75 => "75%",
            VisualTierScale::Scale50 => "50%",
        }
    }
    pub fn env(self) -> Option<&'static str> {
        match self {
            VisualTierScale::Default => None,
            VisualTierScale::Scale75 => Some("probes:0.75,lights:0.75,lod-lights:0.75"),
            VisualTierScale::Scale50 => Some("probes:0.5,lights:0.5,lod-lights:0.5"),
        }
    }
}

/// The switches the game keeps in `settings.xml` (`advancedGraphics`); the
/// field names follow the tags.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Graphics {
    pub rt_dynamic_shadows: bool,
    pub rt_lod_light_shadows: bool,
    pub shadow_alpha_tinted_shadows: bool,
    pub shadow_long_shadows: bool,
    pub shadow_particle_shadows: bool,
    /// Screen-space RO samples: 0 (off), 2 or 4.
    pub ssro_sample_count: u32,
    pub grass_lod: f64,
    pub lod_scale: f64,
    pub tree_tessellation_enabled: bool,
    pub damage_models_enabled: bool,
    pub vehicle_hd_count: u32,
    pub water_reflection_ssr: bool,
    pub water_reflection_res: WaterReflectionRes,
    pub volumetrics_raymarch_resolution_unclamped: bool,
    pub decoration_resolution_shift: u32,
    /// `manualMipBias`: negative sharpens textures.
    pub manual_mip_bias: f64,
    pub anisotropic_filtering: AnisotropicFiltering,
    pub motion_blur: bool,
    pub map_msaa: bool,
    /// Enable the hardened PS5 Pro engine quality tiers (`VICTORY_GRAPHICS_PRESET=ps5-pro`).
    #[serde(default)]
    pub ps5_pro_tiers: bool,
    /// Lower global illumination tier (`VICTORY_HOOK_SETTINGS_TIER=gi:low`).
    #[serde(default)]
    pub gi_tier: GiTier,
    /// Lower ray tracing BVH/scene detail tier (`VICTORY_HOOK_SETTINGS_TIER=rt:...`).
    #[serde(default)]
    pub rt_tier: RtTier,
    /// Lower sun/local/soft/grass shadow tiers (`VICTORY_HOOK_SETTINGS_TIER`).
    #[serde(default)]
    pub shadow_tier: ShadowTier,
    /// Lower volumetric fog/ambient tiers (`VICTORY_HOOK_SETTINGS_TIER`).
    #[serde(default)]
    pub fog_tier: FogTier,
    /// Scale light probe budget and far light distances (`VICTORY_HOOK_VISUAL_TIER`).
    #[serde(default)]
    pub visual_tier_scale: VisualTierScale,
}

impl Default for Graphics {
    /// Series X's.
    fn default() -> Self {
        GraphicsPreset::SeriesX.values().graphics
    }
}

impl Graphics {
    /// The same switches, floats within a thousandth (a hand-edited file).
    pub fn same_as(&self, other: &Graphics) -> bool {
        let near = |a: f64, b: f64| (a - b).abs() < 1e-3;
        self.rt_dynamic_shadows == other.rt_dynamic_shadows
            && self.rt_lod_light_shadows == other.rt_lod_light_shadows
            && self.shadow_alpha_tinted_shadows == other.shadow_alpha_tinted_shadows
            && self.shadow_long_shadows == other.shadow_long_shadows
            && self.shadow_particle_shadows == other.shadow_particle_shadows
            && self.ssro_sample_count == other.ssro_sample_count
            && near(self.grass_lod, other.grass_lod)
            && near(self.lod_scale, other.lod_scale)
            && self.tree_tessellation_enabled == other.tree_tessellation_enabled
            && self.damage_models_enabled == other.damage_models_enabled
            && self.vehicle_hd_count == other.vehicle_hd_count
            && self.water_reflection_ssr == other.water_reflection_ssr
            && self.water_reflection_res == other.water_reflection_res
            && self.volumetrics_raymarch_resolution_unclamped
                == other.volumetrics_raymarch_resolution_unclamped
            && self.decoration_resolution_shift == other.decoration_resolution_shift
            && near(self.manual_mip_bias, other.manual_mip_bias)
            && self.anisotropic_filtering == other.anisotropic_filtering
            && self.motion_blur == other.motion_blur
            && self.map_msaa == other.map_msaa
            && self.ps5_pro_tiers == other.ps5_pro_tiers
            && self.gi_tier == other.gi_tier
            && self.rt_tier == other.rt_tier
            && self.shadow_tier == other.shadow_tier
            && self.fog_tier == other.fog_tier
            && self.visual_tier_scale == other.visual_tier_scale
    }
}

/// One preset's values.
pub struct Values {
    pub console: Console,
    pub resolution: Resolution,
    pub render_scale_pct: u32,
    pub ray_tracing: bool,
    pub upscaler: Upscaler,
    pub graphics: Graphics,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GraphicsPreset {
    Lowest,
    SeriesS,
    Medium,
    #[default]
    SeriesX,
    Ps5Pro,
    Ultra,
    /// The values match no preset.
    Custom,
}

impl GraphicsPreset {
    /// The presets one click applies, lowest to highest.
    pub const ALL: [GraphicsPreset; 6] = [
        GraphicsPreset::Lowest,
        GraphicsPreset::SeriesS,
        GraphicsPreset::Medium,
        GraphicsPreset::SeriesX,
        GraphicsPreset::Ps5Pro,
        GraphicsPreset::Ultra,
    ];

    pub fn label(self) -> &'static str {
        match self {
            GraphicsPreset::Lowest => "Lowest",
            GraphicsPreset::SeriesS => "Series S",
            GraphicsPreset::Medium => "Medium",
            GraphicsPreset::SeriesX => "Series X",
            GraphicsPreset::Ps5Pro => "PS5 Pro",
            GraphicsPreset::Ultra => "Ultra",
            GraphicsPreset::Custom => "Custom",
        }
    }

    /// One line on what the preset is for.
    pub fn blurb(self) -> &'static str {
        match self {
            GraphicsPreset::Lowest => {
                "720p output with ray tracing off and minimum detail. Lowest GPU/VRAM load; flat ambient lighting."
            }
            GraphicsPreset::SeriesS => {
                "Xbox Series S profile: 1080p output (720p internal). Saves ~1 GB VRAM and ~1.3 ms GPU; best for 8-12 GB cards."
            }
            GraphicsPreset::Medium => {
                "1440p output (960p internal) with Series X lighting and trimmed detail. Balanced GPU headroom."
            }
            GraphicsPreset::SeriesX => {
                "Xbox Series X baseline: 4K output (1440p internal) with full ray tracing and balanced CPU/GPU load."
            }
            GraphicsPreset::Ps5Pro => {
                "Hardened PS5 Pro tiers: BVH Ultra, High GI/reflections/shadows, enlarged render pools. Low GPU cost (+0.3-1 ms), +0.4-0.8 GB VRAM, high visual upgrade."
            }
            GraphicsPreset::Ultra => {
                "4K output (1440p internal) with all settings.xml detail at maximum. Negligible GPU cost on RTX 50-series; lodScale 1.3 adds ~450 CPU draws in cities."
            }
            GraphicsPreset::Custom => "Modified from the presets above. Choose a preset to reset.",
        }
    }

    /// The preset's values; `None` for [`GraphicsPreset::Custom`].
    pub fn values_opt(self) -> Option<Values> {
        (self != GraphicsPreset::Custom).then(|| self.values())
    }

    /// The preset's values (Custom: Series X's).
    pub fn values(self) -> Values {
        let wr = WaterReflectionRes::R512;
        match self {
            GraphicsPreset::Lowest => Values {
                console: Console::SeriesS,
                resolution: Resolution::R720,
                render_scale_pct: 67,
                ray_tracing: false,
                upscaler: Upscaler::Title,
                graphics: Graphics {
                    rt_dynamic_shadows: false,
                    rt_lod_light_shadows: false,
                    shadow_alpha_tinted_shadows: false,
                    shadow_long_shadows: false,
                    shadow_particle_shadows: false,
                    ssro_sample_count: 0,
                    grass_lod: 0.5,
                    lod_scale: 0.7,
                    tree_tessellation_enabled: false,
                    damage_models_enabled: false,
                    vehicle_hd_count: 0,
                    water_reflection_ssr: false,
                    water_reflection_res: WaterReflectionRes::R256,
                    volumetrics_raymarch_resolution_unclamped: false,
                    decoration_resolution_shift: 2,
                    manual_mip_bias: -2.0,
                    anisotropic_filtering: AnisotropicFiltering::Off,
                    motion_blur: false,
                    map_msaa: false,
                    ps5_pro_tiers: false,
                    gi_tier: GiTier::Default,
                    rt_tier: RtTier::Default,
                    shadow_tier: ShadowTier::Default,
                    fog_tier: FogTier::Default,
                    visual_tier_scale: VisualTierScale::Default,
                },
            },
            GraphicsPreset::SeriesS => Values {
                console: Console::SeriesS,
                resolution: Resolution::R1080,
                render_scale_pct: 67,
                ray_tracing: true,
                upscaler: Upscaler::Title,
                graphics: Graphics {
                    rt_dynamic_shadows: true,
                    rt_lod_light_shadows: false,
                    shadow_alpha_tinted_shadows: false,
                    shadow_long_shadows: false,
                    shadow_particle_shadows: true,
                    ssro_sample_count: 2,
                    grass_lod: 0.8,
                    lod_scale: 1.0,
                    tree_tessellation_enabled: false,
                    damage_models_enabled: true,
                    vehicle_hd_count: 0,
                    water_reflection_ssr: true,
                    water_reflection_res: wr,
                    volumetrics_raymarch_resolution_unclamped: false,
                    decoration_resolution_shift: 1,
                    manual_mip_bias: -1.5,
                    anisotropic_filtering: AnisotropicFiltering::X4,
                    motion_blur: true,
                    map_msaa: false,
                    ps5_pro_tiers: false,
                    gi_tier: GiTier::Default,
                    rt_tier: RtTier::Default,
                    shadow_tier: ShadowTier::Default,
                    fog_tier: FogTier::Default,
                    visual_tier_scale: VisualTierScale::Default,
                },
            },
            GraphicsPreset::Medium => Values {
                console: Console::SeriesX,
                resolution: Resolution::R1440,
                render_scale_pct: 67,
                ray_tracing: true,
                upscaler: Upscaler::Title,
                graphics: Graphics {
                    rt_dynamic_shadows: true,
                    rt_lod_light_shadows: false,
                    shadow_alpha_tinted_shadows: true,
                    shadow_long_shadows: false,
                    shadow_particle_shadows: true,
                    ssro_sample_count: 2,
                    grass_lod: 0.9,
                    lod_scale: 1.0,
                    tree_tessellation_enabled: false,
                    damage_models_enabled: true,
                    vehicle_hd_count: 1,
                    water_reflection_ssr: true,
                    water_reflection_res: wr,
                    volumetrics_raymarch_resolution_unclamped: false,
                    decoration_resolution_shift: 0,
                    manual_mip_bias: -0.5,
                    anisotropic_filtering: AnisotropicFiltering::X8,
                    motion_blur: true,
                    map_msaa: false,
                    ps5_pro_tiers: false,
                    gi_tier: GiTier::Default,
                    rt_tier: RtTier::Default,
                    shadow_tier: ShadowTier::Default,
                    fog_tier: FogTier::Default,
                    visual_tier_scale: VisualTierScale::Default,
                },
            },
            GraphicsPreset::SeriesX | GraphicsPreset::Custom => Values {
                console: Console::SeriesX,
                resolution: Resolution::R2160,
                render_scale_pct: 67,
                ray_tracing: true,
                upscaler: Upscaler::Title,
                graphics: Graphics {
                    rt_dynamic_shadows: true,
                    rt_lod_light_shadows: false,
                    shadow_alpha_tinted_shadows: true,
                    shadow_long_shadows: false,
                    shadow_particle_shadows: true,
                    ssro_sample_count: 2,
                    grass_lod: 1.0,
                    lod_scale: 1.0,
                    tree_tessellation_enabled: false,
                    damage_models_enabled: true,
                    vehicle_hd_count: 2,
                    water_reflection_ssr: true,
                    water_reflection_res: wr,
                    volumetrics_raymarch_resolution_unclamped: false,
                    decoration_resolution_shift: 0,
                    manual_mip_bias: 0.0,
                    anisotropic_filtering: AnisotropicFiltering::X16,
                    motion_blur: true,
                    map_msaa: false,
                    ps5_pro_tiers: false,
                    gi_tier: GiTier::Default,
                    rt_tier: RtTier::Default,
                    shadow_tier: ShadowTier::Default,
                    fog_tier: FogTier::Default,
                    visual_tier_scale: VisualTierScale::Default,
                },
            },
            GraphicsPreset::Ps5Pro => Values {
                console: Console::SeriesX,
                resolution: Resolution::R2160,
                render_scale_pct: 67,
                ray_tracing: true,
                upscaler: Upscaler::Title,
                graphics: Graphics {
                    rt_dynamic_shadows: true,
                    rt_lod_light_shadows: true,
                    shadow_alpha_tinted_shadows: true,
                    shadow_long_shadows: true,
                    shadow_particle_shadows: true,
                    ssro_sample_count: 2,
                    grass_lod: 1.0,
                    lod_scale: 1.0,
                    tree_tessellation_enabled: false,
                    damage_models_enabled: true,
                    vehicle_hd_count: 2,
                    water_reflection_ssr: true,
                    water_reflection_res: wr,
                    volumetrics_raymarch_resolution_unclamped: false,
                    decoration_resolution_shift: 0,
                    manual_mip_bias: 0.0,
                    anisotropic_filtering: AnisotropicFiltering::X16,
                    motion_blur: true,
                    map_msaa: true,
                    ps5_pro_tiers: true,
                    gi_tier: GiTier::Default,
                    rt_tier: RtTier::Default,
                    shadow_tier: ShadowTier::Default,
                    fog_tier: FogTier::Default,
                    visual_tier_scale: VisualTierScale::Default,
                },
            },
            GraphicsPreset::Ultra => Values {
                console: Console::SeriesX,
                resolution: Resolution::R2160,
                // The most the title's memory takes at this output.
                render_scale_pct: 67,
                ray_tracing: true,
                upscaler: Upscaler::Title,
                graphics: Graphics {
                    rt_dynamic_shadows: true,
                    rt_lod_light_shadows: true,
                    shadow_alpha_tinted_shadows: true,
                    shadow_long_shadows: true,
                    shadow_particle_shadows: true,
                    ssro_sample_count: 4,
                    grass_lod: 1.5,
                    lod_scale: 1.3,
                    tree_tessellation_enabled: true,
                    damage_models_enabled: true,
                    vehicle_hd_count: 4,
                    water_reflection_ssr: true,
                    water_reflection_res: WaterReflectionRes::R1024,
                    volumetrics_raymarch_resolution_unclamped: true,
                    decoration_resolution_shift: 0,
                    manual_mip_bias: 0.0,
                    anisotropic_filtering: AnisotropicFiltering::X16,
                    motion_blur: false,
                    map_msaa: true,
                    ps5_pro_tiers: false,
                    gi_tier: GiTier::Default,
                    rt_tier: RtTier::Default,
                    shadow_tier: ShadowTier::Default,
                    fog_tier: FogTier::Default,
                    visual_tier_scale: VisualTierScale::Default,
                },
            },
        }
    }

    /// Sets what the preset covers in `s`; the frame cap, VSync, overlay,
    /// paths and every other choice stay. Custom changes nothing.
    pub fn apply(self, s: &mut Settings) {
        let Some(v) = self.values_opt() else { return };
        s.console = v.console;
        s.resolution = v.resolution;
        s.render_scale_pct = v.render_scale_pct;
        s.ray_tracing = v.ray_tracing;
        s.upscaler = v.upscaler;
        s.graphics = v.graphics;
    }

    /// Whether `s` holds exactly this preset's values.
    pub fn matches(self, s: &Settings) -> bool {
        let Some(v) = self.values_opt() else {
            return false;
        };
        v.resolution.size() == Some(s.display_size())
            && s.console == v.console
            && s.render_scale_pct() == v.render_scale_pct
            && s.ray_tracing == v.ray_tracing
            && s.upscaler == v.upscaler
            && s.graphics.same_as(&v.graphics)
    }

    /// The preset `s` holds, or Custom.
    pub fn detect(s: &Settings) -> GraphicsPreset {
        GraphicsPreset::ALL
            .into_iter()
            .find(|p| p.matches(s))
            .unwrap_or(GraphicsPreset::Custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn applied(p: GraphicsPreset) -> Settings {
        let mut s = Settings::default();
        p.apply(&mut s);
        s
    }

    #[test]
    fn every_preset_applies_and_is_detected_back() {
        for p in GraphicsPreset::ALL {
            let s = applied(p);
            assert_eq!(GraphicsPreset::detect(&s), p, "{p:?}");
            for other in GraphicsPreset::ALL {
                assert_eq!(other.matches(&s), other == p, "{p:?} vs {other:?}");
            }
        }
        assert!(!GraphicsPreset::Custom.matches(&Settings::default()));
    }

    #[test]
    fn presets_survive_the_settings_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(crate::config::FILE);
        for p in GraphicsPreset::ALL {
            let s = applied(p);
            s.save(&path).unwrap();
            let back = Settings::load(&path).unwrap();
            assert_eq!(back, s, "{p:?}");
            assert_eq!(GraphicsPreset::detect(&back), p, "{p:?}");
        }
    }

    #[test]
    fn editing_any_control_makes_it_custom() {
        let base = applied(GraphicsPreset::SeriesX);
        let edits: [fn(&mut Settings); 14] = [
            |s| s.graphics.grass_lod = 0.9,
            |s| s.graphics.lod_scale = 1.1,
            |s| s.graphics.motion_blur = false,
            |s| s.graphics.map_msaa = true,
            |s| s.graphics.ssro_sample_count = 4,
            |s| s.graphics.vehicle_hd_count = 3,
            |s| s.graphics.manual_mip_bias = -0.25,
            |s| s.graphics.water_reflection_res = WaterReflectionRes::R1024,
            |s| s.graphics.decoration_resolution_shift = 1,
            |s| s.render_scale_pct = 50,
            |s| s.upscaler = Upscaler::FidelityFx,
            |s| s.ray_tracing = false,
            |s| s.resolution = Resolution::R1440,
            |s| s.console = Console::SeriesS,
        ];
        for (i, edit) in edits.iter().enumerate() {
            let mut s = base.clone();
            edit(&mut s);
            assert_eq!(GraphicsPreset::detect(&s), GraphicsPreset::Custom, "{i}");
        }
        // Settings a preset leaves alone do not leave the preset.
        let mut s = base.clone();
        s.fps = crate::config::FpsCap::Unlimited;
        s.fps_overlay = false;
        s.compile_threads = 3;
        s.apply_game_settings = false;
        assert_eq!(GraphicsPreset::detect(&s), GraphicsPreset::SeriesX);
        // A custom size that is a preset's size is that preset's.
        let mut s = base.clone();
        s.resolution = Resolution::Custom;
        s.custom_width = 3840;
        s.custom_height = 2160;
        assert_eq!(GraphicsPreset::detect(&s), GraphicsPreset::SeriesX);
    }

    #[test]
    fn series_x_is_the_default() {
        assert_eq!(GraphicsPreset::default(), GraphicsPreset::SeriesX);
        assert_eq!(
            GraphicsPreset::detect(&Settings::default()),
            GraphicsPreset::SeriesX
        );
        assert_eq!(
            Graphics::default(),
            GraphicsPreset::SeriesX.values().graphics
        );
    }

    #[test]
    fn lowest_values() {
        let s = applied(GraphicsPreset::Lowest);
        assert_eq!(s.display_size(), (1280, 720));
        assert_eq!(s.render_scale_pct, 67);
        assert!(!s.ray_tracing);
        assert_eq!(s.console, Console::SeriesS);
        assert_eq!(s.upscaler, Upscaler::Title);
        let g = s.graphics;
        assert!(!g.rt_dynamic_shadows && !g.rt_lod_light_shadows);
        assert!(!g.shadow_alpha_tinted_shadows && !g.shadow_long_shadows);
        assert!(!g.shadow_particle_shadows);
        assert_eq!(g.ssro_sample_count, 0);
        assert_eq!((g.grass_lod, g.lod_scale), (0.5, 0.7));
        assert!(!g.tree_tessellation_enabled && !g.damage_models_enabled);
        assert_eq!(g.vehicle_hd_count, 0);
        assert!(!g.water_reflection_ssr);
        assert_eq!(g.water_reflection_res.size(), (256, 128));
        assert!(!g.volumetrics_raymarch_resolution_unclamped);
        assert_eq!(g.decoration_resolution_shift, 2);
        assert_eq!(g.manual_mip_bias, -2.0);
        assert!(!g.motion_blur && !g.map_msaa);
    }

    #[test]
    fn series_s_values() {
        let s = applied(GraphicsPreset::SeriesS);
        assert_eq!(s.display_size(), (1920, 1080));
        assert_eq!(s.internal_size(), (1280, 720));
        assert!(s.ray_tracing);
        assert_eq!(s.console, Console::SeriesS);
        // The title's FidelityFX default renders black: Series S uses 6.
        assert_eq!(s.upscaler, Upscaler::Title);
        let g = s.graphics;
        assert!(g.rt_dynamic_shadows && !g.rt_lod_light_shadows);
        assert!(!g.shadow_alpha_tinted_shadows && !g.shadow_long_shadows);
        assert!(g.shadow_particle_shadows);
        assert_eq!(g.ssro_sample_count, 2);
        assert_eq!((g.grass_lod, g.lod_scale), (0.8, 1.0));
        assert!(!g.tree_tessellation_enabled && g.damage_models_enabled);
        assert_eq!(g.vehicle_hd_count, 0);
        assert!(g.water_reflection_ssr);
        assert_eq!(g.water_reflection_res.size(), (512, 256));
        assert_eq!(g.decoration_resolution_shift, 1);
        assert_eq!(g.manual_mip_bias, -1.5);
        assert!(g.motion_blur && !g.map_msaa && !g.ps5_pro_tiers);
    }

    #[test]
    fn medium_values() {
        let s = applied(GraphicsPreset::Medium);
        assert_eq!(s.display_size(), (2560, 1440));
        assert_eq!(s.render_scale_pct, 67);
        assert_eq!(s.console, Console::SeriesX);
        let g = s.graphics;
        assert!(g.shadow_alpha_tinted_shadows && !g.shadow_long_shadows);
        assert_eq!((g.grass_lod, g.lod_scale), (0.9, 1.0));
        assert_eq!(g.vehicle_hd_count, 1);
        assert_eq!(g.decoration_resolution_shift, 0);
        assert_eq!(g.manual_mip_bias, -0.5);
        assert!(g.motion_blur);
    }

    #[test]
    fn series_x_values() {
        let s = applied(GraphicsPreset::SeriesX);
        assert_eq!(s.display_size(), (3840, 2160));
        assert_eq!(s.internal_size(), (2560, 1440));
        assert_eq!(s.console, Console::SeriesX);
        let g = s.graphics;
        assert!(g.rt_dynamic_shadows && !g.rt_lod_light_shadows);
        assert!(g.shadow_alpha_tinted_shadows && !g.shadow_long_shadows);
        assert!(g.shadow_particle_shadows);
        assert_eq!(g.ssro_sample_count, 2);
        assert_eq!((g.grass_lod, g.lod_scale), (1.0, 1.0));
        assert!(!g.tree_tessellation_enabled && g.damage_models_enabled);
        assert_eq!(g.vehicle_hd_count, 2);
        assert_eq!(g.water_reflection_res.size(), (512, 256));
        assert_eq!(g.decoration_resolution_shift, 0);
        assert_eq!(g.manual_mip_bias, 0.0);
        assert!(g.motion_blur && !g.map_msaa && !g.ps5_pro_tiers);
    }

    #[test]
    fn ps5_pro_values() {
        let s = applied(GraphicsPreset::Ps5Pro);
        assert_eq!(s.display_size(), (3840, 2160));
        assert_eq!(s.internal_size(), (2560, 1440));
        assert_eq!(s.render_scale_pct, 67);
        assert_eq!(s.console, Console::SeriesX);
        assert!(s.ray_tracing);
        assert_eq!(s.upscaler, Upscaler::Title);
        let g = s.graphics;
        assert!(g.ps5_pro_tiers);
        assert!(g.rt_dynamic_shadows && g.rt_lod_light_shadows);
        assert!(g.shadow_alpha_tinted_shadows && g.shadow_long_shadows);
        assert!(g.shadow_particle_shadows);
        assert_eq!(g.ssro_sample_count, 2);
        assert_eq!((g.grass_lod, g.lod_scale), (1.0, 1.0));
        assert!(!g.tree_tessellation_enabled && g.damage_models_enabled);
        assert_eq!(g.vehicle_hd_count, 2);
        assert!(g.water_reflection_ssr);
        assert_eq!(g.water_reflection_res.size(), (512, 256));
        assert!(!g.volumetrics_raymarch_resolution_unclamped);
        assert_eq!(g.decoration_resolution_shift, 0);
        assert_eq!(g.manual_mip_bias, 0.0);
        assert_eq!(g.anisotropic_filtering, AnisotropicFiltering::X16);
        assert!(g.motion_blur && g.map_msaa);
        // Switching to another preset clears ps5_pro_tiers.
        let mut back = s;
        GraphicsPreset::SeriesX.apply(&mut back);
        assert!(!back.graphics.ps5_pro_tiers);
    }

    #[test]
    fn ultra_values() {
        let s = applied(GraphicsPreset::Ultra);
        assert_eq!(s.display_size(), (3840, 2160));
        assert_eq!(s.render_scale_pct, 67);
        assert_eq!(s.internal_size(), (2560, 1440), "what its memory takes");
        // Native 4K is a choice of its own: it needs a larger card.
        let native = Settings {
            render_scale_pct: 100,
            ..s.clone()
        };
        assert_eq!(GraphicsPreset::detect(&native), GraphicsPreset::Custom);
        assert_eq!(native.internal_size(), (3840, 2160));
        let g = s.graphics;
        assert!(g.rt_lod_light_shadows && g.shadow_long_shadows);
        assert_eq!(g.ssro_sample_count, 4);
        assert_eq!((g.grass_lod, g.lod_scale), (1.5, 1.3));
        assert!(g.tree_tessellation_enabled);
        assert_eq!(g.vehicle_hd_count, 4);
        assert_eq!(g.water_reflection_res.size(), (1024, 512));
        assert!(g.volumetrics_raymarch_resolution_unclamped);
        assert!(!g.motion_blur && g.map_msaa);
    }

    #[test]
    fn a_preset_keeps_the_choices_it_does_not_cover() {
        let mut s = Settings {
            game_dir: r"D:\Games\Title".into(),
            fps: crate::config::FpsCap::Fps120,
            fps_overlay: false,
            extra_env: "VICTORY_X=1".into(),
            ..Settings::default()
        };
        GraphicsPreset::Lowest.apply(&mut s);
        assert_eq!(s.game_dir, r"D:\Games\Title");
        assert_eq!(s.fps, crate::config::FpsCap::Fps120);
        assert!(!s.fps_overlay);
        assert_eq!(s.extra_env, "VICTORY_X=1");
        GraphicsPreset::Custom.apply(&mut s);
        assert_eq!(GraphicsPreset::detect(&s), GraphicsPreset::Lowest);
    }
}
