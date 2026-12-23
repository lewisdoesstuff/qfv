//! What does not need the library: the switches, which DLSS mode a title's
//! render and output sizes call for, the FidelityFX flags and the Vulkan
//! layouts Streamline is told, and the camera constants built from what an
//! upscaling names.
//!
//! Ported from SandBar's D3D12 integration (`sandbar/main`
//! `crates/victory-gpu/src/streamline/plan.rs`, GPL-3.0): the modes, presets,
//! constants, jitter and motion-vector conventions unchanged; its D3D12
//! resource states replaced by Vulkan layouts.

use super::abi;

/// `VICTORY_DLSS_MODE`: the render scale asked for (the title's renderer is
/// patched to it, see the app's `native_1440p::prepare_upscaler`), named as
/// DLSS names its modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Dlaa,
    Quality,
    Balanced,
    Performance,
    UltraPerformance,
}

impl Mode {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name.trim().to_ascii_lowercase().as_str() {
            "dlaa" | "native" => Mode::Dlaa,
            "quality" => Mode::Quality,
            "balanced" => Mode::Balanced,
            "performance" => Mode::Performance,
            "ultraperformance" | "ultra-performance" | "ultra_performance" => {
                Mode::UltraPerformance
            }
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Dlaa => "dlaa",
            Mode::Quality => "quality",
            Mode::Balanced => "balanced",
            Mode::Performance => "performance",
            Mode::UltraPerformance => "ultraperformance",
        }
    }

    /// The render size over the output size (DLSS's ratios).
    pub fn scale(self) -> f32 {
        match self {
            Mode::Dlaa => 1.0,
            Mode::Quality => 2.0 / 3.0,
            Mode::Balanced => 0.58,
            Mode::Performance => 0.5,
            Mode::UltraPerformance => 1.0 / 3.0,
        }
    }

    /// The FidelityFX quality mode of the same ratio (native AA, quality,
    /// balanced, performance, ultra performance), which the title notes.
    pub fn ffx_mode(self) -> u8 {
        match self {
            Mode::Dlaa => 0,
            Mode::Quality => 1,
            Mode::Balanced => 2,
            Mode::Performance => 3,
            Mode::UltraPerformance => 4,
        }
    }

    /// The `sl::DLSSMode` of the same ratio.
    pub fn sl_mode(self) -> u32 {
        match self {
            Mode::Dlaa => abi::DLSS_DLAA,
            Mode::Quality => abi::DLSS_MAX_QUALITY,
            Mode::Balanced => abi::DLSS_BALANCED,
            Mode::Performance => abi::DLSS_MAX_PERFORMANCE,
            Mode::UltraPerformance => abi::DLSS_ULTRA_PERFORMANCE,
        }
    }

    /// The mode the title has room for. Its memory is laid out for its own
    /// scene size (Series S 1280x720, Series X 2560x1440: 2/3 of the output),
    /// and a larger scene does not fit: its allocator fails on a render
    /// target of that size during loading and stops the title at its
    /// fatal-error break (0x80000003, #663, with or without
    /// frame generation): 0x882000 bytes for Series S at 1080p, 0x1fe0000
    /// (3840x2176 R11G11B10) for Series X at 2160p. DLAA's scene is the
    /// output's full size, so it runs only where that is no larger than the
    /// title's own (`full_size_fits`: Series X with the 1440p output), and
    /// at Quality's scale (the title's own, 2/3) everywhere else.
    pub fn for_scene(self, full_size_fits: bool) -> Self {
        if !full_size_fits && self == Mode::Dlaa {
            Mode::Quality
        } else {
            self
        }
    }

    /// The render size the title makes of `output` at this scale (it
    /// truncates, as the title's own sizing code does).
    pub fn render_size(self, output: [u32; 2]) -> [u32; 2] {
        output.map(|v| (v as f32 * self.scale()) as u32)
    }

    /// The mode whose scene for `output` is `size` (within a pixel), if one is.
    pub fn of_size(size: [u32; 2], output: [u32; 2]) -> Option<Self> {
        [
            Mode::Dlaa,
            Mode::Quality,
            Mode::Balanced,
            Mode::Performance,
            Mode::UltraPerformance,
        ]
        .into_iter()
        .find(|m| {
            m.render_size(output)
                .iter()
                .zip(size)
                .all(|(a, b)| a.abs_diff(b) <= 1)
        })
    }

    /// This mode, or the one the console's title takes in its place: on
    /// Series S, DLAA is quality. The Series S title renders its scene at
    /// 1280x720 for its 1920x1080 picture (quality's scale). With the scene
    /// at DLAA's 1920x1080 it stops on a check during the boot screens
    /// (0x80000003 at its fatal-error break), its registers there the same each time
    /// (a 0x882000-byte request, 64 KiB aligned), whether DLSS asked for
    /// that scale or frame generation alone kept the scene at the picture's
    /// size: issues #308, #331, #663, #707 and #710, with and without FSR 3
    /// frame generation (#663's same start at quality went on).
    pub fn on_console(self, series_s: bool) -> Self {
        if series_s && self == Mode::Dlaa {
            Mode::Quality
        } else {
            self
        }
    }
}

/// The one render size DLSS answered for every mode, if it answered the same for all.
/// A driver-side DLSS override (the NVIDIA App's) does that: on an RTX 3060 with the
/// override at ultra performance, 640x360 for a 1920x1080 output, as optimal, minimum
/// and maximum alike, so no other scene size is taken.
pub fn one_size_for_all(sizes: &[(u32, Option<[u32; 2]>)]) -> Option<[u32; 2]> {
    let first = sizes.first()?.1?;
    (sizes.len() > 1 && sizes.iter().all(|s| s.1 == Some(first))).then_some(first)
}

/// `VICTORY_DLSS_PRESET=auto`: not a `sl::DLSSPreset` but a promise to name
/// one per the mode actually taken ([`resolve`]).
pub const AUTO: u32 = u32::MAX;

/// The default SR preset when `VICTORY_DLSS_PRESET` is unset: Preset K
/// (Transformer). Cuts DLSS GPU time by ~0.6 ms at 4K Performance compared
/// with Streamline's default (Preset M in Performance mode).
pub const DEFAULT_PRESET: u32 = 11;

/// `VICTORY_DLSS_PRESET`: the DLSS model for every mode (`sl::DLSSPreset`),
/// or [`AUTO`] to pick it by the mode.
pub fn preset(name: &str) -> Option<u32> {
    Some(match name.trim().to_ascii_lowercase().as_str() {
        "" | "default" => 0,
        "auto" | "recommended" => AUTO,
        "e" => 5,
        "f" => 6,
        "j" => 10,
        "k" => 11,
        "l" => 12,
        "m" => 13,
        _ => return None,
    })
}

/// The model to hand to Streamline for `mode` (`sl::DLSSMode`): `asked`
/// itself, or, for [`AUTO`], what NVIDIA's own recommendation names per
/// mode — `M` for performance, `L` for ultra performance, `K` for the rest.
/// `M` and `L` are the DLSS 4.5 models, whose extra tensor work is free on
/// cards with native FP8 (RTX 40 and later) and is not on the ones before,
/// which is why `default` (what the game ships) is left alone.
pub fn resolve(asked: u32, mode: u32) -> u32 {
    if asked != AUTO {
        return asked;
    }
    match mode {
        abi::DLSS_MAX_PERFORMANCE => 13,
        abi::DLSS_ULTRA_PERFORMANCE => 12,
        _ => 11,
    }
}

/// What the log calls a preset number: the letter the variable takes.
pub fn preset_name(asked: u32) -> &'static str {
    match asked {
        0 => "default",
        5 => "e",
        6 => "f",
        10 => "j",
        11 => "k",
        12 => "l",
        13 => "m",
        AUTO => "auto",
        _ => "?",
    }
}

/// The name of a `sl::DLSSMode`.
pub fn sl_mode_name(mode: u32) -> &'static str {
    match mode {
        abi::DLSS_OFF => "off",
        abi::DLSS_MAX_PERFORMANCE => "performance",
        abi::DLSS_BALANCED => "balanced",
        abi::DLSS_MAX_QUALITY => "quality",
        abi::DLSS_ULTRA_PERFORMANCE => "ultra performance",
        abi::DLSS_ULTRA_QUALITY => "ultra quality",
        abi::DLSS_DLAA => "DLAA",
        _ => "?",
    }
}

/// The DLSS modes tried for a render size, largest render size first.
pub const MODES: [u32; 6] = [
    abi::DLSS_DLAA,
    abi::DLSS_ULTRA_QUALITY,
    abi::DLSS_MAX_QUALITY,
    abi::DLSS_BALANCED,
    abi::DLSS_MAX_PERFORMANCE,
    abi::DLSS_ULTRA_PERFORMANCE,
];

/// The DLSS mode for a title that renders `render` for an output of
/// `output`: of the modes whose optimal render size (`optimal`, from the
/// library) holds `render` (DLSS makes its feature for that size and takes
/// smaller ones as a sub-rectangle), the one with the smallest.
pub fn pick_mode(
    render: [u32; 2],
    output: [u32; 2],
    optimal: impl Fn(u32) -> Option<[u32; 2]>,
) -> Option<u32> {
    if render[0] == 0 || render[1] == 0 || render[0] > output[0] || render[1] > output[1] {
        return None;
    }
    MODES
        .iter()
        .filter_map(|&mode| optimal(mode).map(|size| (mode, size)))
        .filter(|&(_, size)| {
            size[0] >= render[0]
                && size[1] >= render[1]
                && size[0] <= output[0]
                && size[1] <= output[1]
        })
        .min_by_key(|&(_, size)| u64::from(size[0]) * u64::from(size[1]))
        .map(|(mode, _)| mode)
}

// FidelityFX API upscale flags (`FFX_UPSCALE_ENABLE_*`).
pub const FFX_HIGH_DYNAMIC_RANGE: u32 = 1 << 0;
pub const FFX_DISPLAY_RESOLUTION_MOTION_VECTORS: u32 = 1 << 1;
pub const FFX_MOTION_VECTORS_JITTER_CANCELLATION: u32 = 1 << 2;
pub const FFX_DEPTH_INVERTED: u32 = 1 << 3;
pub const FFX_DEPTH_INFINITE: u32 = 1 << 4;
pub const FFX_AUTO_EXPOSURE: u32 = 1 << 5;

/// `VkImageLayout`s (the raw values): under vk every title image lives in
/// `GENERAL`; DLSS's inputs are read in `SHADER_READ_ONLY_OPTIMAL`, its
/// output written in `GENERAL` (a storage image), and `sl::Resource::state`
/// names the layout each is in when the evaluation runs.
pub const LAYOUT_GENERAL: u32 = 1;
pub const LAYOUT_SHADER_READ_ONLY: u32 = 5;

/// The layout DLSS is told an input is in (and that it is put in for the
/// evaluation): read-only, whatever FidelityFX state the title named.
pub fn input_layout(_ffx_state: u32) -> u32 {
    LAYOUT_SHADER_READ_ONLY
}

/// The layout DLSS is told the output is in: `GENERAL`, which a storage
/// write needs.
pub fn output_layout(_ffx_state: u32) -> u32 {
    LAYOUT_GENERAL
}

/// FidelityFX's `GETJITTERPHASECOUNT` answer for a render width and an
/// output width: 8 times the square of the upscale ratio (the SDK's
/// `ffxFsr3GetJitterPhaseCount`), at least 1, so the title's divisions by it
/// never meet a zero at any DLSS scale (1/3 gives 72, 1/2 gives 32).
pub fn jitter_phase_count(render_width: u32, display_width: u32) -> i32 {
    if render_width == 0 || display_width == 0 {
        return 8;
    }
    let ratio = display_width as f32 / render_width as f32;
    ((8.0 * ratio * ratio) as i32).max(1)
}

/// What an upscaling says of the camera, and of how to read its inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub jitter: [f32; 2],
    /// Multiplies the motion vectors into render pixels (FidelityFX).
    pub motion_scale: [f32; 2],
    pub render: [u32; 2],
    pub output: [u32; 2],
    pub near: f32,
    pub far: f32,
    pub fov_y: f32,
    pub reset: bool,
    /// The context's creation flags (`FFX_*` above).
    pub flags: u32,
}

impl Camera {
    pub fn depth_inverted(&self) -> bool {
        self.flags & FFX_DEPTH_INVERTED != 0
    }

    pub fn display_motion_vectors(&self) -> bool {
        self.flags & FFX_DISPLAY_RESOLUTION_MOTION_VECTORS != 0
    }

    /// The camera with its nearer plane as the near one. FidelityFX takes
    /// the two distances in either order (its upscaler reads the smaller as
    /// the near plane and lets the inverted-depth flag say which end of the
    /// depth range it is), and the title, whose depth is inverted, names the
    /// far plane first (near 10000, far 0.15 in the first dispatch of
    /// 2026-11-26). Streamline's constants name them as they are.
    pub fn planes_in_order(&self) -> Camera {
        let mut camera = *self;
        if self.near > self.far && self.far > 0.0 {
            (camera.near, camera.far) = (self.far, self.near);
        }
        camera
    }

    /// The size the motion vectors cover.
    pub fn motion_size(&self) -> [u32; 2] {
        if self.display_motion_vectors() {
            self.output
        } else {
            self.render
        }
    }

    /// Streamline's motion vector scale: it multiplies by the render size
    /// itself before handing the scale to DLSS, which then gets FidelityFX's
    /// scale back.
    pub fn mvec_scale(&self, multiplier: [f32; 2]) -> [f32; 2] {
        let size = self.motion_size();
        [0, 1].map(|i| self.motion_scale[i] * multiplier[i] / size[i].max(1) as f32)
    }

    /// The common constants of a frame. The title names no camera matrices:
    /// the projection is made of the field of view, the aspect and the depth
    /// range it gives; camera motion is in the motion vectors, so the
    /// clip-to-previous-clip matrices stay the identity and the camera stands
    /// at the origin looking down +z.
    pub fn constants(
        &self,
        jitter_multiplier: [f32; 2],
        mvec_multiplier: [f32; 2],
    ) -> abi::Constants {
        let aspect = self.render[0].max(1) as f32 / self.render[1].max(1) as f32;
        let view_to_clip = projection(
            self.near,
            self.far,
            self.fov_y,
            aspect,
            self.depth_inverted(),
        );
        let clip_to_view = invert(&view_to_clip).unwrap_or(IDENTITY);
        abi::Constants {
            base: abi::BaseStructure::new(abi::CONSTANTS, 2),
            camera_view_to_clip: view_to_clip,
            clip_to_camera_view: clip_to_view,
            clip_to_lens_clip: IDENTITY,
            clip_to_prev_clip: IDENTITY,
            prev_clip_to_clip: IDENTITY,
            jitter_offset: [
                self.jitter[0] * jitter_multiplier[0],
                self.jitter[1] * jitter_multiplier[1],
            ],
            mvec_scale: self.mvec_scale(mvec_multiplier),
            camera_pinhole_offset: [0.0, 0.0],
            camera_pos: [0.0, 0.0, 0.0],
            camera_up: [0.0, 1.0, 0.0],
            camera_right: [1.0, 0.0, 0.0],
            camera_fwd: [0.0, 0.0, 1.0],
            camera_near: self.near,
            camera_far: self.far,
            camera_fov: self.fov_y,
            camera_aspect_ratio: aspect,
            motion_vectors_invalid_value: 0.0,
            depth_inverted: abi::boolean(self.depth_inverted()),
            camera_motion_included: abi::TRUE,
            motion_vectors_3d: abi::FALSE,
            reset: abi::boolean(self.reset && reset_passed()),
            orthographic_projection: abi::FALSE,
            motion_vectors_dilated: abi::FALSE,
            motion_vectors_jittered: abi::boolean(
                self.flags & FFX_MOTION_VECTORS_JITTER_CANCELLATION != 0,
            ),
            min_relative_linear_depth_object_separation: 40.0,
        }
    }

    /// The constants of a Ray Reconstruction evaluation: [`Self::constants`]
    /// with the title's camera of `view` (RR reads world-space normals
    /// through `worldToView` and `viewToClip`): the right-handed projection
    /// of the view's scales ([`projection_rh`], the planes in order), its
    /// inverse, and the camera's position and axes. Forward is minus the
    /// view's third row (which points backward). Camera motion stays in the
    /// motion vectors (clip-to-previous-clip the identity), as for SR.
    pub fn constants_rr(
        &self,
        jitter_multiplier: [f32; 2],
        mvec_multiplier: [f32; 2],
        view: &super::rr::RrView,
    ) -> abi::Constants {
        let mut c = self.constants(jitter_multiplier, mvec_multiplier);
        let ordered = self.planes_in_order();
        let m = projection_rh(
            ordered.near,
            ordered.far,
            view.scale[0],
            view.scale[1],
            self.depth_inverted(),
        );
        c.camera_view_to_clip = m;
        c.clip_to_camera_view = invert(&m).unwrap_or(IDENTITY);
        c.camera_pos = view.pos;
        c.camera_right = view.vtw[0];
        c.camera_up = view.vtw[1];
        c.camera_fwd = view.vtw[2].map(|v| -v);
        c.camera_near = ordered.near;
        c.camera_far = ordered.far;
        c
    }
}

/// A right-handed view (the camera looks down −z) to clip, in Streamline's
/// layout (row vectors, rows as stored), for Ray Reconstruction: x and y
/// scaled by the title's own `sx`, `sy`; reversed Z (`inverted`) puts `near`
/// at depth 1 and `far` at 0; a far plane past 1e30 (or not finite, or not
/// past `near`) is at infinity. A view point at `z = −d` lands at clip
/// `z = −d·a + b`, `w = d`. SR keeps the left-handed [`projection`].
pub fn projection_rh(near: f32, far: f32, sx: f32, sy: f32, inverted: bool) -> abi::Float4x4 {
    let infinite = !far.is_finite() || far > 1e30 || far <= near;
    let (a, b) = match (inverted, infinite) {
        (true, false) => (near / (far - near), near * far / (far - near)),
        (true, true) => (0.0, near),
        (false, false) => (far / (near - far), near * far / (near - far)),
        (false, true) => (-1.0, -near),
    };
    [
        [sx, 0.0, 0.0, 0.0],
        [0.0, sy, 0.0, 0.0],
        [0.0, 0.0, a, -1.0],
        [0.0, 0.0, b, 0.0],
    ]
}

/// Main 12-12 (the user's DLSS brightness sawtooth: a jump, then a drift
/// over 8-18 frames, every 0.1-0.3 s; gone under the title's TAAU, not
/// changed by `VICTORY_DLSS_AUTO_EXPOSURE=1`): whether the title's history
/// reset reaches DLSS. `VICTORY_DLSS_RESET=0` keeps it from DLSS (a test
/// switch; how often the title asks is in the "DLSS: history resets" line).
pub fn reset_passed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DLSS_RESET").map_or(true, |v| v != "0"))
}

pub const IDENTITY: abi::Float4x4 = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// A left-handed perspective projection in Streamline's layout (row vectors,
/// rows as stored): depth 0 at `near` and 1 at `far`, or reversed; a far
/// plane past 1e30 (or not finite) is at infinity. Degenerate inputs give
/// the identity.
pub fn projection(near: f32, far: f32, fov_y: f32, aspect: f32, inverted: bool) -> abi::Float4x4 {
    if !(near > 0.0 && fov_y > 0.0 && fov_y < std::f32::consts::PI && aspect > 0.0) || near.is_nan()
    {
        return IDENTITY;
    }
    let y = 1.0 / (fov_y * 0.5).tan();
    let x = y / aspect;
    let infinite = !far.is_finite() || far > 1e30 || far <= near;
    let (a, b) = match (infinite, inverted) {
        (false, false) => (far / (far - near), -near * far / (far - near)),
        (false, true) => (near / (near - far), far * near / (far - near)),
        (true, false) => (1.0, -near),
        (true, true) => (0.0, near),
    };
    [
        [x, 0.0, 0.0, 0.0],
        [0.0, y, 0.0, 0.0],
        [0.0, 0.0, a, 1.0],
        [0.0, 0.0, b, 0.0],
    ]
}

/// A 4x4 inverse by cofactors; `None` if singular.
pub fn invert(m: &abi::Float4x4) -> Option<abi::Float4x4> {
    let a: [f64; 16] = std::array::from_fn(|i| f64::from(m[i / 4][i % 4]));
    let mut inv = [0f64; 16];
    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15]
        + a[9] * a[7] * a[14]
        + a[13] * a[6] * a[11]
        - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15]
        - a[8] * a[7] * a[14]
        - a[12] * a[6] * a[11]
        + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15]
        + a[8] * a[7] * a[13]
        + a[12] * a[5] * a[11]
        - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14]
        - a[8] * a[6] * a[13]
        - a[12] * a[5] * a[10]
        + a[12] * a[6] * a[9];
    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15]
        - a[9] * a[3] * a[14]
        - a[13] * a[2] * a[11]
        + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15]
        + a[8] * a[3] * a[14]
        + a[12] * a[2] * a[11]
        - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15]
        - a[8] * a[3] * a[13]
        - a[12] * a[1] * a[11]
        + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14]
        + a[8] * a[2] * a[13]
        + a[12] * a[1] * a[10]
        - a[12] * a[2] * a[9];
    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15]
        + a[5] * a[3] * a[14]
        + a[13] * a[2] * a[7]
        - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15]
        - a[4] * a[3] * a[14]
        - a[12] * a[2] * a[7]
        + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15]
        + a[4] * a[3] * a[13]
        + a[12] * a[1] * a[7]
        - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14]
        - a[4] * a[2] * a[13]
        - a[12] * a[1] * a[6]
        + a[12] * a[2] * a[5];
    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11]
        - a[5] * a[3] * a[10]
        - a[9] * a[2] * a[7]
        + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11]
        + a[4] * a[3] * a[10]
        + a[8] * a[2] * a[7]
        - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11]
        - a[4] * a[3] * a[9]
        - a[8] * a[1] * a[7]
        + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10]
        + a[4] * a[2] * a[9]
        + a[8] * a[1] * a[6]
        - a[8] * a[2] * a[5];
    let det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if det.abs() < 1e-30 || !det.is_finite() {
        return None;
    }
    Some(std::array::from_fn(|r| {
        std::array::from_fn(|c| (inv[r * 4 + c] / det) as f32)
    }))
}

/// `"x,y"` as two multipliers (`VICTORY_DLSS_JITTER`, `VICTORY_DLSS_MV`):
/// what a run may have to flip; unset or malformed is `[1, 1]`.
pub fn pair(value: Option<&str>) -> [f32; 2] {
    let Some(value) = value else {
        return [1.0, 1.0];
    };
    let mut parts = value.split(',').map(|p| p.trim().parse::<f32>());
    match (parts.next(), parts.next(), parts.next()) {
        (Some(Ok(x)), Some(Ok(y)), None) if x.is_finite() && y.is_finite() => [x, y],
        _ => [1.0, 1.0],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DLSS's optimal render sizes for a 2560x1440 output, as the 310 SDK
    /// reports them (ultra quality has none).
    fn optimal_1440p(mode: u32) -> Option<[u32; 2]> {
        Some(match mode {
            abi::DLSS_DLAA => [2560, 1440],
            abi::DLSS_MAX_QUALITY => [1707, 960],
            abi::DLSS_BALANCED => [1485, 835],
            abi::DLSS_MAX_PERFORMANCE => [1280, 720],
            abi::DLSS_ULTRA_PERFORMANCE => [853, 480],
            _ => return None,
        })
    }

    #[test]
    fn the_title_render_sizes_pick_their_mode() {
        let out = [2560, 1440];
        for (mode, sl) in [
            (Mode::Dlaa, abi::DLSS_DLAA),
            (Mode::Quality, abi::DLSS_MAX_QUALITY),
            (Mode::Balanced, abi::DLSS_BALANCED),
            (Mode::Performance, abi::DLSS_MAX_PERFORMANCE),
            (Mode::UltraPerformance, abi::DLSS_ULTRA_PERFORMANCE),
        ] {
            let render = mode.render_size(out);
            assert_eq!(
                pick_mode(render, out, optimal_1440p),
                Some(sl),
                "{mode:?} {render:?}"
            );
            assert_eq!(mode.sl_mode(), sl);
            assert_eq!(Mode::from_name(mode.name()), Some(mode));
        }
        assert_eq!(Mode::Quality.render_size(out), [1706, 960]);
        assert_eq!(Mode::Balanced.render_size(out), [1484, 835]);
        // Series S: a 1280x720 scene for a 1920x1080 output is quality.
        let s = |mode: u32| optimal_1440p(mode).map(|[w, h]| [w * 3 / 4, h * 3 / 4]);
        assert_eq!(
            pick_mode([1280, 720], [1920, 1080], s),
            Some(abi::DLSS_MAX_QUALITY)
        );
        // A size between modes takes the next larger one.
        assert_eq!(
            pick_mode([1600, 900], out, optimal_1440p),
            Some(abi::DLSS_MAX_QUALITY)
        );
        // Nothing for a render larger than the output, or empty.
        assert_eq!(pick_mode([2561, 1440], out, optimal_1440p), None);
        assert_eq!(pick_mode([0, 1440], out, optimal_1440p), None);
        assert_eq!(pick_mode([1280, 720], out, |_| None), None);
    }

    /// Series S has no DLAA: its title stops with the scene at that scale.
    /// Every other mode, and every mode on Series X, stays as asked.
    #[test]
    fn series_s_takes_dlaa_at_quality() {
        let all = [
            Mode::Dlaa,
            Mode::Quality,
            Mode::Balanced,
            Mode::Performance,
            Mode::UltraPerformance,
        ];
        assert_eq!(Mode::Dlaa.on_console(true), Mode::Quality);
        for mode in all {
            assert_eq!(mode.on_console(false), mode);
            if mode != Mode::Dlaa {
                assert_eq!(mode.on_console(true), mode);
            }
            // never above the Series S title's own 1280x720 scene
            let [w, h] = mode.on_console(true).render_size([1920, 1080]);
            assert!(w <= 1280 && h <= 720, "{mode:?}: {w}x{h}");
        }
    }

    #[test]
    fn one_size_for_every_mode_is_told_with_its_mode() {
        let out = [1920, 1080];
        // A driver override: 640x360 for every mode, so a 960x540 scene fits none.
        let fixed: Vec<(u32, Option<[u32; 2]>)> =
            MODES.iter().map(|&m| (m, Some([640, 360]))).collect();
        assert_eq!(
            pick_mode([960, 540], out, |m| fixed
                .iter()
                .find(|s| s.0 == m)
                .and_then(|s| s.1)),
            None
        );
        assert_eq!(one_size_for_all(&fixed), Some([640, 360]));
        assert_eq!(Mode::of_size([640, 360], out), Some(Mode::UltraPerformance));
        assert_eq!(
            pick_mode([640, 360], out, |m| fixed
                .iter()
                .find(|s| s.0 == m)
                .and_then(|s| s.1)),
            Some(MODES[0])
        );
        // Sizes of their own, a missing answer or a single mode: not one size.
        let s = |mode: u32| optimal_1440p(mode).map(|[w, h]| [w * 3 / 4, h * 3 / 4]);
        let own: Vec<(u32, Option<[u32; 2]>)> = MODES.iter().map(|&m| (m, s(m))).collect();
        assert_eq!(one_size_for_all(&own), None);
        let mut gap = fixed.clone();
        gap[2].1 = None;
        assert_eq!(one_size_for_all(&gap), None);
        assert_eq!(one_size_for_all(&fixed[..1]), None);
        assert_eq!(one_size_for_all(&[]), None);
        // Each mode's own scene is found again; a size of none is not.
        for mode in [
            Mode::Dlaa,
            Mode::Quality,
            Mode::Balanced,
            Mode::Performance,
            Mode::UltraPerformance,
        ] {
            assert_eq!(Mode::of_size(mode.render_size(out), out), Some(mode));
        }
        assert_eq!(Mode::of_size([1000, 600], out), None);
    }

    #[test]
    fn names_and_presets() {
        assert_eq!(Mode::from_name(" Quality "), Some(Mode::Quality));
        assert_eq!(
            Mode::from_name("ultra-performance"),
            Some(Mode::UltraPerformance)
        );
        assert_eq!(Mode::from_name("fast"), None);
        assert_eq!(Mode::Balanced.ffx_mode(), 2);
        // #663: DLAA only where its full-size scene fits; every other mode unchanged.
        assert_eq!(Mode::Dlaa.for_scene(false), Mode::Quality);
        assert_eq!(Mode::Dlaa.for_scene(true), Mode::Dlaa);
        assert_eq!(Mode::Performance.for_scene(false), Mode::Performance);
        assert_eq!(preset("K"), Some(11));
        assert_eq!(preset("default"), Some(0));
        assert_eq!(preset("a"), None);
        // `auto` is not a model: it names one per the mode taken.
        assert_eq!(preset("auto"), Some(AUTO));
        assert_eq!(resolve(AUTO, abi::DLSS_MAX_PERFORMANCE), 13);
        assert_eq!(resolve(AUTO, abi::DLSS_ULTRA_PERFORMANCE), 12);
        assert_eq!(resolve(AUTO, abi::DLSS_MAX_QUALITY), 11);
        assert_eq!(resolve(AUTO, abi::DLSS_DLAA), 11);
        // A named model is handed over as it was, whatever the mode.
        assert_eq!(resolve(12, abi::DLSS_MAX_PERFORMANCE), 12);
        assert_eq!(preset_name(AUTO), "auto");
        assert_eq!(preset_name(13), "m");
        assert_eq!(preset_name(0), "default");
        assert_eq!(sl_mode_name(abi::DLSS_DLAA), "DLAA");
    }

    /// The Vulkan layouts are the raw `VkImageLayout`s; the jitter phase
    /// count is never 0 at any DLSS scale (the title divides by it).
    #[test]
    fn layouts_and_jitter_phase_counts() {
        assert_eq!(
            LAYOUT_GENERAL,
            ash::vk::ImageLayout::GENERAL.as_raw() as u32
        );
        assert_eq!(
            LAYOUT_SHADER_READ_ONLY,
            ash::vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL.as_raw() as u32
        );
        assert_eq!(input_layout(0x200), LAYOUT_SHADER_READ_ONLY);
        assert_eq!(output_layout(0x2), LAYOUT_GENERAL);
        for mode in [
            Mode::Dlaa,
            Mode::Quality,
            Mode::Balanced,
            Mode::Performance,
            Mode::UltraPerformance,
        ] {
            for out in [3840u32, 2560, 1920] {
                let render = mode.render_size([out, out])[0];
                assert!(
                    jitter_phase_count(render, out) >= 8,
                    "{mode:?} {render}/{out}"
                );
            }
        }
        assert_eq!(jitter_phase_count(1920, 3840), 32);
        assert_eq!(jitter_phase_count(1280, 3840), 72);
        assert_eq!(jitter_phase_count(2560, 3840), 18);
        assert_eq!(jitter_phase_count(0, 3840), 8);
    }

    fn camera(flags: u32) -> Camera {
        Camera {
            jitter: [0.25, -0.5],
            motion_scale: [1706.0, 960.0],
            render: [1706, 960],
            output: [2560, 1440],
            near: 0.1,
            far: 10_000.0,
            fov_y: 1.0,
            reset: true,
            flags,
        }
    }

    #[test]
    fn constants_follow_the_upscaling() {
        let c = camera(FFX_HIGH_DYNAMIC_RANGE | FFX_DEPTH_INVERTED | FFX_AUTO_EXPOSURE)
            .constants([1.0, 1.0], [1.0, 1.0]);
        // Motion vectors in UV space scaled to pixels: Streamline gets them
        // back to [-1, 1].
        assert_eq!(c.mvec_scale, [1.0, 1.0]);
        assert_eq!(c.jitter_offset, [0.25, -0.5]);
        assert_eq!(
            (c.depth_inverted, c.reset, c.camera_motion_included),
            (abi::TRUE, abi::TRUE, abi::TRUE)
        );
        assert_eq!(c.motion_vectors_jittered, abi::FALSE);
        assert!((c.camera_aspect_ratio - 1706.0 / 960.0).abs() < 1e-6);
        let flipped = camera(0).constants([-1.0, 1.0], [1.0, -2.0]);
        assert_eq!(flipped.jitter_offset, [-0.25, -0.5]);
        assert_eq!(flipped.mvec_scale, [1.0, -2.0]);
        assert_eq!(flipped.depth_inverted, abi::FALSE);
        // Display-resolution motion vectors are scaled by the output size.
        let display = camera(FFX_DISPLAY_RESOLUTION_MOTION_VECTORS);
        assert_eq!(display.motion_size(), [2560, 1440]);
        assert_eq!(
            display.mvec_scale([1.0, 1.0]),
            [1706.0 / 2560.0, 960.0 / 1440.0]
        );
    }

    /// Points at the near and far planes land at the depth the convention
    /// says; the inverse maps clip space back.
    #[test]
    fn projections_place_near_and_far() {
        let depth = |m: &abi::Float4x4, z: f32| {
            let (zc, wc) = (z * m[2][2] + m[3][2], z * m[2][3] + m[3][3]);
            zc / wc
        };
        let standard = projection(0.5, 100.0, 1.2, 16.0 / 9.0, false);
        assert!((depth(&standard, 0.5) - 0.0).abs() < 1e-5);
        assert!((depth(&standard, 100.0) - 1.0).abs() < 1e-5);
        let reversed = projection(0.5, 100.0, 1.2, 16.0 / 9.0, true);
        assert!((depth(&reversed, 0.5) - 1.0).abs() < 1e-5);
        assert!((depth(&reversed, 100.0) - 0.0).abs() < 1e-5);
        let infinite = projection(0.5, f32::MAX, 1.2, 1.0, true);
        assert!((depth(&infinite, 0.5) - 1.0).abs() < 1e-5);
        assert!(depth(&infinite, 1e7) < 1e-6);
        assert_eq!(projection(0.0, 100.0, 1.2, 1.0, false), IDENTITY);
        let inverse = invert(&standard).unwrap();
        let product: abi::Float4x4 = std::array::from_fn(|r| {
            std::array::from_fn(|c| (0..4).map(|k| standard[r][k] * inverse[k][c]).sum())
        });
        for r in 0..4 {
            for c in 0..4 {
                let want = if r == c { 1.0 } else { 0.0 };
                assert!(
                    (product[r][c] - want).abs() < 1e-4,
                    "{r} {c} {}",
                    product[r][c]
                );
            }
        }
        assert_eq!(invert(&[[0.0; 4]; 4]), None);
    }

    /// The title names the far plane first (inverted depth): in order, the
    /// projection puts the nearer plane at depth 1 and the farther at 0; as
    /// named, it took the farther for the near plane of an endless range.
    #[test]
    fn planes_named_far_first_are_put_in_order() {
        let mut named = camera(FFX_DEPTH_INVERTED);
        (named.near, named.far) = (10_000.0, 0.15);
        let ordered = named.planes_in_order();
        assert_eq!((ordered.near, ordered.far), (0.15, 10_000.0));
        assert_eq!(ordered.planes_in_order(), ordered);
        let c = ordered.constants([1.0, 1.0], [1.0, 1.0]);
        assert_eq!((c.camera_near, c.camera_far), (0.15, 10_000.0));
        let depth = |z: f32| {
            let m = &c.camera_view_to_clip;
            (z * m[2][2] + m[3][2]) / (z * m[2][3] + m[3][3])
        };
        assert!((depth(0.15) - 1.0).abs() < 1e-5 && depth(10_000.0).abs() < 1e-5);
        // As named: an endless range from 10000 on.
        let wrong = named.constants([1.0, 1.0], [1.0, 1.0]);
        assert_eq!(wrong.camera_view_to_clip[3][2], 10_000.0);
        // An endless far plane, or a plane at 0, is left alone.
        let mut endless = camera(FFX_DEPTH_INVERTED);
        (endless.near, endless.far) = (0.15, f32::MAX);
        assert_eq!(endless.planes_in_order(), endless);
        (endless.near, endless.far) = (0.15, 0.0);
        assert_eq!(endless.planes_in_order(), endless);
    }

    fn mul_row(v: [f32; 4], m: &abi::Float4x4) -> [f32; 4] {
        std::array::from_fn(|c| (0..4).map(|k| v[k] * m[k][c]).sum())
    }

    fn mat_mul(a: &abi::Float4x4, b: &abi::Float4x4) -> abi::Float4x4 {
        std::array::from_fn(|r| std::array::from_fn(|c| (0..4).map(|k| a[r][k] * b[k][c]).sum()))
    }

    /// A camera yawed and pitched, at `pos`: view-to-world rows right, up,
    /// back (world), built in f64.
    fn test_view(yaw: f64, pitch: f64, pos: [f32; 3]) -> super::super::rr::RrView {
        let (sy, cy, sp, cp) = (yaw.sin(), yaw.cos(), pitch.sin(), pitch.cos());
        // Forward (world, z up): yaw about z, pitch above the horizon.
        let fwd = [cp * cy, cp * sy, sp];
        let right = [sy, -cy, 0.0];
        // up = right x fwd
        let up = [
            right[1] * fwd[2] - right[2] * fwd[1],
            right[2] * fwd[0] - right[0] * fwd[2],
            right[0] * fwd[1] - right[1] * fwd[0],
        ];
        let back = fwd.map(|v| -v);
        super::super::rr::RrView {
            vtw: [right, up, back].map(|r| r.map(|v| v as f32)),
            pos,
            scale: [1.2, 2.1],
            frame: 0,
        }
    }

    #[test]
    fn rr_world_to_view_inverts_view_to_world() {
        let v = test_view(0.7, -0.2, [100.0, -20.0, 5.0]);
        let wtv = v.world_to_view();
        let vtw = v.view_to_world();
        // [pos, 1]·WTV is the view's origin.
        let o = mul_row([100.0, -20.0, 5.0, 1.0], &wtv);
        assert!(o[..3].iter().all(|c| c.abs() < 1e-4), "{o:?}");
        assert!((o[3] - 1.0).abs() < 1e-6);
        // WTV·VTW = I
        let p = mat_mul(&wtv, &vtw);
        for r in 0..4 {
            for c in 0..4 {
                let want = if r == c { 1.0 } else { 0.0 };
                assert!((p[r][c] - want).abs() < 1e-5, "{r} {c} {}", p[r][c]);
            }
        }
        // 10 m ahead (along minus back) is at view z = -10.
        let ahead: [f32; 3] = std::array::from_fn(|i| v.pos[i] - 10.0 * v.vtw[2][i]);
        let q = mul_row([ahead[0], ahead[1], ahead[2], 1.0], &wtv);
        assert!((q[2] + 10.0).abs() < 1e-3, "{q:?}");
        // 3 m to the right is at view x = 3.
        let right: [f32; 3] = std::array::from_fn(|i| v.pos[i] + 3.0 * v.vtw[0][i]);
        let r = mul_row([right[0], right[1], right[2], 1.0], &wtv);
        assert!((r[0] - 3.0).abs() < 1e-3 && r[1].abs() < 1e-3, "{r:?}");
    }

    #[test]
    fn rr_projection_is_right_handed_reversed_z() {
        let m = projection_rh(0.1, 1000.0, 1.2, 2.1, true);
        let depth = |d: f32| {
            let c = mul_row([0.0, 0.0, -d, 1.0], &m);
            c[2] / c[3]
        };
        assert!((depth(0.1) - 1.0).abs() < 1e-5);
        assert!(depth(1000.0).abs() < 1e-5);
        assert!(depth(10.0) > depth(100.0));
        assert_eq!(m[2][3], -1.0);
        assert_eq!((m[0][0], m[1][1]), (1.2, 2.1));
        // Not reversed: near 0, far 1.
        let f = projection_rh(0.1, 1000.0, 1.0, 1.0, false);
        let d = |z: f32| {
            let c = mul_row([0.0, 0.0, -z, 1.0], &f);
            c[2] / c[3]
        };
        assert!(d(0.1).abs() < 1e-5 && (d(1000.0) - 1.0).abs() < 1e-4);
        // Endless reversed: near at 1, far towards 0.
        let e = projection_rh(0.1, f32::INFINITY, 1.0, 1.0, true);
        let de = |z: f32| {
            let c = mul_row([0.0, 0.0, -z, 1.0], &e);
            c[2] / c[3]
        };
        assert!((de(0.1) - 1.0).abs() < 1e-5 && de(1e7) < 1e-6);
        // The inverse maps clip back to view.
        assert!(invert(&m).is_some());
        // SR's stays left-handed (guards against "fixing" the wrong one).
        assert_eq!(projection(0.1, 1000.0, 1.0, 1.7, true)[2][3], 1.0);
    }

    #[test]
    fn rr_constants_forward_is_minus_back() {
        let v = test_view(1.1, 0.3, [5.0, 6.0, 7.0]);
        let mut cam = camera(FFX_HIGH_DYNAMIC_RANGE | FFX_DEPTH_INVERTED);
        (cam.near, cam.far) = (10_000.0, 0.15);
        let c = cam.constants_rr([1.0, 1.0], [1.0, 1.0], &v);
        assert_eq!(c.camera_fwd, v.vtw[2].map(|x| -x));
        assert_eq!(c.camera_right, v.vtw[0]);
        assert_eq!(c.camera_up, v.vtw[1]);
        assert_eq!(c.camera_pos, v.pos);
        // Planes in order, reversed: near at 1.
        assert_eq!((c.camera_near, c.camera_far), (0.15, 10_000.0));
        assert_eq!(c.camera_view_to_clip[2][3], -1.0);
        let p = mul_row([0.0, 0.0, -0.15, 1.0], &c.camera_view_to_clip);
        assert!((p[2] / p[3] - 1.0).abs() < 1e-4);
        // The rest as SR's: jitter, motion, identity clip-to-previous-clip.
        let sr = cam.constants([1.0, 1.0], [1.0, 1.0]);
        assert_eq!(c.jitter_offset, sr.jitter_offset);
        assert_eq!(c.mvec_scale, sr.mvec_scale);
        assert_eq!(c.clip_to_prev_clip, IDENTITY);
        assert_eq!(c.camera_motion_included, abi::TRUE);
    }

    #[test]
    fn multiplier_pairs() {
        assert_eq!(pair(None), [1.0, 1.0]);
        assert_eq!(pair(Some("-1, 1")), [-1.0, 1.0]);
        assert_eq!(pair(Some("1")), [1.0, 1.0]);
        assert_eq!(pair(Some("1,2,3")), [1.0, 1.0]);
        assert_eq!(pair(Some("x,1")), [1.0, 1.0]);
    }
}
