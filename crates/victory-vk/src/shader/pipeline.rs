//! Pipelines: compute pipelines, graphics through graphics pipeline
//! libraries (GPL: vertex input / pre-raster / fragment / output, linked
//! fast at draw time, optimised in the background) or shader objects, and
//! the compile pool that makes them off the title's threads.
//!
//! Layout is the same for every program (the binding model of
//! [`super::layout`]): set 0 the heap, set 1 the sampler heap (static
//! samplers are entries of it). The push block holds, for each stage, that
//! stage's root views (u64 each) then its user data, at the stage's
//! `RootLayout::push_base` (review D2: VS/MS, GS and PS each have their
//! own). So there is one `VkPipelineLayout` per push-block size (all
//! stages see the whole block), not per program; a [`Pipeline`] carries
//! each stage's offsets for the recorder.
//!
//! Threads: the pool's workers own clones of what they need (`ash::Device`,
//! the cache, `Arc`s of the SPIR-V and layouts); nothing is borrowed across
//! threads (re-review 2 D2/E2a).
//!
//! Dynamic state (`VK_EXT_extended_dynamic_state1/2/3`): everything the
//! title sets per draw except what is baked in the libraries (see
//! [`GraphicsKey`]).
//!
//! M0 condition 2 (as written in vk/M0-2026-12-02.md): "Pipeline switches
//! are memory-bound under load." (µs/draw switching every draw: 0.39 /
//! 0.63 / 0.72 / 2.95 against D3D12's 1.08 / 1.87 / 2.78 / 3.49; 6 threads
//! 0.85.) Keep pipeline objects small and hot; sort or batch switches where
//! the title allows.
//!
//! Package: WP-08 (needs WP-07).

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ash::vk;

use super::cache::Cache;
use super::driver_cache::DriverCache;
use super::keep::Kept;
use super::layout::{RootLayout, Spirv, Stage};
use super::times::{self, Work};
use crate::device::Device;
use crate::error::{Error, Result};
pub use words::Source;
pub(super) use words::WORD_WAITS;
use words::{Cold, ColdRest};

/// The largest push block (Vulkan's guaranteed `maxPushConstantsSize`).
const MAX_PUSH: u32 = 256;

mod age;
#[cfg(test)]
mod get_bench;
#[cfg(test)]
mod memory_probe;
mod retire;
mod slot;
mod warm;
mod words;
pub use age::{EVICT_S_DEFAULT, EVICT_UNUSED_S_DEFAULT, WaitOnce};
use age::{EvictAge, FrameClock, evict_times, frames_alone};
use slot::{Apart, Chunk, Made, Slot};
use warm::PrimeSeen;
pub use warm::{PrimeReport, Primed, Warmed};

/// A lock that a panicked holder does not poison (every guarded structure
/// here is consistent between its statements).
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// The size a push block of `bytes` gets: at least 16, a multiple of 16.
fn round_push(bytes: u32) -> u32 {
    bytes.max(1).next_multiple_of(16)
}

/// The dynamic state of every graphics pipeline: what the title sets per
/// draw (viewports, scissors, topology within its class, blend factor,
/// stencil reference, depth bounds), and primitive restart, which the
/// recorder sets per draw to `Pipeline::strip_cut` on a strip topology only
/// (D3D12 cuts strips only; restart on a list needs
/// primitiveTopologyListRestart, VUID-…-topology-06252: P4's finding,
/// p4-sonnet 12-02). The recorder sets each before a draw. A key with vertex
/// input adds `VERTEX_INPUT_BINDING_STRIDE` (strides come with
/// `vkCmdBindVertexBuffers2`), and a mesh pipeline leaves out the input
/// assembly's ([`dynamic_states`]); nothing else is dynamic.
pub const DYNAMIC_STATES: [vk::DynamicState; 7] = [
    vk::DynamicState::VIEWPORT_WITH_COUNT,
    vk::DynamicState::SCISSOR_WITH_COUNT,
    vk::DynamicState::PRIMITIVE_TOPOLOGY,
    vk::DynamicState::BLEND_CONSTANTS,
    vk::DynamicState::STENCIL_REFERENCE,
    vk::DynamicState::DEPTH_BOUNDS,
    vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
];

/// The robustness a shader stage is made with (D3, main 12-02;
/// `VK_EXT_pipeline_robustness`). Core robustBufferAccess is on (robustBufferAccess2
/// needs it), so a stage that doesn't say otherwise is robust everywhere:
/// every pipeline the crate makes chains this on each stage.
/// - `robust` (the stage reads a bounded root view: `RootLayout::robust()`):
///   storage buffers `ROBUST_BUFFER_ACCESS_2` (reads past a bounded
///   descriptor's range give zeros); uniform buffers, vertex inputs and
///   images DISABLED.
/// - else all four DISABLED (ours included: clamp, value writer, prelude,
///   tex programs, testkit).
pub fn robustness(robust: bool) -> vk::PipelineRobustnessCreateInfoEXT<'static> {
    let all = robust_all();
    vk::PipelineRobustnessCreateInfoEXT::default()
        .storage_buffers(if robust || all {
            vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS_2
        } else {
            vk::PipelineRobustnessBufferBehaviorEXT::DISABLED
        })
        .uniform_buffers(if all {
            vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS_2
        } else {
            vk::PipelineRobustnessBufferBehaviorEXT::DISABLED
        })
        .vertex_inputs(vk::PipelineRobustnessBufferBehaviorEXT::DISABLED)
        .images(vk::PipelineRobustnessImageBehaviorEXT::DISABLED)
}

/// Whether the device has `VK_EXT_pipeline_robustness` on with its feature
/// (set by `Device::new`; true until then, the NVIDIA case). Without it
/// (AMD, 12-16) no [`robustness`] structure may be chained: every stage then
/// keeps the device-wide robustBufferAccess / robustBufferAccess2, which is
/// correct, only more robust than asked.
static PIPELINE_ROBUSTNESS: AtomicBool = AtomicBool::new(true);

/// Called by `Device::new` with what the device turned on.
pub fn set_pipeline_robustness(on: bool) {
    PIPELINE_ROBUSTNESS.store(on, Ordering::Relaxed);
}

/// See [`set_pipeline_robustness`].
pub fn pipeline_robustness() -> bool {
    PIPELINE_ROBUSTNESS.load(Ordering::Relaxed)
}

/// AMD blocker 2: how a D24S8 target of the title's made as D32S8
/// (`fmt::d24s8_as_d32s8`, [`Raster::depth_bias_d24`]) gets D24's constant
/// depth bias through `VK_EXT_depth_bias_control` ([`depth_bias_constant`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct D24Bias {
    /// The float representation (`r = 1`, the factor scaled by `2^-24`);
    /// else the forced-unorm one (`r` as for a unorm depth of the float's
    /// 24 significant bits, the factor as it is).
    pub float: bool,
    /// `depthBiasExact`: the implementation may not scale `r` up.
    pub exact: bool,
}

/// [`D24Bias`] as bits (1 on, 2 exact, 4 float); 0: not on (every NVIDIA
/// card without the fallback, where nothing is chained).
static D24_BIAS: AtomicU32 = AtomicU32::new(0);

/// Called by `Device::new` with the representation the device turned on.
pub fn set_d24_bias(on: Option<D24Bias>) {
    let v = on.map_or(0, |b| 1 | u32::from(b.exact) << 1 | u32::from(b.float) << 2);
    D24_BIAS.store(v, Ordering::Relaxed);
}

/// See [`set_d24_bias`].
pub fn d24_bias() -> Option<D24Bias> {
    match D24_BIAS.load(Ordering::Relaxed) {
        0 => None,
        v => Some(D24Bias {
            float: v & 4 != 0,
            exact: v & 2 != 0,
        }),
    }
}

/// The constant depth bias factor of a pipeline and, for a D24 target made
/// as D32S8 on a device with a representation for it ([`d24_bias`]), the
/// representation structure to chain to its rasterization state.
///
/// D3D12 (and Vulkan) scale a constant bias `B` by the target's minimum
/// resolvable difference `r`: `2^-24` on a D24 target, but `2^(e - 23)` on a
/// float one, `e` the exponent of the primitive's largest depth (so the
/// same `B` is half as strong below depth 0.5, a quarter below 0.25, ...).
/// With the float representation `r` is 1, so `B * 2^-24` (exact: a power
/// of two) is D24's offset at every depth; with the forced-unorm one `r` is
/// constant over the whole range, as for a unorm depth of the float's 24
/// significant bits, so `B` stays (checked on the card:
/// `shader::d24_bias_tests`). The slope factor and the clamp are in depth
/// units on every format: unchanged.
pub fn depth_bias_constant(
    constant: f32,
    d24: bool,
    on: Option<D24Bias>,
) -> (f32, Option<vk::DepthBiasRepresentationInfoEXT<'static>>) {
    match on {
        Some(b) if d24 => {
            let (factor, rep) = if b.float {
                (
                    constant * (1.0 / 16_777_216.0),
                    vk::DepthBiasRepresentationEXT::FLOAT,
                )
            } else {
                (
                    constant,
                    vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORCE_UNORM,
                )
            };
            (
                factor,
                Some(
                    vk::DepthBiasRepresentationInfoEXT::default()
                        .depth_bias_representation(rep)
                        .depth_bias_exact(b.exact),
                ),
            )
        }
        _ => (constant, None),
    }
}

/// `rob` as the head of a `pNext` chain (a stage's, set by hand): its
/// address with pipeline robustness on, else null (nothing chained).
pub fn robustness_p_next(
    rob: &mut vk::PipelineRobustnessCreateInfoEXT<'_>,
) -> *const std::ffi::c_void {
    robustness_p_next_if(pipeline_robustness(), rob)
}

fn robustness_p_next_if(
    on: bool,
    rob: &mut vk::PipelineRobustnessCreateInfoEXT<'_>,
) -> *const std::ffi::c_void {
    if on {
        std::ptr::from_mut(rob).cast_const().cast()
    } else {
        std::ptr::null()
    }
}

/// `.push_next(rob)` for a [`robustness`] structure, only on a device with
/// pipeline robustness ([`pipeline_robustness`]).
pub trait WithRobustness<'a>: Sized {
    fn with_robustness(self, rob: &'a mut vk::PipelineRobustnessCreateInfoEXT<'static>) -> Self {
        self.with_robustness_if(pipeline_robustness(), rob)
    }

    fn with_robustness_if(
        self,
        on: bool,
        rob: &'a mut vk::PipelineRobustnessCreateInfoEXT<'static>,
    ) -> Self;
}

impl<'a> WithRobustness<'a> for vk::PipelineShaderStageCreateInfo<'a> {
    fn with_robustness_if(
        self,
        on: bool,
        rob: &'a mut vk::PipelineRobustnessCreateInfoEXT<'static>,
    ) -> Self {
        if on { self.push_next(rob) } else { self }
    }
}

impl<'a> WithRobustness<'a> for vk::GraphicsPipelineCreateInfo<'a> {
    fn with_robustness_if(
        self,
        on: bool,
        rob: &'a mut vk::PipelineRobustnessCreateInfoEXT<'static>,
    ) -> Self {
        if on { self.push_next(rob) } else { self }
    }
}

/// `VICTORY_VK_ROBUST_ALL=1` (Neon 12-03): every stage reads storage and
/// uniform buffers with robustBufferAccess2, so a zero or out-of-range buffer
/// descriptor reads zeros instead of faulting (an A/B for the device losses;
/// slower pipelines, and the driver's pipeline cache is cold for them).
pub fn robust_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_ROBUST_ALL").is_ok_and(|v| v == "1"))
}

/// T3.4 (§7.2): the driver's statistics of chosen pipelines at run time.
///
/// `VICTORY_VK_PIPE_STATS=1` (with `VK_KHR_pipeline_executable_properties`,
/// `device.rs`) and `VICTORY_VK_PIPE_STATS_FILTER=<a>,<b>;...` (substrings of
/// the program's name or prefixes of its title hash; `*` every program;
/// default the ten hot programs of run 1661, [`DEFAULT_FILTER`]). The front
/// end names each program it prepares ([`note_program`]); a pipeline of a named
/// program is made with `CAPTURE_STATISTICS_KHR` (only those, so the driver's
/// cache stays warm for the rest; the flag is in the pool's keys) and its
/// executables' statistics are logged (`vk pipe stats: ...`) and appended to
/// `D:/victory-data/pipe-stats/<exe>.csv` (`VICTORY_VK_PIPE_STATS_DIR`).
/// A graphics pipeline of a named program is made monolithic (no libraries,
/// whose flags would have to agree).
pub mod stats {
    use std::collections::HashMap;
    use std::io::Write;
    use std::sync::{Mutex, OnceLock};

    use ash::vk;

    use super::{Spirv, spirv_hash};

    /// The hot programs of run 1661 (`VICTORY_VK_CARD_TIME=1`), by name.
    pub const DEFAULT_FILTER: &[&str] = &[
        "CS_ProjDecalResolve_Scalarized",
        "CS_ShadowRenderTiledCascades",
        "PS_VehicleLiveryOffDetailMapsOffDeferred_NoDeform",
        "CS_FinalGather_1_1_1_0",
        "CS_Gather_Classified_0",
        "CS_ScreenProbes_TemporalResolve_ReflectiveCaustics",
        "CS_TAA2_Resolve",
        "CS_ReconstructRaymarchClassifiedNoAlpha",
        "CS_2GBufFixupAndClearTemp",
        "PS_DeferredTexturedStdNC_48fb7423",
    ];

    /// Whether `VICTORY_VK_PIPE_STATS=1`.
    pub fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("VICTORY_VK_PIPE_STATS").is_ok_and(|v| v.trim() == "1"))
    }

    fn filter() -> &'static [String] {
        static F: OnceLock<Vec<String>> = OnceLock::new();
        F.get_or_init(|| {
            parse_filter(
                std::env::var("VICTORY_VK_PIPE_STATS_FILTER")
                    .ok()
                    .as_deref(),
            )
        })
    }

    /// The filter's terms: `value` split at `,` and `;`, or [`DEFAULT_FILTER`]
    /// when it is unset or empty. Pure, for testing.
    pub(crate) fn parse_filter(value: Option<&str>) -> Vec<String> {
        let terms: Vec<String> = value
            .unwrap_or("")
            .split([',', ';'])
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(String::from)
            .collect();
        if terms.is_empty() {
            DEFAULT_FILTER.iter().map(|s| s.to_string()).collect()
        } else {
            terms
        }
    }

    /// Whether a program named `name` (title hash `hash`) is one of `terms`.
    /// Pure, for testing.
    pub(crate) fn matches(terms: &[String], name: Option<&str>, hash: &str) -> bool {
        terms.iter().any(|t| {
            t == "*"
                || name.is_some_and(|n| n.contains(t.as_str()))
                || (t.len() >= 4
                    && t.chars().all(|c| c.is_ascii_hexdigit())
                    && hash
                        .to_ascii_lowercase()
                        .starts_with(&t.to_ascii_lowercase()))
        })
    }

    /// The chosen programs: their label by the hash the pool keys SPIR-V by.
    fn chosen() -> &'static Mutex<HashMap<[u8; 32], String>> {
        static C: OnceLock<Mutex<HashMap<[u8; 32], String>>> = OnceLock::new();
        C.get_or_init(|| Mutex::new(HashMap::new()))
    }

    /// The front end's note of a program it prepared: `spirv` is program
    /// `name` (if its container names it), title hash `hash`. Free unless
    /// [`on`]; call it before the program's pipeline is asked for.
    pub fn note_program(spirv: &Spirv, name: Option<&str>, hash: &str) {
        if !on() || !matches(filter(), name, hash) {
            return;
        }
        let label = format!("{hash} {}", name.unwrap_or("-"));
        super::lock(chosen()).insert(spirv_hash(spirv), label);
    }

    /// The label of `spirv` if its pipelines capture statistics.
    pub fn wanted(spirv: &Spirv) -> Option<String> {
        if !on() {
            return None;
        }
        let chosen = super::lock(chosen());
        if chosen.is_empty() {
            return None;
        }
        chosen.get(&spirv_hash(spirv)).cloned()
    }

    fn value(s: &vk::PipelineExecutableStatisticKHR<'_>) -> String {
        // SAFETY: the union member the statistic's format names.
        unsafe {
            match s.format {
                vk::PipelineExecutableStatisticFormatKHR::BOOL32 => (s.value.b32 != 0).to_string(),
                vk::PipelineExecutableStatisticFormatKHR::INT64 => s.value.i64.to_string(),
                vk::PipelineExecutableStatisticFormatKHR::UINT64 => s.value.u64.to_string(),
                vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => format!("{:.3}", s.value.f64),
                _ => "?".into(),
            }
        }
    }

    /// A statistic's name as one CSV/log token.
    fn token(raw: &[std::ffi::c_char]) -> String {
        let bytes: Vec<u8> = raw
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8)
            .collect();
        String::from_utf8_lossy(&bytes)
            .trim()
            .replace([' ', ',', '='], "_")
    }

    fn csv_path() -> std::path::PathBuf {
        let dir = std::env::var_os("VICTORY_VK_PIPE_STATS_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                if cfg!(windows) {
                    "D:/victory-data/pipe-stats".into()
                } else {
                    std::env::temp_dir().join("victory-pipe-stats")
                }
            });
        let exe = std::env::current_exe()
            .ok()
            .and_then(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()))
            .unwrap_or_else(|| "victory".into());
        dir.join(format!("{exe}.csv"))
    }

    /// Logs and appends to the CSV the statistics of each executable of
    /// `pipeline` (made with `CAPTURE_STATISTICS_KHR`). Failures are said once.
    pub(super) fn dump(
        pe: &ash::khr::pipeline_executable_properties::Device,
        pipeline: vk::Pipeline,
        label: &str,
        kind: &str,
    ) {
        static FILE: Mutex<()> = Mutex::new(());
        // (once per program: an evicted pipeline is made again)
        static DONE: OnceLock<Mutex<std::collections::HashSet<String>>> = OnceLock::new();
        let done = DONE.get_or_init(Default::default);
        if !super::lock(done).insert(format!("{kind} {label}")) {
            return;
        }
        let info = vk::PipelineInfoKHR::default().pipeline(pipeline);
        // SAFETY: a pipeline made with CAPTURE_STATISTICS_KHR on this device.
        let props = match unsafe { pe.get_pipeline_executable_properties(&info) } {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!("vk pipe stats: {label} {kind}: no executables ({e:?})");
                return;
            }
        };
        let mut rows = Vec::new();
        for (i, p) in props.iter().enumerate() {
            let exec = token(&p.name);
            let ei = vk::PipelineExecutableInfoKHR::default()
                .pipeline(pipeline)
                .executable_index(i as u32);
            // SAFETY: as above; `i` is one of its executables.
            let stats = match unsafe { pe.get_pipeline_executable_statistics(&ei) } {
                Ok(s) => s,
                Err(e) => {
                    tracing::warn!("vk pipe stats: {label} {kind} {exec}: no statistics ({e:?})");
                    continue;
                }
            };
            let mut line = format!(
                "vk pipe stats: {label} kind={kind} exec={exec} subgroup={}",
                p.subgroup_size
            );
            for s in &stats {
                let (name, v) = (token(&s.name), value(s));
                line.push_str(&format!(" {name}={v}"));
                rows.push(format!(
                    "{label},{kind},{exec},{},{name},{v}",
                    p.subgroup_size
                ));
            }
            tracing::info!("{line}");
        }
        let path = csv_path();
        let _g = super::lock(&FILE);
        let new = !path.exists();
        let wrote = std::fs::create_dir_all(path.parent().unwrap_or(std::path::Path::new(".")))
            .and_then(|()| {
                let mut f = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path)?;
                if new {
                    writeln!(f, "program,kind,executable,subgroup,statistic,value")?;
                }
                for r in &rows {
                    writeln!(f, "{r}")?;
                }
                Ok(())
            });
        if let Err(e) = wrote {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!("vk pipe stats: {} not written: {e}", path.display()));
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn vk_cpu_pipe_stats_filter_defaults_to_the_hot_ten() {
            assert_eq!(parse_filter(None).len(), 10);
            assert_eq!(parse_filter(Some(" ; ")).len(), 10);
            assert_eq!(
                parse_filter(Some("CS_TAA2, e4a9f58e;x")),
                vec!["CS_TAA2", "e4a9f58e", "x"]
            );
        }

        #[test]
        fn vk_cpu_pipe_stats_filter_matches_names_and_hash_prefixes() {
            let t = parse_filter(Some("CS_ProjDecal,E4A9F58E"));
            assert!(matches(
                &t,
                Some("CS_ProjDecalResolve_Vectorized_466256e5"),
                "0"
            ));
            assert!(matches(&t, None, "e4a9f58e3acfcf7b"));
            assert!(!matches(&t, Some("CS_TAA2_Resolve"), "191ecaed66eea3b1"));
            // a short or non-hex term is a name, never a hash prefix
            assert!(!matches(
                &parse_filter(Some("e4a")),
                None,
                "e4a9f58e3acfcf7b"
            ));
            assert!(matches(&parse_filter(Some("*")), None, "0"));
            let d = parse_filter(None);
            assert!(matches(
                &d,
                Some("CS_ShadowRenderTiledCascadesCB_9945271c_Wrapped"),
                "0"
            ));
        }
    }
}

/// The fixed-function state baked into a graphics pipeline (everything
/// else is dynamic: [`DYNAMIC_STATES`]).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GraphicsKey {
    /// Program hashes (the cache's keys) per stage present (merged ES+GS
    /// pairs are one entry of their merged program).
    pub stages: Vec<(Stage, [u8; 32])>,
    /// The formats of the targets **as bound** (a pipeline that declares
    /// another format is keyed by what it draws into: run 289).
    pub color_formats: Vec<vk::Format>,
    pub depth_format: vk::Format,
    pub stencil_format: vk::Format,
    pub samples: vk::SampleCountFlags,
    pub sample_mask: u32,
    /// Per colour target; blending is forced off on integer formats (run
    /// 283: a MAX blend into an R8_UINT target).
    pub blend: Vec<Blend>,
    pub alpha_to_coverage: bool,
    pub raster: Raster,
    pub depth_stencil: DepthStencil,
    /// Vertex input, if the program has a vertex stage that reads attributes
    /// (strides are dynamic: `vkCmdBindVertexBuffers2`).
    pub vertex_input: Vec<VertexAttr>,
    pub topology_class: vk::PrimitiveTopology,
    pub strip_cut: bool,
    /// Console `RECTANGLES` (type 19): drawn through victory-shader's
    /// `rect_list_gs`.
    pub rect_list: bool,
}

/// Baked into the output library; everything not here is dynamic state
/// (viewports, scissors, blend constants, stencil reference, depth bounds,
/// topology within its class).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Blend {
    pub enable: bool,
    pub color: (vk::BlendFactor, vk::BlendFactor, vk::BlendOp),
    pub alpha: (vk::BlendFactor, vk::BlendFactor, vk::BlendOp),
    pub write_mask: vk::ColorComponentFlags,
    pub logic_op: Option<vk::LogicOp>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Raster {
    pub cull: vk::CullModeFlags,
    pub front_ccw: bool,
    pub fill_wireframe: bool,
    /// Depth bias: constant, clamp, slope (f32 bits).
    pub depth_bias: Option<(u32, u32, u32)>,
    /// AMD blocker 2: the pipeline draws into a D24S8 of the title's made as
    /// D32S8 (`fmt::d24s8_as_d32s8`): its constant bias is in D24's units
    /// ([`depth_bias_constant`]). Always false on a card with D24S8.
    pub depth_bias_d24: bool,
    pub depth_clip: bool,
    pub conservative: bool,
}

/// One vertex attribute (a D3D12 input element).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexAttr {
    pub location: u32,
    pub binding: u32,
    pub format: vk::Format,
    pub offset: u32,
    /// `D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA` (victory-gpu
    /// `pipeline/host.rs:688`).
    pub per_instance: bool,
    /// Instance step rate (`VK_EXT_vertex_attribute_divisor` when > 1).
    pub divisor: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DepthStencil {
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: vk::CompareOp,
    pub depth_bounds_test: bool,
    pub stencil: Option<(StencilFace, StencilFace)>,
    /// D3D12 PSO `StencilReadMask` / `StencilWriteMask` (baked, as D3D12).
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
}

/// One face's stencil state (the reference is dynamic).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StencilFace {
    pub fail: vk::StencilOp,
    pub pass: vk::StencilOp,
    pub depth_fail: vk::StencilOp,
    pub compare: vk::CompareOp,
}

/// Where one stage's part of the push block is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StagePush {
    /// Byte offset of the stage's root views (then its user data).
    pub base: u16,
    pub root_views: u8,
    pub user_words: u8,
    /// D3: bit `i` = root view `i` is bounded (`RootLayout::bounded`, CBV
    /// bits cleared): the recorder writes its descriptor at set 2 binding
    /// `base / 8 + i` instead of reading the push slot (which stays).
    pub bounded: u32,
    /// Wave 30: bit `i` = root view `i` is room-checked
    /// (`RootLayout::room_views`): the recorder writes its room word (in
    /// view order) from `rooms_at`, then the sink address.
    pub rooms: u32,
    /// Wave 30: byte offset of the stage's first room word in the push
    /// block (`push_base + RootLayout::rooms_at`; 0 without `rooms`).
    pub rooms_at: u16,
}

/// A program ready to bind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pipeline {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub bind_point: vk::PipelineBindPoint,
    /// False while only the fast-linked GPL is ready (the optimised one is
    /// still compiling).
    pub optimised: bool,
    /// Per stage, indexed by `Stage as usize` (absent stages: default).
    pub push: [StagePush; 6],
    /// Bytes of the whole push block (the layout's size; with Wave 33's
    /// [`one_layout`] the layout's range is `MAX_PUSH`, of which the
    /// pipeline reads these first bytes). The recorder
    /// pushes all of it each time: root view addresses and user data where
    /// [`StagePush`] says, **zeros everywhere else**. A stage's static base
    /// word (`RootLayout::static_base_at`, layout.rs) is one of those zeros.
    pub push_bytes: u32,
    /// D3: any stage of the program reads a bounded root view, so the draw or
    /// dispatch runs with robustBufferAccess2 (`robustness(true)` on that
    /// stage; counted by `ListCounters::robust_calls`).
    pub robust: bool,
    /// `GraphicsKey::strip_cut`: the recorder enables primitive restart for
    /// a draw on a strip topology (dynamic state; false for compute).
    pub strip_cut: bool,
    /// Objective 1: some stage may write storage memory (a UAV store, image
    /// write or atomic; [`writes_storage`]), so a draw with it leaves shader
    /// writes for the next barrier to flush (`sync::DIRTY_GFX_UAV`). Always
    /// true for compute (every dispatch counts). Not part of any key.
    pub uav_writes: bool,
    /// True when this graphics pipeline was created with
    /// `vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE` (i.e. non-mesh graphics
    /// pipeline with vertex attributes). False for compute, mesh, and
    /// attribute-less graphics pipelines.
    pub has_dynamic_stride: bool,
    /// True when any stage in this pipeline declares `OpCapability RayQueryKHR`
    /// (used by `VICTORY_VK_RT_ASYNC` to join async RT builds lazily).
    pub uses_ray_query: bool,
}

/// A request in the pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ticket(pub u64);

/// Wave 33 (`VICTORY_VK_W33_ONE_LAYOUT`; on unless `=0`, the default since
/// the full-precompile work of 12-13: GPL shader libraries then depend on no
/// program's push size): every pipeline is made over **one** layout, whose push range is
/// the whole [`MAX_PUSH`] block, instead of one layout per rounded push
/// size. Read once (a startup switch: every pipeline of the process is made
/// over the layouts it chose).
///
/// Why: every layout has the same three set layouts, so the per-size
/// layouts only differ in their push range, yet a pipeline switch between
/// two sizes is a layout change for the recorder, which sets the heaps'
/// offsets again (`vkCmdSetDescriptorBufferOffsetsEXT`; run 2164 with W30:
/// `heap_binds_offsets` ~4.1M per 600 frames). Over one layout the heaps
/// stay bound across every switch on a bind point (`Recorder::bind_heaps`
/// compares the layout handle).
///
/// Valid use: a pipeline's push block (`Pipeline::push_bytes`, at most
/// `MAX_PUSH`) lies inside the layout's one `ALL` range `[0, MAX_PUSH)`,
/// which therefore covers every stage's push block
/// (VUID-VkGraphicsPipelineCreateInfo-layout-07987 and the compute twin),
/// and `vkCmdPushConstants` still pushes `[0, push_bytes)` with `ALL`
/// (VUID-vkCmdPushConstants-offset-01795: the range holds it;
/// `size-01796`/`offset-00370`: inside `[0, MAX_PUSH)`). The bytes past a
/// pipeline's block keep whatever the last push left: no shader of that
/// pipeline reads them (its block ends at its `push_bytes`).
pub fn one_layout() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| one_layout_from(std::env::var("VICTORY_VK_W33_ONE_LAYOUT").ok().as_deref()))
}

/// [`one_layout`]'s rule for the switch's value: on unless `0`.
fn one_layout_from(v: Option<&str>) -> bool {
    v.is_none_or(|v| v.trim() != "0")
}

/// Pipeline layouts, one per push-block size (Wave 33's switch: one).
pub struct Layouts {
    /// The device the layouts are made on (vk-lead).
    device: ash::Device,
    /// Sets 0, 1 and 2: `Heap::set_layout`, `SamplerHeap::set_layout` and
    /// `Heap::root_views.set_layout` (D3; owned by the heaps; not destroyed
    /// here).
    sets: [vk::DescriptorSetLayout; 3],
    /// The layouts made so far, by push-block size (WP-08: `for_push_bytes`
    /// fills it, `destroy` empties it).
    by_size: std::sync::Mutex<std::collections::HashMap<u32, vk::PipelineLayout>>,
    /// Wave 33 ([`one_layout`]): every size gets the one `MAX_PUSH` layout.
    one: bool,
}

impl Layouts {
    /// Layouts over set 0 (the heap), set 1 (the sampler heap, static
    /// samplers included) and set 2 (the bounded root views, D3): pass
    /// `heap.set_layout`, `samplers.set_layout` and
    /// `heap.root_views.set_layout`. No layout is made until asked for.
    /// One layout for every size with [`one_layout`] on.
    /// Owner: vk-lead (with the multi-stage remap, layout.rs).
    pub fn new(
        dev: &Device,
        heap: vk::DescriptorSetLayout,
        samplers: vk::DescriptorSetLayout,
        root_views: vk::DescriptorSetLayout,
    ) -> Layouts {
        Self::new_with(dev, heap, samplers, root_views, one_layout())
    }

    /// [`Self::new`] with Wave 33's one layout on or off whatever the
    /// switch says (the tests compare the two in one process).
    pub fn new_with(
        dev: &Device,
        heap: vk::DescriptorSetLayout,
        samplers: vk::DescriptorSetLayout,
        root_views: vk::DescriptorSetLayout,
        one: bool,
    ) -> Layouts {
        Layouts {
            device: dev.device.clone(),
            sets: [heap, samplers, root_views],
            by_size: std::sync::Mutex::new(std::collections::HashMap::new()),
            one,
        }
    }

    /// Whether every size gets the one `MAX_PUSH` layout (Wave 33).
    pub fn is_one(&self) -> bool {
        self.one
    }

    /// The layout whose push block is `bytes` long (rounded up to 16; at
    /// most 256, else `Other`), one range with `ShaderStageFlags::ALL`, so
    /// pushes use `ALL` too. Made once per rounded size: a second ask
    /// returns the same layout. Wave 33 ([`Self::is_one`]): the one layout
    /// of range `MAX_PUSH`, whatever the size (still checked).
    pub fn for_push_bytes(&self, dev: &ash::Device, bytes: u32) -> Result<vk::PipelineLayout> {
        debug_assert!(
            dev.handle() == self.device.handle(),
            "layouts asked on another device"
        );
        let size = round_push(bytes);
        if size > MAX_PUSH {
            return Err(Error::Other(format!(
                "a push block of {bytes} bytes is over the {MAX_PUSH} bytes Vulkan guarantees"
            )));
        }
        let size = if self.one { MAX_PUSH } else { size };
        // Held across the create, so two threads never make one size twice.
        let mut by_size = lock(&self.by_size);
        if let Some(&layout) = by_size.get(&size) {
            return Ok(layout);
        }
        let range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::ALL)
            .offset(0)
            .size(size)];
        let ci = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&self.sets)
            .push_constant_ranges(&range);
        // SAFETY: a valid create info over the heaps' set layouts, which
        // outlive the layouts (the owner destroys these first).
        let layout = unsafe { dev.create_pipeline_layout(&ci, None) }
            .map_err(|e| Error::vk("vkCreatePipelineLayout", e))?;
        by_size.insert(size, layout);
        Ok(layout)
    }

    /// The push block a set of stages needs: each stage's [`StagePush`]
    /// from its `RootLayout` (`base` = `push_base`, root views, user data)
    /// and the total, which is the end of the last part. A stage's part is
    /// `RootLayout::push_bytes` long, including its static base word.
    /// `Other` if two stages' parts overlap or the total passes 256.
    pub fn plan(programs: &[(Stage, &RootLayout)]) -> Result<([StagePush; 6], u32)> {
        let mut push = [StagePush::default(); 6];
        // Each stage's part, as the half-open byte range [start, end).
        let mut spans: [Option<(u32, u32)>; 6] = [None; 6];
        let mut total = 0u32;
        for &(stage, root) in programs {
            let i = stage as usize;
            if spans[i].is_some() {
                return Err(Error::Other(format!("two programs for stage {stage:?}")));
            }
            let start = root.push_base;
            let end = start
                .checked_add(root.push_bytes())
                .filter(|&end| end <= MAX_PUSH)
                .ok_or_else(|| {
                    Error::Other(format!(
                        "the {stage:?} part (at {start}, {} bytes) passes the {MAX_PUSH}-byte push block",
                        root.push_bytes()
                    ))
                })?;
            let (Ok(base), Ok(root_views), Ok(user_words)) = (
                u16::try_from(start),
                u8::try_from(root.root_views.len()),
                u8::try_from(root.user_data_words),
            ) else {
                return Err(Error::Other(format!("the {stage:?} part is too large")));
            };
            let rooms = root.room_views();
            let rooms_at = if rooms == 0 {
                0
            } else {
                // Inside the part, which ends at or before MAX_PUSH (above).
                (start + root.rooms_at()) as u16
            };
            push[i] = StagePush {
                base,
                root_views,
                user_words,
                bounded: root.bounded_views(),
                rooms,
                rooms_at,
            };
            spans[i] = Some((start, end));
            total = total.max(end);
        }
        for (a, sa) in spans.iter().enumerate() {
            for (b, sb) in spans.iter().enumerate().skip(a + 1) {
                if let (Some((a0, a1)), Some((b0, b1))) = (sa, sb) {
                    // An empty part takes no bytes, so it overlaps nothing.
                    if a0 < a1 && b0 < b1 && a0 < b1 && b0 < a1 {
                        return Err(Error::Other(format!(
                            "stage parts {a} ({a0}..{a1}) and {b} ({b0}..{b1}) of the push block overlap"
                        )));
                    }
                }
            }
        }
        Ok((push, total))
    }

    pub fn destroy(self, dev: &Device) {
        debug_assert!(
            dev.device.handle() == self.device.handle(),
            "layouts destroyed on another device"
        );
        for (_, layout) in lock(&self.by_size).drain() {
            // SAFETY: made by `for_push_bytes`; the caller has destroyed
            // every pipeline made with it (the pool's `destroy`).
            unsafe { self.device.destroy_pipeline_layout(layout, None) };
        }
    }
}

/// Tickets are slots in a chunked, append-only table: a chunk is made once
/// and never moves, so `get` reads a slot with two atomic loads and no lock.
const CHUNK: usize = 1024;
const CHUNKS: usize = 4096;
/// The ticket of a request the table had no room for (`get` says so).
const NO_ROOM: u64 = u64::MAX;

/// Spec retained for evictable pipelines (compute or monolithic graphics) so
/// an evicted cold pipeline can be recreated from `VkPipelineCache` in <0.2 ms.
///
/// The job's SPIR-V is a [`Kept`] (`VICTORY_VK_SPIRV_DROP`): its words are
/// let go once the pipeline has not been asked for a while and read from
/// the translation cache again by [`RecreateSpec::job`].
#[allow(clippy::large_enum_variant)]
enum RecreateSpec {
    Compute {
        spirv: Kept,
        rest: CsRest,
    },
    MonolithicGfx {
        programs: Vec<(Stage, Kept)>,
        rest: GfxRest,
    },
}

/// A [`CsJob`] without its SPIR-V.
#[derive(Clone)]
struct CsRest {
    ticket: u64,
    push: [StagePush; 6],
    push_bytes: u32,
    layout: vk::PipelineLayout,
}

/// A [`GfxJob`] without its programs' SPIR-V.
#[derive(Clone)]
struct GfxRest {
    ticket: u64,
    key: GraphicsKey,
    push: [StagePush; 6],
    push_bytes: u32,
    layout: vk::PipelineLayout,
}

impl RecreateSpec {
    fn compute(j: CsJob) -> RecreateSpec {
        RecreateSpec::Compute {
            spirv: Kept::new(j.spirv),
            rest: CsRest {
                ticket: j.ticket,
                push: j.push,
                push_bytes: j.push_bytes,
                layout: j.layout,
            },
        }
    }

    fn monolithic(j: GfxJob) -> RecreateSpec {
        RecreateSpec::MonolithicGfx {
            programs: j
                .programs
                .into_iter()
                .map(|(s, p)| (s, Kept::new(p)))
                .collect(),
            rest: GfxRest {
                ticket: j.ticket,
                key: j.key,
                push: j.push,
                push_bytes: j.push_bytes,
                layout: j.layout,
            },
        }
    }

    /// What the job again is made of, nothing read yet.
    fn cold(&self) -> Cold {
        match self {
            RecreateSpec::Compute { spirv, rest } => Cold::new(
                true,
                ColdRest::Compute(rest.clone()),
                vec![(Stage::Compute, Source::Kept(spirv.clone()))],
            ),
            RecreateSpec::MonolithicGfx { programs, rest } => Cold::new(
                true,
                ColdRest::Graphics(Box::new(rest.clone())),
                programs
                    .iter()
                    .map(|(s, p)| (*s, Source::Kept(p.clone())))
                    .collect(),
            ),
        }
    }

    /// The job again, its SPIR-V read back if it was let go.
    fn job(&self) -> Result<Job> {
        Ok(match self {
            RecreateSpec::Compute { spirv, rest } => Job::Compute(CsJob {
                ticket: rest.ticket,
                spirv: spirv.get()?,
                push: rest.push,
                push_bytes: rest.push_bytes,
                layout: rest.layout,
            }),
            RecreateSpec::MonolithicGfx { programs, rest } => Job::Graphics(GfxJob {
                ticket: rest.ticket,
                key: rest.key.clone(),
                programs: programs
                    .iter()
                    .map(|(s, p)| Ok((*s, p.get()?)))
                    .collect::<Result<_>>()?,
                push: rest.push,
                push_bytes: rest.push_bytes,
                layout: rest.layout,
            }),
        })
    }
}

/// A library made once and shared by every pipeline whose key it fits.
type LibCell = Arc<OnceLock<Result<vk::Pipeline>>>;
type LibMap<K> = Mutex<HashMap<K, LibCell>>;

#[derive(Clone, PartialEq, Eq, Hash)]
struct Formats {
    colors: Vec<vk::Format>,
    depth: vk::Format,
    stencil: vk::Format,
}

/// What each library depends on. The vertex input and output libraries also
/// depend on whether strides are dynamic (`strides`: the key has vertex
/// input; `VERTEX_INPUT_BINDING_STRIDE` is vertex input interface state).
///
/// The two shader libraries (pre-rasterization, fragment shader) are
/// **format-free** (full precompile, 12-13): with dynamic rendering, a
/// pre-rasterization or fragment shader library reads only `viewMask` of its
/// `VkPipelineRenderingCreateInfo` (the formats belong to the fragment
/// output interface), so they are made with [`rendering_info_none`] and
/// keyed without the formats. One pre/frag pair then serves every format set
/// it is drawn into, and a library made by `victory warm` (from the PSO
/// book, whatever the formats at the draw) is the one a run asks the
/// driver's cache for. Their dynamic states are [`DYNAMIC_STATES`] alone: a
/// library's dynamic states count only for the state it holds (DXVK makes
/// its vertex input library with the stride and its shader libraries
/// without), so the stride is not part of their keys either.
#[derive(Clone, PartialEq, Eq, Hash)]
struct VertexLib {
    attrs: Vec<VertexAttr>,
    topology: vk::PrimitiveTopology,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PreLib {
    /// Per stage: its program's hash and whether the stage is robust (D3).
    programs: Vec<(Stage, [u8; 32], bool)>,
    raster: Raster,
    layout: vk::PipelineLayout,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FragLib {
    program: Option<[u8; 32]>,
    /// The fragment stage is robust (D3).
    robust: bool,
    depth_stencil: DepthStencil,
    samples: vk::SampleCountFlags,
    sample_mask: u32,
    alpha_to_coverage: bool,
    layout: vk::PipelineLayout,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct OutLib {
    formats: Formats,
    samples: vk::SampleCountFlags,
    sample_mask: u32,
    alpha_to_coverage: bool,
    blend: Vec<Blend>,
    strides: bool,
}

#[derive(Default)]
struct Libs {
    vertex: LibMap<VertexLib>,
    pre: LibMap<PreLib>,
    frag: LibMap<FragLib>,
    out: LibMap<OutLib>,
}

/// The two shader libraries of a graphics job ([`shader_lib_keys`]): their
/// keys and the programs they are made of.
struct ShaderLibs<'a> {
    pre: PreLib,
    frag: FragLib,
    pre_programs: Vec<(Stage, &'a Spirv, bool)>,
    pixel: Option<&'a Spirv>,
}

/// The pre-rasterization and fragment shader libraries of `key` made of
/// `programs` (one per stage) with push block `push` over `layout`: the
/// same keys whether the pool links a pipeline ([`build_graphics`]) or a
/// warm primes the libraries alone ([`CompilePool::prime_graphics_libs`]).
/// No formats in either ([`PreLib`]).
fn shader_lib_keys<'a>(
    push: &[StagePush; 6],
    layout: vk::PipelineLayout,
    key: &GraphicsKey,
    programs: &'a [(Stage, Arc<Spirv>)],
) -> Result<ShaderLibs<'a>> {
    let in_pre = |s: Stage| {
        matches!(
            s,
            Stage::Vertex | Stage::Geometry | Stage::Mesh | Stage::Amplification
        )
    };
    let pre_programs: Vec<(Stage, &Spirv, bool)> = programs
        .iter()
        .filter(|(s, _)| in_pre(*s))
        .map(|(s, p)| (*s, &**p, stage_robust_of(push, *s, p)))
        .collect();
    if pre_programs.is_empty() {
        return Err(Error::Other(
            "a graphics pipeline needs a pre-rasterization stage".into(),
        ));
    }
    let pixel = programs
        .iter()
        .find(|(s, _)| *s == Stage::Pixel)
        .map(|(_, p)| &**p);
    let pre = PreLib {
        programs: pre_programs
            .iter()
            .map(|&(s, p, r)| (s, spirv_hash(p), r))
            .collect(),
        raster: key.raster,
        layout,
    };
    let frag = FragLib {
        program: pixel.map(spirv_hash),
        robust: pixel.is_some_and(|p| stage_robust_of(push, Stage::Pixel, p)),
        depth_stencil: key.depth_stencil,
        samples: key.samples,
        sample_mask: key.sample_mask,
        alpha_to_coverage: key.alpha_to_coverage,
        layout,
    };
    Ok(ShaderLibs {
        pre,
        frag,
        pre_programs,
        pixel,
    })
}

/// What `VkPipelineCreationFeedback` said of one create (core 1.3;
/// `VK_EXT_pipeline_creation_feedback`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Feedback {
    /// The driver filled it in.
    pub valid: bool,
    /// `APPLICATION_PIPELINE_CACHE_HIT`: the whole object came from the
    /// `VkPipelineCache` (no compile).
    pub hit: bool,
    /// The driver's own time for the create, in ns.
    pub ns: u64,
}

impl Feedback {
    fn of(f: &vk::PipelineCreationFeedback) -> Feedback {
        let valid = f.flags.contains(vk::PipelineCreationFeedbackFlags::VALID);
        let fb = Feedback {
            valid,
            hit: valid
                && f.flags
                    .contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT),
            ns: if valid { f.duration } else { 0 },
        };
        if !fb.hit {
            // A create the driver did not report as a cache hit (or did not
            // report at all) may have added to the blob.
            DRIVER_MISSES.fetch_add(1, Ordering::Relaxed);
        }
        fb
    }
}

/// Creates not reported as `APPLICATION_PIPELINE_CACHE_HIT` (W5): what can
/// make the driver's blob worth saving again ([`save_blob_now_and_then`]).
static DRIVER_MISSES: AtomicU64 = AtomicU64::new(0);

/// How a library is made: extra create flags (the GPU test's
/// `FAIL_ON_PIPELINE_COMPILE_REQUIRED`) and, for a diagnostic only, the
/// old-style explicit formats in a shader library (`None` everywhere in the
/// pool: format-free).
#[derive(Clone, Copy, Default)]
struct How<'a> {
    flags: vk::PipelineCreateFlags,
    formats: Option<&'a Formats>,
}

/// One phase of a graphics job ([`Phases`]): its wall time, whether this
/// job made the object (else another job's, shared) and the driver's
/// feedback when it did.
#[derive(Clone, Copy, Debug, Default)]
struct Phase {
    ms: f64,
    made: Option<Feedback>,
}

impl Phase {
    fn since(t: Instant, made: Option<Feedback>) -> Phase {
        Phase {
            ms: t.elapsed().as_secs_f64() * 1e3,
            made,
        }
    }
}

impl std::fmt::Display for Phase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:.1}", self.ms)?;
        match self.made {
            None => write!(f, "(shared)"),
            Some(fb) if !fb.valid => write!(f, "(made)"),
            Some(fb) => write!(
                f,
                "({} {:.1})",
                if fb.hit { "hit" } else { "miss" },
                fb.ns as f64 / 1e6
            ),
        }
    }
}

/// Where a graphics job's time went (`say_slow_gfx`): the monolithic cache
/// probe, then each library (`(shared)`: another job's; `(hit ms)` /
/// `(miss ms)`: the driver's feedback and own time) and the fast link.
/// The feedback knows of our `VkPipelineCache` alone: where the driver keeps
/// the pipelines itself (`driver_cache`) all say `miss`, and only the time
/// tells one it had from one it compiled.
#[derive(Clone, Copy, Debug, Default)]
struct Phases {
    mono: f64,
    vertex: Option<Phase>,
    pre: Phase,
    frag: Phase,
    out: Phase,
    link: Phase,
}

impl std::fmt::Display for Phases {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "mono={:.1}", self.mono)?;
        if let Some(v) = &self.vertex {
            write!(f, " vertex={v}")?;
        }
        write!(
            f,
            " pre={} frag={} out={} link={}",
            self.pre, self.frag, self.out, self.link
        )
    }
}

/// The requests the pool has seen, for "one pipeline per key".
#[derive(Default)]
struct Seen {
    graphics: HashMap<GraphicsKey, u64>,
    /// Compute: blake3 over the words, the wave size and the root layout.
    compute: HashMap<[u8; 32], u64>,
}

#[derive(Clone)]
struct CsJob {
    ticket: u64,
    spirv: Arc<Spirv>,
    push: [StagePush; 6],
    push_bytes: u32,
    layout: vk::PipelineLayout,
}

#[derive(Clone)]
struct GfxJob {
    ticket: u64,
    key: GraphicsKey,
    programs: Vec<(Stage, Arc<Spirv>)>,
    push: [StagePush; 6],
    push_bytes: u32,
    layout: vk::PipelineLayout,
}

struct OptJob {
    ticket: u64,
    /// The libraries of the fast link, in link order.
    libs: Vec<vk::Pipeline>,
    push: [StagePush; 6],
    push_bytes: u32,
    layout: vk::PipelineLayout,
    strip_cut: bool,
    /// `Pipeline::robust` of the job (after P3's narrowing, [`gfx_robust`]).
    robust: bool,
    /// `Pipeline::uav_writes` of the job ([`gfx_uav_writes`]).
    uav_writes: bool,
    /// `Pipeline::has_dynamic_stride` of the job.
    has_dynamic_stride: bool,
    /// Raw `VkShaderStageFlags` for DGC execution-set registration.
    dgc_stages: u32,
    /// `Pipeline::uses_ray_query` of the job.
    uses_ray_query: bool,
}

enum Job {
    Compute(CsJob),
    Graphics(GfxJob),
    Optimise(OptJob),
}

impl Job {
    fn ticket(&self) -> u64 {
        match self {
            Job::Compute(j) => j.ticket,
            Job::Graphics(j) => j.ticket,
            Job::Optimise(j) => j.ticket,
        }
    }
}

/// Three queues: workers take a request a recording waits for
/// ([`CompilePool::hurry`]) first, then requests for a first pipeline, then
/// optimising links.
#[derive(Default)]
struct Queues {
    /// Jobs a recording is waiting for (rung 1, run 1114: a title thread
    /// waited 10 s for one queued behind the thousands of pipelines the
    /// title makes at boot).
    urgent: VecDeque<Job>,
    fast: VecDeque<Job>,
    opt: VecDeque<Job>,
    /// Programs whose words the readers get ([`words`]).
    read: VecDeque<words::Read>,
    /// Graphics pipelines currently in flight across `Job::Graphics` and
    /// `Job::Optimise`. When 0 (and `retire_fast` is empty), no thread or
    /// fast-linked pipeline can reference any GPL library in `Shared::libs`.
    gfx_active: usize,
    /// When `gfx_active` last dropped to 0, to debounce draining `libs`.
    last_gfx_done: Option<Instant>,
    shutdown: bool,
}

impl Queues {
    /// Jobs and reads that no thread has taken yet.
    fn waiting(&self) -> usize {
        self.urgent.len() + self.fast.len() + self.opt.len() + self.read.len()
    }
}

/// Everything the workers share. They hold `Arc`s of it, and own clones of
/// the device; nothing here is borrowed across threads.
struct Shared {
    device: ash::Device,
    instance: ash::Instance,
    pdev: vk::PhysicalDevice,
    layouts: Arc<Layouts>,
    cache: Arc<Cache>,
    /// Read and filled where the driver has no cache of its own
    /// ([`Shared::made_through`]).
    vk_cache: vk::PipelineCache,
    /// The driver's own cache, where it has one.
    own: DriverCache,
    /// The card's smallest and largest subgroup sizes, and whether a
    /// compute pipeline may ask for one.
    subgroups: (u32, u32),
    can_pick_subgroup: bool,
    /// What the device was made with (the fixed `WANTED` set).
    gpl: bool,
    divisor: bool,
    conservative: bool,
    /// True when `dev.dgc.is_some()` (adds `VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT`).
    dgc_bindable: bool,
    /// Optional `VkIndirectExecutionSetEXT` registry for `Full` DGC mode.
    dgc_exec_sets: Option<Arc<crate::dgc::DgcExecSets>>,
    next: AtomicU64,
    /// Apart from the queues and counters that the workers write: every `get`
    /// reads these.
    chunks: Apart<Box<[OnceLock<Chunk>]>>,
    seen: Mutex<Seen>,
    libs: Libs,
    /// What a warm has made so far ([`warm`]).
    primed: Mutex<PrimeSeen>,
    queues: Mutex<Queues>,
    /// Latest presented frame number, updated by `CompilePool::on_frame`.
    frame: Apart<AtomicU64>,
    /// Incremented whenever any live `VkPipeline` is replaced (`publish_live`
    /// superseding a prior/fast pipeline) or evicted (`on_frame` sweep).
    /// Cross-list recording caches key on this generation so no evicted or
    /// superseded pipeline handle can ever be reused.
    live_gen: Apart<AtomicU64>,
    /// Superseded `slot.fast` pipelines awaiting deferred `vkDestroyPipeline`:
    /// `(published_at_frame, handle)`.
    retire_fast: Mutex<Vec<(u64, vk::Pipeline)>>,
    /// When the frames were, for the eviction's ages.
    clock: Mutex<FrameClock>,
    /// Whether the last sweep's frames were the world's (for the log).
    in_world: AtomicBool,
    /// Running totals for logging (`fast_destroyed`, `libs_destroyed`, `evicted`, `mono_hits`).
    trimmed_fast: AtomicU64,
    trimmed_libs: AtomicU64,
    evicted_total: AtomicU64,
    mono_hits: AtomicU64,
    cache_control: bool,
    /// `VICTORY_VK_PIPE_STATS=1`: the executables' statistics ([`stats`]).
    pipe_exec: Option<ash::khr::pipeline_executable_properties::Device>,
    work: Condvar,
    /// The urgent worker sleeps here ([`CompilePool::hurry`] wakes it).
    urgent_work: Condvar,
    /// The readers sleep here ([`words`]).
    read_work: Condvar,
    /// `wait` sleeps here; a worker locks it after setting a result.
    done: Mutex<()>,
    done_cv: Condvar,
}

impl Shared {
    /// The `VkPipelineCache` a pipeline is made through: none where the
    /// driver keeps them itself (`shader::driver_cache`).
    fn made_through(&self) -> vk::PipelineCache {
        if self.own.keeps() {
            vk::PipelineCache::null()
        } else {
            self.vk_cache
        }
    }

    /// Saves the driver's blob, unless the driver keeps the pipelines itself:
    /// then the blob of an earlier version is only in the way (it can be
    /// gigabytes), and goes. What the pipelines take on disk.
    fn save_blob(&self) -> Result<usize> {
        if self.own.keeps() {
            self.cache.drop_pipeline_blob();
            return Ok(self.own.bytes() as usize);
        }
        let t = times::Began::now();
        // SAFETY: the cache is internally synchronised (no EXTERNALLY_SYNCHRONIZED flag).
        let blob = unsafe { self.device.get_pipeline_cache_data(self.vk_cache) }
            .map_err(|e| Error::vk("vkGetPipelineCacheData", e))?;
        times::note(Work::Blob, t, &"taken", blob.len(), String::new);
        if !blob.is_empty() {
            let t = times::Began::now();
            self.cache.save_pipeline_blob(&blob)?;
            times::note(Work::Blob, t, &"written", blob.len(), String::new);
        }
        Ok(blob.len())
    }

    /// What makes a compute pipeline another one: its program, the wave size
    /// it asks for and its root layout.
    fn compute_key(&self, spirv: &Spirv, root: &RootLayout) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(&spirv.wave_size.to_le_bytes());
        h.update(&(spirv.words.len() as u64).to_le_bytes());
        hash_words(&mut h, &spirv.words);
        h.update(&root.key_bytes());
        // T3.4: a pipeline made with CAPTURE_STATISTICS_KHR is another pipeline
        // (graphics keys carry the program hashes the choice follows from).
        if self.pipe_exec.is_some() && stats::wanted(spirv).is_some() {
            h.update(b"capture-statistics");
        }
        // T3.4 P3: a stage made without robustness is another pipeline.
        if narrowed(spirv) {
            h.update(b"robust-narrow");
        }
        *h.finalize().as_bytes()
    }

    /// Whether the card can run a compute program that asks for `wave` lanes
    /// (0: any).
    fn wave_fits(&self, wave: u32) -> Result<()> {
        let (lo, hi) = self.subgroups;
        if wave != 0 && (!self.can_pick_subgroup || !(lo..=hi).contains(&wave)) {
            return Err(Error::Unsupported(
                "a compute program's wave size is outside the card's subgroup sizes",
            ));
        }
        Ok(())
    }

    /// Each stage's part of the push block, the block's size and the pipeline
    /// layout of a pipeline of `roots`.
    fn plan(
        &self,
        roots: &[(Stage, &RootLayout)],
    ) -> Result<([StagePush; 6], u32, vk::PipelineLayout)> {
        let (push, total) = Layouts::plan(roots)?;
        let layout = self.layouts.for_push_bytes(&self.device, total)?;
        Ok((push, round_push(total), layout))
    }

    fn slot(&self, id: u64) -> Option<Slot<'_>> {
        let id = usize::try_from(id).ok()?;
        self.chunks.get(id / CHUNK)?.get()?.slot(id % CHUNK)
    }

    /// [`Self::slot`]'s live pipeline.
    #[inline]
    fn made(&self, id: u64) -> Option<&Made> {
        let id = usize::try_from(id).ok()?;
        self.chunks.get(id / CHUNK)?.get()?.made(id % CHUNK)
    }

    /// A new ticket (its chunk made if it is the first of it), or `None`.
    fn new_ticket(&self) -> Option<u64> {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let chunk = self.chunks.get(usize::try_from(id).ok()? / CHUNK)?;
        chunk.get_or_init(|| Chunk::new(CHUNK));
        Some(id)
    }

    fn wake(&self) {
        drop(lock(&self.done));
        self.done_cv.notify_all();
    }

    fn publish(&self, id: u64, r: Result<Pipeline>) {
        if let Some(slot) = self.slot(id) {
            let _ = slot.fast.set(r);
            slot.reading.store(false, Ordering::Release);
            slot.waited.clear();
        }
        self.wake();
    }

    fn publish_live(&self, id: u64, p: Pipeline, evictable: Option<RecreateSpec>) {
        if let Some(slot) = self.slot(id) {
            if let Some(spec) = evictable {
                let _ = slot.recreate.set(spec);
                slot.evictable.store(true, Ordering::Release);
            }
            let f = self.frame.load(Ordering::Acquire);
            let prev = slot.made.publish(&p, f);
            slot.recreating.store(false, Ordering::Release);
            slot.waited.clear();
            let mut retired = false;
            if let Some(prev) = prev {
                lock(&self.retire_fast).push((f, prev));
                retired = true;
            }
            if let Some(Ok(fast_p)) = slot.fast.get()
                && !slot.fast_retired.swap(true, Ordering::AcqRel)
            {
                lock(&self.retire_fast).push((f, fast_p.pipeline));
                retired = true;
            }
            if retired {
                self.live_gen.fetch_add(1, Ordering::Release);
            }
        }
        self.wake();
    }

    fn enqueue_urgent(&self, job: Job) {
        let mut q = lock(&self.queues);
        if q.shutdown {
            return;
        }
        if matches!(job, Job::Graphics(_)) {
            q.gfx_active += 1;
        }
        q.urgent.push_back(job);
        drop(q);
        self.urgent_work.notify_one();
        self.wake_general_for_urgent();
    }

    /// W39-2: the general workers an urgent job wakes ([`general_wake`]).
    fn wake_general_for_urgent(&self) {
        match general_wake(hurry_all_on()) {
            GeneralWake::All => self.work.notify_all(),
            GeneralWake::One => self.work.notify_one(),
        }
    }

    fn enqueue(&self, job: Job) {
        let mut q = lock(&self.queues);
        if q.shutdown {
            return;
        }
        match job {
            Job::Optimise(_) => q.opt.push_back(job),
            Job::Graphics(_) => {
                q.gfx_active += 1;
                q.fast.push_back(job);
            }
            Job::Compute(_) => q.fast.push_back(job),
        }
        drop(q);
        self.work.notify_one();
    }

    /// Hands an active graphics ticket from `Job::Graphics` into `Job::Optimise`
    /// without dropping `gfx_active` in between.
    fn handoff_to_opt(&self, job: OptJob, guard: GfxActiveGuard<'_>) {
        let mut q = lock(&self.queues);
        if q.shutdown {
            drop(q);
            drop(guard);
            return;
        }
        q.opt.push_back(Job::Optimise(job));
        std::mem::forget(guard);
        drop(q);
        self.work.notify_one();
    }

    fn finish_gfx(&self) {
        let mut q = lock(&self.queues);
        q.gfx_active = q.gfx_active.saturating_sub(1);
        if q.gfx_active == 0 {
            q.last_gfx_done = Some(Instant::now());
        }
    }

    /// The next job for a worker, and whether it was a waited-for one;
    /// `urgent_only`: the worker kept for the jobs a recording waits for
    /// ([`CompilePool::hurry`]).
    fn next_job(&self, urgent_only: bool) -> Option<(Job, bool)> {
        let mut q = lock(&self.queues);
        loop {
            if q.shutdown {
                return None;
            }
            let q2 = &mut *q;
            // `pick` takes a waited-for job first whenever there is one.
            let from_urgent = !q2.urgent.is_empty();
            if let Some(j) = pick(&mut q2.urgent, &mut q2.fast, &mut q2.opt, urgent_only) {
                return Some((j, from_urgent));
            }
            // The urgent worker waits on its own condvar: a general job's
            // notify_one must not be spent waking it (r1f gate: a lost
            // wakeup left a test's pipeline unmade).
            let cv = if urgent_only {
                &self.urgent_work
            } else {
                &self.work
            };
            q = cv.wait(q).unwrap_or_else(|p| p.into_inner());
        }
    }
}

// ---- W39-2 (12-13): pipeline bursts at cutscene cuts ----------------------
//
// Run 2339 (m1 intro): 1,423 pipeline evictions mid-cutscene under the code
// default of 1200 frames (~35 s at the cutscene's rate; the launcher already
// sets 18000), and camera cuts that each bind ~185 first pipelines (f4071:
// an 880 ms frame). Every recording that misses hurries its ticket into
// `urgent`, which the urgent worker (ABOVE_NORMAL) and every general worker
// (`pick` prefers it) drain. But a hurried job was in `fast`, so no general
// worker was idle (an idle one would have taken it from there): they finish
// their background compile first and then take urgent jobs at BELOW_NORMAL
// (Wave 35), where the title's own threads (~8.5 of 12 busy) preempt them.
//
// `VICTORY_VK_PIPE_HURRY_ALL` (on; `=0`: as before):
// - a general worker runs a waited-for job at the urgent worker's priority
//   (+1) and drops back to -1 for the next background job: raised only while
//   it compiles something a title thread is blocked on;
// - an urgent job wakes every idle general worker (`notify_all`), not one;
// - a waiting recording parks on the pool's done condvar
//   ([`CompilePool::park`]) between checks instead of a plain 200 us sleep,
//   so it resumes as soon as a pipeline is published.
// The eviction default is now [`EVICT_FRAMES_DEFAULT`] (no switch: set
// `VICTORY_VK_PIPE_EVICT_FRAMES` for the old value).

/// `VICTORY_VK_PIPE_EVICT_FRAMES` when unset or not a number (W39-2; the
/// launcher's value).
pub const EVICT_FRAMES_DEFAULT: u64 = 18_000;

/// The eviction age in frames for `VICTORY_VK_PIPE_EVICT_FRAMES` = `v`.
#[cfg(test)]
fn evict_frames_of(v: Option<&str>) -> u64 {
    evict_frames_with_default(v, EVICT_FRAMES_DEFAULT)
}

fn evict_frames_with_default(v: Option<&str>, default: u64) -> u64 {
    v.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default)
}

/// `VICTORY_VK_PIPE_EVICT_UNUSED_FRAMES` when unset or not a number.
pub const EVICT_UNUSED_FRAMES_DEFAULT: u64 = 3_600;

/// The eviction age in frames of a pipeline no recording has asked for yet,
/// for `VICTORY_VK_PIPE_EVICT_UNUSED_FRAMES` = `v` and the general age
/// `evict_frames` (never above it; `0`: the general age, as before).
///
/// The warm-up makes every pipeline of the blob (~7,300 at 12-19), and a
/// scene asks for a fraction of them. The driver keeps pipelines in card
/// memory of its own that grows by doubling: 64, 128 and 256 MB at the
/// warm-up, then 512 MB once one more does not fit (about five minutes into
/// a 4K city drive), plus ~490 MB it reports as pipeline memory. With the
/// general age (18,000 frames, W39-2: evicting pipelines a cutscene comes
/// back to cost bursts) nothing is evicted in a session's first ten minutes.
/// A pipeline nobody has asked for is a different case: nothing waits for
/// it, and one that is asked for later is made again from the pipeline
/// cache as any evicted one is. Run 12-19 with every age at 3,600: the
/// 512 MB step did not happen and pipeline memory was 225 MB for 495 MB
/// (about 780 MB of card memory), 155 pipelines made again.
#[cfg(test)]
fn evict_unused_frames_of(v: Option<&str>, evict_frames: u64) -> u64 {
    evict_unused_frames_with_default(v, evict_frames, EVICT_UNUSED_FRAMES_DEFAULT)
}

fn evict_unused_frames_with_default(v: Option<&str>, evict_frames: u64, default: u64) -> u64 {
    match v
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default)
    {
        0 => evict_frames,
        n => n.min(evict_frames),
    }
}

/// `VICTORY_VK_PIPE_HURRY_ALL` (on; `=0` off).
pub fn hurry_all_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_PIPE_HURRY_ALL").map_or(true, |v| v.trim() != "0"))
}

/// Idle general workers an urgent job wakes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GeneralWake {
    One,
    All,
}

fn general_wake(hurry_all: bool) -> GeneralWake {
    if hurry_all {
        GeneralWake::All
    } else {
        GeneralWake::One
    }
}

/// Priority for urgent/waited-for compile workers and SPIR-V readers
/// (`VICTORY_VK_PIPE_URGENT_PRIO`, default `2` = `THREAD_PRIORITY_HIGHEST`,
/// matching the recording thread waiting on them so other priority-2 title job
/// threads don't starve `first bind` compiles for 20–100 ms; `1` = old
/// `ABOVE_NORMAL`).
fn urgent_priority() -> i32 {
    static P: OnceLock<i32> = OnceLock::new();
    *P.get_or_init(|| {
        std::env::var("VICTORY_VK_PIPE_URGENT_PRIO")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .filter(|&p| matches!(p, -1..=2))
            .unwrap_or(2)
    })
}

/// The thread priority a worker runs a job at (`set_current_thread_priority`
/// units): the urgent worker always `urgent_priority()`; a general one the
/// same for a waited-for job (`from_urgent`) under `hurry_all`, otherwise -1.
fn job_priority(urgent_only: bool, from_urgent: bool, hurry_all: bool) -> i32 {
    if urgent_only || (from_urgent && hurry_all) {
        urgent_priority()
    } else {
        -1
    }
}

/// The job a worker takes: a waited-for one first, then a first pipeline,
/// then an optimising link; the urgent worker takes waited-for ones only.
fn pick<J>(
    urgent: &mut VecDeque<J>,
    fast: &mut VecDeque<J>,
    opt: &mut VecDeque<J>,
    urgent_only: bool,
) -> Option<J> {
    if urgent_only {
        return urgent.pop_front();
    }
    urgent
        .pop_front()
        .or_else(|| fast.pop_front())
        .or_else(|| opt.pop_front())
}

/// Takes the job of `ticket` out of `q`, if it is there.
fn take_ticket<J>(q: &mut VecDeque<J>, ticket: u64, id: impl Fn(&J) -> u64) -> Option<J> {
    let at = q.iter().position(|j| id(j) == ticket)?;
    q.remove(at)
}

/// The compile pool: worker threads turning SPIR-V into pipelines.
pub struct CompilePool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl CompilePool {
    /// `threads` workers (the plan: cores the title leaves idle, low
    /// priority). Each keeps clones of the device (`ash::Device` and the
    /// GPL/shader-object loaders it needs), the cache and the layouts.
    pub fn new(
        dev: &Device,
        layouts: Arc<Layouts>,
        cache: Arc<Cache>,
        threads: usize,
    ) -> Result<CompilePool> {
        let mut sub = vk::PhysicalDeviceVulkan13Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sub);
        // SAFETY: a plain query; `sub` outlives it.
        unsafe {
            dev.instance
                .get_physical_device_properties2(dev.pdev, &mut p2)
        };
        let subgroups = (sub.min_subgroup_size, sub.max_subgroup_size);
        let can_pick_subgroup = dev.feats.v13.subgroup_size_control == vk::TRUE
            && sub
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE);
        let enabled = |name: &str| dev.enabled.iter().any(|e| e == name);
        let own = DriverCache::new(dev.props.vendor_id);
        // The driver's blob from the last run; a stale one is the driver's to refuse.
        let t = times::Began::now();
        let blob = if own.keeps() {
            Vec::new()
        } else {
            cache.pipeline_blob().unwrap_or_default()
        };
        times::note(Work::Blob, t, &"read", blob.len(), String::new);
        LOADED_BLOB_BYTES.store(blob.len() as u64, Ordering::Relaxed);
        if own.keeps() {
            tracing::info!(
                bytes = own.bytes(),
                "vk pipelines are in the driver's own cache"
            );
        } else {
            tracing::info!(bytes = blob.len(), "vk pipeline cache blob loaded");
        }
        let ci = vk::PipelineCacheCreateInfo::default().initial_data(&blob);
        // SAFETY: a valid create info; destroyed by `destroy`.
        let t = times::Began::now();
        let vk_cache = unsafe { dev.device.create_pipeline_cache(&ci, None) }
            .map_err(|e| Error::vk("vkCreatePipelineCache", e))?;
        times::note(Work::Blob, t, &"given", blob.len(), String::new);
        let shared = Arc::new(Shared {
            device: dev.device.clone(),
            instance: dev.instance.clone(),
            pdev: dev.pdev,
            layouts,
            cache,
            vk_cache,
            own,
            subgroups,
            can_pick_subgroup,
            gpl: dev.feats.gpl.graphics_pipeline_library == vk::TRUE,
            divisor: enabled("VK_EXT_vertex_attribute_divisor"),
            conservative: enabled("VK_EXT_conservative_rasterization"),
            dgc_bindable: dev.dgc.is_some(),
            dgc_exec_sets: dev.dgc_exec_sets.clone(),
            next: AtomicU64::new(0),
            chunks: Apart((0..CHUNKS).map(|_| OnceLock::new()).collect()),
            seen: Mutex::new(Seen::default()),
            libs: Libs::default(),
            primed: Mutex::new(PrimeSeen::default()),
            queues: Mutex::new(Queues::default()),
            frame: Apart(AtomicU64::new(0)),
            live_gen: Apart(AtomicU64::new(1)),
            retire_fast: Mutex::new(Vec::new()),
            clock: Mutex::default(),
            in_world: AtomicBool::new(false),
            trimmed_fast: AtomicU64::new(0),
            trimmed_libs: AtomicU64::new(0),
            evicted_total: AtomicU64::new(0),
            mono_hits: AtomicU64::new(0),
            cache_control: dev.feats.v13.pipeline_creation_cache_control == vk::TRUE,
            pipe_exec: dev.pipe_exec.clone().filter(|_| stats::on()),
            work: Condvar::new(),
            urgent_work: Condvar::new(),
            read_work: Condvar::new(),
            done: Mutex::new(()),
            done_cv: Condvar::new(),
        });
        let mut pool = CompilePool {
            shared,
            workers: Vec::new(),
        };
        // `threads` workers, and one more kept for the jobs a recording waits
        // for: with every worker on a boot-time pipeline (~1 s each), a
        // hurried job waited for one of them to finish first (run 1119: back
        // to back waits of 1.0-2.5 s until the title's 30 s watchdog fired).
        for i in 0..=threads.max(1) {
            let sh = pool.shared.clone();
            let urgent_only = i == threads.max(1);
            let name = if urgent_only {
                "vk-pipeline-urgent".to_string()
            } else {
                format!("vk-pipeline-{i}")
            };
            let spawned = compile_thread(name).spawn(move || {
                // Wave 35: background shader compilers at BELOW_NORMAL (-1) like D3D12
                // so they don't starve render/sync threads; urgent worker at ABOVE_NORMAL (+1).
                // W39-2: a general worker is raised while it runs a
                // waited-for job (`worker`, `job_priority`).
                crate::set_current_thread_priority(job_priority(urgent_only, false, false));
                worker(sh, urgent_only)
            });
            match spawned {
                Ok(h) => pool.workers.push(h),
                Err(e) => return Err(pool.not_made(&e)),
            }
        }
        if super::keep::async_read() {
            for i in 0..words::READERS {
                let sh = pool.shared.clone();
                let spawned = compile_thread(format!("vk-pipeline-read-{i}")).spawn(move || {
                    // As the urgent worker: a recording waits for each read.
                    crate::set_current_thread_priority(job_priority(true, true, false));
                    words::reader(&sh);
                });
                match spawned {
                    Ok(h) => pool.workers.push(h),
                    Err(e) => return Err(pool.not_made(&e)),
                }
            }
        }
        Ok(pool)
    }

    /// A thread of a new pool did not start: the rest are stopped.
    fn not_made(mut self, e: &std::io::Error) -> Error {
        self.stop();
        if let Ok(sh) = Arc::try_unwrap(self.shared) {
            sh.teardown();
        }
        Error::Other(format!("compile pool thread: {e}"))
    }

    /// A compute pipeline for `spirv` (honouring its required wave size;
    /// `Unsupported` through `get` if the card can't run it).
    pub fn compute(&self, spirv: Arc<Spirv>, root: RootLayout) -> Ticket {
        let sh = &self.shared;
        let key = sh.compute_key(&spirv, &root);
        let id = {
            let mut seen = lock(&sh.seen);
            if let Some(&id) = seen.compute.get(&key) {
                return Ticket(id);
            }
            let Some(id) = sh.new_ticket() else {
                return Ticket(NO_ROOM);
            };
            seen.compute.insert(key, id);
            id
        };
        let planned = sh
            .wave_fits(spirv.wave_size)
            .and_then(|()| sh.plan(&[(Stage::Compute, &root)]));
        match planned {
            Ok((push, push_bytes, layout)) => sh.enqueue(Job::Compute(CsJob {
                ticket: id,
                spirv,
                push,
                push_bytes,
                layout,
            })),
            Err(e) => sh.publish(id, Err(e)),
        }
        Ticket(id)
    }

    /// A graphics pipeline from one program per stage, each with its own
    /// root layout: fast-linked from libraries now (ready on return if
    /// every library is cached), optimised later.
    pub fn graphics(
        &self,
        key: &GraphicsKey,
        programs: Vec<(Stage, Arc<Spirv>, RootLayout)>,
    ) -> Ticket {
        self.graphics_with(key, programs, None)
    }

    /// [`CompilePool::graphics`] with words of the draw's own in the push block, where `own` lies.
    /// They are [`Stage::Compute`]'s part, which no graphics pipeline has a program for: the
    /// recorder is given them as that stage's user data.
    pub fn graphics_with(
        &self,
        key: &GraphicsKey,
        programs: Vec<(Stage, Arc<Spirv>, RootLayout)>,
        own: Option<&RootLayout>,
    ) -> Ticket {
        let held = programs
            .into_iter()
            .map(|(s, p, r)| (s, Source::Held(p), r))
            .collect();
        self.graphics_from(key, held, own)
    }

    /// [`CompilePool::graphics_with`] of programs whose words need not be in
    /// memory: the readers get those that are not, all at once, and the
    /// pipeline is made after ([`words`]). Reads nothing on this thread.
    pub fn graphics_from(
        &self,
        key: &GraphicsKey,
        programs: Vec<(Stage, Source, RootLayout)>,
        own: Option<&RootLayout>,
    ) -> Ticket {
        let sh = &self.shared;
        let id = {
            let mut seen = lock(&sh.seen);
            if let Some(&id) = seen.graphics.get(key) {
                return Ticket(id);
            }
            let Some(id) = sh.new_ticket() else {
                return Ticket(NO_ROOM);
            };
            seen.graphics.insert(key.clone(), id);
            id
        };
        let roots: Vec<_> = programs
            .iter()
            .map(|(s, _, r)| (*s, r))
            .chain(own.map(|r| (Stage::Compute, r)))
            .collect();
        let planned = if sh.gpl {
            sh.plan(&roots)
        } else {
            Err(Error::Unsupported("graphics pipeline libraries"))
        };
        match planned {
            Ok((push, push_bytes, layout)) => sh.gather(Cold::new(
                false,
                ColdRest::Graphics(Box::new(GfxRest {
                    ticket: id,
                    key: key.clone(),
                    push,
                    push_bytes,
                    layout,
                })),
                programs.into_iter().map(|(s, p, _)| (s, p)).collect(),
            )),
            Err(e) => sh.publish(id, Err(e)),
        }
        Ticket(id)
    }

    /// The pipeline, if made (the best one so far).
    #[inline]
    pub fn get(&self, t: Ticket) -> Option<Result<Pipeline>> {
        if let Some(made) = self.shared.made(t.0)
            && let Some(p) = made.get(self.shared.frame.load(Ordering::Relaxed))
        {
            return Some(Ok(p));
        }
        self.get_other(t)
    }

    /// Monotonic generation bumped whenever any live pipeline is evicted or
    /// superseded. Cross-list pipeline caches invalidate whenever this moves.
    #[inline]
    pub fn live_gen(&self) -> u64 {
        self.shared.live_gen.load(Ordering::Acquire)
    }

    /// Latest presented frame number observed by the pool (`on_frame`).
    #[inline]
    pub fn current_frame(&self) -> u64 {
        self.shared.frame.load(Ordering::Relaxed)
    }

    /// [`Self::get`] of a pipeline that has no live optimised form.
    #[cold]
    fn get_other(&self, t: Ticket) -> Option<Result<Pipeline>> {
        if t.0 == NO_ROOM {
            return Some(Err(Error::Exhausted("pipeline tickets")));
        }
        let slot = self.shared.slot(t.0)?;
        if slot.made.evicted.load(Ordering::Acquire) {
            if !slot.recreating.swap(true, Ordering::AcqRel)
                && let Some(spec) = slot.recreate.get()
            {
                crate::pace::add(crate::pace::P::PipeRecreated, 1);
                let _asking = super::cache::Asking::begin();
                if super::keep::async_read() {
                    self.shared.gather(spec.cold());
                    return None;
                }
                match spec.job() {
                    Ok(job) => self.shared.enqueue_urgent(job),
                    // Its SPIR-V is gone from the cache (said by `Kept`):
                    // the pipeline stays evicted, and a later ask tries again.
                    Err(_) => slot.recreating.store(false, Ordering::Release),
                }
            }
            return None;
        }
        slot.fast.get().cloned()
    }

    /// What is left of the one wait of `limit` a recording gives `t`'s
    /// pipeline, on whatever thread and in whatever frame; it begins with the
    /// first call and starts over when the pipeline is made or evicted.
    /// `None`: it is over (the draw is skipped at once).
    pub fn wait_left(&self, t: Ticket, limit: Duration) -> Option<Duration> {
        let Some(slot) = self.shared.slot(t.0) else {
            return Some(limit);
        };
        // The wait is for the compile: it begins when the words are there,
        // as when the recording read them itself.
        let read = self.shared.wait_for_words(&slot);
        slot.waited
            .left(crate::pace::now_ns(), limit)
            .map(|left| left + read)
    }

    /// Moves `t`'s first-pipeline job ahead of every other queued job: a
    /// recording on a title thread is waiting for it. Its place in the
    /// first-pipeline queue it left (0: next), or `None` if it is not queued
    /// (being made, made, or an optimising link only).
    pub fn hurry(&self, t: Ticket) -> Option<usize> {
        let sh = &self.shared;
        let mut q = lock(&sh.queues);
        let at = q.fast.iter().position(|j| j.ticket() == t.0)?;
        let job = take_ticket(&mut q.fast, t.0, Job::ticket)?;
        q.urgent.push_back(job);
        drop(q);
        // The urgent worker, and idle general ones if there are any
        // (whichever comes first takes it; the others find nothing and
        // wait). W39-2: every idle one (`VICTORY_VK_PIPE_HURRY_ALL`).
        sh.urgent_work.notify_one();
        sh.wake_general_for_urgent();
        Some(at)
    }

    /// W39-2: sleeps a recording waiting for a pipeline for up to `d`, or
    /// until a worker publishes any pipeline (`done_cv`), whichever comes
    /// first; the caller checks its ticket again. A publish between the
    /// caller's check and this lock is missed, and costs at most `d` (as
    /// the plain sleep it replaces did).
    pub fn park(&self, d: Duration) {
        let sh = &self.shared;
        let g = lock(&sh.done);
        drop(sh.done_cv.wait_timeout(g, d));
    }

    /// Jobs queued or being compiled (`victory warm --vk` waits for 0, so the
    /// optimised pipelines are in the blob too).
    pub fn busy(&self) -> usize {
        let q = lock(&self.shared.queues);
        q.waiting() + RUNNING.load(Ordering::Relaxed) as usize
    }

    /// Drops every job still queued (not those being compiled): each of
    /// their tickets reads as an error (`cancelled`), so a `wait` on one
    /// returns. For `victory warm --vk` stopped early: what is made stays
    /// in the driver's cache, which the caller then saves. Returns how many
    /// jobs were dropped.
    pub fn cancel_queued(&self) -> usize {
        let (jobs, reads) = {
            let mut q = lock(&self.shared.queues);
            let reads: Vec<words::Read> = q.read.drain(..).collect();
            let mut jobs: Vec<Job> = q.urgent.drain(..).collect();
            jobs.extend(q.fast.drain(..));
            jobs.extend(q.opt.drain(..));
            // A queued graphics job (first or optimising) counted itself
            // active when it was queued.
            let gfx = jobs
                .iter()
                .filter(|j| matches!(j, Job::Graphics(_) | Job::Optimise(_)))
                .count();
            q.gfx_active = q.gfx_active.saturating_sub(gfx);
            if q.gfx_active == 0 {
                q.last_gfx_done = Some(Instant::now());
            }
            (jobs, reads)
        };
        // (A pipeline waits for up to one read a stage: it is one job.)
        let unread: std::collections::HashSet<u64> =
            reads.iter().map(words::Read::ticket).collect();
        for &id in &unread {
            self.shared
                .publish(id, Err(Error::Other("cancelled".into())));
        }
        for j in &jobs {
            // A ticket whose first pipeline exists keeps it (`publish`
            // sets the slot once).
            self.shared
                .publish(j.ticket(), Err(Error::Other("cancelled".into())));
        }
        jobs.len() + unread.len()
    }

    /// As [`CompilePool::busy`], but never waits for the queues' lock: `None`
    /// if a worker or a title thread holds it just now. For the stats
    /// overlay's sampler, which asks four times a second and keeps its last
    /// count on a `None`; a title thread never waits behind it.
    pub fn busy_try(&self) -> Option<usize> {
        let q = self.shared.queues.try_lock().ok()?;
        Some(q.waiting() + RUNNING.load(Ordering::Relaxed) as usize)
    }

    /// Advances the pool's frame clock and destroys superseded `slot.fast`
    /// pipelines (after `VICTORY_VK_PIPE_RETIRE_FRAMES`, default 30 frames)
    /// plus idle GPL libraries once all graphics links and fast pipelines
    /// have retired (`VICTORY_VK_TRIM_PIPELINES=0` disables).
    pub fn on_frame(&self, frame: u64) {
        let t0 = std::time::Instant::now();
        self.on_frame_inner(frame);
        crate::pace::add_since(crate::pace::P::PipeOnFrameNs, t0);
    }

    fn on_frame_inner(&self, frame: u64) {
        static CFG: OnceLock<(bool, u64)> = OnceLock::new();
        let &(trim_on, retire_frames) = CFG.get_or_init(|| {
            let on = std::env::var("VICTORY_VK_TRIM_PIPELINES").map_or(true, |v| v.trim() != "0");
            let frames = std::env::var("VICTORY_VK_PIPE_RETIRE_FRAMES")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(30);
            (on, frames)
        });
        let sh = &self.shared;
        sh.frame.store(frame, Ordering::Release);
        if !trim_on {
            return;
        }
        let (due_fast, fast_pending) = {
            let mut rf = lock(&sh.retire_fast);
            let due = retire::take_due(&mut rf, frame, retire_frames, retire::per_frame());
            (due, !rf.is_empty())
        };
        for pipe in &due_fast {
            // SAFETY: `slot.opt` replaced `fast` at least `retire_frames`
            // presents ago (N-2 paced), so no recording or in-flight GPU work
            // still references `pipe`.
            unsafe { sh.device.destroy_pipeline(*pipe, None) };
        }
        let mut due_libs = Vec::new();
        // NVIDIA's nvoglv64.dll crashes in vkCmdBindPipeline if a GPL library
        // is destroyed while a linked pipeline is still live (run 1459). Keep
        // library trimming opt-in behind VICTORY_VK_TRIM_GPL_LIBS=1.
        static TRIM_LIBS: OnceLock<bool> = OnceLock::new();
        let trim_libs = *TRIM_LIBS.get_or_init(|| {
            std::env::var("VICTORY_VK_TRIM_GPL_LIBS").is_ok_and(|v| v.trim() == "1")
        });
        if trim_libs && !fast_pending {
            let mut q = lock(&sh.queues);
            if !q.shutdown
                && q.gfx_active == 0
                && q.last_gfx_done
                    .is_some_and(|t| t.elapsed() >= Duration::from_secs(5))
            {
                for cell in drain_libs(&sh.libs.vertex)
                    .into_iter()
                    .chain(drain_libs(&sh.libs.pre))
                    .chain(drain_libs(&sh.libs.frag))
                    .chain(drain_libs(&sh.libs.out))
                {
                    if let Some(Ok(lib)) = cell.get() {
                        due_libs.push(*lib);
                    }
                }
                q.last_gfx_done = None;
            }
        }
        for lib in &due_libs {
            // SAFETY: `gfx_active == 0` under `queues` lock while draining, and
            // `retire_fast` is empty (all graphics slots use standalone `opt`
            // pipelines), so nothing holds or links `lib`.
            unsafe { sh.device.destroy_pipeline(*lib, None) };
        }
        // Periodic LRU eviction of cold evictable (compute + monolithic gfx)
        // pipelines (`VICTORY_VK_PIPE_EVICT_FRAMES`, default
        // [`EVICT_FRAMES_DEFAULT`] since W39-2, was 1200 in runs 2072..2089; 0
        // disables). Evicted handles go into `retire_fast` and are destroyed
        // `retire_frames` later; if needed again, `get()` recreates them from
        // `VkPipelineCache`. A pipeline must also have gone unused for
        // [`EVICT_S_DEFAULT`] seconds (`VICTORY_VK_PIPE_EVICT_S`), and both
        // ages count play only ([`FrameClock`]): a menu evicts nothing,
        // however long. Only a card out of memory goes by frames alone.
        static EVICT_FRAMES_ENV: OnceLock<Option<String>> = OnceLock::new();
        let evict_frames = evict_frames_with_default(
            EVICT_FRAMES_ENV
                .get_or_init(|| std::env::var("VICTORY_VK_PIPE_EVICT_FRAMES").ok())
                .as_deref(),
            crate::mem::by_vram(2_400, 6_000, EVICT_FRAMES_DEFAULT),
        );
        static EVICT_UNUSED_ENV: OnceLock<Option<String>> = OnceLock::new();
        let evict_unused_frames = evict_unused_frames_with_default(
            EVICT_UNUSED_ENV
                .get_or_init(|| std::env::var("VICTORY_VK_PIPE_EVICT_UNUSED_FRAMES").ok())
                .as_deref(),
            evict_frames,
            crate::mem::by_vram(600, 1_200, EVICT_UNUSED_FRAMES_DEFAULT),
        );
        // `VICTORY_VK_SPIRV_DROP`: the words of stages no pipeline was made
        // from for a while are let go (`keep`; one pass, no reads).
        if frame > 0 && frame % 60 == 0 {
            super::keep::cool(frame);
        }
        let mut newly_evicted = 0u64;
        if evict_frames > 0 && frame > 0 && frame % 60 == 0 {
            static EVICT_S: OnceLock<(Duration, Duration)> = OnceLock::new();
            let &(used_time, unused_time) = EVICT_S.get_or_init(|| {
                evict_times(std::env::var("VICTORY_VK_PIPE_EVICT_S").ok().as_deref())
            });
            let now = Instant::now();
            let mut clock = lock(&sh.clock);
            let short = frames_alone(crate::mem::tight_vram(), crate::mem::vram_pressure());
            let age = |frames, time| EvictAge {
                frames,
                time: if short { Duration::ZERO } else { time },
            };
            // By the play up to the last sweep; this one's frames are
            // counted below, once it has seen what they asked for.
            let used_before = clock.cutoff(age(evict_frames, used_time));
            let unused_before = clock.cutoff(age(evict_unused_frames, unused_time));
            let (mut used, since) = (0u64, clock.last_frame());
            let count = sh.next.load(Ordering::Relaxed) as usize;
            let mut to_retire = Vec::new();
            for chunk_idx in 0..count.div_ceil(CHUNK) {
                let Some(chunk) = sh.chunks.get(chunk_idx).and_then(OnceLock::get) else {
                    break;
                };
                let lim = (count - chunk_idx * CHUNK).min(CHUNK);
                for slot in chunk.slots().take(lim) {
                    if !slot.evictable.load(Ordering::Relaxed) {
                        continue;
                    }
                    if !slot.made.is_live() {
                        continue;
                    }
                    let (last, asked) = slot.made.used();
                    let before = if asked {
                        used += u64::from(last > since);
                        used_before
                    } else {
                        unused_before
                    };
                    if before.is_some_and(|b| last < b)
                        && let Some(old) = slot.made.take()
                    {
                        slot.waited.clear();
                        slot.made.evicted.store(true, Ordering::Release);
                        to_retire.push((frame, old));
                    }
                }
            }
            let longest = EvictAge {
                frames: evict_frames,
                time: used_time,
            };
            let world = clock.sweep(frame, now, used, longest);
            if sh.in_world.swap(world, Ordering::Relaxed) != world {
                tracing::info!(
                    frame,
                    world,
                    used,
                    played_s = clock.played().as_secs(),
                    "vk: the pipelines' age clock {}",
                    if world { "runs" } else { "stands still" }
                );
            }
            if !to_retire.is_empty() {
                sh.live_gen.fetch_add(1, Ordering::Release);
                newly_evicted = to_retire.len() as u64;
                lock(&sh.retire_fast).extend(to_retire);
            }
        }
        crate::pace::add(crate::pace::P::PipeDestroyed, due_fast.len() as u64);
        crate::pace::add(crate::pace::P::PipeEvicted, newly_evicted);
        let tf = sh
            .trimmed_fast
            .fetch_add(due_fast.len() as u64, Ordering::Relaxed)
            + due_fast.len() as u64;
        // A sweep's are destroyed over many frames: a line when the last goes.
        if (!due_fast.is_empty() && !fast_pending) || !due_libs.is_empty() || newly_evicted > 0 {
            let tl = sh
                .trimmed_libs
                .fetch_add(due_libs.len() as u64, Ordering::Relaxed)
                + due_libs.len() as u64;
            let te = sh.evicted_total.fetch_add(newly_evicted, Ordering::Relaxed) + newly_evicted;
            tracing::info!(
                frame,
                fast = due_fast.len(),
                libs = due_libs.len(),
                evicted = newly_evicted,
                total_fast = tf,
                total_libs = tl,
                total_evicted = te,
                mono_hits = sh.mono_hits.load(Ordering::Relaxed),
                "vk: trimmed superseded/evicted pipelines"
            );
        }
    }

    /// Whether the driver writes the pipelines to its own cache as they are
    /// made ([`super::driver_cache`]): [`Self::save_blob`] has nothing to do.
    pub fn driver_keeps(&self) -> bool {
        self.shared.own.keeps()
    }

    /// Saves the driver's pipeline cache blob now, where there is one; the
    /// bytes the pipelines take on disk.
    pub fn save_blob(&self) -> Result<usize> {
        self.shared.save_blob()
    }

    /// Blocks until `t` is made (for warm / tests; never on a title thread).
    pub fn wait(&self, t: Ticket) -> Result<Pipeline> {
        let sh = &self.shared;
        let mut g = lock(&sh.done);
        loop {
            if let Some(r) = self.get(t) {
                return r;
            }
            if sh.slot(t.0).is_none() {
                return Err(Error::Other(format!("no ticket {}", t.0)));
            }
            g = sh.done_cv.wait(g).unwrap_or_else(|p| p.into_inner());
        }
    }

    /// Saves the driver's pipeline cache blob through the cache, stops the
    /// workers and destroys every pipeline (after a device wait).
    pub fn destroy(mut self, dev: &Device) {
        debug_assert!(
            dev.device.handle() == self.shared.device.handle(),
            "pool destroyed on another device"
        );
        self.stop();
        match Arc::try_unwrap(self.shared) {
            Ok(sh) => sh.teardown(),
            // Unreachable: the workers are joined and held the only clones.
            Err(_) => debug_assert!(false, "the pool is still shared"),
        }
    }

    /// Stops the workers: queued requests are dropped, running ones finish.
    fn stop(&mut self) {
        {
            let mut q = lock(&self.shared.queues);
            q.shutdown = true;
            q.fast.clear();
            q.opt.clear();
            q.read.clear();
        }
        self.shared.read_work.notify_all();
        self.shared.work.notify_all();
        self.shared.urgent_work.notify_all();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

impl Shared {
    /// Saves the driver's blob, then destroys every pipeline, library and
    /// the driver cache; dropping `self` gives the layouts and the cache back.
    fn teardown(self) {
        // SAFETY: the pool's workers are joined; the caller has waited for
        // the device, so no recording that names these is pending.
        unsafe {
            let _ = self.save_blob();
            for (_, pipe) in lock(&self.retire_fast).drain(..) {
                self.device.destroy_pipeline(pipe, None);
            }
            for chunk in self.chunks.iter().filter_map(OnceLock::get) {
                for slot in chunk.slots() {
                    if !slot.fast_retired.load(Ordering::Relaxed)
                        && let Some(Ok(p)) = slot.fast.get()
                    {
                        self.device.destroy_pipeline(p.pipeline, None);
                    }
                    if let Some(p) = slot.made.take() {
                        self.device.destroy_pipeline(p, None);
                    }
                }
            }
            for cell in drain_libs(&self.libs.vertex)
                .into_iter()
                .chain(drain_libs(&self.libs.pre))
                .chain(drain_libs(&self.libs.frag))
                .chain(drain_libs(&self.libs.out))
            {
                if let Some(Ok(lib)) = cell.get() {
                    self.device.destroy_pipeline(*lib, None);
                }
            }
            self.device.destroy_pipeline_cache(self.vk_cache, None);
        }
    }
}

fn drain_libs<K>(m: &LibMap<K>) -> Vec<LibCell> {
    lock(m).drain().map(|(_, c)| c).collect()
}

/// Feeds `words` (little endian) to `h`, a buffer at a time.
fn hash_words(h: &mut blake3::Hasher, words: &[u32]) {
    let mut buf = [0u8; 4096];
    for chunk in words.chunks(buf.len() / 4) {
        for (dst, w) in buf.chunks_exact_mut(4).zip(chunk) {
            dst.copy_from_slice(&w.to_le_bytes());
        }
        h.update(&buf[..chunk.len() * 4]);
    }
}

fn spirv_hash(s: &Spirv) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&s.wave_size.to_le_bytes());
    hash_words(&mut h, &s.words);
    *h.finalize().as_bytes()
}

/// Jobs a worker has taken and not finished (`CompilePool::busy`).
static RUNNING: AtomicU64 = AtomicU64::new(0);

/// Jobs the workers have finished since the process began (pipelines and
/// optimising links made, failed ones too): what the stats overlay's
/// `BUILT` shows. One relaxed add a job.
static FINISHED: AtomicU64 = AtomicU64::new(0);

/// Compile jobs finished so far ([`FINISHED`]).
pub fn jobs_finished() -> u64 {
    FINISHED.load(Ordering::Relaxed)
}

/// The stack of a thread that compiles pipelines. The driver's compiler runs on
/// it and recurses with the shader's nesting, how deep is not ours to know; an
/// overflow of Rust's default 2 MiB ends the process without a word. Address
/// space only: a page is committed when the stack first reaches it.
const COMPILE_STACK: usize = 64 << 20;

fn compile_thread(name: String) -> std::thread::Builder {
    std::thread::Builder::new()
        .name(name)
        .stack_size(COMPILE_STACK)
}

fn worker(sh: Arc<Shared>, urgent_only: bool) {
    // The priority the spawn set ([`job_priority`] of no urgent job).
    let mut prio = job_priority(urgent_only, false, false);
    while let Some((job, from_urgent)) = sh.next_job(urgent_only) {
        // W39-2: a general worker runs a waited-for job at the urgent
        // worker's priority, and drops back for the next background one.
        let want = job_priority(urgent_only, from_urgent, hurry_all_on());
        if want != prio {
            crate::set_current_thread_priority(want);
            prio = want;
        }
        let id = job.ticket();
        RUNNING.fetch_add(1, Ordering::Relaxed);
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&sh, job)));
        RUNNING.fetch_sub(1, Ordering::Relaxed);
        FINISHED.fetch_add(1, Ordering::Relaxed);
        if ran.is_err() {
            // A waiter must never hang on a ticket whose compile panicked.
            sh.publish(id, Err(Error::Other("a pipeline compile panicked".into())));
        }
        if !urgent_only {
            save_blob_now_and_then(&sh);
        }
    }
}

/// Size of the pipeline cache blob loaded at startup, used to gate periodic
/// mid-run saves on already-warm multi-GiB caches (clean exit always saves).
static LOADED_BLOB_BYTES: AtomicU64 = AtomicU64::new(0);

/// Main 12-03 (runs 1172-1178): the driver's blob was saved only at a clean
/// teardown, which crashed or killed runs never reach, so every run compiled
/// the world load's pipelines afresh (1-2.3 s each, on title threads: the
/// title's heartbeat watchdog). Saved every 20 s while compiles happen.
fn save_blob_now_and_then(sh: &Shared) {
    use std::time::{Duration, Instant};
    static MADE: AtomicU64 = AtomicU64::new(0);
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    // Wave 46 + H18d: periodic saving of a 2+ GiB NVIDIA pipeline cache every
    // 20 s (or on `vk-pipeline-urgent` at ABOVE_NORMAL priority after 64 builds)
    // caused +2.4 GiB commit spikes (31->33.6 GiB) and 218 ms Lap-2 hitches.
    // Never run on the urgent worker, and on an already-warm >=512 MiB cache
    // default `min_made` to 512 (clean exit always saves unconditionally).
    static CFG: std::sync::OnceLock<(u64, Option<u64>)> = std::sync::OnceLock::new();
    let &(secs, min_override) = CFG.get_or_init(|| {
        let s = std::env::var("VICTORY_VK_CACHE_SAVE_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(300);
        let m = std::env::var("VICTORY_VK_CACHE_SAVE_MIN_MADE")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok());
        (s, m)
    });
    if secs == 0 || sh.own.keeps() {
        return;
    }
    let min_made = min_override.unwrap_or_else(|| {
        if LOADED_BLOB_BYTES.load(Ordering::Relaxed) >= 512 << 20 {
            512
        } else {
            64
        }
    });
    let count = MADE.fetch_add(1, Ordering::Relaxed) + 1;
    // W5 (`VICTORY_VK_CACHE_SAVE_HITS=1`: count every job, as before): only
    // creates the driver did not serve from the cache count toward a save.
    // 4K dock-walk (run 2421, a warm 1.2 GiB cache): 3,784 jobs, nearly all
    // cache hits, passed the 512 gate, so 300 s in (lap 2's seg1, every run)
    // `vkGetPipelineCacheData` re-made the same 1.26 GB blob into a heap
    // buffer: +1.25 GB commit, the driver paging its cache back in (49-149 k
    // faults/s, 2 GB of working set), a 1.2 GB write, a 576 ms frame and seg1
    // 35.7 ms against 32.2-33.1 for the other laps. Misses still save (a cold
    // cache, new pipelines), and a clean exit always saves.
    static SAVED_AT_MISSES: AtomicU64 = AtomicU64::new(0);
    let misses = DRIVER_MISSES
        .load(Ordering::Relaxed)
        .saturating_sub(SAVED_AT_MISSES.load(Ordering::Relaxed));
    if count.is_multiple_of(1024) {
        tracing::info!(
            jobs = count,
            misses,
            min_made,
            "vk pipeline cache: periodic save counts driver misses (W5)"
        );
    }
    if save_counts_hits() {
        if count < min_made {
            return;
        }
    } else if misses < min_made {
        return;
    }
    let Ok(mut last) = LAST.try_lock() else {
        return;
    };
    let now = Instant::now();
    let since = last.get_or_insert(now);
    if now.duration_since(*since) < Duration::from_secs(secs) {
        return;
    }
    *since = now;
    let made = MADE.swap(0, Ordering::Relaxed);
    SAVED_AT_MISSES.store(DRIVER_MISSES.load(Ordering::Relaxed), Ordering::Relaxed);
    let saved = sh.save_blob();
    tracing::info!(
        bytes = saved.as_ref().copied().unwrap_or(0),
        made,
        misses,
        ok = saved.is_ok(),
        "vk pipeline cache blob saved (periodic)"
    );
}

/// `VICTORY_VK_CACHE_SAVE_HITS=1` (off): the periodic save counts every
/// compile job, cache hits included (before W5).
fn save_counts_hits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_CACHE_SAVE_HITS").is_ok_and(|v| v.trim() == "1"))
}

/// RAII guard for `Queues::gfx_active`, ensuring errors and panics never
/// leak the active graphics-compile count.
struct GfxActiveGuard<'a>(&'a Shared);

impl Drop for GfxActiveGuard<'_> {
    fn drop(&mut self) {
        self.0.finish_gfx();
    }
}

/// Whether `VICTORY_VK_MONOLITHIC=1` forces monolithic graphics pipelines
/// (no GPL libraries, no `RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT`, no `slot.fast`).
fn force_monolithic() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_MONOLITHIC").is_ok_and(|v| v.trim() == "1"))
}

fn run(sh: &Shared, job: Job) {
    match job {
        Job::Compute(j) => {
            let t0 = std::time::Instant::now();
            let r = build_compute(sh, &j);
            let ms = t0.elapsed().as_millis();
            // Main 12-03 (run 1185): title threads waited 1-3.4 s per
            // compute pipeline at the world load; the driver's part.
            if ms >= 300 {
                // Wave 35: which program (its SPIR-V's hash: the same hash
                // again later is the same program made again, a new one a
                // new variant) and the layout it was made with.
                tracing::warn!(
                    ticket = j.ticket,
                    ms,
                    spirv_words = j.spirv.words.len(),
                    spirv_hash = %spirv_short(&j.spirv),
                    wave = j.spirv.wave_size,
                    push_bytes = j.push_bytes,
                    "vk: a compute pipeline took long to make (driver)"
                );
            }
            match r {
                Ok(p) => sh.publish_live(j.ticket, p, Some(RecreateSpec::compute(j))),
                Err(e) => sh.publish(j.ticket, Err(e)),
            }
        }
        Job::Graphics(j) => {
            let guard = GfxActiveGuard(sh);
            // Wave 35: a graphics pipeline the title waits for over half a
            // second is said with its key ([`say_slow_gfx`]).
            let t0 = std::time::Instant::now();
            // Fast path (mirrors DXVK / vkd3d-proton): if monolithic is forced
            // (e.g. `warm --vk`) or `VkPipelineCache` already has a monolithic
            // hit (`FAIL_ON_PIPELINE_COMPILE_REQUIRED`), skip GPL libraries and
            // `slot.fast` completely.
            // T3.4: a pipeline whose statistics are captured is made whole.
            // A form that leaves pixels out ([`draws_part`]) is made whole too:
            // no draw waits for it, so the fast link gains nothing, and the
            // libraries and the optimised link are two compiles of a pixel
            // program that can take seconds.
            let whole = draws_part(&j.push);
            let mono = if force_monolithic() || !sh.gpl || whole || gfx_stats(sh, &j).is_some() {
                build_graphics_monolithic(sh, &j, false)
            } else if sh.cache_control {
                build_graphics_monolithic(sh, &j, true)
            } else {
                Ok(None)
            };
            let mut phases = Phases {
                mono: t0.elapsed().as_secs_f64() * 1e3,
                ..Phases::default()
            };
            match mono {
                Ok(Some(p)) => {
                    sh.mono_hits.fetch_add(1, Ordering::Relaxed);
                    say_slow_gfx(&j, t0, "monolithic", None);
                    sh.publish_live(j.ticket, p, Some(RecreateSpec::monolithic(j)));
                    return;
                }
                Err(e) if force_monolithic() || !sh.gpl => {
                    say_slow_gfx(&j, t0, "monolithic-failed", None);
                    sh.publish(j.ticket, Err(e));
                    return;
                }
                Ok(None) | Err(_) => {}
            }
            let built = build_graphics(sh, &j, &mut phases);
            say_slow_gfx(
                &j,
                t0,
                if built.is_ok() { "libraries" } else { "failed" },
                Some(&phases),
            );
            match built {
                Ok((fast, libs)) => {
                    let dgc_stages = j
                        .programs
                        .iter()
                        .fold(vk::ShaderStageFlags::empty(), |acc, (s, _)| {
                            acc | stage_flag(*s)
                        })
                        .as_raw();
                    sh.publish(j.ticket, Ok(fast));
                    sh.handoff_to_opt(
                        OptJob {
                            ticket: j.ticket,
                            libs,
                            push: j.push,
                            push_bytes: j.push_bytes,
                            layout: j.layout,
                            strip_cut: j.key.strip_cut,
                            robust: gfx_robust(&j),
                            uav_writes: fast.uav_writes,
                            has_dynamic_stride: fast.has_dynamic_stride,
                            dgc_stages,
                            uses_ray_query: fast.uses_ray_query,
                        },
                        guard,
                    );
                }
                Err(e) => sh.publish(j.ticket, Err(e)),
            }
        }
        Job::Optimise(j) => {
            let _guard = GfxActiveGuard(sh);
            let t0 = std::time::Instant::now();
            let linked = link(sh, &j.libs, j.layout, true, How::default());
            // A compile of its own, beside the libraries' (`warm`'s module docs).
            let ms = t0.elapsed().as_millis();
            if ms >= slow_gfx_ms() {
                tracing::warn!(
                    ticket = j.ticket,
                    ms,
                    "vk: an optimised graphics link took long to make (driver)"
                );
            }
            match linked {
                Ok((pipeline, _)) => {
                    if sh.dgc_bindable {
                        crate::dgc::note_pipeline_stages(pipeline, j.dgc_stages);
                    }
                    if let Some(sets) = &sh.dgc_exec_sets {
                        let key = crate::dgc::DgcExecSetKey {
                            layout_raw: vk::Handle::as_raw(j.layout),
                            stage_flags: j.dgc_stages,
                            has_dynamic_stride: j.has_dynamic_stride,
                        };
                        sets.register(key, pipeline);
                    }
                    sh.publish_live(
                        j.ticket,
                        Pipeline {
                            pipeline,
                            layout: j.layout,
                            bind_point: vk::PipelineBindPoint::GRAPHICS,
                            optimised: true,
                            push: j.push,
                            push_bytes: j.push_bytes,
                            robust: j.robust,
                            strip_cut: j.strip_cut,
                            uav_writes: j.uav_writes,
                            has_dynamic_stride: j.has_dynamic_stride,
                            uses_ray_query: j.uses_ray_query,
                        },
                        None,
                    );
                }
                // The fast-linked pipeline stays the best one.
                Err(e) => eprintln!("victory-vk: optimised pipeline link failed: {e}"),
            }
        }
    }
}

/// The root layouts of `programs`, and of the draw's `own` words
/// ([`CompilePool::graphics_with`]).
fn roots_with<'a>(
    programs: &'a [(Stage, Arc<Spirv>, RootLayout)],
    own: Option<&'a RootLayout>,
) -> Vec<(Stage, &'a RootLayout)> {
    let of_programs = programs.iter().map(|(s, _, r)| (*s, r));
    of_programs
        .chain(own.map(|r| (Stage::Compute, r)))
        .collect()
}

/// Whether a graphics pipeline with push block `push` is a form that leaves
/// pixels out: words of the draw's own ([`CompilePool::graphics_with`]) are
/// [`Stage::Compute`]'s part, and only such a form has them.
fn draws_part(push: &[StagePush; 6]) -> bool {
    push[Stage::Compute as usize].user_words != 0
}

/// Wave 35: a program's [`spirv_hash`] as the slow-compile warnings name it
/// (its first 8 bytes in hex; only made on those).
pub fn spirv_short(spirv: &Spirv) -> String {
    spirv_hash(spirv)[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Wave 35: a graphics job that took at least [`slow_gfx_ms`] from its start
/// to its pipeline (`path`: how it was made) is said with its stages'
/// program hashes, their SPIR-V hashes and its whole key's hash, so a slow
/// compile in the middle of a run reads as a new variant (new hashes) or a
/// key made again (hashes seen before). A job linked from libraries says
/// where its time went too ([`Phases`]: the monolithic probe, each library
/// with the driver's cache-hit bit, the link).
fn say_slow_gfx(j: &GfxJob, t0: std::time::Instant, path: &str, phases: Option<&Phases>) {
    let ms = t0.elapsed().as_millis();
    if ms < slow_gfx_ms() {
        return;
    }
    let phases = phases.map_or_else(String::new, ToString::to_string);
    use std::hash::{Hash, Hasher};
    let mut k = std::collections::hash_map::DefaultHasher::new();
    j.key.hash(&mut k);
    let stages: Vec<String> = j
        .key
        .stages
        .iter()
        .map(|(s, h)| {
            let short: String = h[..8].iter().map(|b| format!("{b:02x}")).collect();
            format!("{s:?}:{short}")
        })
        .collect();
    let spirv: Vec<String> = j
        .programs
        .iter()
        .map(|(s, p)| format!("{s:?}:{}", spirv_short(p)))
        .collect();
    tracing::warn!(
        ticket = j.ticket,
        ms,
        path,
        key_hash = %format_args!("{:016x}", k.finish()),
        stages = %stages.join(" "),
        spirv = %spirv.join(" "),
        colors = ?j.key.color_formats,
        depth = ?j.key.depth_format,
        samples = j.key.samples.as_raw(),
        topology = ?j.key.topology_class,
        vertex_attrs = j.key.vertex_input.len(),
        rect_list = j.key.rect_list,
        fade = draws_part(&j.push),
        phases = %phases,
        "vk: a graphics pipeline took long to make (driver)"
    );
}

/// [`say_slow_gfx`]'s threshold: 500 ms, or `VICTORY_VK_SLOW_GFX_MS` (`0`
/// says every graphics job, to see each live link's phases and cache hits).
fn slow_gfx_ms() -> u128 {
    static MS: OnceLock<u128> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_VK_SLOW_GFX_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(500)
    })
}

/// Shader modules made for one pipeline, destroyed when it is made.
struct Modules<'a> {
    device: &'a ash::Device,
    list: Vec<vk::ShaderModule>,
}

impl<'a> Modules<'a> {
    fn new(device: &'a ash::Device) -> Self {
        Modules {
            device,
            list: Vec::new(),
        }
    }

    fn make(&mut self, spirv: &Spirv) -> Result<vk::ShaderModule> {
        let ci = vk::ShaderModuleCreateInfo::default().code(&spirv.words);
        let t = times::Began::now();
        // SAFETY: valid SPIR-V words (the translator's output).
        let m = unsafe { self.device.create_shader_module(&ci, None) }
            .map_err(|e| Error::vk("vkCreateShaderModule", e))?;
        times::note(Work::Module, t, &"-", spirv.words.len(), String::new);
        self.list.push(m);
        Ok(m)
    }
}

impl Drop for Modules<'_> {
    fn drop(&mut self) {
        for &m in &self.list {
            // SAFETY: made by `make`; a pipeline create has copied it.
            unsafe { self.device.destroy_shader_module(m, None) };
        }
    }
}

fn build_compute(sh: &Shared, j: &CsJob) -> Result<Pipeline> {
    compute_pipeline(sh, j, false)?.ok_or(Error::Unsupported("a compute pipeline not made"))
}

/// `j`'s pipeline; with `fail_on_compile`, `None` if the driver has it in no
/// cache.
fn compute_pipeline(sh: &Shared, j: &CsJob, fail_on_compile: bool) -> Result<Option<Pipeline>> {
    let mut modules = Modules::new(&sh.device);
    let module = modules.make(&j.spirv)?;
    let wave = j.spirv.wave_size;
    let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
        .required_subgroup_size(wave);
    let robust = stage_robust_of(&j.push, Stage::Compute, &j.spirv);
    let mut rob = robustness(robust);
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main")
        .with_robustness(&mut rob);
    if wave != 0 {
        stage = stage.push_next(&mut size);
    }
    let stats = sh.pipe_exec.as_ref().and(stats::wanted(&j.spirv));
    let mut flags = vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT;
    if stats.is_some() {
        flags |= vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR;
    }
    if fail_on_compile {
        flags |= vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
    }
    let mut flags2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(
        vk::PipelineCreateFlags2KHR::from_raw(
            u64::from(flags.as_raw()) | crate::dgc::PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT,
        ),
    );
    let mut ci = [vk::ComputePipelineCreateInfo::default()
        .flags(flags)
        .stage(stage)
        .layout(j.layout)];
    if sh.dgc_bindable && crate::dgc::compute_enabled() {
        flags2.p_next = ci[0].p_next as *mut std::ffi::c_void;
        ci[0].p_next = (&raw const flags2).cast();
    }
    // SAFETY: a valid create info; `module`, `size`, `rob`, and `flags2` live past the
    // call.
    let t = times::Began::now();
    let made = unsafe {
        sh.device
            .create_compute_pipelines(sh.made_through(), &ci, None)
    };
    times::note(
        Work::Compute,
        t,
        &format_args!("{}", spirv_short(&j.spirv)),
        j.spirv.words.len(),
        || format!("wave {wave}"),
    );
    let pipeline = match made {
        Ok(v) => v[0],
        Err((_, vk::Result::PIPELINE_COMPILE_REQUIRED)) => vk::Pipeline::null(),
        Err((_, e)) => return Err(Error::vk("vkCreateComputePipelines", e)),
    };
    if pipeline == vk::Pipeline::null() {
        return Ok(None);
    }
    if let (Some(label), Some(pe)) = (&stats, &sh.pipe_exec) {
        stats::dump(pe, pipeline, label, "compute");
    }
    Ok(Some(Pipeline {
        pipeline,
        layout: j.layout,
        bind_point: vk::PipelineBindPoint::COMPUTE,
        // A compute pipeline has no second, better one.
        optimised: true,
        push: j.push,
        push_bytes: j.push_bytes,
        robust,
        strip_cut: false,
        uav_writes: true,
        has_dynamic_stride: false,
        uses_ray_query: spirv_uses_ray_query(&j.spirv.words),
    }))
}

/// T3.4: the label of a graphics job whose statistics are captured (some
/// program of it is chosen, [`stats::wanted`]), if the device can give them.
fn gfx_stats(sh: &Shared, j: &GfxJob) -> Option<String> {
    sh.pipe_exec.as_ref()?;
    let labels: Vec<String> = j
        .programs
        .iter()
        .filter_map(|(s, p)| stats::wanted(p).map(|l| format!("{s:?}:{l}")))
        .collect();
    (!labels.is_empty()).then(|| labels.join("|"))
}

/// Whether `stage`'s program reads a bounded root view (D3): its stage gets
/// `robustness(true)`.
fn stage_robust(push: &[StagePush; 6], stage: Stage) -> bool {
    let p = &push[stage as usize];
    // Wave 30: a room-checked view keeps the stage robust (its heap SSBOs).
    p.bounded != 0 || p.rooms != 0
}

/// Whether any stage is robust (`Pipeline::robust`).
#[allow(dead_code)]
fn any_robust(push: &[StagePush; 6]) -> bool {
    push.iter().any(|p| p.bounded != 0 || p.rooms != 0)
}

/// `VICTORY_VK_ROBUST_NARROW=1` (T3.4 P3, default off): a stage whose program
/// clamps its bounded root-view loads itself (direct SPIR-V, marked
/// [`NARROW_MARKER`]) is made without robustness.
pub fn robust_narrow() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_ROBUST_NARROW").is_ok_and(|v| v.trim() == "1"))
}

/// The `OpSourceExtension` victory-shader's direct emitter puts in a program
/// whose bounded root-view accesses are all clamped loads
/// (`emit_spirv::options::NARROW_MARKER`; the same text).
pub const NARROW_MARKER: &str = "victory-robust-narrow";

/// Whether `words` carry [`NARROW_MARKER`] (searched in the module's debug
/// section, before its annotations).
pub(crate) fn has_narrow_marker(words: &[u32]) -> bool {
    const OP_SOURCE_EXTENSION: u32 = 4;
    let want: Vec<u8> = NARROW_MARKER.bytes().collect();
    let mut i = 5;
    while i < words.len() {
        let (op, n) = (words[i] & 0xffff, (words[i] >> 16) as usize);
        if n == 0 {
            return false;
        }
        match op {
            OP_SOURCE_EXTENSION => {
                let text: Vec<u8> = words[i + 1..(i + n).min(words.len())]
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .take_while(|&b| b != 0)
                    .collect();
                if text == want {
                    return true;
                }
            }
            // OpDecorate onwards: past the debug section
            71.. => return false,
            _ => {}
        }
        i += n;
    }
    false
}

/// Whether P3 narrowing is explicitly disabled via `VICTORY_VK_ROBUST_NARROW=0`.
fn robust_narrow_disabled() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| std::env::var("VICTORY_VK_ROBUST_NARROW").is_ok_and(|v| v.trim() == "0"))
}

/// Whether P3 narrows `spirv`'s stage. `victory-shader` only emits
/// [`NARROW_MARKER`] when `options::robust_narrow()` is true for that program
/// (either globally via `VICTORY_VK_ROBUST_NARROW=1` or per-program via
/// `VICTORY_SHADER_OVERRIDES`), so a module carrying the marker was explicitly
/// opted in unless `VICTORY_VK_ROBUST_NARROW=0` disables it.
fn narrowed(spirv: &Spirv) -> bool {
    !robust_narrow_disabled() && has_narrow_marker(&spirv.words)
}

/// [`stage_robust`] after P3: a narrowed program's stage is not robust.
fn stage_robust_of(push: &[StagePush; 6], stage: Stage, spirv: &Spirv) -> bool {
    stage_robust(push, stage) && !narrowed(spirv)
}

/// [`any_robust`] after P3, for a graphics job.
fn gfx_robust(j: &GfxJob) -> bool {
    j.programs
        .iter()
        .any(|(s, p)| stage_robust_of(&j.push, *s, p))
}

/// `Pipeline::uav_writes` of a graphics job: some program may write
/// storage memory ([`writes_storage`]).
fn gfx_uav_writes(j: &GfxJob) -> bool {
    j.programs.iter().any(|(_, p)| writes_storage(&p.words))
}

/// `Pipeline::uses_ray_query` of a graphics job.
fn gfx_uses_ray_query(j: &GfxJob) -> bool {
    j.programs
        .iter()
        .any(|(_, p)| spirv_uses_ray_query(&p.words))
}

/// Whether the SPIR-V module `words` declares `OpCapability RayQueryKHR`
/// (4472). Only scans the capability preamble before `OpEntryPoint`.
pub fn spirv_uses_ray_query(words: &[u32]) -> bool {
    const OP_CAPABILITY: u16 = 17;
    const OP_ENTRY_POINT: u16 = 15;
    const CAP_RAY_QUERY_KHR: u32 = 4472;
    let mut i = 5usize; // SPIR-V header is 5 words.
    while i < words.len() {
        let head = words[i];
        let count = (head >> 16) as usize;
        let op = (head & 0xffff) as u16;
        if count == 0 || i + count > words.len() {
            break;
        }
        if op == OP_CAPABILITY && count >= 2 && words[i + 1] == CAP_RAY_QUERY_KHR {
            return true;
        }
        if op == OP_ENTRY_POINT {
            break;
        }
        i += count;
    }
    false
}

/// Whether the SPIR-V module `words` may write storage memory (Objective 1:
/// a graphics program with a UAV): an `OpImageWrite`, an atomic other than
/// a load, or a store or memory copy through a pointer in a storage class
/// other than the stage's own memory (`Function`, `Private`, `Output`,
/// `Workgroup`, the task payload). Conservative: a store through a pointer
/// whose storage class the scan could not tell counts, and so does a
/// malformed module. One pass in module order (SSA: a store's pointer is
/// defined before it, `OpPhi` aside, whose unknown operands count).
pub fn writes_storage(words: &[u32]) -> bool {
    // Storage classes that are not memory a later draw or dispatch sees.
    const PRIVATE_CLASSES: [u32; 7] = [
        1,    // Input
        3,    // Output
        4,    // Workgroup
        6,    // Private
        7,    // Function
        9,    // PushConstant
        5402, // TaskPayloadWorkgroupEXT
    ];
    const OP_TYPE_POINTER: u32 = 32;
    const OP_TYPE_FORWARD_POINTER: u32 = 39;
    const OP_STORE: u32 = 62;
    const OP_COPY_MEMORY: u32 = 63;
    const OP_COPY_MEMORY_SIZED: u32 = 64;
    const OP_IMAGE_WRITE: u32 = 99;
    const OP_ATOMIC_LOAD: u32 = 227;
    // Pointer-valued results: (result type, result id) at words 1 and 2.
    const POINTER_RESULTS: [u32; 15] = [
        1,   // OpUndef
        46,  // OpConstantNull
        55,  // OpFunctionParameter
        57,  // OpFunctionCall
        59,  // OpVariable
        60,  // OpImageTexelPointer
        61,  // OpLoad (a pointer loaded from memory)
        65,  // OpAccessChain
        66,  // OpInBoundsAccessChain
        67,  // OpPtrAccessChain
        70,  // OpInBoundsPtrAccessChain
        83,  // OpCopyObject
        120, // OpConvertUToPtr
        124, // OpBitcast
        169, // OpSelect
    ];
    const OP_PHI: u32 = 245;
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return true;
    }
    let bound = words[3] as usize;
    // Per id: 0 unknown, else storage class + 1 (types and values alike).
    let mut class = vec![0u32; bound.min(1 << 22)];
    let get = |class: &[u32], id: u32| class.get(id as usize).copied().unwrap_or(0);
    let mut i = 5;
    while i < words.len() {
        let (op, n) = (words[i] & 0xffff, (words[i] >> 16) as usize);
        if n == 0 || i + n > words.len() {
            return true;
        }
        let w = &words[i..i + n];
        let set = |class: &mut Vec<u32>, id: u32, c: u32| {
            if let Some(slot) = class.get_mut(id as usize) {
                *slot = c;
            }
        };
        let writes_through = |class: &[u32], ptr: u32| match get(class, ptr) {
            0 => true,
            c => !PRIVATE_CLASSES.contains(&(c - 1)),
        };
        match op {
            OP_TYPE_POINTER | OP_TYPE_FORWARD_POINTER if n >= 3 => {
                set(&mut class, w[1], w[2] + 1);
            }
            OP_STORE | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED if n >= 2 => {
                if writes_through(&class, w[1]) {
                    return true;
                }
            }
            OP_IMAGE_WRITE => return true,
            // OpAtomicStore .. OpAtomicXor, the flag ones, float add/min/max.
            228..=242 | 318 | 319 | 5614 | 5615 | 6035 => return true,
            OP_ATOMIC_LOAD => {}
            OP_PHI if n >= 3 => {
                let c = get(&class, w[1]);
                if c != 0 {
                    set(&mut class, w[2], c);
                }
            }
            _ if n >= 3 && POINTER_RESULTS.contains(&op) => {
                let c = get(&class, w[1]);
                if c != 0 {
                    set(&mut class, w[2], c);
                }
            }
            _ => {}
        }
        i += n;
    }
    false
}

#[cfg(test)]
mod save_gate_tests {
    /// The age of a pipeline nobody asked for: 3,600 frames unless set,
    /// never above the general age, and the general age for `0`.
    #[test]
    fn vk_cpu_unused_pipelines_have_their_own_eviction_age() {
        use super::evict_unused_frames_of as age;
        assert_eq!(age(None, 18_000), 3_600);
        assert_eq!(age(Some("junk"), 18_000), 3_600);
        assert_eq!(age(Some(" 600 "), 18_000), 600);
        assert_eq!(age(Some("0"), 18_000), 18_000);
        assert_eq!(age(Some("90000"), 18_000), 18_000);
        assert_eq!(age(None, 1_200), 1_200);
        // The general eviction off (0): this one is off too.
        assert_eq!(age(None, 0), 0);
    }

    use super::{DRIVER_MISSES, Feedback};
    use ash::vk;
    use std::sync::atomic::Ordering;

    /// W5: only creates the driver did not report as cache hits count toward
    /// the periodic blob save (a missing report counts, as before).
    #[test]
    fn vk_cpu_only_driver_misses_count_toward_the_blob_save() {
        let fb = |flags| vk::PipelineCreationFeedback { flags, duration: 5 };
        let before = DRIVER_MISSES.load(Ordering::Relaxed);
        let hit = Feedback::of(&fb(vk::PipelineCreationFeedbackFlags::VALID
            | vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT));
        assert!(hit.hit && hit.valid && hit.ns == 5);
        assert_eq!(DRIVER_MISSES.load(Ordering::Relaxed), before);
        let miss = Feedback::of(&fb(vk::PipelineCreationFeedbackFlags::VALID));
        assert!(!miss.hit && miss.valid);
        let none = Feedback::of(&fb(vk::PipelineCreationFeedbackFlags::empty()));
        assert!(!none.hit && !none.valid && none.ns == 0);
        assert!(DRIVER_MISSES.load(Ordering::Relaxed) >= before + 2);
    }
}

#[cfg(test)]
mod writes_storage_tests {
    use super::writes_storage;

    /// One instruction: opcode and operands.
    fn op(code: u32, operands: &[u32]) -> Vec<u32> {
        let mut w = vec![((operands.len() as u32 + 1) << 16) | code];
        w.extend_from_slice(operands);
        w
    }

    /// A module (header, bound 100): `%1` float, `%4` a float constant,
    /// `%2`/`%3` an Output pointer type and variable, `%5`/`%6` a
    /// StorageBuffer pointer type and variable, `%7` a
    /// PhysicalStorageBuffer pointer type, then `body`.
    fn module(body: &[Vec<u32>]) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, 100, 0];
        for i in [
            op(22, &[1, 32]),
            op(43, &[1, 4, 0]),
            op(32, &[2, 3, 1]),
            op(59, &[2, 3, 3]),
            op(32, &[5, 12, 1]),
            op(59, &[5, 6, 12]),
            op(32, &[7, 5349, 1]),
        ] {
            w.extend(i);
        }
        for i in body {
            w.extend(i);
        }
        w
    }

    #[test]
    fn vk_cpu_spirv_uses_ray_query_detects_capability() {
        // Header (5 words) + OpCapability(17, count=2) RayQueryKHR(4472) + OpEntryPoint(15, count=1).
        let with_rq = [
            0x0723_0203u32,
            0x0001_0500,
            0,
            1,
            0,
            (2 << 16) | 17,
            4472,
            (1 << 16) | 15,
        ];
        assert!(super::spirv_uses_ray_query(&with_rq));
        // Header + OpCapability Shader(1) + OpEntryPoint.
        let without_rq = [
            0x0723_0203u32,
            0x0001_0500,
            0,
            1,
            0,
            (2 << 16) | 17,
            1,
            (1 << 16) | 15,
        ];
        assert!(!super::spirv_uses_ray_query(&without_rq));
        // Capability after OpEntryPoint is ignored.
        let after_ep = [
            0x0723_0203u32,
            0x0001_0500,
            0,
            1,
            0,
            (1 << 16) | 15,
            (2 << 16) | 17,
            4472,
        ];
        assert!(!super::spirv_uses_ray_query(&after_ep));
    }

    #[test]
    fn vk_cpu_writes_storage_sees_uav_writes_only() {
        // Outputs only (a pixel shader without UAVs): no.
        assert!(!writes_storage(&module(&[op(62, &[3, 4])])));
        // Through an access chain into the output: no.
        assert!(!writes_storage(&module(&[
            op(65, &[2, 10, 3]),
            op(62, &[10, 4])
        ])));
        // Loads and an atomic load: no.
        assert!(!writes_storage(&module(&[
            op(61, &[1, 11, 6]),
            op(227, &[1, 12, 6, 13, 14])
        ])));
        // A store to a storage buffer: yes, and through a chain of it.
        assert!(writes_storage(&module(&[op(62, &[6, 4])])));
        assert!(writes_storage(&module(&[
            op(65, &[5, 10, 6]),
            op(62, &[10, 4])
        ])));
        // A device-address store (a root UAV): yes.
        assert!(writes_storage(&module(&[
            op(120, &[7, 8, 9]),
            op(62, &[8, 4])
        ])));
        // Image writes and read-modify-write atomics: yes.
        assert!(writes_storage(&module(&[op(99, &[20, 21, 22])])));
        assert!(writes_storage(&module(&[op(234, &[1, 12, 6, 13, 14, 4])])));
    }

    #[test]
    fn vk_cpu_writes_storage_is_conservative() {
        // A store through a pointer of unknown class, or a bad module: yes.
        assert!(writes_storage(&module(&[op(62, &[99, 4])])));
        assert!(writes_storage(&[1, 2, 3]));
        let mut cut = module(&[op(62, &[3, 4])]);
        cut.push(5 << 16 | 62);
        assert!(writes_storage(&cut));
    }
}

#[cfg(test)]
mod narrow_tests {
    use super::*;

    /// A module header, `OpCapability Shader`, `OpSourceExtension text` and
    /// an `OpDecorate`.
    fn module(text: &str, after_decorate: bool) -> Vec<u32> {
        let mut bytes = text.as_bytes().to_vec();
        bytes.resize(bytes.len() / 4 * 4 + 4, 0);
        let s: Vec<u32> = bytes
            .chunks(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, 10, 0, 2 << 16 | 17, 1];
        let ext = |w: &mut Vec<u32>| {
            w.push(((s.len() as u32 + 1) << 16) | 4);
            w.extend(&s);
        };
        if !after_decorate {
            ext(&mut w);
        }
        w.extend([3 << 16 | 71, 1, 2]);
        if after_decorate {
            ext(&mut w);
        }
        w
    }

    #[test]
    fn vk_cpu_the_narrow_marker_is_read_from_the_debug_section() {
        assert!(has_narrow_marker(&module(NARROW_MARKER, false)));
        assert!(!has_narrow_marker(&module(
            "victory-robust-narrower",
            false
        )));
        assert!(!has_narrow_marker(&module("other", false)));
        // (only in the debug section)
        assert!(!has_narrow_marker(&module(NARROW_MARKER, true)));
        assert!(!has_narrow_marker(&[0x0723_0203, 0, 0, 0, 0, 0]));
    }
}

/// The flags every library is made with (the optimising link needs the
/// retained information).
const LIB_FLAGS: vk::PipelineCreateFlags = vk::PipelineCreateFlags::from_raw(
    vk::PipelineCreateFlags::LIBRARY_KHR.as_raw()
        | vk::PipelineCreateFlags::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT.as_raw()
        | vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT.as_raw(),
);

/// Builds a single monolithic graphics pipeline (no GPL libraries, no
/// `RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT`, no `slot.fast`). When
/// `fail_on_compile` is true, returns `Ok(None)` on a `VkPipelineCache` miss
/// (`VK_PIPELINE_COMPILE_REQUIRED`) so runtime can fall back to GPL.
fn build_graphics_monolithic(
    sh: &Shared,
    j: &GfxJob,
    fail_on_compile: bool,
) -> Result<Option<Pipeline>> {
    let key = &j.key;
    let r = &key.raster;
    if r.conservative && !sh.conservative {
        return Err(Error::Unsupported(
            "conservative rasterization (VK_EXT_conservative_rasterization is not enabled)",
        ));
    }
    let mesh = j.programs.iter().any(|(s, _)| *s == Stage::Mesh);
    let strides = !key.vertex_input.is_empty();
    let formats = Formats {
        colors: key.color_formats.clone(),
        depth: key.depth_format,
        stencil: key.stencil_format,
    };

    // Vertex input + input assembly (non-mesh pipelines only).
    let mut bindings: Vec<vk::VertexInputBindingDescription> = Vec::new();
    let mut divisors: Vec<vk::VertexInputBindingDivisorDescriptionEXT> = Vec::new();
    let mut attrs: Vec<vk::VertexInputAttributeDescription> = Vec::new();
    if !mesh {
        for a in &key.vertex_input {
            if !bindings.iter().any(|b| b.binding == a.binding) {
                bindings.push(vk::VertexInputBindingDescription {
                    binding: a.binding,
                    stride: 0,
                    input_rate: if a.per_instance {
                        vk::VertexInputRate::INSTANCE
                    } else {
                        vk::VertexInputRate::VERTEX
                    },
                });
            }
            if a.divisor > 1 && !divisors.iter().any(|d| d.binding == a.binding) {
                divisors.push(vk::VertexInputBindingDivisorDescriptionEXT {
                    binding: a.binding,
                    divisor: a.divisor,
                });
            }
            attrs.push(vk::VertexInputAttributeDescription {
                location: a.location,
                binding: a.binding,
                format: a.format,
                offset: a.offset,
            });
        }
        if !divisors.is_empty() && !sh.divisor {
            return Err(Error::Unsupported(
                "an instance step rate above 1 (VK_EXT_vertex_attribute_divisor is not enabled)",
            ));
        }
    }
    let mut div = vk::PipelineVertexInputDivisorStateCreateInfoEXT::default()
        .vertex_binding_divisors(&divisors);
    let mut vi = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    if !divisors.is_empty() {
        vi = vi.push_next(&mut div);
    }
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(key.topology_class)
        .primitive_restart_enable(false);

    // Shader stages.
    let mut modules = Modules::new(&sh.device);
    let mut robs: Vec<_> = j
        .programs
        .iter()
        .map(|(s, p)| robustness(stage_robust_of(&j.push, *s, p)))
        .collect();
    let mut stages = Vec::with_capacity(j.programs.len());
    for ((stage, spirv), rob) in j.programs.iter().zip(robs.iter_mut()) {
        stages.push(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(stage_flag(*stage))
                .module(modules.make(spirv)?)
                .name(c"main")
                .with_robustness(rob),
        );
    }

    // Rasterization.
    let mut conservative = vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
        .conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::OVERESTIMATE);
    // AMD blocker 2: a D24 target made as D32S8 (none on a card with D24S8).
    let mut bias_rep = r
        .depth_bias
        .and_then(|b| depth_bias_constant(f32::from_bits(b.0), r.depth_bias_d24, d24_bias()).1);
    let mut raster = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(!r.depth_clip)
        .polygon_mode(if r.fill_wireframe {
            vk::PolygonMode::LINE
        } else {
            vk::PolygonMode::FILL
        })
        .cull_mode(r.cull)
        .front_face(if r.front_ccw {
            vk::FrontFace::COUNTER_CLOCKWISE
        } else {
            vk::FrontFace::CLOCKWISE
        })
        .line_width(1.0);
    if let Some((constant, clamp, slope)) = r.depth_bias {
        let (constant, _) =
            depth_bias_constant(f32::from_bits(constant), r.depth_bias_d24, d24_bias());
        raster = raster
            .depth_bias_enable(true)
            .depth_bias_constant_factor(constant)
            .depth_bias_clamp(f32::from_bits(clamp))
            .depth_bias_slope_factor(f32::from_bits(slope));
        if let Some(rep) = bias_rep.as_mut() {
            raster = raster.push_next(rep);
        }
    }
    if r.conservative {
        raster = raster.push_next(&mut conservative);
    }

    // Depth-stencil.
    let d = &key.depth_stencil;
    let face = |f: &StencilFace| vk::StencilOpState {
        fail_op: f.fail,
        pass_op: f.pass,
        depth_fail_op: f.depth_fail,
        compare_op: f.compare,
        compare_mask: u32::from(d.stencil_read_mask),
        write_mask: u32::from(d.stencil_write_mask),
        reference: 0,
    };
    let (front, back) = d
        .stencil
        .map(|(a, b)| (face(&a), face(&b)))
        .unwrap_or_default();
    let ds = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(d.depth_test)
        .depth_write_enable(d.depth_write)
        .depth_compare_op(d.depth_compare)
        .depth_bounds_test_enable(d.depth_bounds_test)
        .stencil_test_enable(d.stencil.is_some())
        .front(front)
        .back(back)
        .min_depth_bounds(0.0)
        .max_depth_bounds(1.0);

    // Multisample.
    let mask = mask_words(key.samples, key.sample_mask);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(key.samples)
        .sample_mask(
            &mask[..if key.samples == vk::SampleCountFlags::TYPE_64 {
                2
            } else {
                1
            }],
        )
        .alpha_to_coverage_enable(key.alpha_to_coverage);

    // Color blend.
    let eff_blend = effective_blend(sh, key);
    let attachments: Vec<_> = eff_blend
        .iter()
        .map(|b| {
            vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(b.enable)
                .src_color_blend_factor(b.color.0)
                .dst_color_blend_factor(b.color.1)
                .color_blend_op(b.color.2)
                .src_alpha_blend_factor(b.alpha.0)
                .dst_alpha_blend_factor(b.alpha.1)
                .alpha_blend_op(b.alpha.2)
                .color_write_mask(b.write_mask)
        })
        .collect();
    let logic = eff_blend.iter().find_map(|b| b.logic_op);
    let blend = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(logic.is_some())
        .logic_op(logic.unwrap_or(vk::LogicOp::COPY))
        .attachments(&attachments);

    let viewport = vk::PipelineViewportStateCreateInfo::default();
    let states = dynamic_states(strides, mesh);
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
    let mut rendering = rendering_info(&formats);
    let mut vi_rob = robustness(false);
    let mut flags = vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT;
    if fail_on_compile {
        flags |= vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
    }
    let stats = gfx_stats(sh, j);
    if stats.is_some() {
        flags |= vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR;
    }
    let mut ci = vk::GraphicsPipelineCreateInfo::default()
        .flags(flags)
        .stages(&stages)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&ms)
        .depth_stencil_state(&ds)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(j.layout)
        .push_next(&mut rendering)
        .with_robustness(&mut vi_rob);
    if !mesh {
        ci = ci.vertex_input_state(&vi).input_assembly_state(&ia);
    }
    let t = times::Began::now();
    // SAFETY: valid create info whose chained structures outlive the call.
    let made = if sh.dgc_bindable {
        let mut flags2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(
            vk::PipelineCreateFlags2KHR::from_raw(
                u64::from(ci.flags.as_raw())
                    | crate::dgc::PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT,
            ),
        );
        flags2.p_next = ci.p_next as *mut std::ffi::c_void;
        let mut ci2 = ci;
        ci2.p_next = (&raw const flags2).cast();
        unsafe {
            sh.device
                .create_graphics_pipelines(sh.made_through(), std::slice::from_ref(&ci2), None)
        }
    } else {
        unsafe {
            sh.device
                .create_graphics_pipelines(sh.made_through(), std::slice::from_ref(&ci), None)
        }
    };
    times::note(
        Work::Graphics,
        t,
        &j.ticket,
        j.programs.iter().map(|(_, p)| p.words.len()).sum(),
        || {
            let p: Vec<_> = j.programs.iter().map(|(_, p)| spirv_short(p)).collect();
            p.join(" ")
        },
    );
    if let (Ok(v), Some(label), Some(pe)) = (&made, &stats, &sh.pipe_exec)
        && v[0] != vk::Pipeline::null()
    {
        stats::dump(pe, v[0], label, "graphics");
    }
    match made {
        Ok(v) if v[0] == vk::Pipeline::null() && fail_on_compile => Ok(None),
        Ok(v) => {
            if sh.dgc_bindable {
                let dgc_stages = j
                    .programs
                    .iter()
                    .fold(vk::ShaderStageFlags::empty(), |acc, (s, _)| {
                        acc | stage_flag(*s)
                    })
                    .as_raw();
                crate::dgc::note_pipeline_stages(v[0], dgc_stages);
                if let Some(sets) = &sh.dgc_exec_sets {
                    let key = crate::dgc::DgcExecSetKey {
                        layout_raw: vk::Handle::as_raw(j.layout),
                        stage_flags: dgc_stages,
                        has_dynamic_stride: !mesh && strides,
                    };
                    sets.register(key, v[0]);
                }
            }
            Ok(Some(Pipeline {
                pipeline: v[0],
                layout: j.layout,
                bind_point: vk::PipelineBindPoint::GRAPHICS,
                optimised: true,
                push: j.push,
                push_bytes: j.push_bytes,
                robust: gfx_robust(j),
                strip_cut: key.strip_cut,
                uav_writes: gfx_uav_writes(j),
                has_dynamic_stride: !mesh && strides,
                uses_ray_query: gfx_uses_ray_query(j),
            }))
        }
        Err((_, vk::Result::PIPELINE_COMPILE_REQUIRED)) if fail_on_compile => Ok(None),
        Err((_, e)) => Err(Error::vk("vkCreateGraphicsPipelines (monolithic)", e)),
    }
}

/// The libraries of `j.key` and the fast link of them, plus the libraries
/// in link order (for the optimising link). `phases` hears where the time
/// went.
fn build_graphics(
    sh: &Shared,
    j: &GfxJob,
    phases: &mut Phases,
) -> Result<(Pipeline, Vec<vk::Pipeline>)> {
    let key = &j.key;
    let strides = !key.vertex_input.is_empty();
    let formats = Formats {
        colors: key.color_formats.clone(),
        depth: key.depth_format,
        stencil: key.stencil_format,
    };
    let shader = shader_lib_keys(&j.push, j.layout, key, &j.programs)?;
    let mesh = shader
        .pre_programs
        .iter()
        .any(|(s, _, _)| *s == Stage::Mesh);

    let mut libs = Vec::with_capacity(4);
    // Each library: made by this job (its feedback kept) or another's.
    fn made_by(
        made: &mut Option<Feedback>,
        r: Result<(vk::Pipeline, Feedback)>,
    ) -> Result<vk::Pipeline> {
        let (lib, fb) = r?;
        *made = Some(fb);
        Ok(lib)
    }
    // A mesh pipeline has no vertex input state.
    if !mesh {
        let k = VertexLib {
            attrs: key.vertex_input.clone(),
            topology: key.topology_class,
        };
        let (t, mut made) = (Instant::now(), None);
        libs.push(lib_of(&sh.libs.vertex, k, |k| {
            made_by(&mut made, vertex_lib(sh, k, How::default()))
        })?);
        phases.vertex = Some(Phase::since(t, made));
    }
    let (t, mut made) = (Instant::now(), None);
    libs.push(lib_of(&sh.libs.pre, shader.pre, |k| {
        made_by(
            &mut made,
            pre_lib(sh, k, &shader.pre_programs, How::default()),
        )
    })?);
    phases.pre = Phase::since(t, made);
    let (t, mut made) = (Instant::now(), None);
    libs.push(lib_of(&sh.libs.frag, shader.frag, |k| {
        made_by(&mut made, frag_lib(sh, k, shader.pixel, How::default()))
    })?);
    phases.frag = Phase::since(t, made);
    let k = OutLib {
        formats,
        samples: key.samples,
        sample_mask: key.sample_mask,
        alpha_to_coverage: key.alpha_to_coverage,
        blend: effective_blend(sh, key),
        strides,
    };
    let (t, mut made) = (Instant::now(), None);
    libs.push(lib_of(&sh.libs.out, k, |k| {
        made_by(&mut made, out_lib(sh, k, How::default()))
    })?);
    phases.out = Phase::since(t, made);

    let t = Instant::now();
    let (pipeline, fb) = link(sh, &libs, j.layout, false, How::default())?;
    phases.link = Phase::since(t, Some(fb));
    if sh.dgc_bindable {
        let dgc_stages = j
            .programs
            .iter()
            .fold(vk::ShaderStageFlags::empty(), |acc, (s, _)| {
                acc | stage_flag(*s)
            })
            .as_raw();
        crate::dgc::note_pipeline_stages(pipeline, dgc_stages);
        if let Some(sets) = &sh.dgc_exec_sets {
            let key = crate::dgc::DgcExecSetKey {
                layout_raw: vk::Handle::as_raw(j.layout),
                stage_flags: dgc_stages,
                has_dynamic_stride: !mesh && strides,
            };
            sets.register(key, pipeline);
        }
    }
    let fast = Pipeline {
        pipeline,
        layout: j.layout,
        bind_point: vk::PipelineBindPoint::GRAPHICS,
        optimised: false,
        push: j.push,
        push_bytes: j.push_bytes,
        robust: gfx_robust(j),
        strip_cut: key.strip_cut,
        uav_writes: gfx_uav_writes(j),
        has_dynamic_stride: !mesh && strides,
        uses_ray_query: gfx_uses_ray_query(j),
    };
    Ok((fast, libs))
}

/// The library for `k`, made by `make` the first time any thread asks (the
/// others wait for it; a failure is kept too).
fn lib_of<K: Hash + Eq + Clone>(
    map: &LibMap<K>,
    k: K,
    make: impl FnOnce(&K) -> Result<vk::Pipeline>,
) -> Result<vk::Pipeline> {
    let cell = lock(map).entry(k.clone()).or_default().clone();
    cell.get_or_init(|| make(&k)).clone()
}

/// The dynamic states of a pipeline or a library: [`DYNAMIC_STATES`], and the
/// vertex strides' if there are any (`strides`).
///
/// One with a mesh program (`mesh`) may not have the input assembly's or the
/// strides' (VUID-VkGraphicsPipelineCreateInfo-pDynamicStates-07065 and
/// -07066). With them NVIDIA's driver (595.99) loses the depth bias of a mesh
/// pipeline that is bound after one without a bias.
fn dynamic_states(strides: bool, mesh: bool) -> Vec<vk::DynamicState> {
    let mut v = DYNAMIC_STATES.to_vec();
    if mesh {
        v.retain(|&s| {
            s != vk::DynamicState::PRIMITIVE_TOPOLOGY
                && s != vk::DynamicState::PRIMITIVE_RESTART_ENABLE
        });
    } else if strides {
        v.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
    }
    v
}

/// Makes one graphics pipeline or library through the driver's cache. A
/// create with `FAIL_ON_PIPELINE_COMPILE_REQUIRED` (only [`How::flags`]
/// asks for it) that would compile gives a null pipeline.
fn create_graphics(sh: &Shared, ci: &vk::GraphicsPipelineCreateInfo<'_>) -> Result<vk::Pipeline> {
    // SAFETY: a valid create info whose chained structures outlive the call.
    let made = if sh.dgc_bindable {
        let mut flags2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(
            vk::PipelineCreateFlags2KHR::from_raw(
                u64::from(ci.flags.as_raw())
                    | crate::dgc::PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT,
            ),
        );
        flags2.p_next = ci.p_next as *mut std::ffi::c_void;
        let mut ci2 = *ci;
        ci2.p_next = (&raw const flags2).cast();
        unsafe {
            sh.device
                .create_graphics_pipelines(sh.made_through(), std::slice::from_ref(&ci2), None)
        }
    } else {
        unsafe {
            sh.device
                .create_graphics_pipelines(sh.made_through(), std::slice::from_ref(ci), None)
        }
    };
    match made {
        Ok(v) => Ok(v[0]),
        Err((_, vk::Result::PIPELINE_COMPILE_REQUIRED)) => Ok(vk::Pipeline::null()),
        Err((_, e)) => Err(Error::vk("vkCreateGraphicsPipelines", e)),
    }
}

/// Links `libs` (fast, or with link-time optimisation), with the driver's
/// feedback.
fn link(
    sh: &Shared,
    libs: &[vk::Pipeline],
    layout: vk::PipelineLayout,
    optimise: bool,
    how: How<'_>,
) -> Result<(vk::Pipeline, Feedback)> {
    let mut flags = vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT | how.flags;
    if optimise {
        flags |= vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT;
    }
    let mut list = vk::PipelineLibraryCreateInfoKHR::default().libraries(libs);
    let mut fb = vk::PipelineCreationFeedback::default();
    let mut fb_info =
        vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut fb);
    let ci = vk::GraphicsPipelineCreateInfo::default()
        .flags(flags)
        .layout(layout)
        .push_next(&mut list)
        .push_next(&mut fb_info);
    let p = create_graphics(sh, &ci)?;
    Ok((p, Feedback::of(&fb)))
}

fn vertex_lib(sh: &Shared, k: &VertexLib, how: How<'_>) -> Result<(vk::Pipeline, Feedback)> {
    let mut bindings: Vec<vk::VertexInputBindingDescription> = Vec::new();
    let mut divisors: Vec<vk::VertexInputBindingDivisorDescriptionEXT> = Vec::new();
    for a in &k.attrs {
        if !bindings.iter().any(|b| b.binding == a.binding) {
            bindings.push(vk::VertexInputBindingDescription {
                binding: a.binding,
                // The stride is dynamic (`vkCmdBindVertexBuffers2`).
                stride: 0,
                input_rate: if a.per_instance {
                    vk::VertexInputRate::INSTANCE
                } else {
                    vk::VertexInputRate::VERTEX
                },
            });
        }
        if a.divisor > 1 && !divisors.iter().any(|d| d.binding == a.binding) {
            divisors.push(vk::VertexInputBindingDivisorDescriptionEXT {
                binding: a.binding,
                divisor: a.divisor,
            });
        }
    }
    if !divisors.is_empty() && !sh.divisor {
        return Err(Error::Unsupported(
            "an instance step rate above 1 (VK_EXT_vertex_attribute_divisor is not enabled)",
        ));
    }
    let attrs: Vec<_> = k
        .attrs
        .iter()
        .map(|a| vk::VertexInputAttributeDescription {
            location: a.location,
            binding: a.binding,
            format: a.format,
            offset: a.offset,
        })
        .collect();
    let mut div = vk::PipelineVertexInputDivisorStateCreateInfoEXT::default()
        .vertex_binding_divisors(&divisors);
    let mut vi = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    if !divisors.is_empty() {
        vi = vi.push_next(&mut div);
    }
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(k.topology)
        // Dynamic (`DYNAMIC_STATES`): set per draw by the recorder.
        .primitive_restart_enable(false);
    let states = dynamic_states(!k.attrs.is_empty(), false);
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
    let mut lib = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
        .flags(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE);
    // Vertex inputs are never robust (D3): the library has no stage to carry
    // it, so it is chained on the library itself.
    let mut rob = robustness(false);
    let mut fb = vk::PipelineCreationFeedback::default();
    let mut fb_info =
        vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut fb);
    let ci = vk::GraphicsPipelineCreateInfo::default()
        .flags(LIB_FLAGS | how.flags)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .dynamic_state(&dynamic)
        .push_next(&mut lib)
        .with_robustness(&mut rob)
        .push_next(&mut fb_info);
    let p = create_graphics(sh, &ci)?;
    Ok((p, Feedback::of(&fb)))
}

fn stage_flag(s: Stage) -> vk::ShaderStageFlags {
    match s {
        Stage::Vertex => vk::ShaderStageFlags::VERTEX,
        Stage::Pixel => vk::ShaderStageFlags::FRAGMENT,
        Stage::Compute => vk::ShaderStageFlags::COMPUTE,
        Stage::Geometry => vk::ShaderStageFlags::GEOMETRY,
        Stage::Mesh => vk::ShaderStageFlags::MESH_EXT,
        Stage::Amplification => vk::ShaderStageFlags::TASK_EXT,
    }
}

/// A format-free pre-rasterization shader library ([`PreLib`]).
fn pre_lib(
    sh: &Shared,
    k: &PreLib,
    programs: &[(Stage, &Spirv, bool)],
    how: How<'_>,
) -> Result<(vk::Pipeline, Feedback)> {
    let r = &k.raster;
    if r.conservative && !sh.conservative {
        return Err(Error::Unsupported(
            "conservative rasterization (VK_EXT_conservative_rasterization is not enabled)",
        ));
    }
    let mut modules = Modules::new(&sh.device);
    // One robustness structure per stage (D3), alive past the create call.
    let mut robs: Vec<_> = programs.iter().map(|&(_, _, r)| robustness(r)).collect();
    let mut stages = Vec::with_capacity(programs.len());
    for (&(stage, spirv, _), rob) in programs.iter().zip(robs.iter_mut()) {
        stages.push(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(stage_flag(stage))
                .module(modules.make(spirv)?)
                .name(c"main")
                .with_robustness(rob),
        );
    }
    let mut conservative = vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
        .conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::OVERESTIMATE);
    // AMD blocker 2: a D24 target made as D32S8 (none on a card with D24S8).
    let mut bias_rep = r
        .depth_bias
        .and_then(|b| depth_bias_constant(f32::from_bits(b.0), r.depth_bias_d24, d24_bias()).1);
    let mut raster = vk::PipelineRasterizationStateCreateInfo::default()
        // D3D12 DepthClipEnable false = no clipping, depth clamped.
        .depth_clamp_enable(!r.depth_clip)
        .polygon_mode(if r.fill_wireframe {
            vk::PolygonMode::LINE
        } else {
            vk::PolygonMode::FILL
        })
        .cull_mode(r.cull)
        .front_face(if r.front_ccw {
            vk::FrontFace::COUNTER_CLOCKWISE
        } else {
            vk::FrontFace::CLOCKWISE
        })
        .line_width(1.0);
    if let Some((constant, clamp, slope)) = r.depth_bias {
        let (constant, _) =
            depth_bias_constant(f32::from_bits(constant), r.depth_bias_d24, d24_bias());
        raster = raster
            .depth_bias_enable(true)
            .depth_bias_constant_factor(constant)
            .depth_bias_clamp(f32::from_bits(clamp))
            .depth_bias_slope_factor(f32::from_bits(slope));
        if let Some(rep) = bias_rep.as_mut() {
            raster = raster.push_next(rep);
        }
    }
    if r.conservative {
        raster = raster.push_next(&mut conservative);
    }
    // The counts are 0: viewports and scissors are dynamic, with count.
    let viewport = vk::PipelineViewportStateCreateInfo::default();
    let mut rendering = shader_rendering_info(how);
    // The shader libraries' dynamic states: never the vertex stride
    // (vertex input interface state, [`PreLib`]).
    let mesh = programs.iter().any(|p| p.0 == Stage::Mesh);
    let states = dynamic_states(false, mesh);
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
    let mut lib = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
        .flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
    let mut fb = vk::PipelineCreationFeedback::default();
    let mut fb_info =
        vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut fb);
    let ci = vk::GraphicsPipelineCreateInfo::default()
        .flags(LIB_FLAGS | how.flags)
        .stages(&stages)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .dynamic_state(&dynamic)
        .layout(k.layout)
        .push_next(&mut lib)
        .push_next(&mut rendering)
        .push_next(&mut fb_info);
    let p = create_graphics(sh, &ci)?;
    Ok((p, Feedback::of(&fb)))
}

/// The dynamic-rendering formats: the output library's and a monolithic
/// pipeline's.
fn rendering_info(f: &Formats) -> vk::PipelineRenderingCreateInfo<'_> {
    vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&f.colors)
        .depth_attachment_format(f.depth)
        .stencil_attachment_format(f.stencil)
}

/// The shader libraries' rendering info ([`PreLib`]): `viewMask` 0, no
/// colour attachment, depth and stencil `UNDEFINED`. A pre-rasterization or
/// fragment shader library reads only the view mask (the formats are the
/// fragment output interface's), and every library of a link agrees on 0.
fn rendering_info_none() -> vk::PipelineRenderingCreateInfo<'static> {
    vk::PipelineRenderingCreateInfo::default()
        .view_mask(0)
        .color_attachment_formats(&[])
        .depth_attachment_format(vk::Format::UNDEFINED)
        .stencil_attachment_format(vk::Format::UNDEFINED)
}

/// A shader library's rendering info: [`rendering_info_none`], or the
/// old-style formats a diagnostic asks for ([`How::formats`]).
fn shader_rendering_info<'a>(how: How<'a>) -> vk::PipelineRenderingCreateInfo<'a> {
    match how.formats {
        Some(f) => rendering_info(f),
        None => rendering_info_none(),
    }
}

/// The sample mask words for `samples` (one per 32 samples).
fn mask_words(samples: vk::SampleCountFlags, mask: u32) -> [u32; 2] {
    [
        mask,
        if samples == vk::SampleCountFlags::TYPE_64 {
            !0
        } else {
            0
        },
    ]
}

/// A format-free fragment shader library ([`PreLib`]).
fn frag_lib(
    sh: &Shared,
    k: &FragLib,
    program: Option<&Spirv>,
    how: How<'_>,
) -> Result<(vk::Pipeline, Feedback)> {
    let mut modules = Modules::new(&sh.device);
    // The fragment stage's robustness (D3), alive past the create call.
    let mut rob = robustness(k.robust);
    let mut stages = Vec::new();
    if let Some(spirv) = program {
        stages.push(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(modules.make(spirv)?)
                .name(c"main")
                .with_robustness(&mut rob),
        );
    }
    let d = &k.depth_stencil;
    let face = |f: &StencilFace| vk::StencilOpState {
        fail_op: f.fail,
        pass_op: f.pass,
        depth_fail_op: f.depth_fail,
        compare_op: f.compare,
        compare_mask: u32::from(d.stencil_read_mask),
        write_mask: u32::from(d.stencil_write_mask),
        // Dynamic.
        reference: 0,
    };
    let (front, back) = d
        .stencil
        .map(|(a, b)| (face(&a), face(&b)))
        .unwrap_or_default();
    let ds = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(d.depth_test)
        .depth_write_enable(d.depth_write)
        .depth_compare_op(d.depth_compare)
        .depth_bounds_test_enable(d.depth_bounds_test)
        .stencil_test_enable(d.stencil.is_some())
        .front(front)
        .back(back)
        // Dynamic.
        .min_depth_bounds(0.0)
        .max_depth_bounds(1.0);
    let mask = mask_words(k.samples, k.sample_mask);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(k.samples)
        .sample_mask(
            &mask[..if k.samples == vk::SampleCountFlags::TYPE_64 {
                2
            } else {
                1
            }],
        )
        .alpha_to_coverage_enable(k.alpha_to_coverage);
    let mut rendering = shader_rendering_info(how);
    // As the pre library's: never the vertex stride.
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&DYNAMIC_STATES);
    let mut lib = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
        .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);
    let mut fb = vk::PipelineCreationFeedback::default();
    let mut fb_info =
        vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut fb);
    let ci = vk::GraphicsPipelineCreateInfo::default()
        .flags(LIB_FLAGS | how.flags)
        .stages(&stages)
        .depth_stencil_state(&ds)
        .multisample_state(&ms)
        .dynamic_state(&dynamic)
        .layout(k.layout)
        .push_next(&mut lib)
        .push_next(&mut rendering)
        .push_next(&mut fb_info);
    let p = create_graphics(sh, &ci)?;
    Ok((p, Feedback::of(&fb)))
}

fn out_lib(sh: &Shared, k: &OutLib, how: How<'_>) -> Result<(vk::Pipeline, Feedback)> {
    let attachments: Vec<_> = k
        .blend
        .iter()
        .map(|b| {
            vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(b.enable)
                .src_color_blend_factor(b.color.0)
                .dst_color_blend_factor(b.color.1)
                .color_blend_op(b.color.2)
                .src_alpha_blend_factor(b.alpha.0)
                .dst_alpha_blend_factor(b.alpha.1)
                .alpha_blend_op(b.alpha.2)
                .color_write_mask(b.write_mask)
        })
        .collect();
    let logic = k.blend.iter().find_map(|b| b.logic_op);
    let blend = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(logic.is_some())
        .logic_op(logic.unwrap_or(vk::LogicOp::COPY))
        .attachments(&attachments);
    let mask = mask_words(k.samples, k.sample_mask);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(k.samples)
        .sample_mask(
            &mask[..if k.samples == vk::SampleCountFlags::TYPE_64 {
                2
            } else {
                1
            }],
        )
        .alpha_to_coverage_enable(k.alpha_to_coverage);
    let mut rendering = rendering_info(&k.formats);
    let states = dynamic_states(k.strides, false);
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
    let mut lib = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
        .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE);
    let mut fb = vk::PipelineCreationFeedback::default();
    let mut fb_info =
        vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut fb);
    let ci = vk::GraphicsPipelineCreateInfo::default()
        .flags(LIB_FLAGS | how.flags)
        .color_blend_state(&blend)
        .multisample_state(&ms)
        .dynamic_state(&dynamic)
        .push_next(&mut lib)
        .push_next(&mut rendering)
        .push_next(&mut fb_info);
    let p = create_graphics(sh, &ci)?;
    Ok((p, Feedback::of(&fb)))
}

/// One blend per colour target as the pipeline bakes it: missing ones off,
/// and blending off wherever the target's format cannot blend (integer
/// formats: run 283, a MAX blend into an R8_UINT target).
fn effective_blend(sh: &Shared, key: &GraphicsKey) -> Vec<Blend> {
    let off = Blend {
        enable: false,
        color: (
            vk::BlendFactor::ONE,
            vk::BlendFactor::ZERO,
            vk::BlendOp::ADD,
        ),
        alpha: (
            vk::BlendFactor::ONE,
            vk::BlendFactor::ZERO,
            vk::BlendOp::ADD,
        ),
        write_mask: vk::ColorComponentFlags::RGBA,
        logic_op: None,
    };
    key.color_formats
        .iter()
        .enumerate()
        .map(|(i, &format)| {
            let mut b = key.blend.get(i).copied().unwrap_or(off);
            if b.enable && !can_blend(sh, format) {
                b.enable = false;
            }
            b
        })
        .collect()
}

fn can_blend(sh: &Shared, format: vk::Format) -> bool {
    let name = format!("{format:?}");
    if name.contains("UINT") || name.contains("SINT") {
        return false;
    }
    // SAFETY: a plain query.
    let props = unsafe {
        sh.instance
            .get_physical_device_format_properties(sh.pdev, format)
    };
    props
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND)
}

#[cfg(test)]
mod hurry_tests {
    use super::*;

    // vk-lead 12-02 (rung 1, run 1114): a hurried ticket's job leaves its queue (and only it,
    // the others keeping their order); one not queued is left alone.
    #[test]
    fn vk_cpu_a_hurried_ticket_leaves_its_queue_and_the_rest_keep_their_order() {
        let mut q: VecDeque<u64> = (0..1000).collect();
        assert_eq!(take_ticket(&mut q, 934, |&j| j), Some(934));
        assert_eq!(q.len(), 999);
        assert!(q.iter().copied().eq((0..1000).filter(|&j| j != 934)));
        assert_eq!(take_ticket(&mut q, 934, |&j| j), None, "already taken");
        assert_eq!(take_ticket(&mut q, 5000, |&j| j), None, "never queued");
    }

    // vk-lead 12-02 (run 1119): the urgent worker takes only waited-for jobs; the others take
    // them first, then first pipelines, then optimising links.
    #[test]
    fn vk_cpu_the_urgent_worker_takes_only_waited_for_jobs() {
        let (mut u, mut f, mut o): (VecDeque<u32>, VecDeque<u32>, VecDeque<u32>) =
            ([1].into(), [2].into(), [3].into());
        assert_eq!(pick(&mut u, &mut f, &mut o, true), Some(1));
        assert_eq!(
            pick(&mut u, &mut f, &mut o, true),
            None,
            "no first pipelines"
        );
        assert_eq!(pick(&mut u, &mut f, &mut o, false), Some(2));
        assert_eq!(pick(&mut u, &mut f, &mut o, false), Some(3));
        u.push_back(4);
        f.push_back(5);
        assert_eq!(
            pick(&mut u, &mut f, &mut o, false),
            Some(4),
            "waited-for first"
        );
    }

    // W39-2 (run 2339: 1,423 evictions mid-cutscene at 1200): the code
    // default is the launcher's 18000; the variable still sets it.
    /// A compile thread has room for a compiler that recurses far past the
    /// default 2 MiB.
    #[test]
    fn vk_cpu_a_compile_thread_has_a_deep_stack() {
        fn deep(levels: usize) -> usize {
            let frame = std::hint::black_box([levels as u8; 4096]);
            if levels == 0 {
                return 0;
            }
            deep(levels - 1) + usize::from(frame[levels % 4096] == levels as u8)
        }
        // 16 MiB of frames at the least (a debug build's are larger).
        const LEVELS: usize = (16 << 20) / 4096;
        let thread = compile_thread("vk-pipeline-test".into())
            .spawn(|| deep(LEVELS))
            .unwrap();
        assert_eq!(thread.join().unwrap(), LEVELS);
    }

    #[test]
    fn vk_cpu_evict_frames_default_is_18000() {
        assert_eq!(EVICT_FRAMES_DEFAULT, 18_000);
        assert_eq!(evict_frames_of(None), 18_000);
        assert_eq!(evict_frames_of(Some("not a number")), 18_000);
        assert_eq!(evict_frames_of(Some(" 1200 ")), 1200);
        assert_eq!(evict_frames_of(Some("0")), 0, "0 still disables");
    }

    // W39-2: an urgent job wakes every idle general worker; `=0` one.
    #[test]
    fn vk_cpu_urgent_jobs_wake_every_idle_general_worker() {
        assert_eq!(general_wake(true), GeneralWake::All);
        assert_eq!(general_wake(false), GeneralWake::One);
    }

    // W39-2: the policy on real threads: N workers idle on one condvar (as
    // `next_job` waits), N urgent jobs queued at once under the lock and a
    // single `All` wake: every worker starts (none waits for a later
    // notify).
    #[test]
    fn vk_cpu_one_wake_starts_every_idle_worker_under_hurry_all() {
        use std::sync::atomic::AtomicUsize;
        const N: usize = 4;
        let st = Arc::new((Mutex::new((0usize, 0usize)), Condvar::new()));
        let started = Arc::new(AtomicUsize::new(0));
        let mut hs = Vec::new();
        for _ in 0..N {
            let (st, started) = (st.clone(), started.clone());
            hs.push(std::thread::spawn(move || {
                let (m, cv) = &*st;
                let mut g = lock(m);
                g.1 += 1; // idle
                while g.0 == 0 {
                    g = cv.wait(g).unwrap_or_else(|p| p.into_inner());
                }
                g.0 -= 1; // took a job
                started.fetch_add(1, Ordering::SeqCst);
            }));
        }
        let (m, cv) = &*st;
        while lock(m).1 < N {
            std::thread::yield_now();
        }
        lock(m).0 = N;
        match general_wake(true) {
            GeneralWake::All => cv.notify_all(),
            GeneralWake::One => cv.notify_one(),
        }
        for h in hs {
            h.join().unwrap();
        }
        assert_eq!(started.load(Ordering::SeqCst), N);
    }

    // W39-2: a general worker is raised only for a waited-for job, and only
    // under the switch; the urgent worker is always raised.
    #[test]
    fn vk_cpu_general_workers_are_raised_only_for_waited_for_jobs() {
        let u = urgent_priority();
        assert_eq!(job_priority(true, false, false), u);
        assert_eq!(job_priority(true, true, true), u);
        assert_eq!(job_priority(false, false, true), -1, "background job");
        assert_eq!(job_priority(false, true, true), u, "waited-for job");
        assert_eq!(job_priority(false, true, false), -1, "=0: as before");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::desc::{Heap, SamplerHeap};
    use crate::shader::layout::RootViewKind;
    use crate::shader::test_shaders::{POOL_ADD, TRI_FRAG, TRI_VERT};
    use crate::testkit::Kit;

    /// AMD blocker 2: a D24 target made as D32S8 on a device with the float
    /// representation gets `B * 2^-24` (D24's offset, exact) and the
    /// structure; anything else (every NVIDIA pipeline, a real float target,
    /// no extension) keeps the factor as it was and chains nothing.
    #[test]
    fn vk_cpu_d24_bias_is_scaled_only_for_an_emulated_d24_target() {
        let float = |exact| Some(D24Bias { float: true, exact });
        let unorm = |exact| {
            Some(D24Bias {
                float: false,
                exact,
            })
        };
        for b in [0.0f32, 1.0, -3.0, 1000.0, 16_777_216.0, 0.37] {
            for exact in [false, true] {
                let (c, rep) = depth_bias_constant(b, true, float(exact));
                assert_eq!(c.to_bits(), (b / 16_777_216.0).to_bits(), "{b}");
                let rep = rep.expect("a representation");
                assert_eq!(
                    rep.depth_bias_representation,
                    vk::DepthBiasRepresentationEXT::FLOAT
                );
                assert_eq!(rep.depth_bias_exact, vk::Bool32::from(exact));
                let (c, rep) = depth_bias_constant(b, true, unorm(exact));
                assert_eq!(c.to_bits(), b.to_bits(), "{b}: unorm keeps the factor");
                let rep = rep.expect("a representation");
                assert_eq!(
                    rep.depth_bias_representation,
                    vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORCE_UNORM
                );
                assert_eq!(rep.depth_bias_exact, vk::Bool32::from(exact));
            }
            for (d24, on) in [
                (false, float(true)),
                (false, unorm(true)),
                (true, None),
                (false, None),
            ] {
                let (c, rep) = depth_bias_constant(b, d24, on);
                assert_eq!(c.to_bits(), b.to_bits(), "{b} {d24} {on:?}");
                assert!(rep.is_none());
            }
        }
        // 1 unit is D24's step (2^-24) as the float representation's factor.
        assert_eq!(
            depth_bias_constant(1.0, true, float(true)).0,
            2f32.powi(-24)
        );
        // No device turns it on without the fallback.
        if !crate::fmt::d24s8_as_d32s8() {
            assert_eq!(d24_bias(), None);
        }
    }

    pub(super) fn root(user: u32, views: Vec<(u32, RootViewKind)>, base: u32) -> RootLayout {
        RootLayout {
            user_data_words: user,
            root_views: views,
            push_base: base,
            static_samplers: Vec::new(),
            bounded: 0,
            bda_rooms: 0,
        }
    }

    pub(super) fn spirv(words: &[u32], wave_size: u32) -> Arc<Spirv> {
        Arc::new(Spirv {
            words: words.to_vec(),
            wave_size,
        })
    }

    /// The pool's world: heaps (for their set layouts), layouts, a cache dir.
    pub(super) struct World {
        heap: Heap,
        samplers: SamplerHeap,
        pub(super) layouts: Arc<Layouts>,
        pub(super) cache: Arc<Cache>,
        dir: std::path::PathBuf,
    }

    pub(super) fn world(dev: &Device, tag: &str) -> World {
        let dir = std::env::temp_dir().join(format!("vk-pipe-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let heap = Heap::new(dev, 1024).unwrap();
        let samplers = SamplerHeap::new(dev, 16, &dir).unwrap();
        let layouts = Arc::new(Layouts::new(
            dev,
            heap.set_layout,
            samplers.set_layout,
            heap.root_views.set_layout,
        ));
        let cache = Arc::new(Cache::open(&dir).unwrap());
        World {
            heap,
            samplers,
            layouts,
            cache,
            dir,
        }
    }

    impl World {
        pub(super) fn end(self, dev: &Device) {
            Arc::into_inner(self.layouts)
                .expect("the pool gave its layouts back")
                .destroy(dev);
            self.heap.destroy(dev);
            self.samplers.destroy(dev);
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn vk_cpu_plan_places_each_stage_at_its_base_and_refuses_overlaps() {
        // VS: 2 user words at 0. PS: 4 user words at 16. Stage index = `Stage as usize`.
        let vs = root(2, vec![], 0);
        let ps = root(4, vec![], 16);
        let (push, total) = Layouts::plan(&[(Stage::Vertex, &vs), (Stage::Pixel, &ps)]).unwrap();
        assert_eq!(
            push[Stage::Vertex as usize],
            StagePush {
                base: 0,
                root_views: 0,
                user_words: 2,
                bounded: 0,
                rooms: 0,
                rooms_at: 0,
            }
        );
        assert_eq!(
            push[Stage::Pixel as usize],
            StagePush {
                base: 16,
                root_views: 0,
                user_words: 4,
                bounded: 0,
                rooms: 0,
                rooms_at: 0,
            }
        );
        assert_eq!(push[Stage::Compute as usize], StagePush::default());
        assert_eq!(total, 32, "the end of the last part");
        // A root view is 8 bytes; a static base word counts in its stage's part.
        let mut gs = root(1, vec![(0, RootViewKind::Srv)], 32);
        gs.static_samplers = vec![(0, 15)];
        let (push, total) = Layouts::plan(&[
            (Stage::Vertex, &vs),
            (Stage::Pixel, &ps),
            (Stage::Geometry, &gs),
        ])
        .unwrap();
        assert_eq!(
            push[Stage::Geometry as usize],
            StagePush {
                base: 32,
                root_views: 1,
                user_words: 1,
                bounded: 0,
                rooms: 0,
                rooms_at: 0,
            }
        );
        assert_eq!(total, 32 + 8 + 4 + 4);
        // Overlapping parts are refused.
        let ps_low = root(4, vec![], 0);
        assert!(Layouts::plan(&[(Stage::Vertex, &vs), (Stage::Pixel, &ps_low)]).is_err());
        let ps_touch = root(4, vec![], 8);
        assert!(
            Layouts::plan(&[(Stage::Vertex, &vs), (Stage::Pixel, &ps_touch)]).is_ok(),
            "touching is not overlapping"
        );
        // Past 256 bytes (Vulkan's guaranteed push size) is refused.
        let big = root(60, vec![], 24);
        assert!(Layouts::plan(&[(Stage::Pixel, &big)]).is_err());
        // Compute alone at 0.
        let cs = root(2, vec![(0, RootViewKind::Uav)], 0);
        let (push, total) = Layouts::plan(&[(Stage::Compute, &cs)]).unwrap();
        assert_eq!(push[Stage::Compute as usize].root_views, 1);
        assert_eq!(total, 16);
        // D3: the bounded mask keeps SRV/UAV bits of views that exist; a
        // CBV's bit and bits past the views are dropped.
        let mut b = root(
            0,
            vec![
                (0, RootViewKind::Cbv),
                (1, RootViewKind::Srv),
                (2, RootViewKind::Uav),
            ],
            0,
        );
        b.bounded = 0b1111_0111;
        let (push, _) = Layouts::plan(&[(Stage::Compute, &b)]).unwrap();
        assert_eq!(push[Stage::Compute as usize].bounded, 0b110);
        assert!(b.robust());
        b.bounded = 0b1;
        assert!(!b.robust(), "a CBV alone is never bounded");
    }

    #[test]
    fn vk_gpu_compute_through_the_pool_runs_with_its_push_block() {
        // The pool's compute pipeline runs a program in the binding model's push layout
        // (a root UAV address, two user words); wave 64 is refused on a card
        // whose subgroups are smaller, and made where they reach it.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let d = &dev.device;
        let w = world(dev, "cs");
        // Layouts: rounded to 16, one per size, at most 256.
        let l20 = w.layouts.for_push_bytes(d, 20).unwrap();
        assert_eq!(w.layouts.for_push_bytes(d, 32).unwrap(), l20);
        assert!(w.layouts.for_push_bytes(d, 257).is_err());

        let pool = CompilePool::new(dev, w.layouts.clone(), w.cache.clone(), 2).unwrap();
        let r = root(2, vec![(0, RootViewKind::Uav)], 0);
        let t = pool.compute(spirv(POOL_ADD, 0), r.clone());
        let p = pool.wait(t).unwrap();
        assert_eq!(p.bind_point, vk::PipelineBindPoint::COMPUTE);
        assert_eq!(p.push_bytes, 16);
        assert_eq!(
            p.push[Stage::Compute as usize],
            StagePush {
                base: 0,
                root_views: 1,
                user_words: 2,
                bounded: 0,
                rooms: 0,
                rooms_at: 0,
            }
        );
        assert_eq!(pool.get(t).unwrap().unwrap(), p, "get gives what wait gave");
        assert_eq!(p.layout, w.layouts.for_push_bytes(d, 16).unwrap());

        let out = dev
            .buffer(
                65 * 4,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        out.words().fill(0);
        let mut push = Vec::new();
        push.extend_from_slice(&out.address.to_le_bytes());
        push.extend_from_slice(&3u32.to_le_bytes());
        push.extend_from_slice(&7u32.to_le_bytes());
        dev.once(|cb| {
            // SAFETY: recording; everything lives until `once` waits.
            unsafe {
                d.cmd_bind_pipeline(cb, p.bind_point, p.pipeline);
                d.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::ALL, 0, &push);
                d.cmd_dispatch(cb, 1, 1, 1);
            }
            dev.host_read_barrier(cb);
        })
        .unwrap();
        let got = out.words().to_vec();
        for (i, &v) in got.iter().take(64).enumerate() {
            assert_eq!(v, i as u32 * 3 + 7, "word {i}");
        }
        // Wave 64: refused below 64 lanes, made at 64.
        let mut sub = vk::PhysicalDeviceVulkan13Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sub);
        // SAFETY: a plain query; `sub` outlives it.
        unsafe {
            dev.instance
                .get_physical_device_properties2(dev.pdev, &mut p2)
        };
        let (lo, hi) = (sub.min_subgroup_size, sub.max_subgroup_size);
        assert!(
            (lo..=hi).contains(&got[64]),
            "subgroup {} in {lo}..={hi}",
            got[64]
        );
        let t64 = pool.compute(spirv(POOL_ADD, 64), r);
        match pool.wait(t64) {
            Err(crate::error::Error::Unsupported(_)) => {
                assert!(hi < 64, "refused on a 64-lane card")
            }
            Ok(_) => assert!(hi >= 64, "made on a card without 64 lanes"),
            Err(e) => panic!("wave 64: {e}"),
        }
        pool.destroy(dev);
        dev.free(&out);
        assert!(
            Cache::open(&w.dir).unwrap().pipeline_blob().is_some(),
            "destroy saves the pipeline cache blob through the cache"
        );
        w.end(dev);
        k.vvl_check().unwrap();
    }

    /// The target pair of the graphics test: RGBA8 UNORM and R32 UINT, 4x4.
    struct Targets {
        images: [(vk::Image, vk::DeviceMemory, vk::ImageView); 2],
        back: crate::device::Buf,
    }

    pub(super) const FORMATS: [vk::Format; 2] = [vk::Format::R8G8B8A8_UNORM, vk::Format::R32_UINT];

    fn targets(dev: &Device) -> Targets {
        let d = &dev.device;
        let images = FORMATS.map(|format| {
            let ci = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width: 4,
                    height: 4,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC);
            // SAFETY: valid create infos; freed in `drop_targets`.
            unsafe {
                let image = d.create_image(&ci, None).unwrap();
                let req = d.get_image_memory_requirements(image);
                let ty = dev
                    .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    .unwrap();
                let memory = d
                    .allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(ty),
                        None,
                    )
                    .unwrap();
                d.bind_image_memory(image, memory, 0).unwrap();
                let view = d
                    .create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(format)
                            .subresource_range(colour_range()),
                        None,
                    )
                    .unwrap();
                (image, memory, view)
            }
        });
        let back = dev
            .buffer(
                2 * 16 * 4,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        Targets { images, back }
    }

    fn colour_range() -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1)
    }

    fn drop_targets(dev: &Device, t: Targets) {
        // SAFETY: idle (every draw waited); ours.
        unsafe {
            for (image, memory, view) in t.images {
                dev.device.destroy_image_view(view, None);
                dev.device.destroy_image(image, None);
                dev.device.free_memory(memory, None);
            }
        }
        dev.free(&t.back);
    }

    /// Draws the triangle with `p` into both targets (cleared to 0 first) and
    /// returns their 16 pixels each, as u32s.
    fn draw(dev: &Device, p: &Pipeline, t: &Targets) -> [[u32; 16]; 2] {
        let d = &dev.device;
        // The push block: VS user words at its base, PS user words at its base.
        let mut push = vec![0u8; p.push_bytes as usize];
        let put = |push: &mut Vec<u8>, at: usize, w: u32| {
            push[at..at + 4].copy_from_slice(&w.to_le_bytes());
        };
        let vs = p.push[Stage::Vertex as usize];
        let ps = p.push[Stage::Pixel as usize];
        let vs_user = vs.base as usize + vs.root_views as usize * 8;
        let ps_user = ps.base as usize + ps.root_views as usize * 8;
        put(&mut push, vs_user, 0.5f32.to_bits());
        for (i, w) in [10, 200, 30, 0xDEAD_BEEF].into_iter().enumerate() {
            put(&mut push, ps_user + i * 4, w);
        }
        dev.once(|cb| {
            let to_general: Vec<_> = t
                .images
                .iter()
                .map(|&(image, ..)| {
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .src_access_mask(vk::AccessFlags2::MEMORY_READ)
                        .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                        .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(image)
                        .subresource_range(colour_range())
                })
                .collect();
            let attachments: Vec<_> = t
                .images
                .iter()
                .map(|&(_, _, view)| {
                    vk::RenderingAttachmentInfo::default()
                        .image_view(view)
                        .image_layout(vk::ImageLayout::GENERAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .clear_value(vk::ClearValue::default())
                })
                .collect();
            let area = vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: vk::Extent2D {
                    width: 4,
                    height: 4,
                },
            };
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: 4.0,
                height: 4.0,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let to_copy = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            // SAFETY: recording; every object lives until `once` waits.
            unsafe {
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_general),
                );
                d.cmd_begin_rendering(
                    cb,
                    &vk::RenderingInfo::default()
                        .render_area(area)
                        .layer_count(1)
                        .color_attachments(&attachments),
                );
                d.cmd_bind_pipeline(cb, p.bind_point, p.pipeline);
                // Every dynamic state (DYNAMIC_STATES; no vertex input here).
                d.cmd_set_viewport_with_count(cb, &[viewport]);
                d.cmd_set_scissor_with_count(cb, &[area]);
                d.cmd_set_primitive_topology(cb, vk::PrimitiveTopology::TRIANGLE_LIST);
                d.cmd_set_blend_constants(cb, &[0.0; 4]);
                d.cmd_set_stencil_reference(cb, vk::StencilFaceFlags::FRONT_AND_BACK, 0);
                d.cmd_set_depth_bounds(cb, 0.0, 1.0);
                d.cmd_set_primitive_restart_enable(cb, false);
                d.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::ALL, 0, &push);
                d.cmd_draw(cb, 3, 1, 0, 0);
                d.cmd_end_rendering(cb);
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&to_copy),
                );
                for (i, &(image, ..)) in t.images.iter().enumerate() {
                    let r = [vk::BufferImageCopy::default()
                        .buffer_offset(i as u64 * 64)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .layer_count(1),
                        )
                        .image_extent(vk::Extent3D {
                            width: 4,
                            height: 4,
                            depth: 1,
                        })];
                    d.cmd_copy_image_to_buffer(
                        cb,
                        image,
                        vk::ImageLayout::GENERAL,
                        t.back.buffer,
                        &r,
                    );
                }
            }
            dev.host_read_barrier(cb);
        })
        .unwrap();
        let w = t.back.words();
        let mut out = [[0u32; 16]; 2];
        out[0].copy_from_slice(&w[..16]);
        out[1].copy_from_slice(&w[16..32]);
        out
    }

    #[test]
    fn vk_cpu_a_mesh_pipeline_never_declares_the_input_assemblys_states() {
        let assembly = [
            vk::DynamicState::PRIMITIVE_TOPOLOGY,
            vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
        ];
        let stride = vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE;
        for strides in [false, true] {
            let (mesh, vertex) = (
                dynamic_states(strides, true),
                dynamic_states(strides, false),
            );
            assert!(assembly.iter().all(|s| !mesh.contains(s)));
            assert!(assembly.iter().all(|s| vertex.contains(s)));
            assert!(!mesh.contains(&stride));
            assert_eq!(vertex.contains(&stride), strides);
            assert_eq!(mesh.len() + assembly.len(), DYNAMIC_STATES.len());
        }
    }

    pub(super) fn key(blend_on_integer: bool) -> GraphicsKey {
        let blend0 = Blend {
            enable: true,
            color: (
                vk::BlendFactor::ONE,
                vk::BlendFactor::ZERO,
                vk::BlendOp::ADD,
            ),
            alpha: (
                vk::BlendFactor::ONE,
                vk::BlendFactor::ZERO,
                vk::BlendOp::ADD,
            ),
            write_mask: vk::ColorComponentFlags::RGBA,
            logic_op: None,
        };
        // Run 283: a MAX blend into an integer target. The pool forces it off
        // (else VVL reports blending on a format without BLEND).
        let blend1 = Blend {
            enable: blend_on_integer,
            color: (vk::BlendFactor::ONE, vk::BlendFactor::ONE, vk::BlendOp::MAX),
            alpha: (vk::BlendFactor::ONE, vk::BlendFactor::ONE, vk::BlendOp::MAX),
            write_mask: vk::ColorComponentFlags::R,
            logic_op: None,
        };
        GraphicsKey {
            stages: vec![(Stage::Vertex, [1; 32]), (Stage::Pixel, [2; 32])],
            color_formats: FORMATS.to_vec(),
            depth_format: vk::Format::UNDEFINED,
            stencil_format: vk::Format::UNDEFINED,
            samples: vk::SampleCountFlags::TYPE_1,
            sample_mask: !0,
            blend: vec![blend0, blend1],
            alpha_to_coverage: false,
            raster: Raster {
                cull: vk::CullModeFlags::NONE,
                front_ccw: false,
                fill_wireframe: false,
                depth_bias: None,
                depth_bias_d24: false,
                depth_clip: true,
                conservative: false,
            },
            depth_stencil: DepthStencil {
                depth_test: false,
                depth_write: false,
                depth_compare: vk::CompareOp::ALWAYS,
                depth_bounds_test: false,
                stencil: None,
                stencil_read_mask: 0xFF,
                stencil_write_mask: 0xFF,
            },
            vertex_input: Vec::new(),
            topology_class: vk::PrimitiveTopology::TRIANGLE_LIST,
            strip_cut: false,
            rect_list: false,
        }
    }

    #[test]
    fn vk_gpu_a_form_that_leaves_pixels_out_is_made_whole_and_warmed() {
        // With words of the draw's own (`graphics_with`) a pipeline is made
        // whole at once, with no fast link before it; and a warm given the
        // same words makes the very pipeline a run then finds.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "form");
        let programs = || {
            vec![
                (Stage::Vertex, spirv(TRI_VERT, 0), root(2, vec![], 0)),
                (Stage::Pixel, spirv(TRI_FRAG, 0), root(4, vec![], 16)),
            ]
        };
        let own = root(1, vec![], 32);
        let pool = CompilePool::new(dev, w.layouts.clone(), w.cache.clone(), 1).unwrap();
        let sh = pool.shared.clone();
        if sh.cache_control {
            let warm = |own| pool.warm_graphics(&key(true), &programs(), own).unwrap();
            // (`Cached` where the driver has it on disk from an earlier test)
            assert_ne!(warm(Some(&own)), Warmed::Seen);
            assert_eq!(warm(Some(&own)), Warmed::Seen);
        }
        let made = pool
            .wait(pool.graphics_with(&key(true), programs(), Some(&own)))
            .unwrap();
        assert!(made.optimised, "whole");
        assert!(draws_part(&made.push));
        assert_eq!(made.push[Stage::Compute as usize].base, 32);
        assert!(lock(&sh.libs.frag).is_empty(), "no library was made");
        if sh.cache_control {
            let (push, push_bytes, layout) = sh.plan(&roots_with(&programs(), Some(&own))).unwrap();
            let job = GfxJob {
                ticket: NO_ROOM,
                key: key(true),
                programs: programs().into_iter().map(|(s, p, _)| (s, p)).collect(),
                push,
                push_bytes,
                layout,
            };
            let again = build_graphics_monolithic(&sh, &job, true).unwrap();
            let again = again.expect("what was warmed is found without a compile");
            // SAFETY: made just now; nothing uses it.
            unsafe { sh.device.destroy_pipeline(again.pipeline, None) };
        }
        let tg = targets(dev);
        let got = draw(dev, &made, &tg);
        assert_eq!(got[0], [u32::from_le_bytes([10, 200, 30, 255]); 16]);
        k.vvl_check().unwrap();
        drop_targets(dev, tg);
        drop(sh);
        pool.destroy(dev);
        w.end(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_graphics_libraries_link_and_draw() {
        // A vertex + pixel pair, each with its own push part (VS at 0, PS at 16),
        // linked from GPL libraries, draws a full-target triangle into an RGBA8
        // and an R32_UINT target (blend asked for on the integer one: forced off).
        // The optimised pipeline replaces the fast-linked one and draws the same
        // pixels. One key, one pipeline: asking again gives the same one.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let w = world(dev, "gfx");
        let pool = CompilePool::new(dev, w.layouts.clone(), w.cache.clone(), 2).unwrap();
        let programs = || {
            vec![
                (Stage::Vertex, spirv(TRI_VERT, 0), root(2, vec![], 0)),
                (Stage::Pixel, spirv(TRI_FRAG, 0), root(4, vec![], 16)),
            ]
        };
        let t = pool.graphics(&key(true), programs());
        let fast = pool.wait(t).unwrap();
        assert_eq!(fast.bind_point, vk::PipelineBindPoint::GRAPHICS);
        assert_eq!(fast.push_bytes, 32);
        assert_eq!(fast.push[Stage::Pixel as usize].base, 16);
        let tg = targets(dev);
        let want_rgba = u32::from_le_bytes([10, 200, 30, 255]);
        let got = draw(dev, &fast, &tg);
        k.vvl_check().unwrap();
        assert_eq!(got[0], [want_rgba; 16], "RGBA8 target");
        assert_eq!(
            got[1], [0xDEAD_BEEF; 16],
            "R32_UINT target, blend forced off"
        );

        // The optimised pipeline arrives (2-4 background threads) and draws the same.
        let start = std::time::Instant::now();
        let best = loop {
            let p = pool.get(t).unwrap().unwrap();
            if p.optimised {
                break p;
            }
            assert!(
                start.elapsed().as_secs() < 60,
                "no optimised pipeline in 60 s"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        assert_eq!(
            draw(dev, &best, &tg),
            got,
            "the optimised pipeline draws the same"
        );
        // The same key again: the same pipeline (keyed by the whole GraphicsKey).
        let again = pool.wait(pool.graphics(&key(true), programs())).unwrap();
        assert_eq!(again.pipeline, best.pipeline);
        // Another key (blend off on the integer target): another pipeline, same pixels.
        let other = pool.wait(pool.graphics(&key(false), programs())).unwrap();
        assert_ne!(other.pipeline, best.pipeline);
        assert_eq!(draw(dev, &other, &tg), got);
        k.vvl_check().unwrap();

        pool.destroy(dev);
        drop_targets(dev, tg);
        assert!(Cache::open(&w.dir).unwrap().pipeline_blob().is_some());
        w.end(dev);
        k.vvl_check().unwrap();
    }

    /// The triangle's programs (VS part at 0, PS part at 16) and their push
    /// plan: (programs, push, push bytes).
    fn tri_programs() -> (Vec<(Stage, Arc<Spirv>, RootLayout)>, [StagePush; 6], u32) {
        let programs = vec![
            (Stage::Vertex, spirv(TRI_VERT, 0), root(2, vec![], 0)),
            (Stage::Pixel, spirv(TRI_FRAG, 0), root(4, vec![], 16)),
        ];
        let roots: Vec<_> = programs.iter().map(|(s, _, r)| (*s, r)).collect();
        let (push, total) = Layouts::plan(&roots).unwrap();
        (programs, push, total)
    }

    /// A one-target key of the triangle: `color` (blend off), `depth` (its
    /// test off either way).
    fn key_into(color: vk::Format, depth: vk::Format) -> GraphicsKey {
        let mut k = key(false);
        k.color_formats = vec![color];
        k.blend.truncate(1);
        k.blend[0].enable = false;
        k.depth_format = depth;
        k
    }

    #[test]
    fn vk_cpu_gpl_shader_library_keys_are_format_free() {
        // Full precompile (12-13): two keys that differ only in their formats
        // (colour count and formats, depth, stencil) give the same
        // pre-rasterization and fragment library keys, so one pair made by a
        // warm serves every format set it is drawn into. The state the
        // libraries hold still keys them apart.
        let (programs, push, _) = tri_programs();
        let spirv: Vec<(Stage, Arc<Spirv>)> =
            programs.iter().map(|(s, p, _)| (*s, p.clone())).collect();
        let layout = vk::PipelineLayout::null();
        let a = key(true);
        let mut b = a.clone();
        b.color_formats = vec![vk::Format::R16G16B16A16_SFLOAT];
        b.blend.truncate(1);
        b.depth_format = vk::Format::D32_SFLOAT_S8_UINT;
        b.stencil_format = vk::Format::D32_SFLOAT_S8_UINT;
        let c = key_into(vk::Format::B10G11R11_UFLOAT_PACK32, vk::Format::D32_SFLOAT);
        assert_ne!(a, b);
        let ka = shader_lib_keys(&push, layout, &a, &spirv).unwrap();
        for other in [&b, &c] {
            let ko = shader_lib_keys(&push, layout, other, &spirv).unwrap();
            assert_eq!(ka.pre, ko.pre, "pre library keyed by formats");
            assert_eq!(ka.frag, ko.frag, "fragment library keyed by formats");
        }
        assert_eq!(ka.pre_programs.len(), 1);
        assert!(ka.pixel.is_some());
        // Raster state is the pre library's, depth-stencil and samples the
        // fragment library's.
        let mut r = a.clone();
        r.raster.cull = vk::CullModeFlags::BACK;
        let kr = shader_lib_keys(&push, layout, &r, &spirv).unwrap();
        assert_ne!(ka.pre, kr.pre);
        assert_eq!(ka.frag, kr.frag);
        let mut d = a.clone();
        d.depth_stencil.depth_test = true;
        d.samples = vk::SampleCountFlags::TYPE_4;
        let kd = shader_lib_keys(&push, layout, &d, &spirv).unwrap();
        assert_eq!(ka.pre, kd.pre);
        assert_ne!(ka.frag, kd.frag);
        // Vertex input is not theirs either (the vertex input library's).
        let mut v = a.clone();
        v.vertex_input = vec![VertexAttr {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: 0,
            per_instance: false,
            divisor: 1,
        }];
        let kv = shader_lib_keys(&push, layout, &v, &spirv).unwrap();
        assert_eq!((&ka.pre, &ka.frag), (&kv.pre, &kv.frag));
        // No pre-rasterization stage: refused.
        let ps_only = vec![spirv[1].clone()];
        assert!(shader_lib_keys(&push, layout, &a, &ps_only).is_err());
    }

    #[test]
    fn vk_cpu_w30_and_w33_are_on_unless_turned_off() {
        // 12-13: Wave 30's room-checked roots and Wave 33's one layout are
        // the defaults (`vk_env` exports both as 1 when unset, so the keys
        // are the explicit setting's).
        use crate::shader::layout::w30_mode;
        assert_eq!(w30_mode(None), 1);
        assert_eq!(w30_mode(Some("1")), 1);
        assert_eq!(w30_mode(Some(" 0 ")), 0);
        assert_eq!(w30_mode(Some("2")), 2);
        assert_eq!(w30_mode(Some("")), 1);
        assert!(one_layout_from(None));
        assert!(one_layout_from(Some("1")));
        assert!(one_layout_from(Some("")));
        assert!(!one_layout_from(Some("0")));
        assert!(!one_layout_from(Some(" 0")));
    }

    /// A 4x4 image of `format` for `usage`, its memory and a view of
    /// `aspect`.
    fn image_4x4(
        dev: &Device,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> (vk::Image, vk::DeviceMemory, vk::ImageView) {
        let d = &dev.device;
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: 4,
                height: 4,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(usage);
        // SAFETY: valid create infos; freed by the caller.
        unsafe {
            let image = d.create_image(&ci, None).unwrap();
            let req = d.get_image_memory_requirements(image);
            let ty = dev
                .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .unwrap();
            let memory = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty),
                    None,
                )
                .unwrap();
            d.bind_image_memory(image, memory, 0).unwrap();
            let view = d
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(aspect)
                                .level_count(1)
                                .layer_count(1),
                        ),
                    None,
                )
                .unwrap();
            (image, memory, view)
        }
    }

    /// Draws the triangle with `p` into one 4x4 `color` target (and a
    /// cleared `depth` one unless `UNDEFINED`), and returns the colour
    /// target's bytes (`bpp` per pixel).
    fn draw_one(
        dev: &Device,
        p: &Pipeline,
        color: vk::Format,
        bpp: u64,
        depth: vk::Format,
    ) -> Vec<u8> {
        let d = &dev.device;
        let c = image_4x4(
            dev,
            color,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            vk::ImageAspectFlags::COLOR,
        );
        let z = (depth != vk::Format::UNDEFINED).then(|| {
            image_4x4(
                dev,
                depth,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                vk::ImageAspectFlags::DEPTH,
            )
        });
        let back = dev
            .buffer(
                16 * bpp,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        let mut push = vec![0u8; p.push_bytes as usize];
        let vs = p.push[Stage::Vertex as usize];
        let ps = p.push[Stage::Pixel as usize];
        let vs_user = vs.base as usize + vs.root_views as usize * 8;
        let ps_user = ps.base as usize + ps.root_views as usize * 8;
        push[vs_user..vs_user + 4].copy_from_slice(&0.5f32.to_bits().to_le_bytes());
        for (i, w) in [10u32, 200, 30, 0xDEAD_BEEF].into_iter().enumerate() {
            push[ps_user + i * 4..ps_user + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        dev.once(|cb| {
            let barrier = |image: vk::Image, aspect: vk::ImageAspectFlags| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_READ)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(image)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(aspect)
                            .level_count(1)
                            .layer_count(1),
                    )
            };
            let mut to_general = vec![barrier(c.0, vk::ImageAspectFlags::COLOR)];
            if let Some(z) = &z {
                to_general.push(barrier(z.0, vk::ImageAspectFlags::DEPTH));
            }
            let colour = [vk::RenderingAttachmentInfo::default()
                .image_view(c.2)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue::default())];
            let depth_at = z.as_ref().map(|z| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(z.2)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue {
                        depth_stencil: vk::ClearDepthStencilValue {
                            depth: 1.0,
                            stencil: 0,
                        },
                    })
            });
            let area = vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: vk::Extent2D {
                    width: 4,
                    height: 4,
                },
            };
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: 4.0,
                height: 4.0,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let mut rendering = vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
                .color_attachments(&colour);
            if let Some(a) = &depth_at {
                rendering = rendering.depth_attachment(a);
            }
            let to_copy = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            let r = [vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: 4,
                    height: 4,
                    depth: 1,
                })];
            // SAFETY: recording; every object lives until `once` waits.
            unsafe {
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_general),
                );
                d.cmd_begin_rendering(cb, &rendering);
                d.cmd_bind_pipeline(cb, p.bind_point, p.pipeline);
                d.cmd_set_viewport_with_count(cb, &[viewport]);
                d.cmd_set_scissor_with_count(cb, &[area]);
                d.cmd_set_primitive_topology(cb, vk::PrimitiveTopology::TRIANGLE_LIST);
                d.cmd_set_blend_constants(cb, &[0.0; 4]);
                d.cmd_set_stencil_reference(cb, vk::StencilFaceFlags::FRONT_AND_BACK, 0);
                d.cmd_set_depth_bounds(cb, 0.0, 1.0);
                d.cmd_set_primitive_restart_enable(cb, false);
                d.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::ALL, 0, &push);
                d.cmd_draw(cb, 3, 1, 0, 0);
                d.cmd_end_rendering(cb);
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&to_copy),
                );
                d.cmd_copy_image_to_buffer(cb, c.0, vk::ImageLayout::GENERAL, back.buffer, &r);
            }
            dev.host_read_barrier(cb);
        })
        .unwrap();
        let bytes: Vec<u8> = back
            .words()
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .take(16 * bpp as usize)
            .collect();
        dev.free(&back);
        // SAFETY: idle (`once` waited); ours.
        unsafe {
            for (image, memory, view) in std::iter::once(c).chain(z) {
                d.destroy_image_view(view, None);
                d.destroy_image(image, None);
                d.free_memory(memory, None);
            }
        }
        bytes
    }

    /// An IEEE half as f32 (normal numbers and zero: what the test reads).
    fn half(h: u16) -> f32 {
        let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exp = i32::from((h >> 10) & 0x1f);
        let mant = f32::from(h & 0x3ff);
        if exp == 0 {
            return sign * mant * 2f32.powi(-24);
        }
        sign * (1.0 + mant / 1024.0) * 2f32.powi(exp - 15)
    }

    /// Times `n` links of `libs` (each destroyed) and returns the median ms.
    fn median_link_ms(
        sh: &Shared,
        libs: &[vk::Pipeline],
        layout: vk::PipelineLayout,
        lto: bool,
        n: usize,
    ) -> f64 {
        let mut ms: Vec<f64> = (0..n)
            .map(|_| {
                let t = Instant::now();
                let (p, _) = link(sh, libs, layout, lto, How::default()).unwrap();
                let took = t.elapsed().as_secs_f64() * 1e3;
                // SAFETY: never bound.
                unsafe { sh.device.destroy_pipeline(p, None) };
                took
            })
            .collect();
        ms.sort_by(f64::total_cmp);
        ms[ms.len() / 2]
    }

    #[test]
    fn vk_gpu_gpl_libraries_are_format_free_and_hit_the_cache() {
        // Full precompile (12-13, audit §5): one format-free pre/frag library
        // pair links with two output libraries of different formats and both
        // draw the right pixels; the pair made into one VkPipelineCache comes
        // back from a cache made of its saved blob with
        // FAIL_ON_PIPELINE_COMPILE_REQUIRED (a hit, no compile). NVIDIA's own
        // behaviour beyond that is printed, not asserted.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let d = &dev.device;
        // 1. The card's GPL properties and driver.
        let mut gpl = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut gpl);
        // SAFETY: a plain query; `gpl` outlives it.
        unsafe {
            dev.instance
                .get_physical_device_properties2(dev.pdev, &mut p2)
        };
        let (driver, name) = (
            p2.properties.driver_version,
            p2.properties
                .device_name_as_c_str()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
        );
        eprintln!(
            "gpl facts: {name} driver {driver:#x}: fast linking {}, independent interpolation decoration {}",
            gpl.graphics_pipeline_library_fast_linking == vk::TRUE,
            gpl.graphics_pipeline_library_independent_interpolation_decoration == vk::TRUE
        );
        let w = world(dev, "gpl-ff");
        let pool0 = CompilePool::new(dev, w.layouts.clone(), w.cache.clone(), 1).unwrap();
        if !pool0.shared.gpl {
            eprintln!("gpl facts: no graphics pipeline libraries on this card: skipped");
            pool0.destroy(dev);
            w.end(dev);
            return;
        }
        let (programs, push, total) = tri_programs();
        let spirv: Vec<(Stage, Arc<Spirv>)> =
            programs.iter().map(|(s, p, _)| (*s, p.clone())).collect();
        let layout = w.layouts.for_push_bytes(d, total).unwrap();
        let rgba8 = vk::Format::R8G8B8A8_UNORM;
        let rgba16f = vk::Format::R16G16B16A16_SFLOAT;
        let d32 = vk::Format::D32_SFLOAT;
        let key_a = key_into(rgba8, vk::Format::UNDEFINED);
        let key_b = key_into(rgba16f, d32);
        let libs_of = |key: &GraphicsKey| shader_lib_keys(&push, layout, key, &spirv).unwrap();
        let ka = libs_of(&key_a);
        let kb = libs_of(&key_b);
        assert_eq!((&ka.pre, &ka.frag), (&kb.pre, &kb.frag));
        let formats_a = Formats {
            colors: vec![rgba8],
            depth: vk::Format::UNDEFINED,
            stencil: vk::Format::UNDEFINED,
        };
        let formats_b = Formats {
            colors: vec![rgba16f],
            depth: d32,
            stencil: vk::Format::UNDEFINED,
        };
        let out_key = |sh: &Shared, key: &GraphicsKey, formats: &Formats| OutLib {
            formats: formats.clone(),
            samples: key.samples,
            sample_mask: key.sample_mask,
            alpha_to_coverage: key.alpha_to_coverage,
            blend: effective_blend(sh, key),
            strides: false,
        };
        let vertex_key = VertexLib {
            attrs: Vec::new(),
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
        };
        let say = |what: &str, fb: &Feedback, ms: f64| {
            eprintln!(
                "gpl facts: {what}: {ms:.2} ms (driver {:.2} ms), feedback valid {}, cache hit {}",
                fb.ns as f64 / 1e6,
                fb.valid,
                fb.hit
            );
        };
        let destroy = |sh: &Shared, libs: &[vk::Pipeline]| {
            for &l in libs {
                if l != vk::Pipeline::null() {
                    // SAFETY: idle (every draw waited); made here.
                    unsafe { sh.device.destroy_pipeline(l, None) };
                }
            }
        };

        // 2. An empty cache C0: the format-free pre and frag libraries.
        let sh0 = &*pool0.shared;
        let t = Instant::now();
        let (pre, fb) = pre_lib(sh0, &ka.pre, &ka.pre_programs, How::default()).unwrap();
        say(
            "C0 pre lib (format-free)",
            &fb,
            t.elapsed().as_secs_f64() * 1e3,
        );
        let t = Instant::now();
        let (frag, fb) = frag_lib(sh0, &ka.frag, ka.pixel, How::default()).unwrap();
        say(
            "C0 frag lib (format-free)",
            &fb,
            t.elapsed().as_secs_f64() * 1e3,
        );
        let (vertex, _) = vertex_lib(sh0, &vertex_key, How::default()).unwrap();
        let (out_a, _) = out_lib(sh0, &out_key(sh0, &key_a, &formats_a), How::default()).unwrap();
        let (out_b, _) = out_lib(sh0, &out_key(sh0, &key_b, &formats_b), How::default()).unwrap();

        // 3. Two output libraries, one pre/frag pair: both draw right.
        let as_pipeline = |pipeline: vk::Pipeline| Pipeline {
            pipeline,
            layout,
            bind_point: vk::PipelineBindPoint::GRAPHICS,
            optimised: false,
            push,
            push_bytes: round_push(total),
            robust: false,
            strip_cut: false,
            uav_writes: false,
            has_dynamic_stride: false,
            uses_ray_query: false,
        };
        let libs_a = [vertex, pre, frag, out_a];
        let libs_b = [vertex, pre, frag, out_b];
        let fast_a = median_link_ms(sh0, &libs_a, layout, false, 100);
        let fast_b = median_link_ms(sh0, &libs_b, layout, false, 100);
        eprintln!(
            "gpl facts: fast link p50 of 100: {fast_a:.3} ms (RGBA8), {fast_b:.3} ms (RGBA16F + D32)"
        );
        let (link_a, _) = link(sh0, &libs_a, layout, false, How::default()).unwrap();
        let (link_b, _) = link(sh0, &libs_b, layout, false, How::default()).unwrap();
        let got_a = draw_one(dev, &as_pipeline(link_a), rgba8, 4, vk::Format::UNDEFINED);
        let got_b = draw_one(dev, &as_pipeline(link_b), rgba16f, 8, d32);
        k.vvl_check().unwrap();
        for px in got_a.chunks_exact(4) {
            assert_eq!(px, &[10u8, 200, 30, 255][..], "RGBA8 target");
        }
        let want = [10.0 / 255.0, 200.0 / 255.0, 30.0 / 255.0, 1.0];
        for px in got_b.chunks_exact(8) {
            for (c, &w) in px.chunks_exact(2).zip(&want) {
                let v = half(u16::from_le_bytes([c[0], c[1]]));
                assert!((v - w).abs() < 2e-3, "RGBA16F target: {v} for {w}");
            }
        }
        destroy(sh0, &[link_a, link_b, vertex, pre, frag, out_a, out_b]);
        // C0 -> blob (saved by the pool's teardown too).
        let blob = pool0.save_blob().unwrap();
        eprintln!("gpl facts: C0 blob {blob} bytes");
        assert!(blob > 0);
        pool0.destroy(dev);

        // 4. C1 from C0's blob: the pair is a deterministic hit.
        let pool1 = CompilePool::new(dev, w.layouts.clone(), w.cache.clone(), 1).unwrap();
        let sh1 = &*pool1.shared;
        if !sh1.cache_control {
            eprintln!("gpl facts: no pipelineCreationCacheControl: the hit checks are skipped");
            pool1.destroy(dev);
            w.end(dev);
            k.vvl_check().unwrap();
            return;
        }
        let fail = How {
            flags: vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
            formats: None,
        };
        let t = Instant::now();
        let (pre1, fb) = pre_lib(sh1, &ka.pre, &ka.pre_programs, fail).unwrap();
        say("C1 pre lib, FAIL_ON", &fb, t.elapsed().as_secs_f64() * 1e3);
        assert_ne!(
            pre1,
            vk::Pipeline::null(),
            "the format-free pre library is in C1"
        );
        let t = Instant::now();
        let (frag1, fb) = frag_lib(sh1, &ka.frag, ka.pixel, fail).unwrap();
        say("C1 frag lib, FAIL_ON", &fb, t.elapsed().as_secs_f64() * 1e3);
        assert_ne!(
            frag1,
            vk::Pipeline::null(),
            "the format-free frag library is in C1"
        );

        // 5. Facts, printed. (i) Old-style libraries (explicit formats) from
        // C1: does the driver's cache ignore their formats?
        for (what, formats) in [("RGBA8", &formats_a), ("RGBA16F + D32", &formats_b)] {
            let old = How {
                formats: Some(formats),
                ..fail
            };
            let (p, fb) = pre_lib(sh1, &ka.pre, &ka.pre_programs, old).unwrap();
            eprintln!(
                "gpl facts: (i) C1 pre lib with old-style {what} formats: {} (feedback hit {})",
                if p == vk::Pipeline::null() {
                    "miss (compile required)"
                } else {
                    "hit"
                },
                fb.hit
            );
            destroy(sh1, &[p]);
            let (p, fb) = frag_lib(sh1, &ka.frag, ka.pixel, old).unwrap();
            eprintln!(
                "gpl facts: (i) C1 frag lib with old-style {what} formats: {} (feedback hit {})",
                if p == vk::Pipeline::null() {
                    "miss (compile required)"
                } else {
                    "hit"
                },
                fb.hit
            );
            destroy(sh1, &[p]);
        }
        // (ii)/(iii) An LTO link (timed against the fast link), then is a
        // monolithic create of the same pipeline a hit in a cache made of the
        // re-saved blob?
        let (vertex1, _) = vertex_lib(sh1, &vertex_key, How::default()).unwrap();
        let (out_a1, _) = out_lib(sh1, &out_key(sh1, &key_a, &formats_a), How::default()).unwrap();
        let libs_a1 = [vertex1, pre1, frag1, out_a1];
        let t = Instant::now();
        let (lto, fb) = link(sh1, &libs_a1, layout, true, How::default()).unwrap();
        let lto_ms = t.elapsed().as_secs_f64() * 1e3;
        say("(iii) LTO link", &fb, lto_ms);
        let fast1 = median_link_ms(sh1, &libs_a1, layout, false, 20);
        eprintln!("gpl facts: (iii) link: fast p50 {fast1:.3} ms, LTO {lto_ms:.1} ms");
        destroy(sh1, &[lto, vertex1, pre1, frag1, out_a1]);
        pool1.save_blob().unwrap();
        pool1.destroy(dev);
        let pool2 = CompilePool::new(dev, w.layouts.clone(), w.cache.clone(), 1).unwrap();
        let job = GfxJob {
            ticket: 0,
            key: key_a.clone(),
            programs: spirv.clone(),
            push,
            push_bytes: round_push(total),
            layout,
        };
        let sh2 = &*pool2.shared;
        let t = Instant::now();
        let mono = build_graphics_monolithic(sh2, &job, true).unwrap();
        eprintln!(
            "gpl facts: (ii) monolithic FAIL_ON after an LTO link (re-saved blob): {} ({:.2} ms)",
            if mono.is_some() {
                "hit"
            } else {
                "miss (compile required)"
            },
            t.elapsed().as_secs_f64() * 1e3
        );
        if let Some(p) = mono {
            destroy(sh2, &[p.pipeline]);
        }
        pool2.destroy(dev);
        w.end(dev);
        k.vvl_check().unwrap();
    }

    /// The crate's sources as (name, text): read from `src/` when the tree
    /// is there (a native build), else the embedded files that make pipelines
    /// (a test exe built elsewhere).
    fn crate_sources() -> Vec<(String, String)> {
        fn walk(dir: &std::path::Path, out: &mut Vec<(String, String)>) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for e in entries.flatten() {
                let path = e.path();
                if path.is_dir() {
                    walk(&path, out);
                } else if path.extension().is_some_and(|x| x == "rs") {
                    if let Ok(text) = std::fs::read_to_string(&path) {
                        out.push((path.display().to_string(), text));
                    }
                }
            }
        }
        let mut found = Vec::new();
        walk(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
            &mut found,
        );
        if found.is_empty() {
            let embedded = [
                ("desc/heap.rs", include_str!("../desc/heap.rs")),
                ("list/indirect.rs", include_str!("../list/indirect.rs")),
                ("list/mod.rs", include_str!("../list/mod.rs")),
                ("shader/pipeline.rs", include_str!("pipeline.rs")),
                ("testkit.rs", include_str!("../testkit.rs")),
                ("tex.rs", include_str!("../tex.rs")),
                ("tex/gpu_detile.rs", include_str!("../tex/gpu_detile.rs")),
            ];
            found = embedded
                .into_iter()
                .map(|(n, t)| (n.to_owned(), t.to_owned()))
                .collect();
        }
        found
    }

    #[test]
    fn vk_cpu_robustness_is_chained_only_with_pipeline_robustness() {
        // AMD (12-16): without VK_EXT_pipeline_robustness no
        // `VkPipelineRobustnessCreateInfoEXT` is in any pNext chain.
        let mut rob = robustness(true);
        let stage =
            vk::PipelineShaderStageCreateInfo::default().with_robustness_if(false, &mut rob);
        assert!(stage.p_next.is_null());
        let mut rob = robustness(true);
        let want = (&raw const rob).cast::<std::ffi::c_void>();
        let stage = vk::PipelineShaderStageCreateInfo::default().with_robustness_if(true, &mut rob);
        assert_eq!(stage.p_next, want);
        let mut rob = robustness(false);
        let ci = vk::GraphicsPipelineCreateInfo::default().with_robustness_if(false, &mut rob);
        assert!(ci.p_next.is_null());
        let mut rob = robustness(false);
        let want = (&raw const rob).cast::<std::ffi::c_void>();
        let ci = vk::GraphicsPipelineCreateInfo::default().with_robustness_if(true, &mut rob);
        assert_eq!(ci.p_next, want);
        let mut rob = robustness(false);
        assert!(robustness_p_next_if(false, &mut rob).is_null());
        let want = (&raw const rob).cast::<std::ffi::c_void>();
        assert_eq!(robustness_p_next_if(true, &mut rob), want);
        // Until a device says otherwise, the NVIDIA case (chained).
        let mut rob = robustness(false);
        let mut chained = vk::PipelineShaderStageCreateInfo::default();
        chained.p_next = robustness_p_next(&mut rob);
        assert_eq!(chained.p_next.is_null(), !pipeline_robustness());
    }

    #[test]
    fn vk_cpu_robustness_is_set_per_stage() {
        // D3, main 12-02: core robustBufferAccess is on (robustBufferAccess2
        // needs it), so every pipeline must say what each stage is: robust
        // storage buffers only for a stage that reads a bounded root view,
        // everything else DISABLED.
        use vk::{
            PipelineRobustnessBufferBehaviorEXT as B, PipelineRobustnessImageBehaviorEXT as I,
        };
        let r = robustness(true);
        assert_eq!(r.storage_buffers, B::ROBUST_BUFFER_ACCESS_2);
        assert_eq!(r.uniform_buffers, B::DISABLED);
        assert_eq!(r.vertex_inputs, B::DISABLED);
        assert_eq!(r.images, I::DISABLED);
        let r = robustness(false);
        assert_eq!(r.storage_buffers, B::DISABLED);
        assert_eq!(r.uniform_buffers, B::DISABLED);
        assert_eq!(r.vertex_inputs, B::DISABLED);
        assert_eq!(r.images, I::DISABLED);

        // A stage is robust when its program reads a bounded view; the
        // pipeline is when any stage is.
        let mut push = [StagePush::default(); 6];
        assert!(!any_robust(&push));
        push[Stage::Pixel as usize].bounded = 0b10;
        assert!(any_robust(&push));
        assert!(stage_robust(&push, Stage::Pixel));
        assert!(!stage_robust(&push, Stage::Vertex));

        // Every file that makes pipelines goes through the helper.
        let mut makers = 0;
        for (name, text) in crate_sources() {
            let code: String = text
                .lines()
                .filter(|l| !l.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n");
            if code.contains("create_compute_pipelines(")
                || code.contains("create_graphics_pipelines(")
            {
                makers += 1;
                assert!(
                    code.contains("robustness("),
                    "{name} makes pipelines without shader::pipeline::robustness"
                );
                // ... and chains it only where the device has it (`WithRobustness`,
                // `robustness_p_next`), never by its bare address.
                assert!(
                    !code.contains(concat!("raw mut ", "rob")),
                    "{name} chains a robustness structure past the gate"
                );
            }
        }
        assert!(makers >= 6, "only {makers} pipeline-making files found");
    }
}
