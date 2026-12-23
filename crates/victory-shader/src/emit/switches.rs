//! The translator's switches read at run time, and the key they add to the shader cache
//! ([`translation_settings`]).

use super::*;

/// The loop limit without an override: `0` (uncapped; loops run until their
/// own exit condition, matching console execution).
pub const DEFAULT_LOOP_LIMIT: u32 = lower::LOOP_LIMIT;

#[cfg(test)]
thread_local! {
    /// Per-test override for [`loop_limit`] so unit tests can exercise a finite
    /// loop cap without changing global process state.
    pub(crate) static TEST_LOOP_LIMIT: std::cell::Cell<Option<u32>> =
        const { std::cell::Cell::new(None) };
}

/// Optional iteration cap after which a translated loop is left, per lane and
/// per entry into the loop: [`DEFAULT_LOOP_LIMIT`] (`0`, uncapped).
///
/// Setting `VICTORY_SHADER_LOOP_LIMIT` (decimal or `0x` hex, `>= 1`) caps
/// loops at that exact count as a diagnostic/TDR aid; unset or `0` emits no
/// loop counter at all. The value is part of the translation, so the shader
/// cache keys on it (`translation_settings`).
pub fn loop_limit() -> u32 {
    #[cfg(test)]
    if let Some(n) = TEST_LOOP_LIMIT.with(|l| l.get()) {
        return n;
    }
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        parse_loop_limit(std::env::var("VICTORY_SHADER_LOOP_LIMIT").ok().as_deref())
    })
}

/// Which of a translated program's group barriers wait for the whole
/// group (`GroupMemoryBarrierWithGroupSync`); the others keep their memory
/// fence and lose the wait. A wait that some thread of the group never
/// reaches is undefined on the host, and NVIDIA's wait is for every
/// thread: the group stands until Windows resets the card. (The console's
/// barrier is the wave's, whatever lanes are live, and a wave that ended
/// is not waited for.) `VICTORY_GROUP_SYNC`:
/// - unset or `2`: every barrier waits, as before.
/// - `1`: the title's `s_barrier` waits only in a block every lane runs,
///   in a program no lane can be cut out of at the iteration limit.
/// - `0`: no barrier waits, neither the title's nor the ones the
///   translation adds (wave64 programs in two host waves exchange through
///   them, so such programs compute wrong values). For one run that tells
///   whether a barrier is what stops the card: with it no run can stand in
///   a barrier.
///
/// Part of the translation: the shader cache keys on it (`victory-gpu`'s
/// does).
pub fn group_sync() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("VICTORY_GROUP_SYNC")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("0") => 0,
            Some("1") => 1,
            _ => 2,
        }
    })
}

/// The names of the `VICTORY_*` switches [`translation_settings`] keys on
/// (for `victory warm`'s stamp, which compares a run's environment with the
/// warm's without a backend; the host's wave size and view limits, set by
/// the backend, are not among them).
pub fn translation_switches() -> &'static [&'static str] {
    TRANSLATION_SWITCHES
}

/// The `VICTORY_*` switches, read while translating, that change what is
/// emitted (beyond the loop limit and [`group_sync`], whose values
/// [`translation_settings`] lists itself).
pub(super) const TRANSLATION_SWITCHES: &[&str] = &[
    "VICTORY_F16_NEAREST",
    "VICTORY_WAVE_OWN_BITS",
    "VICTORY_WAVE_LOCAL",
    "VICTORY_WAVE_WIDE",
    "VICTORY_WAVE_DEEP_SKIPS",
    "VICTORY_WAVE_SELECTIVE_SKIPS",
    "VICTORY_WAVE_PAIRS",
    // Wave 10C (`lower/exchange.rs`, `bitcode/barriers.rs`): on unless `=0`.
    "VICTORY_WAVE_EXCHANGE_OPT",
    "VICTORY_SHADER_OPT",
    "VICTORY_MESH_OUTPUT_STRICT",
    "VICTORY_STRICT_JOINS",
    // Also keyed by value through `shader_opt()` in the settings below.
    "VICTORY_SHADER_OPT",
    "VICTORY_DXCOMPILER",
    "VICTORY_WATERFALL_VALUES",
    "VICTORY_MUL_LEGACY",
    // From the fork's a803c87 merge (other forks' branches).
    "VICTORY_FIRST_HALF",
    "VICTORY_FIRSTLANE_OWN",
    // Wide UAV stores as dword stores (`lower/split.rs`).
    "VICTORY_SPLIT_WIDE_STORES",
    "VICTORY_INDIRECT_SPLIT",
    // Quad reads in pixel shaders (`quad_helpers.rs`).
    "VICTORY_QUAD_HELPERS",
    // quadlod29's two changes, each with its own switch.
    "VICTORY_DPP8_QUAD",
    "VICTORY_CUBE_LOD_FIX",
    // The translator-review items (`review.rs`).
    "VICTORY_GUARD_FAULTS",
    "VICTORY_PRUNE_ROOTS",
    "VICTORY_WIDE_SCALAR_LOADS",
    "VICTORY_MESH_COUNTS",
    // Upstream #3325, #3333, #3349, #3351, #3364 (`lower/dpp_rev.rs`, on unless `=0`).
    "VICTORY_DPP_REV_SRC1",
    "VICTORY_HALF_STRADDLE",
    "VICTORY_SMEM_ALIGN",
    "VICTORY_CODE_RECORDS",
    "VICTORY_OPSEL_VOP3",
    // Upstream #3398 (`intersect.rs`): every ray-node test misses.
    "VICTORY_BVH_MISS",
    // Renderer port 5: tables' constant buffers read as raw bytes (`lower/raw_cbv.rs`).
    "VICTORY_PORT_CBV",
    // Structural review item 2b-1 (`lower/slot_view.rs`): heap-picked views by host index.
    "VICTORY_SLOT_VIEW",
    // Diagnostic: the table read kept, its value unused (`lower/slot_view.rs`).
    "VICTORY_SLOT_VIEW_KEEP",
    "VICTORY_SLOT_VIEW_VERIFY",
    "VICTORY_SLOT_VIEW_NONUNIFORM",
    // Clean-slate review C2 (`lower/record_index.rs`): heap-picked views by their record's index.
    "VICTORY_RECORD_INDEX",
    // R2 option (d) D1 (`lower/record_views.rs`): views by their record, through the record map.
    "VICTORY_RECORD_VIEWS",
    // Review3 step 4 (`lower/record_views.rs`, `lower/raw_cbv.rs`): slices A, K and P's shaders.
    "VICTORY_RECORD_ROOTS",
    "VICTORY_RECORD_ROOTS_ONLY",
    "VICTORY_RECORD_VIEWS_VERIFY",
    "VICTORY_RECORD_BUFFERS",
    "VICTORY_RECORD_BUFFERS_VERIFY",
    "VICTORY_RECORD_BUFFERS_VERIFY_WRITES",
    // Guard selects a later guard makes needless (`bitcode/guards.rs`).
    "VICTORY_GUARD_TRIM",
    // Upstream #1477 and #1337 (`sampler.rs`), off unless `=1`.
    "VICTORY_SAMPLER_CMP_SLOTS",
    "VICTORY_ANISO_POINT_MIP",
    // Vice-Tay 3c83a339 (`lower/dpp_rev.rs`), off unless `=1`.
    "VICTORY_SMINMAX_SCC",
    // Implicit sample levels in compute from thread quads (`lower/memory_ops.rs`), off unless `=1`.
    "VICTORY_COMPUTE_QUAD_LOD",
    // The water light's tile lists, a slot a lane (`water_tile_slots.rs`; on unless `=0`).
    // It was read without being in the key (found 11-30).
    "VICTORY_WATER_TILE_SLOTS",
    // Shorter float forms (`lower/settings.rs` `host_float`).
    "VICTORY_HOST_FLOAT",
    // fxceless 58de9bf4 (#927, upstream #3124; `halves.rs`).
    "VICTORY_HALVES_AS_BITS",
    // T3.1 (`lower/bindless.rs`): views through the vk host's view table; its check mode.
    "VICTORY_VK_BINDLESS_VIEWS",
    "VICTORY_VK_BINDLESS_VERIFY",
    // T3.4 (all off unless `=1`): P1 waterfall loops half-local (`lower/waterfall.rs`), P2
    // native f16 and P3 clamped bounded root views on the direct SPIR-V path
    // (`emit_spirv/options.rs`). The overrides file (P4) is keyed by its content hash below.
    "VICTORY_WAVE_WATERFALL_LOCAL",
    "VICTORY_SHADER_F16_NATIVE",
    "VICTORY_VK_ROBUST_NARROW",
    // Wave 19C (`w19c`): default on; `=0` translates as before.
    "VICTORY_SHADER_W19C_OPT",
    // Wave 25A (`rayquery/emit_query.rs`): committed ray-query getters only on a hit; on
    // unless `=0` (also keyed by `rq-miss-guard=1` below when lifting).
    "VICTORY_SHADER_RQ_MISS_GUARD",
    // Wave H19 (all on unless `=0`/`off`): empty join edges left out before structurizing
    // (`emit_spirv/options.rs` `skip_edges`, also ` skip-edges=1` in `options_key`); root CBV
    // rows `Aligned 16` and heap CBV rows as one `uvec4` (`victory_vk::desc::cbv_vec4`, read by
    // the host into `SpirvLayout`, keyed by `RootLayout::key_bytes`; named here so the warm
    // stamp sees them).
    "VICTORY_SHADER_SKIP_EDGES",
    "VICTORY_VK_ROOT_CBV_A16",
    "VICTORY_VK_HEAP_CBV_VEC4",
];

/// For a cube sample with gradients: whether its level is log2 of the
/// gradient's length in texels (else 1/ln 2 times that, as before
/// quadlod29), and whether it keeps `_cl`'s minimum (else none, as before).
/// Both unless `VICTORY_CUBE_LOD_FIX` says otherwise: `0` neither, `log2`
/// the level alone, `clamp` the minimum alone.
pub(crate) fn cube_lod_fix() -> (bool, bool) {
    static PARTS: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *PARTS.get_or_init(|| match std::env::var("VICTORY_CUBE_LOD_FIX").as_deref() {
        Ok("0") => (false, false),
        Ok("log2") => (true, false),
        Ok("clamp") => (false, true),
        _ => (true, true),
    })
}

/// What, besides the translator itself ([`crate::TRANSLATOR_FINGERPRINT`]),
/// decides what [`translate`] emits in this process, as text: the loop
/// limit, the group barrier mode, the host's widest wave and view-heap cap
/// (set by the GPU side once it knows the host), and the switches of
/// [`TRANSLATION_SWITCHES`] that are set. A cache of translations keys on
/// it with the fingerprint. Cheap enough to ask per translation: the two
/// host values can be set after the first one.
/// Whether `VICTORY_SLOT_VIEW=1`: views the code picks from the view heap are
/// read at the host index the host's table holds for their title slot
/// (`lower/slot_view.rs`). The host reads it too, to keep that table.
pub fn slot_view_on() -> bool {
    lower::slot_view::on()
}

/// Whether `VICTORY_RECORD_INDEX=1`: views the code picks from the view heap
/// are found by the host index their record carries (`lower/record_index.rs`).
/// The host reads it too, to write records' indices and keep their copy.
pub fn record_index_on() -> bool {
    lower::record_index::on()
}

/// Whether `VICTORY_VK_BINDLESS_VIEWS=1` (T3.1, `lower/bindless.rs`): views read through a
/// table or picked from the heap are found by their record through the vk host's view table
/// (or, with [`bindless_verify_on`], only checked against it). The host reads it too: it keeps
/// the view table, binds root SRV [`SLOT_RECORDS`] to the card copy of the heap's records, and
/// (unless verifying) skips the records [`vt_record`] names in its heap sync.
pub fn bindless_views_on() -> bool {
    lower::bindless::views()
}

/// Whether `VICTORY_VK_BINDLESS_VERIFY=1` (with [`bindless_views_on`]): shaders read views at
/// their slots (the picture and the heap sync as without the switch) and count, in root UAV
/// [`SLOT_RECORD_VERIFY`] from dword [`BINDLESS_VERIFY_AT`], what the view table would have
/// given ([`BindlessVerify`]).
pub fn bindless_verify_on() -> bool {
    lower::bindless::verify()
}

/// Whether `VICTORY_RECORD_ROOTS=1` (with `VICTORY_SLOT_VIEW=1`): review3 step 4's shaders
/// (`lower/record_views.rs`'s `roots`). The host reads it too: its root views, the
/// generation table, the per-draw parameters.
pub fn record_roots_on() -> bool {
    lower::record_views::roots()
}

/// Whether `VICTORY_RECORD_BUFFERS=1` (with `VICTORY_RECORD_ROOTS=1`; stage 2a,
/// cpath/stage2a-design.md): a table's buffers read untyped (slice P's) are read
/// by their record on the card, through windows of title memory picked by the
/// address the record holds, not through root SRVs the host binds per draw
/// (`lower/raw_cbv.rs`'s `record_buffer`). The host reads it too: it writes the
/// records' inline address, size and stride, and the windows.
pub fn record_buffers_on() -> bool {
    lower::raw_cbv::record_buffers()
}

/// `VICTORY_RECORD_BUFFERS_VERIFY=1` (with [`record_buffers_on`]): reads
/// through windows are compared with the views' own slots on the card
/// (`RECORD_BUFFERS_VERIFY_AT`); the host makes every slot.
pub fn record_buffers_verify_on() -> bool {
    lower::raw_cbv::record_buffers_verify()
}

/// [`translate`] with `VICTORY_RECORD_BUFFERS` left out of this program
/// alone (`VICTORY_RECORD_BUFFERS_SKIP`: the host keys its cache entry
/// apart): its table buffers are read as without the switch.
pub fn translate_without_record_buffers(container: &[u8]) -> Result<HostShader, ShaderError> {
    lower::raw_cbv::without_record_buffers(|| translate(container))
}

/// Whether `VICTORY_RECORD_VIEWS=1` (with `VICTORY_SLOT_VIEW=1`): views read through a table
/// or picked from the heap are found by their record's key in the record map
/// (`lower/record_views.rs`). The host reads it too, to keep the map.
pub fn record_views_on() -> bool {
    lower::record_views::on()
}

/// Whether `VICTORY_RECORD_VIEWS_VERIFY=1`: with [`record_views_on`], shaders use SLOT_VIEW's
/// index and count what the record map would have given (`SLOT_RECORD_VERIFY`).
pub fn record_views_verify() -> bool {
    lower::record_views::verify()
}

pub fn translation_settings() -> String {
    static SWITCHES: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let switches = SWITCHES.get_or_init(|| {
        TRANSLATION_SWITCHES
            .iter()
            .filter_map(|name| {
                std::env::var_os(name).map(|v| format!(" {name}={}", v.to_string_lossy()))
            })
            .collect()
    });
    format!(
        "loop-limit={} group-sync={} host-wave={} host-nvidia={} view-limit={} shader-opt={} opt={}{switches}",
        loop_limit(),
        group_sync(),
        lower::host_max_wave(),
        u8::from(lower::host_nvidia()),
        shader::view_heap_limit(),
        shader_opt(),
        opt_key()
    ) + &match w19c::opt() {
        // Wave 19C: on by default, so unset keys apart from before too; `=0` adds
        // nothing here (only its `TRANSLATION_SWITCHES` entry).
        0 => String::new(),
        bits => format!(" w19c-opt={bits}"),
    } + &match shader::memory_view_limit() {
        // vk's memory path (vk-lead 12-03): only when set, so the D3D12
        // host's keys are unchanged.
        0 => String::new(),
        m => format!(" memory-limit={m}"),
    } + &match early_depth_rule() {
        // vk Bug 2: on by default, so unset keys apart from before; `VICTORY_EARLY_DEPTH=0`
        // adds nothing (the translation as before, byte for byte, whatever the guards).
        0 => String::new(),
        rule => format!(" early-depth={rule}"),
    } + match (hw_rt(), hw_rt_lift()) {
        // Hardware ray tracing: only when on, so every other key is unchanged.
        (false, _) => "",
        // Wave 25A: the guarded lifting keys apart from the unguarded one (on by
        // default, so a warm cache's `hw-rt=1` programs are not served).
        (true, true) if rq_miss_guard() => " hw-rt=1 rq-miss-guard=1",
        (true, true) => " hw-rt=1",
        (true, false) => " hw-rt=1 hw-rt-lift=0",
    } + if hw_rt() && hw_rt_lift() && hw_rt_min_t() {
        // `VICTORY_HWRT_MIN_T=1`: only when on and lifting, so every other key is
        // unchanged (unset and `=0` alike).
        " hw-rt-min-t=1"
    } else {
        ""
    } + &overrides::settings_key()
        // On by default, so unset keys apart from before; `=0` adds nothing.
        + lower::class_slice::settings_key()
        + bitcode::legacy::settings_key()
        + lower::turns::settings_key()
        // Wave 13B: only when on (unset and `=0` keep every key), so not in
        // `TRANSLATION_SWITCHES`, which would key `=0` too.
        + lower::nan_scrub::settings_key()
        // AMD (12-16): only on a non-NVIDIA host, so NVIDIA's keys are unchanged.
        + if lower::host_khr_derivatives() {
            " derivs=khr"
        } else {
            ""
        }
}

/// The clean-up passes that run over a translated program before it is
/// written (`bitcode::opt`): a set of that module's pass bits. Every pass
/// is exact, so the switch is for telling a translator fault from a
/// clean-up fault, and for measuring what the clean-up is worth.
/// `VICTORY_SHADER_OPT`:
/// - unset: every pass.
/// - `0`: none (the module as the lowering made it).
/// - a number (decimal or `0x` hex): those passes; 1 dead code, 2 constants
///   and identities, 4 one instruction for one value, 8 what a branch taken
///   says about its condition, 16 one read for one place within a block,
///   32 a first-lane read of two host waves without the round that asks
///   which half has a lane (where every lane has one).
///
/// Part of the translation: the shader cache keys on it (`victory-gpu`'s
/// does).
pub fn shader_opt() -> u32 {
    static PASSES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PASSES.get_or_init(|| parse_shader_opt(std::env::var("VICTORY_SHADER_OPT").ok().as_deref()))
}

/// `VICTORY_SHADER_OPT`'s value; every pass when it is unset or
/// unreadable. Pure, for testing.
pub(super) fn parse_shader_opt(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    parsed.map_or(bitcode::opt::ALL, |n| n & bitcode::opt::ALL)
}

/// Wave 19C/21A (`VICTORY_SHADER_W19C_OPT`): clean-ups of the vk path, each a bit.
/// - unset: [`w19c::DEFAULT`] (`HOST | WATERFALL`; `HOST` applies only where the device honours
///   `SignedZeroInfNanPreserve 32`, verified spotless in runs 2091/2092 at 24.7 ms GPU queued);
/// - `0`: none (the translation as before, byte for byte);
/// - a number (decimal or `0x` hex): those bits, for A/B.
///
/// It is in [`TRANSLATION_SWITCHES`] and the direct emitter's `options_key`.
pub mod w19c {
    /// The vk backend tells the translator the card's vendor
    /// (`set_host_nvidia`, `victory-gpu/src/backend.rs`), as the D3D12 host
    /// always has: on NVIDIA, [`super::lower`]'s `host_float` default forms
    /// (bare FMax/FMin) then apply to vk too. Wave 21A gated this bit on
    /// device support for `SignedZeroInfNanPreserve 32` (and declares
    /// `DenormFlushToZero 32` where supported, `emit_spirv::options::module_float_controls`),
    /// fixing run 2084's black lighting (verified spotless in runs 2091 and 2092,
    /// cutting warm GPU queued time to 24.7 ms).
    pub const HOST: u32 = 1;
    /// `bitcode::opt`: a waterfall self-loop whose work does not change
    /// between its passes runs once ([`super::bitcode::opt`]).
    pub const WATERFALL: u32 = 2;
    /// Every bit.
    pub const ALL: u32 = HOST | WATERFALL;
    /// With the switch unset: both HOST (gated on SZINP 32) and WATERFALL.
    pub const DEFAULT: u32 = ALL;

    #[cfg(test)]
    thread_local! {
        /// Tests: these bits, whatever the switch says.
        pub(crate) static TEST: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    }

    /// The bits `VICTORY_SHADER_W19C_OPT` turns on.
    pub fn opt() -> u32 {
        #[cfg(test)]
        if let Some(bits) = TEST.get() {
            return bits;
        }
        static BITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *BITS.get_or_init(|| parse(std::env::var("VICTORY_SHADER_W19C_OPT").ok().as_deref()))
    }

    /// The switch's value; [`DEFAULT`] when it is unset or unreadable. Pure, for testing.
    pub(crate) fn parse(value: Option<&str>) -> u32 {
        value
            .map(str::trim)
            .and_then(|v| match v.strip_prefix("0x") {
                Some(hex) => u32::from_str_radix(hex, 16).ok(),
                None => v.parse().ok(),
            })
            .map_or(DEFAULT, |n| n & ALL)
    }
}

/// `VICTORY_SHADER_LOOP_LIMIT`'s value; `0` (uncapped) when it is unset,
/// unreadable or `0`. Pure, for testing.
pub(super) fn parse_loop_limit(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    match parsed {
        Some(n) if n > 0 => n,
        _ => lower::LOOP_LIMIT,
    }
}
