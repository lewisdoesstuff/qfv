//! What the host card can do, and the switches a lowering runs under: the process's host settings
//! (`set_host_max_wave`, `set_host_nvidia`, ...), the `VICTORY_*` switches read here, and the
//! thread's own modes (two console lanes per host thread, waves of their own, first halves).

use super::*;

/// The blocks where the last lowering on this thread wanted every lane and did not have it
/// (its "... where not every lane runs" refusals), which it forgets.
pub(in crate::emit) fn take_needs() -> Vec<usize> {
    NEEDS.take()
}

pub(super) fn need(block: usize) {
    NEEDS.with_borrow_mut(|n| {
        if !n.contains(&block) {
            n.push(block);
        }
    });
}

/// The mode of a group barrier the translation adds (host waves meeting):
/// a wait for the group with a shared-memory fence; the fence alone with
/// `VICTORY_GROUP_SYNC=0` ([`crate::emit::group_sync`]).
pub(super) fn meeting_mode() -> u32 {
    if crate::emit::group_sync() == 0 {
        8
    } else {
        1 | 8
    }
}

/// Whether the lanes of a group of one wave wait for each other around its LDS accesses
/// ([`super::regions::WaveLds`]): `VICTORY_WAVE_LDS_SYNC` unset or not `0`.
pub(super) fn wave_lds_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_WAVE_LDS_SYNC").map_or(true, |v| v.trim() != "0"))
}

/// The widest wave the host GPU runs (0: not known – no host-specific forms); see
/// [`set_host_max_wave`].
static HOST_MAX_WAVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The host GPU's `WaveLaneCountMax`: 32 lets console wave64 compute programs whose cross-lane
/// code stays inside 32-lane halves run in waves of 32 instead of being refused.
pub fn set_host_max_wave(lanes: u32) {
    HOST_MAX_WAVE.store(lanes, std::sync::atomic::Ordering::Relaxed);
}

/// The bits of `VICTORY_HOST_FLOAT` (a TRANSLATION_SWITCHES member): shorter
/// forms of the console's float operations. From foxhound 03ab73969's
/// VICTORY_HOST_FLOAT (an idea taken, not merged).
pub(crate) mod host_float {
    /// `v_max_f32` and the like: the host's FMax/FMin as they are, without the
    /// code that orders -0 below +0. DXIL lets either zero come out; NVIDIA
    /// cards order them as the console does (foxhound's card test; ours:
    /// `valu_tests::host_float::gpu_host_float_forms_give_the_spelled_out_bits`). Not exact by
    /// the spec: a driver may still rewrite an FMax.
    pub const MAX_MIN: u32 = 1;
    /// `v_mul_legacy_f32` and the like: one compare of `min(|a|, |b|)` with 0,
    /// not one of each factor; a value times itself plainly. Exact by DXIL's
    /// rules.
    pub const LEGACY: u32 = 2;
    /// `v_med3_f32` of a value between two ordered constants: a minimum of a
    /// maximum (rests on the host's zeros as `MAX_MIN` does).
    pub const MED3: u32 = 4;
    pub const ALL: u32 = 7;
    /// Unset: [`MAX_MIN`] (11-30, run 957: house captures match run 907's;
    /// bit-exact on the card test and over 286 programs in the interpreter
    /// differential; -3.3% DXIL on the slowest programs). `LEGACY` stays off
    /// (exact, but +4% instructions, +19% bytes), `MED3` too (no size case).
    /// `VICTORY_HOST_FLOAT=0`: as before. Only on an NVIDIA host
    /// ([`super::set_host_nvidia`]): WARP's FMax/FMin give either zero
    /// (`valu_tests::max_and_min_order_negative_zero_below_positive_zero`),
    /// and other cards are not checked.
    pub const DEFAULT: u32 = MAX_MIN;
}

static HOST_NVIDIA: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tells the translator that the host's card is NVIDIA's (PCI vendor 0x10DE):
/// [`host_float`]'s default forms were checked on such a card only. In the
/// translation settings, so the shader cache keys on it.
pub fn set_host_nvidia(on: bool) {
    HOST_NVIDIA.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// See [`set_host_nvidia`].
pub fn host_nvidia() -> bool {
    HOST_NVIDIA.load(std::sync::atomic::Ordering::Relaxed)
}

static HOST_KHR_DERIVATIVES: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// AMD (12-16): compute programs with quad derivatives name the extension
/// the device enables, `SPV_KHR_compute_shader_derivatives`, in place of
/// `SPV_NV_compute_shader_derivatives` (the same capability and execution
/// mode numbers; NVIDIA's driver takes either, other drivers the KHR one).
/// Set by the vk host for a card that is not NVIDIA's (PCI vendor), apart
/// from [`set_host_nvidia`] (which also needs float controls); in the
/// translation settings only when on, so an NVIDIA host's keys and words
/// are unchanged.
pub fn set_host_khr_derivatives(on: bool) {
    HOST_KHR_DERIVATIVES.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// See [`set_host_khr_derivatives`].
pub fn host_khr_derivatives() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_KHR_DERIVATIVES.get() {
        return on;
    }
    HOST_KHR_DERIVATIVES.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// Tests: [`host_khr_derivatives`] on this thread, whatever was set.
    pub(crate) static TEST_KHR_DERIVATIVES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_HOST_FLOAT`: a set of [`host_float`] bits (a number), unset
/// [`host_float::DEFAULT`] on an NVIDIA host and none elsewhere; bits past
/// [`host_float::ALL`] are ignored.
pub(crate) fn host_float() -> u32 {
    #[cfg(test)]
    if let Some(bits) = TEST_HOST_FLOAT.get() {
        return bits;
    }
    static ASKED: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        std::env::var("VICTORY_HOST_FLOAT")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map(|b| b & host_float::ALL)
    });
    asked.unwrap_or(if host_nvidia() {
        host_float::DEFAULT
    } else {
        0
    })
}

#[cfg(test)]
thread_local! {
    /// Tests: these [`host_float`] bits, whatever the switch says.
    pub(crate) static TEST_HOST_FLOAT: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

thread_local! {
    /// See [`take_needs`].
    static NEEDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    /// See [`with_local_waves`].
    pub(super) static LOCAL_WAVES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_local_waves_any`].
    pub(super) static LOCAL_ANY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_pairs`].
    pub(super) static PAIRS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with console wave64 compute programs on hosts whose waves are 32 lanes lowered
/// **two console lanes per host thread** (AnyPS5's technique; our own mesh form, branch
/// `local/mesh-wave64` 6e4fff4): the group is halved, host wave w runs console wave w, and
/// host lane n runs console lanes n and n + 32 of it. One host wave then holds one whole
/// console wave, so masks are exact 64-bit ballots, lane reads pick the half, reductions
/// combine the halves, and no exchange between host waves (no barrier) is needed. The
/// program must come with every per-lane branch taken wave-wide ([`lane_branches`],
/// [`crate::structure::structure_wide`]): both lanes of a thread then share the control flow,
/// EXEC stays a guard on each vector instruction (as on the console). Vector instructions
/// are lowered once per half, scalar ones once. Only for groups of whole console waves.
pub(in crate::emit) fn with_pairs<R>(f: impl FnOnce() -> R) -> R {
    let was = PAIRS.replace(true);
    let r = f();
    PAIRS.set(was);
    r
}

/// Refusals of a console wave64 compute program that [`with_pairs`] may lower: lane masks
/// read as numbers and lanes read across the console wave, which one host wave per console
/// wave makes exact.
pub(in crate::emit) const PAIR_CAUSES: &[Why] = &[
    LANE_MASK,
    MASK_ELSEWHERE,
    "a lane mask exchanged where not every lane runs",
    "a first-lane read where not every lane runs",
    "a lane read where not every lane runs",
    "a wave-wide branch where not every lane runs",
    "a wave reduction where not every lane runs",
    "a lane permute across two host waves",
    "a lane mask read as data in a half-wave",
    "a constant lane mask in a half-wave",
    "a constant lane mask",
    "an opaque lane mask",
    "a lane mask whose lanes depend on its own value",
    "a lane-mask join of an untracked mask",
    "a select on an untracked mask",
    "wave-wide branches in a thread group of several console waves",
];

/// As [`with_local_waves`], with every other use of a lane mask as a number
/// and every lane read and write taken per host wave too: the program runs
/// as it would on a console of 32-lane waves, lanes numbered 0..31 or
/// 32..63 by half. Right for code that only relies on what HLSL's wave
/// operations promise; a program that takes one wave to be its whole
/// thread group gets per-half results. The last resort for programs that
/// do not translate otherwise.
pub(in crate::emit) fn with_local_waves_any<R>(f: impl FnOnce() -> R) -> R {
    let was = LOCAL_ANY.replace(true);
    let r = with_local_waves(f);
    LOCAL_ANY.set(was);
    r
}

/// Runs `f` with console wave64 programs on 32-lane hosts lowered with each
/// host wave as a wave of its own ("local"): no exchange between the two
/// halves of a console wave, so no barriers and no need for every lane to
/// reach the code. What HLSL's wave operations promise holds for any
/// division of the threads into waves, and the idiom the title's compute
/// programs use them for does not care which wave a thread is in: count or
/// sum over the wave, the first lane reserves that many slots with an atomic
/// add, every lane takes the base (`WaveReadLaneFirst`) plus its prefix.
/// Each lane still gets a slot of its own; only the order differs.
/// Only that idiom's operations are lowered this way: a lane mask read as
/// a number by anything but a bit count, a first-set-bit or `v_mbcnt`, and
/// lane reads and writes outside whole-wave sections, stop the translation.
/// shortcut: where a count or sum goes is not checked. A program that uses
/// a wave-wide result as data for the whole console wave (a tile's maximum,
/// say, with one wave per thread group) gets its half's result. It is used
/// only for programs that do not translate otherwise.
pub(in crate::emit) fn with_local_waves<R>(f: impl FnOnce() -> R) -> R {
    let was = LOCAL_WAVES.replace(true);
    let r = f();
    LOCAL_WAVES.set(was);
    r
}

/// `VICTORY_F16_NEAREST` (on unless `=0`): the results of 16-bit float operations (`v_add_f16`,
/// `v_mul_f16`, `v_cvt_f16_f32` ...) are rounded to nearest as the console rounds them
/// ([`Lower::f16_nearest`]) instead of as the host's `f32tof16` does (toward zero on NVIDIA:
/// the last place of a result that is not exact is then one lower than the console's).
/// On by default since mission1 runs 431 and 436 (picture agent: no picture change; it adds
/// instructions to every such operation). The wave sum of 16-bit floats ([`Lower::half_sum`]) is always exact.
pub(super) fn f16_nearest_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_F16_NEAREST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_F16_NEAREST").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`f16_nearest_on`], for its thread only.
    pub(in crate::emit) static TEST_F16_NEAREST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_WAVE_OWN_BITS=0`: a wave OR where not every lane runs is refused as before
/// ([`crate::emit::own_bits`]).
pub(super) fn own_bits_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAVE_OWN_BITS").is_none_or(|v| v != "0"))
}

thread_local! {
    /// Whether first halves of interpolations are evaluated as the pair
    /// they start ([`with_first_half_pairs`]).
    pub(super) static FIRST_HALF_PAIRS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `translate` with first halves of interpolations evaluated as the
/// pair they start: the translation of a program refused with
/// [`FIRST_HALF`] (`VICTORY_FIRST_HALF=0`: refused again, as before).
pub(in crate::emit) fn with_first_half_pairs<R>(translate: impl FnOnce() -> R) -> R {
    let before = FIRST_HALF_PAIRS.replace(true);
    let result = translate();
    FIRST_HALF_PAIRS.set(before);
    result
}

pub(in crate::emit) fn host_max_wave() -> u32 {
    #[cfg(test)]
    if let Some(lanes) = TEST_HOST_WAVE.get() {
        return lanes;
    }
    HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// A test's host wave size, for its thread only ([`set_host_max_wave`] is the process's).
    pub(in crate::emit) static TEST_HOST_WAVE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    /// The last lowering on this thread: whether two console lanes per host thread, and the IR
    /// block of each group barrier it made (the title's and its own).
    pub(in crate::emit) static LAST_BARRIERS: std::cell::RefCell<(bool, Vec<usize>)> =
        const { std::cell::RefCell::new((false, Vec::new())) };
}
