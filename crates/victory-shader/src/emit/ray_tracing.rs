//! Hardware ray tracing: its switches, and the count of the ray queries lifted per program.

use super::*;

#[cfg(test)]
thread_local! {
    /// A test's choice for [`hw_rt`], for its thread only.
    pub(crate) static TEST_HW_RT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Hardware ray tracing (off by default): the console's traversal loops of
/// the title's ray-tracing compute programs (`image_bvh64_intersect_ray`,
/// `image_bvh_intersect_ray` pairs) are lifted to DXR 1.1 `RayQuery` where
/// every value they leave behind is accounted for (`lower/rayquery.rs`); a
/// loop that is not keeps the software traversal (`intersect.rs`), which then
/// always misses ([`lower::intersect::bvh_miss`]: the title's builder is
/// replaced, so the console structures are never written).
///
/// On with `VICTORY_HW_RT=1` (sandbar hwrt-direct's switch, the D3D12 host
/// there) or with `VICTORY_VK_HW_RT=1` and `VICTORY_BACKEND=vk` (what
/// `victory-gpu`'s `vkrt::requested` reads, less the build's `vk` feature).
/// Read once. Part of the translation: [`translation_settings`] keys on it,
/// only when on (the keys and the DXIL of every program are unchanged off).
/// (Ported from sandbar hwrt-direct 1f07fbe34; Leslie-d-a/VIctory-NVIDIA-HWRT
/// 570a7f7c/61e389e0; original by dakisback2 85b0b11b, ecc49d5b and 72f8316a.)
pub fn hw_rt() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HW_RT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let one = |name| std::env::var_os(name).is_some_and(|v| v == "1");
        one("VICTORY_HW_RT")
            || (one("VICTORY_VK_HW_RT") && std::env::var("VICTORY_BACKEND").as_deref() == Ok("vk"))
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`hw_rt_lift`], for its thread only.
    pub(crate) static TEST_HW_RT_LIFT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_HW_RT_LIFT=0` (diagnostic, sandbar 7bbd5e56b; unset or any other
/// value: the loops are lifted): with [`hw_rt`], no traversal loop is lifted
/// to `RayQuery`, so every ray takes the software walk's forced miss, while
/// the host keeps everything else of the hardware path (the HLE builder,
/// the structure builds, the instances' remap). It tells a device loss in the
/// structure building from one in the lifted traversal. The loops are still
/// found and counted (`lifted 0 of N`, reason `VICTORY_HW_RT_LIFT=0`). Part of
/// the translation when [`hw_rt`] is on.
pub fn hw_rt_lift() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HW_RT_LIFT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_HW_RT_LIFT").is_some_and(|v| v == "0"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`rq_miss_guard`], for its thread only.
    pub(crate) static TEST_RQ_MISS_GUARD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Wave 25A (`VICTORY_SHADER_RQ_MISS_GUARD`, on unless `=0`): a lifted ray query
/// (`rayquery/emit_query.rs`) reads its committed hit's `T`, barycentrics, front face and
/// attributes only where `CommittedStatus` says a triangle was committed, and gives a
/// miss the value the console's software loop leaves (the ray's `TMax`, the loop's
/// initial value, or 0 for an attribute). `SPV_KHR_ray_query` leaves a committed
/// getter with nothing committed undefined: on Blackwell it returned NaNs (white
/// speckles and a spreading black cloud in the temporal GI, a green blotch, strobing
/// light in `prologue`'s dark hallway). `=0` emits the program as before, byte for
/// byte. Part of the translation: in [`super::switches::TRANSLATION_SWITCHES`], and with [`hw_rt`]
/// lifting, [`translation_settings`] names it when on (so a cache made before keeps
/// none of the unguarded programs).
pub fn rq_miss_guard() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RQ_MISS_GUARD.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_SHADER_RQ_MISS_GUARD").is_some_and(|v| v == "0"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`hw_rt_min_t`], for its thread only.
    pub(crate) static TEST_HW_RT_MIN_T: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_HWRT_MIN_T=1` (off by default; unset or any other value: off): a lifted
/// ray query's running minimum of hit distances (`rayquery/live_outs.rs`'s
/// `accumulator_is_min_t`) is kept only below the committed hit's `T` (the ray's
/// `TMax` on a miss), as the console's nearest-first, pruned walk leaves it; else it
/// is the loop's initial value. With [`rq_miss_guard`] the committed `T` it compares
/// with is read only on a hit. Ported from local 03cdd3b1c (Darner 33ceb0a, Darner
/// #214: interior flicker with hardware RT). Part of the translation: with [`hw_rt`]
/// lifting, [`translation_settings`] names it only when on (`hw-rt-min-t=1`), so the
/// key is unchanged unset or `=0` (not in [`super::switches::TRANSLATION_SWITCHES`], which would key
/// `=0` too).
pub fn hw_rt_min_t() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HW_RT_MIN_T.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_HWRT_MIN_T").is_ok_and(|v| v.trim() == "1"))
}

/// What became of a compute program's ray queries with [`hw_rt`]
/// ([`ray_queries`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RayQueries {
    /// Root `RaytracingAccelerationStructure` SRVs of the lifted queries:
    /// `(tlas_root_slot, table_root_slot, table_dword)`, `tlas_root_slot` in
    /// [`SLOT_TLAS_BASE`]`..=`[`SLOT_TLAS_MAX`] (also in the program's
    /// `HostShader::root_srvs`). The host binds there the host structure of
    /// the console structure whose address is in the descriptor at dword
    /// `table_dword` of the table of root parameter `table_root_slot`.
    pub tlas_srvs: Vec<(u8, u8, u32)>,
    /// Traversal loops found: per-lane (`image_bvh64_intersect_ray`), and
    /// wave-shared pairs (`image_bvh_intersect_ray`).
    pub found: [u16; 2],
    /// Of those, lifted to `RayQuery` (the others keep the software walk).
    pub lifted: [u16; 2],
    /// Why the first loop not lifted was not (short).
    pub why: Option<String>,
}

impl RayQueries {
    /// Traversal loops found.
    pub fn found(&self) -> u32 {
        u32::from(self.found[0]) + u32::from(self.found[1])
    }

    /// Of those, lifted.
    pub fn lifted(&self) -> u32 {
        u32::from(self.lifted[0]) + u32::from(self.lifted[1])
    }
}

thread_local! {
    /// The ray queries of the program [`emit`] lowered last on this thread
    /// (with [`hw_rt`]), for [`translate`] to record.
    pub(super) static LAST_RAY_QUERIES: std::cell::RefCell<RayQueries> =
        const { std::cell::RefCell::new(RayQueries { tlas_srvs: Vec::new(), found: [0; 2], lifted: [0; 2], why: None }) };
}

/// The ray queries of each console container [`translate`] translated with
/// [`hw_rt`] in this process, by the container's MD5.
pub(super) fn ray_query_book()
-> &'static std::sync::Mutex<std::collections::HashMap<[u8; 16], RayQueries>> {
    static BOOK: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<[u8; 16], RayQueries>>,
    > = std::sync::OnceLock::new();
    BOOK.get_or_init(Default::default)
}

/// The ray queries of the compute program of console `container` with
/// [`hw_rt`] (empty with it off, and for programs without traversal loops):
/// which root SRV [`SLOT_TLAS_BASE`]`..` holds which console structure
/// ([`RayQueries::tlas_srvs`]), and how many loops were lifted.
///
/// Kept beside [`HostShader`], not in it: a field there would change the
/// struct the shader cache (`victory-shader-abi`) and `victory-gpu` build.
/// Every [`translate`] (and so `emit_spirv::translate_spirv`) records them; a
/// container not translated in this process (a shader-cache hit) is
/// translated once here to learn them. The answer is the same for the same
/// container and switches; ask once per pipeline, not per dispatch.
pub fn ray_queries(container: &[u8]) -> RayQueries {
    if !hw_rt() {
        return RayQueries::default();
    }
    let key = container::hash(container);
    let book = ray_query_book();
    if let Some(q) = book.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return q.clone();
    }
    match translate(container) {
        Ok(_) => book
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned()
            .unwrap_or_default(),
        Err(_) => RayQueries::default(),
    }
}
