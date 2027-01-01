//! Title binary CPU patches ported from PengVIn 0.3.1 (`2aba0df`,
//! GPL-3.0-or-later) via `sanzaru-js/Bedrock` (`420813ba`, GPL-3.0-or-later).
//!
//! Every site compares its exact bytes (and BLAKE3 digest for larger loop
//! replacements) against retail `1.0.2.1` before writing anything, and leaves
//! the title's code untouched when anything differs.
//!
//! **Switches:**
//! - `VICTORY_PENG_CPU=0` turns all patches off (default: on when built in;
//!   individual sub-patches also check their own switch).
//! - `VICTORY_PENG_STREAM=0` leaves `vic_MarkStreamingBitRaw` test-before-lock
//!   and `tupdate_prefetch` out.
//! - `VICTORY_PENG_WORKERS=0` leaves worker idle-before-both-polls out.
//! - `VICTORY_PENG_JOBS=0` leaves AVX2 `sphere_select` and `recycle_buckets` out.
//! - `VICTORY_PENG_DEPS=0` leaves AVX2 job dependency bitplane updates out.
//! - `VICTORY_PENG_VISIBILITY=0` leaves AVX2 visibility select/scatter out.
//! - `VICTORY_PENG_SIM=0` leaves batched simulation updates/links/ranges out.
//! - `VICTORY_PENG_WAKES=0` leaves chained worker waking out (`VICTORY_PENG_WAKES_MAX`,
//!   default `2`, caps wakes per call).
//! - `VICTORY_PENG_ENTITY_PREFETCH=0` leaves the uProf-guided `0x227A3B0`
//!   entity-pointer `prefetcht0` patch out.
//! - `VICTORY_PENG_HOT_ENTITY_PREFETCH=0` leaves the `0x4F2ACA9` entity-pointer
//!   `prefetchw`/`prefetcht0` patch out (`0x4F2ACFB` hotspot).
//! - `VICTORY_PENG_COMP_FIND=0` leaves the 4-way MLP `0x50705D0` component
//!   lookup replacement out (`0x50705FF` hotspot).
//! - `VICTORY_PENG_AABB_PREFETCH=0` leaves the `0x5383480` backwards AABB/OBB
//!   `prefetcht0` patch out (`0x53834EC` hotspot).
//! - `VICTORY_PENG_DEAD_YMM_PREFETCH=0` leaves the `0x0075809` dead YMM zero-store
//!   removal + `prefetcht0` patch out (`0x0075813` hotspot).
//! - `VICTORY_PENG_GETDEF_INLINE=0` leaves the `0x4DA2450` leaf-inlined
//!   `strStreamingModule::GetDefPtr` replacement out (`0x4DA245C` hotspot).
//! - `VICTORY_PENG_HASH_LOOKUP=0` leaves the `0x0047DE5` in-place open-addressing
//!   hash-lookup probe tightening out (`0x0047DE9` hotspot).
//! - `VICTORY_PENG_BRANCHLESS_DIST=0` leaves the `0x4E9A65A` branchless
//!   `vblendvps` patch out (`0x4E9A636` hotspot, `11.83%` branch mispredict).
//! - `VICTORY_PENG_BSEARCH_PREFETCH=0` leaves the `0x01CFE60` dual-child
//!   binary-search `prefetcht0` replacement out (`0x01CFE95` hotspot).
//! - `VICTORY_PENG_LIST_PREFETCH=0` leaves the `0x0111086`/`0x0111223`/`0x01112A0`
//!   intrusive-list next-node `prefetcht0` patch out (`0x0111226` hotspot).
//! - `VICTORY_PENG_KEY_SCAN=0` leaves the AVX2 4-wide key-scan replacement for
//!   `0x4F42240` out.
//! - `VICTORY_PENG_WC_BAR_COPY=0` leaves the AVX2 `vmovntdqa` streaming-load
//!   `memcpy` replacement for the 5 PCIe-BAR WC readback sites out.
//! - `VICTORY_PENG_DOT_SEARCH=0` leaves the transpose-free AVX2/FMA replacement
//!   for `0x04DA09D0` out.
//! - `VICTORY_PENG_BIQUAD_IIR=0` leaves the pipelined 2-lane FMA cascaded
//!   biquad IIR replacement for `0x04DCCDD0` out.
//! - `VICTORY_PENG_AUDIO_IIR=0` leaves the in-lane 128-bit FMA inner-loop
//!   replacement for `0x04DCDF00` (`0x04DCD7D0`) out.
//! - `VICTORY_PENG_RT_PREFETCH=0` leaves the render-thread draw-loop
//!   `prefetcht0` patch at `0x04EBD743` (`0x04EBD630`) out.
//! - `VICTORY_PENG_REFRESH_PREFETCH=0` leaves the `refresh_small` entry and
//!   double-deref `prefetcht0` patch at `0x00033CD0`/`0x00033DB0` out.
//! - `VICTORY_PENG_ZERO_SCAN=0` leaves the AVX2 4× `ymm` zero-skip scan
//!   replacement for `0x04DA9EC0` out.
//! - `VICTORY_PENG_TLS_HOIST=0` leaves the single `gs:[0x58]` TLS hoist
//!   replacement for `0x04E55390` out.
//! - `VICTORY_PENG_SHRINK_WRAP_LEAF=0` leaves the shrink-wrapped leaf fast path
//!   for `0x04F80240` out.
//! - `VICTORY_PENG_ENTRY_PREFETCH=0` leaves the entry `prefetcht0` patch at
//!   `0x0248C2B0` (`0x0248C2A0`) out.
//! - `VICTORY_PENG_DEAD_SHIFT_HOIST=0` leaves the dead `vpslld`/`vpsrad` kill
//!   and hoisted `vextracti128` patch at `0x04835CD9` (`0x048355B0`) out.
//! - `VICTORY_PENG_SSE_LOOP_AVX2=0` leaves the 2×-wide AVX2 loop trampoline at
//!   `0x04EFE29A` (`0x04EFE190`) out.
//! - `VICTORY_PENG_BONE_PREFETCH=0` leaves the store-forwarding stall fix and
//!   bone `prefetcht0` patch at `0x04E33532` (`0x04E333F0`) out.
//! - `VICTORY_PENG_DSP_VM_AVX2=0` leaves the in-place 256-bit AVX2 upgrade
//!   for the three `0x400`-byte audio DSP VM loops (`0x00044038`/`0x00044D3D`/
//!   `0x000445BC` in `0x00040EC0`) out.
//! - `VICTORY_PENG_DRAW_SLOT_PREFETCH=0` leaves the 5RT `prefetcht0`
//!   trampolines inside `0x00040120` (`0x00040140`, `0x000401C6`, `0x00040227`)
//!   out.
//! - `VICTORY_PENG_SHRINK_WRAP_XMM=0` leaves the shrink-wrapped XMM prologue
//!   early-out fast path for `0x04DE98B0` out.
//! - `VICTORY_PENG_EARLY_OUT_R9=0` leaves the shrink-wrapped `r9 == 0`
//!   early-out fast path for 5RT leaf `0x04E4AF00` out.
//! - `VICTORY_PENG_BUMP_BATCH=0` leaves the single-check batch bump-allocator
//!   trampolines inside `0x04F2B980` out.
//! - `VICTORY_PENG_OCC_LOOP_HOIST=0` leaves the dual-row `prefetcht0`
//!   trampoline inside `0x04834F00` (`0x0483529F..0x04835337`) out.
//! - `VICTORY_PENG_SKEL_TLS_HOIST=0` leaves the single `gs:[0x58]` TLS hoist
//!   for `0x0395D660` and child `prefetchw` in `0x0395D5B2` (`0x0395D500`) out.
//! - `VICTORY_PENG_VIS_LOCK_OR=0` leaves the test-before-`lock or` patch at
//!   `0x04F2AD71` inside `0x04F2AB60` out.
//! - `VICTORY_PENG_SHRINK_WRAP_SPHERE_GRID=0` leaves the shrink-wrapped
//!   early-out for `0x04E9A6D0` (`rdx+0xc <= 0.0f`) out.
//! - `VICTORY_PENG_ENTITY_FLAG_EARLY_OUT=0` leaves the shrink-wrapped
//!   early-out + pointer prefetch for `0x000792D0` out.
//! - `VICTORY_PENG_FRUSTUM_STLF_FIX=0` leaves the in-place STLF reload fix at
//!   `0x04E944EF` inside `0x04E94350` out.
//! - `VICTORY_PENG_VHADDPS_CLAMP=0` leaves the `vhaddps` replacement and
//!   branchless `clamp(t, 0.0, 1.0)` inside `0x04D9C460` out.
//! - `VICTORY_PENG_SHRINK_WRAP_SLOT=0` leaves the shrink-wrapped null fast path
//!   for 5RT leaf `0x00004430` out.
//! - `VICTORY_PENG_BIT_SCAN_TZCNT=0` leaves the `tzcnt`/`blsr` bit-scan loop
//!   replacement inside 5RT `0x04E93BD0` out.
//! - `VICTORY_PENG_DIV_POW2_FAST=0` leaves the power-of-2 fast path for
//!   `div r9` inside 5RT `0x04D9DCE0` out.
//!
//! Existing `spin_fixes` (`+0x4B40` TTAS lock, `+0x4D9_DA60` MPMC pop pause) live
//! in `crate::spin_fixes` and are NOT duplicated here.

#[cfg(all(windows, target_arch = "x86_64"))]
pub mod aabb_prefetch;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod audio_iir;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod biquad_iir;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod bit_scan_tzcnt;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod bone_prefetch;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod branchless_dist;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod bsearch_prefetch;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod bump_batch;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod comp_find;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod dead_shift_hoist;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod dead_ymm_prefetch;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod dependencies;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod div_pow2_fast;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod dot_search;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod draw_slot_prefetch;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod dsp_vm_avx2;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod early_out_r9;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod entity_flag_early_out;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod entity_prefetch;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod entry_prefetch;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod frustum_stlf_fix;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod getdef_inline;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod hash_lookup;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod hot_entity_prefetch;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod job_wakes;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod jobs;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod key_scan;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod list_prefetch;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod occ_loop_hoist;
pub mod patch;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod rage9_draw_hooks;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod rt_prefetch;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod shrink_wrap_leaf;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod shrink_wrap_slot;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod shrink_wrap_sphere_grid;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod shrink_wrap_xmm;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod simulation;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod skel_tls_hoist;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod sse_loop_avx2;
pub mod stream;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod tls_hoist;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod vhaddps_clamp;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod vis_lock_or;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod visibility;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod wc_bar_copy;
pub mod workers;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod zero_scan;

#[cfg(test)]
mod tests;

/// The retail `1.0.2.1` executable BLAKE3 prefix (same as `title_hooks::BUILD`).
pub const BUILD: &str = "b99f876b74d4a77f";

fn is_off(v: &str) -> bool {
    ["0", "off", "false", "no"]
        .iter()
        .any(|o| v.trim().eq_ignore_ascii_case(o))
}

fn switch_on_lookup(lookup: &impl Fn(&str) -> Option<String>, name: &str, default: bool) -> bool {
    match lookup(name) {
        Some(v) => {
            let v = v.trim();
            if v.is_empty() { default } else { !is_off(v) }
        }
        None => default,
    }
}

/// Which sub-patches are enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Enabled {
    pub stream: bool,
    pub workers: bool,
    pub jobs: bool,
    pub deps: bool,
    pub visibility: bool,
    pub sim: bool,
    pub wakes: bool,
    pub entity_prefetch: bool,
    pub hot_entity_prefetch: bool,
    pub comp_find: bool,
    pub aabb_prefetch: bool,
    pub dead_ymm_prefetch: bool,
    pub getdef_inline: bool,
    pub hash_lookup: bool,
    pub branchless_dist: bool,
    pub bsearch_prefetch: bool,
    pub list_prefetch: bool,
    pub key_scan: bool,
    pub wc_bar_copy: bool,
    pub dot_search: bool,
    pub biquad_iir: bool,
    pub audio_iir: bool,
    pub rt_prefetch: bool,
    pub refresh_prefetch: bool,
    pub zero_scan: bool,
    pub tls_hoist: bool,
    pub shrink_wrap_leaf: bool,
    pub entry_prefetch: bool,
    pub dead_shift_hoist: bool,
    pub sse_loop_avx2: bool,
    pub bone_prefetch: bool,
    pub dsp_vm_avx2: bool,
    pub draw_slot_prefetch: bool,
    pub shrink_wrap_xmm: bool,
    pub early_out_r9: bool,
    pub bump_batch: bool,
    pub occ_loop_hoist: bool,
    pub skel_tls_hoist: bool,
    pub vis_lock_or: bool,
    pub shrink_wrap_sphere_grid: bool,
    pub entity_flag_early_out: bool,
    pub frustum_stlf_fix: bool,
    pub vhaddps_clamp: bool,
    pub shrink_wrap_slot: bool,
    pub bit_scan_tzcnt: bool,
    pub rage9_draw_hooks: bool,
    pub div_pow2_fast: bool,
}

impl Enabled {
    /// Read from environment variables.
    ///
    /// Note: all sub-patches default ON once `VICTORY_PENG_CPU` is not `0`, and
    /// each can be disabled individually with `=0`.
    pub fn from_env() -> Option<Self> {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    pub(crate) fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Option<Self> {
        if !switch_on_lookup(&lookup, "VICTORY_PENG_CPU", true) {
            return None;
        }
        Some(Self {
            stream: switch_on_lookup(&lookup, "VICTORY_PENG_STREAM", true),
            workers: switch_on_lookup(&lookup, "VICTORY_PENG_WORKERS", true),
            jobs: switch_on_lookup(&lookup, "VICTORY_PENG_JOBS", true),
            deps: switch_on_lookup(&lookup, "VICTORY_PENG_DEPS", true),
            visibility: switch_on_lookup(&lookup, "VICTORY_PENG_VISIBILITY", true),
            sim: switch_on_lookup(&lookup, "VICTORY_PENG_SIM", true),
            wakes: switch_on_lookup(&lookup, "VICTORY_PENG_WAKES", true),
            entity_prefetch: switch_on_lookup(&lookup, "VICTORY_PENG_ENTITY_PREFETCH", true),
            hot_entity_prefetch: switch_on_lookup(
                &lookup,
                "VICTORY_PENG_HOT_ENTITY_PREFETCH",
                true,
            ),
            comp_find: switch_on_lookup(&lookup, "VICTORY_PENG_COMP_FIND", true),
            aabb_prefetch: switch_on_lookup(&lookup, "VICTORY_PENG_AABB_PREFETCH", true),
            dead_ymm_prefetch: switch_on_lookup(&lookup, "VICTORY_PENG_DEAD_YMM_PREFETCH", true),
            getdef_inline: switch_on_lookup(&lookup, "VICTORY_PENG_GETDEF_INLINE", true),
            hash_lookup: switch_on_lookup(&lookup, "VICTORY_PENG_HASH_LOOKUP", true),
            branchless_dist: switch_on_lookup(&lookup, "VICTORY_PENG_BRANCHLESS_DIST", true),
            bsearch_prefetch: switch_on_lookup(&lookup, "VICTORY_PENG_BSEARCH_PREFETCH", true),
            list_prefetch: switch_on_lookup(&lookup, "VICTORY_PENG_LIST_PREFETCH", true),
            key_scan: switch_on_lookup(&lookup, "VICTORY_PENG_KEY_SCAN", true),
            wc_bar_copy: switch_on_lookup(&lookup, "VICTORY_PENG_WC_BAR_COPY", true),
            dot_search: switch_on_lookup(&lookup, "VICTORY_PENG_DOT_SEARCH", true),
            biquad_iir: switch_on_lookup(&lookup, "VICTORY_PENG_BIQUAD_IIR", true),
            audio_iir: switch_on_lookup(&lookup, "VICTORY_PENG_AUDIO_IIR", true),
            rt_prefetch: switch_on_lookup(&lookup, "VICTORY_PENG_RT_PREFETCH", true),
            refresh_prefetch: switch_on_lookup(&lookup, "VICTORY_PENG_REFRESH_PREFETCH", true),
            zero_scan: switch_on_lookup(&lookup, "VICTORY_PENG_ZERO_SCAN", true),
            tls_hoist: switch_on_lookup(&lookup, "VICTORY_PENG_TLS_HOIST", true),
            shrink_wrap_leaf: switch_on_lookup(&lookup, "VICTORY_PENG_SHRINK_WRAP_LEAF", true),
            entry_prefetch: switch_on_lookup(&lookup, "VICTORY_PENG_ENTRY_PREFETCH", true),
            dead_shift_hoist: switch_on_lookup(&lookup, "VICTORY_PENG_DEAD_SHIFT_HOIST", true),
            sse_loop_avx2: switch_on_lookup(&lookup, "VICTORY_PENG_SSE_LOOP_AVX2", true),
            bone_prefetch: switch_on_lookup(&lookup, "VICTORY_PENG_BONE_PREFETCH", true),
            dsp_vm_avx2: switch_on_lookup(&lookup, "VICTORY_PENG_DSP_VM_AVX2", true),
            draw_slot_prefetch: switch_on_lookup(&lookup, "VICTORY_PENG_DRAW_SLOT_PREFETCH", true),
            shrink_wrap_xmm: switch_on_lookup(&lookup, "VICTORY_PENG_SHRINK_WRAP_XMM", true),
            early_out_r9: switch_on_lookup(&lookup, "VICTORY_PENG_EARLY_OUT_R9", true),
            bump_batch: switch_on_lookup(&lookup, "VICTORY_PENG_BUMP_BATCH", true),
            occ_loop_hoist: switch_on_lookup(&lookup, "VICTORY_PENG_OCC_LOOP_HOIST", true),
            skel_tls_hoist: switch_on_lookup(&lookup, "VICTORY_PENG_SKEL_TLS_HOIST", true),
            vis_lock_or: switch_on_lookup(&lookup, "VICTORY_PENG_VIS_LOCK_OR", true),
            shrink_wrap_sphere_grid: switch_on_lookup(
                &lookup,
                "VICTORY_PENG_SHRINK_WRAP_SPHERE_GRID",
                true,
            ),
            entity_flag_early_out: switch_on_lookup(
                &lookup,
                "VICTORY_PENG_ENTITY_FLAG_EARLY_OUT",
                true,
            ),
            frustum_stlf_fix: switch_on_lookup(&lookup, "VICTORY_PENG_FRUSTUM_STLF_FIX", true),
            vhaddps_clamp: switch_on_lookup(&lookup, "VICTORY_PENG_VHADDPS_CLAMP", true),
            shrink_wrap_slot: switch_on_lookup(&lookup, "VICTORY_PENG_SHRINK_WRAP_SLOT", true),
            rage9_draw_hooks: switch_on_lookup(&lookup, "VICTORY_RAGE9_DRAW_HOOKS", true),
            bit_scan_tzcnt: switch_on_lookup(&lookup, "VICTORY_PENG_BIT_SCAN_TZCNT", true),
            div_pow2_fast: switch_on_lookup(&lookup, "VICTORY_PENG_DIV_POW2_FAST", true),
        })
    }
}

/// Installs the enabled PengVIn CPU patches into the mapped title image at
/// `base` (`size` bytes).
///
/// # Safety
/// The title's image of `size` bytes is mapped at `base`, its imports are bound,
/// and no title thread runs its code yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install_asked(base: usize, size: usize, hash: &str) {
    let Some(enabled) = Enabled::from_env() else {
        tracing::info!("peng_cpu: all off (VICTORY_PENG_CPU=0)");
        return;
    };
    if !hash.starts_with(BUILD) {
        tracing::info!("peng_cpu: skipped (build mismatch)");
        return;
    }
    let Some(mut arena) = patch::Arena::near(base, size) else {
        tracing::warn!("peng_cpu: no executable memory within rel32 reach; skipped");
        return;
    };

    let mut installed = Vec::new();
    let mut skipped = Vec::new();

    // SAFETY: caller guarantees mapped image and no title threads running yet.
    unsafe {
        if enabled.workers {
            match workers::install(base, size) {
                Ok(()) => installed.push("workers"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu workers: skipped");
                    skipped.push("workers");
                }
            }
        }
        if enabled.wakes {
            match job_wakes::install(base, size, &mut arena) {
                Ok(()) => installed.push("wakes"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu wakes: skipped");
                    skipped.push("wakes");
                }
            }
        }
        if enabled.sim {
            match simulation::install(base, size, &mut arena) {
                Ok(n) => {
                    if n > 0 {
                        installed.push("sim");
                    } else {
                        skipped.push("sim");
                    }
                }
                Err(why) => {
                    tracing::warn!(why, "peng_cpu sim: skipped");
                    skipped.push("sim");
                }
            }
        }
        if enabled.jobs {
            match jobs::install(base, size, &mut arena) {
                Ok(n) => {
                    if n > 0 {
                        installed.push("jobs");
                    } else {
                        skipped.push("jobs");
                    }
                }
                Err(why) => {
                    tracing::warn!(why, "peng_cpu jobs: skipped");
                    skipped.push("jobs");
                }
            }
        }
        if enabled.deps {
            match dependencies::install(base, size, &mut arena) {
                Ok(n) => {
                    if n > 0 {
                        installed.push("deps");
                    } else {
                        skipped.push("deps");
                    }
                }
                Err(why) => {
                    tracing::warn!(why, "peng_cpu deps: skipped");
                    skipped.push("deps");
                }
            }
        }
        if enabled.visibility {
            match visibility::install(base, size, &mut arena) {
                Ok(()) => installed.push("visibility"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu visibility: skipped");
                    skipped.push("visibility");
                }
            }
        }
        // `stream` runs after `sim`: `tupdate_prefetch` patches `+0x4EE_A9A0`,
        // whose callers `sim` redirects to `updates::drain`.
        if enabled.stream {
            let (bit_ok, prefetch_ok) = stream::install(base, size, !enabled.sim);
            if bit_ok || prefetch_ok {
                installed.push("stream");
            } else {
                skipped.push("stream");
            }
        }
        if enabled.entity_prefetch {
            match entity_prefetch::install(base, size, &mut arena) {
                Ok(()) => installed.push("entity_prefetch"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu entity_prefetch: skipped");
                    skipped.push("entity_prefetch");
                }
            }
        }
        if enabled.hot_entity_prefetch {
            match hot_entity_prefetch::install(base, size, &mut arena) {
                Ok(()) => installed.push("hot_entity_prefetch"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu hot_entity_prefetch: skipped");
                    skipped.push("hot_entity_prefetch");
                }
            }
        }
        if enabled.comp_find {
            match comp_find::install(base, size, &mut arena) {
                Ok(()) => installed.push("comp_find"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu comp_find: skipped");
                    skipped.push("comp_find");
                }
            }
        }
        if enabled.aabb_prefetch {
            match aabb_prefetch::install(base, size, &mut arena) {
                Ok(()) => installed.push("aabb_prefetch"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu aabb_prefetch: skipped");
                    skipped.push("aabb_prefetch");
                }
            }
        }
        if enabled.dead_ymm_prefetch {
            match dead_ymm_prefetch::install(base, size, &mut arena) {
                Ok(()) => installed.push("dead_ymm_prefetch"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu dead_ymm_prefetch: skipped");
                    skipped.push("dead_ymm_prefetch");
                }
            }
        }
        if enabled.getdef_inline {
            match getdef_inline::install(base, size, &mut arena) {
                Ok(()) => installed.push("getdef_inline"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu getdef_inline: skipped");
                    skipped.push("getdef_inline");
                }
            }
        }
        if enabled.hash_lookup {
            match hash_lookup::install(base, size) {
                Ok(()) => installed.push("hash_lookup"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu hash_lookup: skipped");
                    skipped.push("hash_lookup");
                }
            }
        }
        if enabled.branchless_dist {
            match branchless_dist::install(base, size, &mut arena) {
                Ok(()) => installed.push("branchless_dist"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu branchless_dist: skipped");
                    skipped.push("branchless_dist");
                }
            }
        }
        if enabled.bsearch_prefetch {
            match bsearch_prefetch::install(base, size, &mut arena) {
                Ok(()) => installed.push("bsearch_prefetch"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu bsearch_prefetch: skipped");
                    skipped.push("bsearch_prefetch");
                }
            }
        }
        if enabled.list_prefetch {
            match list_prefetch::install(base, size, &mut arena) {
                Ok(()) => installed.push("list_prefetch"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu list_prefetch: skipped");
                    skipped.push("list_prefetch");
                }
            }
        }
        if enabled.key_scan {
            match key_scan::install(base, size, &mut arena) {
                Ok(()) => installed.push("key_scan"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu key_scan: skipped");
                    skipped.push("key_scan");
                }
            }
        }
        if enabled.wc_bar_copy {
            match wc_bar_copy::install(base, size, &mut arena) {
                Ok(()) => installed.push("wc_bar_copy"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu wc_bar_copy: skipped");
                    skipped.push("wc_bar_copy");
                }
            }
        }
        if enabled.dot_search {
            match dot_search::install(base, size, &mut arena) {
                Ok(()) => installed.push("dot_search"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu dot_search: skipped");
                    skipped.push("dot_search");
                }
            }
        }
        if enabled.biquad_iir {
            match biquad_iir::install(base, size, &mut arena) {
                Ok(()) => installed.push("biquad_iir"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu biquad_iir: skipped");
                    skipped.push("biquad_iir");
                }
            }
        }
        if enabled.audio_iir {
            match audio_iir::install(base, size, &mut arena) {
                Ok(()) => installed.push("audio_iir"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu audio_iir: skipped");
                    skipped.push("audio_iir");
                }
            }
        }
        if enabled.rt_prefetch {
            match rt_prefetch::install_rt_draw(base, size, &mut arena) {
                Ok(()) => installed.push("rt_prefetch"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu rt_prefetch: skipped");
                    skipped.push("rt_prefetch");
                }
            }
        }
        if enabled.refresh_prefetch {
            match rt_prefetch::install_refresh_small(base, size, &mut arena) {
                Ok(()) => installed.push("refresh_prefetch"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu refresh_prefetch: skipped");
                    skipped.push("refresh_prefetch");
                }
            }
        }
        if enabled.zero_scan {
            match zero_scan::install(base, size, &mut arena) {
                Ok(()) => installed.push("zero_scan"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu zero_scan: skipped");
                    skipped.push("zero_scan");
                }
            }
        }
        if enabled.tls_hoist {
            match tls_hoist::install(base, size, &mut arena) {
                Ok(()) => installed.push("tls_hoist"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu tls_hoist: skipped");
                    skipped.push("tls_hoist");
                }
            }
        }
        if enabled.shrink_wrap_leaf {
            match shrink_wrap_leaf::install(base, size, &mut arena) {
                Ok(()) => installed.push("shrink_wrap_leaf"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu shrink_wrap_leaf: skipped");
                    skipped.push("shrink_wrap_leaf");
                }
            }
        }
        if enabled.entry_prefetch {
            match entry_prefetch::install(base, size, &mut arena) {
                Ok(()) => installed.push("entry_prefetch"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu entry_prefetch: skipped");
                    skipped.push("entry_prefetch");
                }
            }
        }
        if enabled.dead_shift_hoist {
            match dead_shift_hoist::install(base, size) {
                Ok(()) => installed.push("dead_shift_hoist"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu dead_shift_hoist: skipped");
                    skipped.push("dead_shift_hoist");
                }
            }
        }
        if enabled.sse_loop_avx2 {
            match sse_loop_avx2::install(base, size, &mut arena) {
                Ok(()) => installed.push("sse_loop_avx2"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu sse_loop_avx2: skipped");
                    skipped.push("sse_loop_avx2");
                }
            }
        }
        if enabled.bone_prefetch {
            match bone_prefetch::install(base, size, &mut arena) {
                Ok(()) => installed.push("bone_prefetch"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu bone_prefetch: skipped");
                    skipped.push("bone_prefetch");
                }
            }
        }
        if enabled.dsp_vm_avx2 {
            match dsp_vm_avx2::install(base, size) {
                Ok(()) => installed.push("dsp_vm_avx2"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu dsp_vm_avx2: skipped");
                    skipped.push("dsp_vm_avx2");
                }
            }
        }
        if enabled.draw_slot_prefetch {
            match draw_slot_prefetch::install(base, size, &mut arena) {
                Ok(()) => installed.push("draw_slot_prefetch"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu draw_slot_prefetch: skipped");
                    skipped.push("draw_slot_prefetch");
                }
            }
        }
        if enabled.shrink_wrap_xmm {
            match shrink_wrap_xmm::install(base, size, &mut arena) {
                Ok(()) => installed.push("shrink_wrap_xmm"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu shrink_wrap_xmm: skipped");
                    skipped.push("shrink_wrap_xmm");
                }
            }
        }
        if enabled.early_out_r9 {
            match early_out_r9::install(base, size, &mut arena) {
                Ok(()) => installed.push("early_out_r9"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu early_out_r9: skipped");
                    skipped.push("early_out_r9");
                }
            }
        }
        if enabled.bump_batch {
            match bump_batch::install(base, size, &mut arena) {
                Ok(()) => installed.push("bump_batch"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu bump_batch: skipped");
                    skipped.push("bump_batch");
                }
            }
        }
        if enabled.occ_loop_hoist {
            match occ_loop_hoist::install(base, size, &mut arena) {
                Ok(()) => installed.push("occ_loop_hoist"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu occ_loop_hoist: skipped");
                    skipped.push("occ_loop_hoist");
                }
            }
        }
        if enabled.skel_tls_hoist {
            match skel_tls_hoist::install(base, size, &mut arena) {
                Ok(()) => installed.push("skel_tls_hoist"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu skel_tls_hoist: skipped");
                    skipped.push("skel_tls_hoist");
                }
            }
        }
        if enabled.vis_lock_or {
            match vis_lock_or::install(base, size, &mut arena) {
                Ok(()) => installed.push("vis_lock_or"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu vis_lock_or: skipped");
                    skipped.push("vis_lock_or");
                }
            }
        }
        if enabled.shrink_wrap_sphere_grid {
            match shrink_wrap_sphere_grid::install(base, size, &mut arena) {
                Ok(()) => installed.push("shrink_wrap_sphere_grid"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu shrink_wrap_sphere_grid: skipped");
                    skipped.push("shrink_wrap_sphere_grid");
                }
            }
        }
        if enabled.entity_flag_early_out {
            match entity_flag_early_out::install(base, size, &mut arena) {
                Ok(()) => installed.push("entity_flag_early_out"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu entity_flag_early_out: skipped");
                    skipped.push("entity_flag_early_out");
                }
            }
        }
        if enabled.frustum_stlf_fix {
            match frustum_stlf_fix::install(base, size) {
                Ok(()) => installed.push("frustum_stlf_fix"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu frustum_stlf_fix: skipped");
                    skipped.push("frustum_stlf_fix");
                }
            }
        }
        if enabled.vhaddps_clamp {
            match vhaddps_clamp::install(base, size, &mut arena) {
                Ok(()) => installed.push("vhaddps_clamp"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu vhaddps_clamp: skipped");
                    skipped.push("vhaddps_clamp");
                }
            }
        }
        if enabled.shrink_wrap_slot {
            match shrink_wrap_slot::install(base, size, &mut arena) {
                Ok(()) => installed.push("shrink_wrap_slot"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu shrink_wrap_slot: skipped");
                    skipped.push("shrink_wrap_slot");
                }
            }
        }
        if enabled.rage9_draw_hooks {
            match rage9_draw_hooks::install(base, size, &mut arena) {
                Ok(()) => installed.push("rage9_draw_hooks"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu rage9_draw_hooks: skipped");
                    skipped.push("rage9_draw_hooks");
                }
            }
        }
        if enabled.bit_scan_tzcnt {
            match bit_scan_tzcnt::install(base, size, &mut arena) {
                Ok(()) => installed.push("bit_scan_tzcnt"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu bit_scan_tzcnt: skipped");
                    skipped.push("bit_scan_tzcnt");
                }
            }
        }
        if enabled.div_pow2_fast {
            match div_pow2_fast::install(base, size, &mut arena) {
                Ok(()) => installed.push("div_pow2_fast"),
                Err(why) => {
                    tracing::warn!(why, "peng_cpu div_pow2_fast: skipped");
                    skipped.push("div_pow2_fast");
                }
            }
        }
    }

    if let Err(why) = arena.seal() {
        tracing::error!(why, "peng_cpu: failed to seal trampoline arena");
    }
    tracing::info!(
        ?installed,
        ?skipped,
        ?enabled,
        "peng_cpu: installed (PengVIn 0.3.1 / Bedrock 420813ba, GPL-3.0-or-later)"
    );
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
pub unsafe fn install_asked(_base: usize, _size: usize, _hash: &str) {}
