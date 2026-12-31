//! Step 5c/d/e/f: the title's ray-tracing structure builder on the Vulkan
//! RT cores (`VICTORY_VK_HW_RT=1`, which the app sets
//! unless told otherwise; with it unset nothing here runs).
//!
//! `XboxBvhBuilder.dll` is replaced by `victory-hle`'s `xboxbvh` module (the
//! twelve exports forward here). Its prebuild, build, rehydrate and copy calls
//! become [`VkRtOp`]s recorded into the title's list in title order
//! (`vklist::Side::record_rt_op`); each runs as `victory-vk` `rt` builds on
//! that list's command buffer:
//!
//! - a BLAS: the geometry is read from the title's descriptors, the vertex and
//!   index addresses go through the address table to card addresses, and
//!   `rt::build_blas` builds it;
//! - a TLAS: a [`RemapTable`](victory_vk::rt::remap::RemapTable) of the console BLAS addresses the manager knows
//!   goes to the card, the remap pass rewrites the title's instance records
//!   (which the title wrote on the card) to host BLAS addresses, and
//!   `rt::build_tlases_from_buffers` builds over them (step 5b).
//!
//! The manager keys every structure by the console address the title gave it
//! (`as_map`); the console structure memory itself is never written. A TLAS
//! view in the title's view heap ([`tlas_for_slot`]) names the host structure
//! of its console address, or an empty one until that is built; the slots are
//! written again when the TLAS is (re)built.
//!
//! Ported in shape from `remotes/sandbar/hwrt-direct`'s `hwrt.rs` (Leslie-d-a/
//! VIctory-NVIDIA-HWRT 61e389e0; dakisback2/VIctory-Nvidia-Linux ecc49d5b,
//! GPL-3.0): the console ABI structs, the geometry decoder and the formats.
//!
//! # State (12-18)
//! - Console geometry the title's own decoders read (`IndexFormat` 53, the
//!   meshlet-compressed index buffer; `VertexFormat` 16, the 24-24-16
//!   quantised positions) is decoded on the host (`decode`, with its cache);
//!   a per-geometry `Transform3x4` is honoured (`VICTORY_VK_RT_TRANSFORM`);
//!   updatable BLASes are refitted (`VICTORY_VK_RT_REFIT`); the lifted loops'
//!   root TLAS slots name the console TLAS the translator reports
//!   (`ray_queries.tlas_srvs`).
//! - Procedural (AABB) geometry still keeps its place in the BLAS as an
//!   inactive geometry (`GeometryIndex` stays the title's).
//! - A TLAS names the BLASes known when it is *recorded*.
//! - Idle BLASes evicted past the LRU cap (`maybe_evict_idle`, the 192 MB
//!   pressure cap of `6f9893bb5`) keep their recipe and their remap key
//!   (masked); an instance naming one gets it built again at the next op
//!   (`recipes`, `VICTORY_VK_RT_EVICT_REBUILD`, from upstream #3706's
//!   `BlasLru`). The title freeing its memory forgets both.

// The `XboxBvhBuilder` entry points take the title's pointers as the DLL's do
// (`victory-hle`'s `xboxbvh` calls them from its exports).
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering};

use crate::object::{E_INVALIDARG, HRESULT, Object, S_OK};

type This = *const Object;

/// First root SRV slot of the lifted ray queries' top-level structures
/// (`victory_shader::emit::SLOT_TLAS_BASE` of the D3D12 hardware path): below
/// our own root views (250 and up), above any title root parameter.
pub const SLOT_TLAS_BASE: u8 = 230;
/// Last root SRV slot of [`SLOT_TLAS_BASE`]'s range.
pub const SLOT_TLAS_MAX: u8 = 241;

/// Whether `slot` is one of the root TLAS slots.
pub fn is_tlas_slot(slot: u8) -> bool {
    (SLOT_TLAS_BASE..=SLOT_TLAS_MAX).contains(&slot)
}

/// The instances a new host TLAS for `count` gets room for when TLASes are
/// rebuilt in place (`VICTORY_VK_RT_TLAS_INPLACE`): the next power of two, at
/// least 256, so a title whose instance count moves from frame to frame keeps
/// its structure (and its address) instead of outgrowing it every few frames.
pub(crate) fn tlas_capacity(count: u32) -> u32 {
    count.max(256).checked_next_power_of_two().unwrap_or(count)
}

/// The Vulkan backend selected and not `VICTORY_VK_HW_RT=0` (on by default
/// since the Stage 0 cleanup, runs 2072..2089; the launcher sets it from its
/// ray-tracing choice): the title's structure builder is ours and the
/// structures are built on the card's RT cores. Read once.
/// `victory-shader`'s `emit::hw_rt` reads the same two variables itself, so
/// `victory` exports the defaults into the environment at start-up
/// (`apps/victory`, `vk_env`).
pub fn requested() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let rt_var = std::env::var("VICTORY_VK_HW_RT")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| std::env::var("VICTORY_HW_RT").ok());
        crate::backend::on() && rt_var.is_none_or(|v| v.trim() != "0")
    })
}

/// `VICTORY_VK_W16A_OPT` (Wave 16A; on unless `0`, lap-flippable with
/// `VICTORY_BENCH_AB` / `VICTORY_AB`): the structure builds' inputs in card
/// memory (TLAS instance records, remap tables, decoded indices and
/// positions), the per-batch `VirtualQuery` memo, and fewer barriers in the
/// depth twins' copies (`vk_tex::twin`). `=0`: as before (bf7e48980).
pub(crate) fn w16a_opt() -> bool {
    crate::toggled!("VICTORY_VK_W16A_OPT", on)
}

/// `VICTORY_VK_W17A_OPT` (Wave 17A; on unless `0`, lap-flippable with
/// `VICTORY_BENCH_AB` / `VICTORY_AB`; read once per recording): the depth
/// twins' copies scoped to the views' subresources and kept in the twin
/// across a list's dispatches (`vk_tex::twin`, `vklist::Side::flush_twins`),
/// and a list's adjacent structure builds recorded as one batch
/// (`vklist::Side::record_rt_op`). `=0`: as e1233f62f.
pub(crate) fn w17a_opt() -> bool {
    crate::toggled!("VICTORY_VK_W17A_OPT", on)
}

/// Wave 19A's parts.
pub(crate) const W19A_ALL: u32 = W19A_FAST_CLEAR | W19A_R1Z2_DIRECT | W19A_STATIC_TRACE;
/// Wave 19A's parts on by default: bits 1 and 2 (run 2082: moving p50
/// -2.4 ms, p99 -9.2). Bit 4 is opt-in (`=7`): with it on too, run 2081
/// read +1.4 ms p50 (its BLASes are rebuilt ~80 a second, and a
/// `PREFER_FAST_TRACE` build costs more).
pub(crate) const W19A_DEFAULT: u32 = W19A_FAST_CLEAR | W19A_R1Z2_DIRECT;
/// Wave 19A: whole-target clears deferred into the next pass's load op.
pub(crate) const W19A_FAST_CLEAR: u32 = 1;
/// Wave 19A: r1z2 depth planes copied by a depth-writing draw, no buffer.
pub(crate) const W19A_R1Z2_DIRECT: u32 = 2;
/// Wave 19A: non-refitted BLASes built `PREFER_FAST_TRACE`.
pub(crate) const W19A_STATIC_TRACE: u32 = 4;

/// `VICTORY_VK_W19A_OPT` (Wave 19A; on unless `0`, lap-flippable with
/// `VICTORY_BENCH_AB` / `VICTORY_AB`): a bit mask of the parts on. Unset (or
/// not a number): [`W19A_DEFAULT`] (bits 1 and 2); a number: those bits
/// (`=7`: all three; `=1`: the fast clears alone). `=0`: as 60b9c0b8a. Read at each use
/// (clears, copies, structure builds); an A/B flips the whole mask between
/// laps (on: the mask, off: 0).
pub(crate) fn w19a_bits() -> u32 {
    if !crate::toggled!("VICTORY_VK_W19A_OPT", on) {
        return 0;
    }
    static MASK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| {
        let mask = std::env::var("VICTORY_VK_W19A_OPT")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&m| m != 0)
            .map_or(W19A_DEFAULT, |m| m & W19A_ALL);
        tracing::info!(
            mask,
            "vk VICTORY_VK_W19A_OPT parts (1 fast clear, 2 r1z2 direct, 4 static BLAS fast trace)"
        );
        mask
    })
}

/// Wave 17A: whether the builds `next` may join the pending batch
/// `pending` (one `execute_op`, title order kept inside it): not after a
/// TLAS build (the batch ends with its TLASes), and no destination or
/// refit source of `next` is a destination or source of the batch's, or
/// the other way round (a build that reads or rewrites what an earlier one
/// of the batch writes is recorded after that one's batch).
pub(crate) fn rt_may_join(pending: &[OwnedBuild], next: &[OwnedBuild]) -> bool {
    if pending.iter().any(|b| b.is_tlas) {
        return false;
    }
    let touches = |b: &OwnedBuild, va: u64| va != 0 && (b.dest_va == va || b.source_va == va);
    !next.iter().any(|n| {
        pending
            .iter()
            .any(|p| touches(p, n.dest_va) || touches(p, n.source_va))
    })
}

// ---------------------------------------------------------------------------
// The manager (the card's side)
// ---------------------------------------------------------------------------

#[cfg(windows)]
pub(crate) use host::RtKeep;

#[cfg(windows)]
mod decode;

#[cfg(windows)]
pub use decode::{HybridGeomHooks, HybridReadable, register_hybrid_geom_hooks};

#[cfg(not(windows))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HybridReadable {
    Committed(u64),
    DecommittedFinal(u64),
}

#[cfg(not(windows))]
#[derive(Clone, Copy)]
pub struct HybridGeomHooks {
    pub readable_len: fn(addr: u64, max_bytes: usize) -> Option<HybridReadable>,
    pub ensure_readable: fn(addr: u64, len: usize) -> bool,
    pub final_stamp: fn(addr: u64, len: usize) -> Option<u64>,
    pub with_read_guard: fn(&mut dyn FnMut()),
}

#[cfg(not(windows))]
pub fn register_hybrid_geom_hooks(_hooks: HybridGeomHooks) {}

mod recipes;

mod abi;
mod build;
mod calls;
mod meters;

pub use abi::*;
pub(crate) use build::*;
pub use calls::*;
pub use meters::*;

#[cfg(windows)]
mod host;

#[cfg(windows)]
pub(crate) use host::record;

#[cfg(test)]
mod tests;
