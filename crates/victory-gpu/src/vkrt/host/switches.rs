//! The builder's switches.

use super::*;

/// `VICTORY_VK_RT_STOCK` (default on; `=0` the old per-recording pool):
/// scratch chunks of finished recordings go to a shared stock and the
/// next recordings take them, instead of each recording allocating its
/// own and freeing it at its end. Strictly the same builds and memory
/// lifetimes (a chunk is reused only after its recording has run).
pub(super) fn stock_on() -> bool {
    crate::toggled!("VICTORY_VK_RT_STOCK", on)
}

/// `VICTORY_VK_RT_STOCK_MB` (default 96; it was 64): device-local scratch
/// bytes the stock keeps (host-visible staging: half of it). The stock's
/// chunks now come in power-of-two size classes (`rt::chunk_bytes`), up
/// to 2x a block, and the least recently used are shed. Run 1882 held 62
/// of 64 MB and 29 of 32 MB and still made and freed ~10 chunks a second,
/// so the cap gets a third more room for the rounding.
pub(super) fn stock_cap() -> u64 {
    static ENV: OnceLock<Option<u64>> = OnceLock::new();
    let env = *ENV.get_or_init(|| {
        std::env::var("VICTORY_VK_RT_STOCK_MB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    });
    let default_mb = if victory_vk::mem::tight_vram() {
        24
    } else {
        96
    };
    env.unwrap_or(default_mb) << 20
}

/// `VICTORY_VK_RT_REMAP_CACHE` (default on): a TLAS build takes the BLAS
/// remap table (and the BLASes it pins) made for the current BLAS set
/// instead of walking the whole map and placing every entry again. The
/// same table: it is made again whenever a BLAS is added, replaced or
/// removed.
pub(super) fn remap_cache_on() -> bool {
    crate::toggled!("VICTORY_VK_RT_REMAP_CACHE", on)
}

/// Always on (runs 2072..2089): a full BLAS rebuild at an
/// address that holds a BLAS of the same shape (and is no copy's) writes
/// that structure in place (as the console does) instead of making a new
/// one and retiring the old: no create/destroy, no grace queue, the
/// address and the TLAS remap table stay.
pub(super) fn inplace_on() -> bool {
    true
}

/// `VICTORY_VK_RT_REFIT` (default on, runs 2072..2089): the title's
/// `ALLOW_UPDATE` BLASes are built updatable and its `PERFORM_UPDATE`
/// requests are refits (`UPDATE` mode) of their source, in place when the
/// source is the destination, instead of full builds. `=0`: every BLAS is
/// built non-updatable and a `PERFORM_UPDATE` request is a full build (in
/// place when the destination holds one of the same shape): sandbar
/// 2ebfc2b95 found skinned BLAS refits left stale RT self-shadows and
/// lighting stuck to characters.
pub(super) fn refit_on() -> bool {
    crate::toggled!("VICTORY_VK_RT_REFIT", on)
}

/// `VICTORY_VK_RT_TRANSFORM` (default on; `=0` the descriptor's
/// `Transform3x4` is ignored, as before): a triangle geometry whose
/// console descriptor names a 3x4 matrix is built with it
/// (`transformData`): read where it is when the card can (16-byte
/// aligned, resolved), else copied from title memory into the build's
/// scratch; a matrix that cannot be read, or is not finite, leaves the
/// geometry inactive rather than at the BLAS origin (sandbar 18f73068e).
pub(super) fn transform_on() -> bool {
    crate::toggled!("VICTORY_VK_RT_TRANSFORM", on)
}

/// Always on:
/// consecutive TLAS builds of one title call ([`tlas_run`]) are recorded
/// together: one remap table upload, one pre-barrier, every remap
/// dispatch, one remap barrier, one `vkCmdBuildAccelerationStructuresKHR`
/// over all of them (the card overlaps the builds), one build barrier and
/// one descriptor-slot barrier, instead of that chain once per TLAS with
/// an `ALL_COMMANDS` drain between them (run 1786: ~2 TLAS per call, 5 a
/// frame). The same structures, slots and postbuild sizes, in title order.
pub(super) fn tlas_batch_on() -> bool {
    true
}

/// `VICTORY_VK_W36_OPT` (Wave 36; on unless `0`, lap-flippable with
/// `VICTORY_BENCH_AB` / `VICTORY_AB`, which set victory-vk's switch in
/// `ab::sync_switches`): fewer barriers per structure build op
/// (`build_tlas_batch`), cached TLAS sizes (`rt::tlas_sizes`) and
/// retired structure sets dropped off the retiring thread
/// (`RtKeep::drop`). `=0`: as 24341385d. Read once per op.
pub(crate) fn w36_on() -> bool {
    victory_vk::w36::on()
}

/// `VICTORY_VK_RT_TLAS_INPLACE` (default on; `=0` a new structure every
/// build, as before): a TLAS build at a console address whose host TLAS
/// has room for the instances rebuilds that structure in place, as the
/// console does, so a console TLAS keeps one host address. The lifted
/// ray queries take that address when their dispatch is *recorded*
/// (`vklist` `bind_stage`, a root SRV), and a TLAS build changes the map
/// when it is recorded too, not when the card runs it. With a new
/// structure per build a trace could name a TLAS whose build the card
/// had not run yet (lists recorded in another order than submitted),
/// or one older than the console's: the RT reflections (the deck's
/// glass door, run 1817) flickered between those states. In place, a
/// trace reads whatever the card built there last, in queue order.
pub(super) fn tlas_inplace_on() -> bool {
    crate::toggled!("VICTORY_VK_RT_TLAS_INPLACE", on)
}

/// `VICTORY_VK_RT_SKIP_SAME` (default on; `=0` every request is built): a
/// BLAS request is not built when the structure at its address (its own,
/// no copy's) was last built from the same descriptors and flags, of the
/// same shape, and from the same bytes of every source, all of them
/// decoded on the host and hashed (`decode`, with
/// `VICTORY_VK_RT_DECODE_CACHE`): the build would write what is there.
/// Its postbuild sizes are still given. A request whose card input is
/// title memory read as it is (any other format) is always built.
pub(super) fn skip_same_on() -> bool {
    crate::toggled!("VICTORY_VK_RT_SKIP_SAME", on)
}

/// `VICTORY_VK_RT_SIZES_CACHE` (default on; `=0` a driver query per
/// build): BLAS build sizes come from a cache by shape
/// (`victory_vk::rt::JobOpts::cache_sizes`).
pub(super) fn sizes_cache_on() -> bool {
    crate::toggled!("VICTORY_VK_RT_SIZES_CACHE", on)
}
