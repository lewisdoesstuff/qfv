//! Streamed textures under handles (engine hooks): the title's mip
//! streaming and its loaded textures, through whole-function replacements
//! ([`front`]) for the build in [`table`] (`VICTORY_VK_MIPS_HOOKS`, default
//! on for `b99f876b74d4a77f…` under vk; `=0`, or `VICTORY_VK_TEX_EVENTS=0`:
//! the generic guarded path, as before).
//!
//! Ported from larpcity/larp (GPL-3.0): `crates/larp-gpu/src/mips.rs` (this
//! layer), `apps/larp/src/mips.rs` ([`front`]) and
//! `crates/larp-game/src/mips.rs` ([`table`]). The title-facing half is
//! LARP's; the card half is vk_tex's.
//!
//! **Handles.** As LARP's: bit 62, a generation of 16 bits at bit 24, an
//! index of 24 bits. The title keeps a handle where it kept a texture's
//! memory address; its views of the texture are views at the handle
//! (vkdesc's key [`TexKey::Handle`]), which name the handle's `VkTexture`
//! once it has one.
//!
//! **Changes.** As LARP's: a handle's level set changes only through a
//! change (the hand-out's, or one [`set_levels`] opens), complete once it
//! was [`issued`] and every read of it landed, in the order opened. A
//! change's reads land in a region of ours ([`Memory`]: the range's image,
//! offsets from the value of the memory field; the system commits pages as
//! they are written), told by DirectStorage at each request's end
//! ([`landed`]). A complete change goes to the `vk-mips` worker: a new image
//! of its levels (`tex::create_levels`: no guard, watch or policy), one
//! residency item for a batch of them (the levels it keeps copied on the
//! card from the image the handle shows, the new ones uploaded from the
//! region), then, once the card has reached the item's epoch, the image is
//! the handle's: its `VkTexture` is made or swapped and the slots naming the
//! handle are re-pointed. No slot names an image before its item has run,
//! so no list in flight reads texels not yet written. An image a swap
//! replaces retires by the dead queue (as replaced; the drain reads
//! `submitted()`).
//!
//! **Kept textures.** As LARP's store: complete images by name (the mip
//! file's path hash, the texinfo's index in it, the first level); a change
//! whose name is found reads nothing and shows that image. The kept side
//! (images no handle shows) is capped (`VICTORY_VK_KEPT_MIPS_MB`, 512).
//!
//! **Loaded handles.** A loaded texture's (`tex_init_loaded_q`): its image
//! is made at once, its source the placement memory (title memory, alive
//! while the texture is), every subresource pending for the next release
//! hook (any new texture's upload, ahead of that submission's lists). No
//! guard, watch, policy, staleness or re-upload hashing. The CPU readers'
//! images of its levels are detiled from the placement memory.

mod fast;
pub(crate) mod front;
mod latency;
mod prio;
pub(crate) mod table;

mod changes;
mod clamp;
mod counts;
mod handle;
mod kept;
mod kept_cap;
mod landing;
mod loaded;
mod objects;
mod pool;
mod records;
mod region;
mod retire;
mod space;
mod spots;
mod succeed;
mod views_first;
mod worker;

pub use changes::*;
use clamp::*;
pub(crate) use counts::*;
pub use handle::*;
use kept::*;
pub(crate) use kept_cap::*;
pub(crate) use landing::*;
pub use loaded::*;
pub use objects::*;
pub(crate) use pool::*;
pub(crate) use records::*;
use region::*;
use retire::retire;
use space::*;
pub(crate) use spots::*;
pub use succeed::*;
pub(crate) use views_first::*;
use worker::*;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, RwLock, RwLockWriteGuard};
use std::time::{Duration, Instant};

use ash::vk;
use victory_mem::{GpuEpoch, TextureId};
use victory_vk::mem::residency::{Prepared, Swap};
use victory_vk::tex;

use super::{TexImage, TexKey, Textures, VkTexture};

// ---- the switch -------------------------------------------------------------

/// The build the table is for (its BLAKE3, first 16 hex digits).
pub(crate) const BUILD: &str = "b99f876b74d4a77f";

/// Whether the hooks are wanted for the image of hash `blake3_hex`: under
/// vk, for the table's build, unless `VICTORY_VK_MIPS_HOOKS=0` or
/// `VICTORY_VK_TEX_EVENTS=0`.
pub(crate) fn wanted(blake3_hex: &str) -> bool {
    let off = |name: &str| std::env::var(name).is_ok_and(|v| v.trim() == "0");
    crate::backend::on()
        && blake3_hex.starts_with(BUILD)
        && table::mips(blake3_hex).is_some()
        && !off("VICTORY_VK_MIPS_HOOKS")
        && !off("VICTORY_VK_TEX_EVENTS")
}

/// Set once the replacements are in: from then on the title's streamed
/// textures are handles.
static INSTALLED: AtomicBool = AtomicBool::new(false);

pub(crate) fn installed() -> bool {
    INSTALLED.load(Relaxed)
}

/// The replacements went in (`front::installed`).
pub(crate) fn set_installed() {
    INSTALLED.store(true, Relaxed);
    tracing::info!(
        kept_mb = kept_cap() >> 20,
        "mips: the title's mip streaming and loaded textures are served under handles \
         (VICTORY_VK_MIPS_HOOKS; ported from larp, GPL-3.0)"
    );
}

// ---- the periodic line ---------------------------------------------------------

/// The counters, for the 10 s line.
pub(crate) fn line() -> String {
    let p: Vec<u64> = PREMISE_COUNT.iter().map(|c| c.load(Relaxed)).collect();
    let (kept, kept_mb, stored, kept_hot, kept_hot_mb) = with_mips_ref(|m| {
        (
            m.store.kept.len(),
            m.store.kept_bytes >> 20,
            m.store.by_name.len(),
            m.store.kept.hot.len(),
            m.store.kept.hot_bytes >> 20,
        )
    });
    format!(
        "mips: live={} handed={} loaded={} released={} changes={} reads={} read_mb={} saved={} saved_mb={} \
         found={} stored={} kept={} kept_mb={} kept_hot={} kept_hot_mb={} kept_back={} space_blocks={} space_refused={} kept_cap_mb={} kept_dropped={} items={} shows={} uploaded={} \
         retries={} views={} objects={} nulls={} inherited={} level_images={} regions={} region_mb={} pool_hits={} \
         pool_misses={} pool_fit={} pool_evicted={} pool_prefilled={} pooled_mb={} premises={:?} w27b_trim={} \
         w27b_held={} w27b_acute={} peak_trims={} inherit_no={} forget_successor={} found_imm={} swap_unshown={} clamped={}/{}(max={})",
        LIVE.load(Relaxed),
        HANDED.load(Relaxed),
        HANDED_LOADED.load(Relaxed),
        RELEASED.load(Relaxed),
        CHANGES.load(Relaxed),
        READS.load(Relaxed),
        READ_BYTES.load(Relaxed) >> 20,
        READS_SAVED.load(Relaxed),
        READ_BYTES_SAVED.load(Relaxed) >> 20,
        FOUND.load(Relaxed),
        stored,
        kept,
        kept_mb,
        kept_hot,
        kept_hot_mb,
        KEPT_BACK.load(Relaxed),
        SPACE_BLOCKS.load(Relaxed),
        SPACE_REFUSED.load(Relaxed),
        effective_kept_cap() >> 20,
        KEPT_DROPPED.load(Relaxed),
        ITEMS.load(Relaxed),
        SHOWS.load(Relaxed),
        UPLOADED_SUBS.load(Relaxed),
        RETRIES.load(Relaxed),
        VIEWS.load(Relaxed),
        OBJECTS.load(Relaxed),
        NULLS.load(Relaxed),
        INHERITED.load(Relaxed),
        LEVEL_IMAGES.load(Relaxed),
        REGIONS.load(Relaxed),
        REGION_BYTES.load(Relaxed) >> 20,
        POOL_HITS.load(Relaxed),
        POOL_MISSES.load(Relaxed),
        POOL_FIT_HITS.load(Relaxed),
        POOL_EVICTED.load(Relaxed),
        POOL_PREFILLED.load(Relaxed),
        pooled_bytes() >> 20,
        p,
        u8::from(w27b_trim_on()),
        W27B_HELD.load(Relaxed),
        W27B_ACUTE.load(Relaxed),
        PEAK_TRIMS.load(Relaxed),
        inherit_refusals(),
        forget_successor_line(),
        FOUND_IMMEDIATE.load(Relaxed),
        SWAP_UNSHOWN.load(Relaxed),
        CLAMPED_STREAMED.load(Relaxed),
        CLAMPED_LOADED.load(Relaxed),
        mips_max_dim(),
    )
}

/// Hybrid B3 callback invoked once a `mips::loaded` texture finishes uploading
/// all expected subresources to VRAM. Returns `true` if the host `TxdStore`
/// Class-B backing pages were decommitted.
static ON_LOADED_UPLOADED: OnceLock<fn(u64, u64) -> bool> = OnceLock::new();

/// Registers the callback invoked after a `mips::loaded` texture finishes
/// uploading all expected subresources.
pub fn set_on_loaded_uploaded(cb: fn(u64, u64) -> bool) {
    let _ = ON_LOADED_UPLOADED.set(cb);
}

pub(super) fn notify_loaded_uploaded(addr: u64, len: u64) -> bool {
    ON_LOADED_UPLOADED.get().is_some_and(|cb| cb(addr, len))
}

/// Starts what the layer runs (the worker): at the install.
pub(crate) fn start() {
    worker();
    retire::start();
}

/// Held by every test that counts into the promotion line's figures
/// ([`latency`], [`fast`], [`prio`]: statics of the process) or reads them,
/// which starts them again.
#[cfg(test)]
fn figures() -> std::sync::MutexGuard<'static, ()> {
    static FIGURES: std::sync::Mutex<()> = std::sync::Mutex::new(());
    FIGURES.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests;
