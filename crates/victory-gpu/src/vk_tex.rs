//! Textures of the Vulkan backend (`VICTORY_BACKEND=vk`): the frontend half
//! of package P2b (vk-mem). Spec: victory-notes/vk/p2-design-2026-12-02.md
//! (D2, D3, D4, "vk-lead's answers"), p2-memory-research-2026-12-02.md §2-4,
//! frontend-surface-2026-12-02.md §3.7 (R01-R09) and §5 P2. The tests are in
//! `vk_tex/tests.rs`.
//!
//! Phase 1 pinned the spec in the tests; phase 2 is the body.
//!
//! # What it is
//!
//! - [`texture_desc`] turns the title's resource description into victory-vk's
//!   `tex::TextureDesc` (D3: the layout half is `victory_decode::texture::
//!   source_layout`, P2a; this adds `usage` and decides `source`, counting
//!   each no-source reason, [`NoSource`]).
//! - [`VkTexture`] is one vk texture: a never-reused id, its current image
//!   ([`TexImage`], an `Arc` a list can hold a snapshot of), and the epoch of
//!   its last use (set at Release). It lives in an `Arc`. An image's `Drop`
//!   never retires: it pushes `(image, last, until)` onto the [`DeadQueue`],
//!   and [`Textures::drain_dead`] retires, on a title thread with no backend
//!   lock held (D4), at the later of `last` and what a holder said it needs
//!   ([`TexImage::used_until`]).
//! - [`Textures`] is the frontend's table: one `Arc<VkTexture>` per key (the
//!   frontend's Arc of D4; the lists' own Arcs are P5's), the hook's
//!   `TextureId → Weak<VkTexture>` lookup, lazy creation, Release, and the
//!   release hook body.
//! - [`TexCard`] is the seam: everything that needs a card or the submitter
//!   (`tex::create`, `tex::retire`, `tex::record_upload`, `submitted()`), so
//!   the CPU tests run against a fake ([`BackendTexCard`] is the real one).
//!
//! # Locks (the rules the tests pin)
//!
//! The submitter's `st` is held by a release, by a `Retire` closure and by
//! the release hook. The order is `st → table` (and `st → page table →
//! sparse` inside the hook, which the engine owns).
//!
//! - **`DeadQueue::q` is a leaf.** `VkTexture::drop` may run under `st` (a
//!   `Retire` closure dropping a list's Arc), on the watcher thread, or on a
//!   title thread. It takes `q` and nothing else, and never calls
//!   `tex::retire` (that takes `views`, `heap`, `images` and the `Retire`
//!   queue's lock).
//! - **`table` is held only for map operations.** Never across
//!   `tex::create`, `submitted()`, `tex::retire`, or a drop of the last Arc
//!   (collect the Arcs, drop them after unlocking). A title thread never
//!   holds it while calling `submitted()` or anything that takes `st`.
//! - **The drain takes `q` to swap the vector out, then calls the card with
//!   nothing held** (no table, no `q`). vk-wave4: under vk it runs on
//!   `vk-dead-drain` (`vk_tex/dead_drain.rs`; `VICTORY_VK_DEAD_ASYNC=0`
//!   off), which holds nothing of ours either; a title entry's
//!   [`Textures::drain_dead`] only wakes it.
//! - **The release hook** ([`Textures::on_release`]) runs under `st`. It
//!   takes `table` (a lookup, released before the upload is recorded) and
//!   whatever `tex::record_upload` takes (the engine's page table, sparse,
//!   `PageBytes`). It takes no lock that is taken before `st` (the backend's
//!   addr `RwLock`, `images`, `views`, the arena glue's state) and calls
//!   nothing that takes `st` (`push`, `submit`, `run_item`, `submitted`). It
//!   can drop the last Arc of a texture (a Release that raced it): that is
//!   the leaf push above.
//!
//! # Release (R09, D4), on the title thread, no backend lock held
//!
//! [`Textures::release`] does, in this order:
//!
//! 1. take the texture out of every lookup: the caller's `remove_lookups`
//!    (`PLACED_TEXTURES`, `TARGETS_AT`, the table of textures), then the key
//!    table and the hook's id table;
//! 2. `last = card.submitted()`. It comes after 1, so no new list names the
//!    texture and no later release hook finds it. A hook that already found
//!    it ran under `st`, which `submitted()` takes, so its upload is in the
//!    epoch;
//! 3. the caller's `forget_descriptors` (the frontend's descriptor records;
//!    P3's code);
//! 4. store `last` in the texture and drop the table's Arc. When no list
//!    holds another Arc this queues the texture on the dead queue; a list's
//!    Arc, when it drops at its epoch or reset, queues it later and `last`
//!    is already reached then;
//! 5. `drain_dead()`, then the caller's `free_title_memory` (the `Backing::
//!    Committed` drop). The title memory is not read by the card (the image
//!    has its own); its last reader is a hook upload, ruled out by 1-2.
//!
//! Step 1 also stops the engine's watch and the residency policy's entry
//! (`TexCard::forget_watch`): the title memory can be freed and reused
//! before the deferred retire, and a watch left on it would mark a dead id
//! dirty or collide with a new texture's. `tex::retire`'s own forgets are
//! then no-ops (both are idempotent).
//!
//! # Call sites
//!
//! `create_heap` and `allocate_upload` count ([`note_heap`],
//! [`note_allocate_upload`], D2); `Drop for Resource` calls
//! [`Textures::release`] under vk; [`title_entry`] drains the dead queue at
//! `ExecuteCommandLists` and `hand_out_resource` (the `Create*` calls).
//! [`attach`] (through [`register`]) gives the table its card and installs
//! the release hook.
//!
//! # Residency (WP-20b; the design note is `vk/wp20b-design-2026-12-02.md`)
//!
//! A texture may hold only some of its levels ([`tex::Texture::first_level`]).
//! [`Textures::residency_step`] (from [`title_entry`], next to `drain_dead`,
//! never on the watcher; budget [`StepBudget`]) grows and shrinks them with
//! victory-vk's two-phase swap (`mem/residency.rs`):
//!
//! - **Phase 1** (`TexCard::swap_prepare`, then `TexCard::swaps_begin`): a
//!   new image, and a card item that copies the levels both hold and uploads
//!   the new ones from title memory. A step queues its phase 1s into a
//!   [`SwapBatch`] and begins them all on **one** item at its end
//!   (vk-residency-batch; `VICTORY_VK_RESID_BATCH=0`: one item each). The
//!   step keeps a [`Pending`] with the item's epoch `E_copy`. No lock of
//!   ours is held across the calls.
//! - **Phase 2**, a later pass, once `TexCard::reached(E_copy)`:
//!   1. the texture's image is swapped ([`VkTexture::swap_image`]);
//!   2. `TexCard::repoint(key, &VkTexture)`: every slot that names the
//!      texture is re-decoded against the new image, with new views taken
//!      through the view cache (never the old image's);
//!   3. `last = submitted()`, read after the re-point, stored in the old
//!      image ([`TexImage`]); the step lets go of it. The old image retires
//!      when its last holder does (a list that recorded against it holds a
//!      snapshot, `vklist::Held`): the final drop pushes it on the dead queue
//!      and [`Textures::drain_dead`] calls `TexCard::retire_replaced(old,
//!      max(last, the holders' `used_until`))`: its cached views and the image;
//!   4. the dirty set of the new image is made (below) and
//!      `policy.set_resident`.
//! - **The dirty-set rule.** The hook uploads title writes to whichever image
//!   the texture names when it runs, so some of its uploads to the *old*
//!   image are not in what the copy carries. Every hook call has a sequence
//!   number (`hook_seq`); phase 1 reads the counter *before* the card call
//!   (which reads `submitted()`), so every call numbered up to it is a
//!   release already handed, whose uploads the copy waits for. The pending
//!   entry is made before the card call; hook calls numbered above `seq0`
//!   note the subresources they handled into its window ([`Pending::window`]),
//!   before they take the image. At the swap the new image's outstanding set
//!   is the old image's outstanding set (`table.pending[id]`: not-done
//!   subresources count) ∪ the window ∪ what phase 1 itself left not done, and
//!   goes into `table.pending[id]` so the next release uploads it to the new
//!   image. (Phase 1 is never deferred for held releases: holds are common.)
//! - **Release while pending:** the pending entry is dropped and its new image
//!   retires at the release's `last` (`retire_replaced`); the old (current)
//!   image retires through the dead queue as before. A phase 2 that finds its
//!   texture released does the same itself.
//! - **Candidates, not a scan.** [`Textures::note_use`] (P5's recorder, at
//!   record time) puts a texture that is not fully resident into the grow set,
//!   deduped by [`VkTexture`]'s flag; `policy.to_grow_among` takes the set.
//!   Shrink candidates are `policy.pick_evictions` (the shrink that frees the
//!   most first, among textures not named for `EVICT_MIN_AGE` frames; oldest
//!   stamp breaks ties; one swap per texture), asked for only when
//!   `TexCard::pressure()` says the budget is over its line.
//! - **Locks:** `resid` (the grow set and the pending list) is a leaf like
//!   `DeadQueue::q`: map operations only, never across a card call or a drop
//!   of the last Arc.
//! - **Switch:** `VICTORY_VK_RESIDENCY=1` enables the step in [`title_entry`]
//!   and, with it, everything below (off until a house run shows a VRAM
//!   saving, the wall not worse and a clean picture).
//!
//! # Residency able to go live (WP-M17; `vk/wp-m17-residency-live-2026-12-02.md`)
//!
//! Three feeds drive the step (switch above; each is a no-op without it):
//!
//! - **Presence** (`vk_tex/presence.rs`): the title streams its own textures,
//!   so the levels it has *mapped* are the levels to hold. Created at the
//!   present run (`TexCard::presence` then `tex::create_present`); xmem's maps
//!   and unmaps queue the textures over them (`Engine::presence_changed`); the
//!   step recomputes those only, grows at once when finer levels are mapped
//!   (no stamp gate), shrinks when they are unmapped after
//!   [`presence::SHRINK_FRAMES`] frames (a remap that comes first cancels it).
//!   Grows go through [`StepBudget`]'s item, time and byte caps; the backlog
//!   is counted and logged (once a second at most).
//! - **Budget** (`vk_tex/feed.rs`): the device-local heap's
//!   `VK_EXT_memory_budget` figures, read at most every 250 ms, through the
//!   watermarks (`VICTORY_VK_RES_HIGH`/`_LOW`, default 90 % and 84 %,
//!   `victory_mem::Watermarks::DEFAULT`): above
//!   high the pressure is usage minus low; a grow needs usage plus its bytes
//!   at or under low. A pressure shrink's bytes stay counted as freed for a
//!   second after it finishes (the reading is not instant).
//! - **Use** ([`note_use`]): vkdesc's slot writes and a list's holds stamp the
//!   policy lock-free. **A stamp means "last named"** (a slot write, a
//!   re-write seen unchanged, a list hold, a title map of the texture's
//!   pages), not "last sampled": a bindless slot written once and sampled for
//!   hundreds of frames keeps an old stamp. So pressure eviction does not
//!   order by age alone: the shrink that frees the most comes first, among
//!   textures older than `EVICT_MIN_AGE`, and age breaks ties. A title map
//!   of a texture's pages stamps it too.
//!
//! # Stale superseded textures (WP-M28; `vk/mem-M28-stale-superseded.md`)
//!
//! `VICTORY_VK_TEX_STALE=1` (off: nothing below runs). A texture the audit
//! flagged superseded, sampled only, never a copy source ([`VkTexture::
//! note_copy_src`]) and named by no heap slot goes **stale** when the release
//! hook finds it dirty ([`Textures::go_stale`], in `visit` and `defer`): its
//! source is not guarded again, its dirty and pending subresources are
//! dropped. A slot that names it again ([`on_named`], from vkdesc, after its
//! reverse-map lock is let go) makes it live: guard re-armed, every
//! subresource queued in `table.pending`. The state is `VkTexture::stale`, a
//! lock of its own; the order is stale → vkdesc's reverse map and stale →
//! `table` (never the other way, never `cur` written meanwhile).
//!
//! The vk texture of a resource is made lazily at its first use by the
//! recorder or the descriptor code (P3, P5):
//! `global().get_or_create(TexKey::Resource(this as usize), &desc.plain(),
//! data)`. R04's `PLACED_TEXTURES` already maps `(address, normalised desc)`
//! to one resource, so a placed texture is keyed by that resource too
//! ([`placed_key`] and `TexKey::Placed` stay for a caller with no resource).

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex, MutexGuard, Once, OnceLock, RwLock, Weak};
use std::time::Duration;

use ash::vk;
use victory_decode::texture::{Desc, source_layout};
use victory_mem::{GpuEpoch, Range, TextureId};
use victory_vk::mem::residency::{Prepared, Swap};
use victory_vk::mem::staging::Ticket;
use victory_vk::tex;

use crate::vk_heap::SourceClass;

/// The textures of each source class logged in full (WP-M20a).
const CLASS_LOGGED: u32 = 16;

pub(crate) mod alias_watch;
mod audit;
mod calm;
mod class_c;
pub(crate) mod class_c_refresh;
mod clobber;
mod dead_drain;
mod eager_super;
mod feed;
mod h31;
mod id_map;
pub(crate) mod mips;
mod res_skip;
pub(crate) use alias_watch::alias_watch_tick;
mod presence;
mod retire;
pub(crate) mod sparse_dup;
mod stream_write;
pub(crate) mod twin;
use presence::Grow;

mod describe;
pub(crate) use describe::*;
mod key;
pub(crate) use key::*;
mod card;
pub(crate) use card::*;
mod image;
pub(crate) use image::*;
mod texture;
pub(crate) use texture::*;
mod table;
pub(crate) use table::*;
mod walk;
use walk::*;
mod hook_stats;
use hook_stats::*;
mod counts;
pub(crate) use counts::*;
mod stale;
pub(crate) use stale::*;
mod reup_hash;
pub(crate) use reup_hash::*;
mod swap;
pub(crate) use swap::*;
mod evict;
pub(crate) use evict::*;
mod adopt;
pub(crate) use adopt::*;
mod alias_private;
mod batch;
mod release;
mod release_hook;
mod residency;
mod visit;
pub(crate) use residency::*;
mod entry;
pub(crate) use entry::*;
mod source_log;
pub(crate) use source_log::*;
mod audit_pass;
pub(crate) use audit_pass::*;
mod switches;
pub(crate) use switches::*;
mod shrunk;
pub(crate) use shrunk::*;
mod use_stamps;
pub(crate) use use_stamps::*;

// ---- the process-global instance ----------------------------------------------------------

/// The process-global instance, made on first use.
pub(crate) fn global() -> &'static Arc<Textures> {
    static GLOBAL: OnceLock<Arc<Textures>> = OnceLock::new();
    GLOBAL.get_or_init(|| Arc::new(Textures::new()))
}

/// Whether this process runs the Vulkan backend (the call sites' `if vk`).
pub(crate) fn active() -> bool {
    crate::backend::on() && (!cfg!(test) || crate::backend::vk_if_made().is_some())
}

/// Call site (`create_heap`), under vk only.
pub fn note_heap(bytes: u64) {
    register();
    global().note_heap(bytes);
}

/// Call site (`allocate_upload`), under vk only.
pub fn note_allocate_upload(bytes: u64) {
    register();
    global().note_allocate_upload(bytes);
}

/// The frame from which the first 16 textures of each source class are logged
/// in full: `VICTORY_VK_PLANE_LOG_FROM_FRAME` (default 65), the one setting
/// that moves the plane log of vk-lead's list code too. Read here with the
/// same name and default, not through their code.
pub(crate) fn log_from_frame_from_env() -> u32 {
    std::env::var("VICTORY_VK_PLANE_LOG_FROM_FRAME")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(65)
}

/// The backend exists: the table gets its card and the release hook goes in.
pub fn attach(backend: &'static victory_vk::backend::Backend) {
    let t = global();
    if !t.attach(Arc::new(BackendTexCard::new(backend))) {
        tracing::warn!("vk_tex: a card was already attached");
    } else {
        // `BackendTexCard::policy` is this one.
        let _ = POLICY.set(&backend.policy);
    }
    t.set_log_from_frame(log_from_frame_from_env());
    // vk-wave4: the dead queue drains on `vk-dead-drain`, off the title's
    // threads (`VICTORY_VK_DEAD_ASYNC=0`: on the title entries, as before).
    if dead_drain::on_from_env() && t.start_dead_drain() {
        tracing::info!("vk_tex: the dead queue drains on vk-dead-drain (VICTORY_VK_DEAD_ASYNC)");
    }
    // vk-tex-sup-reup-opt: the eager stale decisions on their own thread.
    if t.stale_on.load(Relaxed) && t.start_eager_worker() {
        tracing::info!(
            "vk_tex: eager stale decisions on vk-eager-stale (VICTORY_VK_TEX_EAGER_SUPER)"
        );
    }
    if residency_on() {
        t.set_presence(true);
        if let Some(n) = presence::shrink_frames_from_env() {
            t.set_shrink_frames(n);
        }
    }
    // WP-M21: the first device loss logs the host-memory and texture-source
    // lines (victory-vk's `sync::set_loss_hook`).
    crate::vk_hostmem::install_loss_hook();
    // vk-w24a: the fault note carries the graveyard's scan.
    if victory_vk::desc::grave::on() {
        crate::vklist::register_fault_note();
    }
    if !backend.set_release_hook(t.release_hook()) {
        tracing::warn!("vk_tex: the release hook was already set; textures will not re-upload");
    }
    // H24 Cut 1: each release's memory half starts the ring's write-watch
    // drain on `vk-ring-ww` (`vram_home::ring_ww_async`).
    victory_vk::submit::set_ring_prefetch_hook(crate::vram_home::ring_prefetch_kick);
}

/// Registers [`attach`] with `on_vk_engine` once (the call-site functions
/// call it first, so a texture made before the engine exists is not lost).
pub fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        global();
        crate::backend::on_vk_engine(|_| {
            if let Some(backend) = crate::backend::vk() {
                attach(backend);
            }
        });
    });
}

#[cfg(test)]
mod tests;
