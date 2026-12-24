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

// ---- the description ------------------------------------------------------

/// Why a texture has no `Source` (or no texture at all), counted under its
/// own reason (D3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum NoSource {
    /// An XOR swizzle or MSAA (render targets and depth, which the card
    /// writes): `record_upload` could not detile it.
    NotAddressable,
    /// More than one plane (depth-stencil).
    Planes,
    /// 3-D with more than one slab: a mip is not one byte range.
    #[allow(dead_code)]
    Slabs,
    /// The layout library has none for the description. A texture is still
    /// made (from the description alone) when its extents are valid;
    /// never the packed `footprint` size as a layout.
    NoLayout,
    /// A buffer: there is no image to make ([`texture_desc`] returns it as
    /// the error).
    Buffer,
}

impl NoSource {
    #[allow(dead_code)]
    pub(crate) const ALL: [NoSource; 5] = [
        NoSource::NotAddressable,
        NoSource::Planes,
        NoSource::Slabs,
        NoSource::NoLayout,
        NoSource::Buffer,
    ];

    /// Index into the counters' per-reason array (the order of [`ALL`]).
    pub(crate) fn index(self) -> usize {
        self as usize
    }
}

/// The title's description as a `tex::TextureDesc` (D3), for the texture at
/// title address `address`.
///
/// - `dxgi` is the PC format of the title's (`victory_decode::format::
///   pc_format`: console 118-120 are 45-47); extent, layers and samples are
///   the layout's; **mips are the layout's resolved count** (never 0).
/// - 1-D: height 1. 3-D: `layers` 1, `extent.depth` the depth.
/// - `usage` from `desc.flags` (the low bits only; the title's flags carry
///   console bits above them): [`usage_of`].
/// - `source` is `Some(Source { address, tiling: layout.swizzle,
///   subresources })` unless a reason holds (checked in this order:
///   not addressable, planes, slabs), and then `None` with the reason.
///
/// `Err(NoSource::Buffer)`: a buffer. A description with no layout but
/// non-zero extents that fit `u32` and explicit mips is
/// `Ok((desc, Some(NoSource::NoLayout)))` with `source: None` (the card then
/// decides: an unknown format fails in `tex::create`). `Err(NoSource::
/// NoLayout)`: no layout and nothing to make an image from (zero or
/// oversize extents, or mips 0, which only a layout resolves).
pub(crate) fn texture_desc(
    desc: &Desc,
    address: u64,
) -> Result<(tex::TextureDesc, Option<NoSource>), NoSource> {
    use victory_formats::texture::Dimension;
    if desc.dimension == victory_decode::texture::BUFFER {
        return Err(NoSource::Buffer);
    }
    // The format the host has (`fmt::from_dxgi` takes the PC number: the
    // console's 16-bit depth with stencil, 118-120, is 45-47 there).
    let dxgi = image_dxgi(desc.flags, victory_decode::format::pc_format(desc.format));
    let mut usage = usage_of(desc.flags, dxgi);
    // Main 12-04 (runs 1271-1272): the title reads textures it made with
    // deny-shader-resource through shader views anyway (the D3D12 driver
    // lets it); without SAMPLED those views were refused and read as 0 -
    // among them, it seems, the depth ScreenProbes_TemporalResolve gates
    // on, so all indirect light was lost.
    if desc.flags & 8 != 0 && sample_denied() {
        usage |= vk::ImageUsageFlags::SAMPLED;
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
            tracing::info!(
                flags = desc.flags,
                dxgi,
                width = desc.width,
                height = desc.height,
                "vk: a deny-shader-resource texture made sampled (VICTORY_VK_SAMPLE_DENIED; first 16)"
            );
        }
    }
    let samples = |n: u32| match n {
        1 | 2 | 4 | 8 | 16 | 32 | 64 => Ok(vk::SampleCountFlags::from_raw(n)),
        _ => Err(NoSource::NoLayout),
    };
    let Some(s) = source_layout(desc) else {
        // No layout: the description alone, if it can make an image.
        let image_type = match desc.dimension {
            2 => vk::ImageType::TYPE_1D,
            3 => vk::ImageType::TYPE_2D,
            4 => vk::ImageType::TYPE_3D,
            _ => return Err(NoSource::NoLayout),
        };
        let width = u32::try_from(desc.width).map_err(|_| NoSource::NoLayout)?;
        let slices = u32::from(desc.depth_or_array_size);
        if width == 0 || desc.height == 0 || slices == 0 || desc.mip_levels == 0 {
            return Err(NoSource::NoLayout);
        }
        let three_d = image_type == vk::ImageType::TYPE_3D;
        let td = tex::TextureDesc {
            dxgi,
            image_type,
            extent: vk::Extent3D {
                width,
                height: if image_type == vk::ImageType::TYPE_1D {
                    1
                } else {
                    desc.height
                },
                depth: if three_d { slices } else { 1 },
            },
            mips: u32::from(desc.mip_levels),
            layers: if three_d { 1 } else { slices },
            samples: samples(desc.sample_count.max(1))?,
            usage,
            source: None,
        };
        return Ok((td, Some(NoSource::NoLayout)));
    };
    let image_type = match s.dimension {
        Dimension::Tex1d => vk::ImageType::TYPE_1D,
        Dimension::Tex2d => vk::ImageType::TYPE_2D,
        Dimension::Tex3d => vk::ImageType::TYPE_3D,
    };
    // A stand-in format (`image_dxgi`) has texels of another width than the
    // title's memory: the card writes it, nothing uploads it.
    let stood_in = dxgi != victory_decode::format::pc_format(desc.format)
        && victory_decode::format::STAND_INS
            .iter()
            .any(|&(f, to)| f == victory_decode::format::pc_format(desc.format) && to == dxgi);
    // Main 12-12 (a crash in the detile of a 128x1 texture at
    // 0x10000000b, read 64 KiB past a small class A block into reserved
    // memory): the card takes a texture's base in 256-byte units, so a base
    // off that grid is no texture the title's memory holds (0x100000001,
    // 0x100000008 in the same run): nothing is read for it.
    let off_grid = address % 256 != 0;
    if off_grid {
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
            tracing::warn!(
                address = format_args!("{address:#x}"),
                "vk: a texture whose base is off the card's 256-byte grid: made without a source, nothing read"
            );
        }
    }
    let why = if !s.addressable || stood_in || off_grid {
        Some(NoSource::NotAddressable)
    } else if s.planes > 1 {
        Some(NoSource::Planes)
    } else {
        None
    };
    let source = why.is_none().then(|| tex::Source {
        address,
        tiling: s.swizzle,
        subresources: s.subresources.clone(),
    });
    let td = tex::TextureDesc {
        dxgi,
        image_type,
        extent: vk::Extent3D {
            width: s.width,
            height: if image_type == vk::ImageType::TYPE_1D {
                1
            } else {
                s.height
            },
            depth: s.depth,
        },
        mips: s.mips,
        layers: s.layers,
        samples: samples(s.samples)?,
        usage,
        source,
    };
    Ok((td, why))
}

/// r1w (runs 1148/1149: a depth clear wrote at card address 0, on an image
/// the depth log never named): the image format of a title texture. A
/// depth-stencil resource (flag bit 1) of `R32_TYPELESS` (39) or
/// `R16_TYPELESS` (53), the usual depth buffer that is also read as
/// `R32_FLOAT`/`R16_UNORM`, was made in the colour member of its family
/// (`fmt::from_dxgi`), so its D32/D16 depth view and clears named a colour
/// image. It is made as `D32_FLOAT` (40) / `D16_UNORM` (55) instead; its
/// shader views read the depth plane (`vkdesc::plane_of`: 40/41, 55/56).
pub(crate) fn image_dxgi(flags: u32, dxgi: u32) -> u32 {
    // r1z2 A/B (main, run 1153): `VICTORY_VK_TYPELESS_DEPTH=0` keeps the
    // typeless formats (colour images), as before r1w.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on =
        *ON.get_or_init(|| std::env::var("VICTORY_VK_TYPELESS_DEPTH").map_or(true, |v| v != "0"));
    // Main 12-03 (Neon's review; run 1231: the sun's tiled cascade shadow
    // mask, 2560x1440 B5G5R5A1, is written as unordered access, and NVIDIA
    // has no storage for A1R5G5B5: every write dropped, all shadowed): a
    // 16-bit colour or R9G9B9E5 texture the card renders to or writes as
    // unordered access is made in the D3D12 path's stand-in (`STAND_INS`:
    // 86/115 -> 28 RGBA8, 67 -> 10 RGBA16F); its views name it too
    // (`vkdesc::view_dxgi`). `VICTORY_VK_STAND_INS=0`: off.
    // Main 12-13 (run 2242: `id=2121`, a 2560x1440 B4G4R4A4 render target,
    // flags 0xc00001, was A4R4G4B4 on vk, which NVIDIA cannot render to:
    // 7,473 draws and 989 clears skipped as `UnrenderableTarget`): the
    // render-target bit (1) takes the stand-in too, as the comment above
    // always said. R9G9B9E5 (67) keeps its own format here.
    if flags & 5 != 0 && matches!(dxgi, 86 | 115) && stand_ins_on() {
        return 28;
    }
    if flags & 2 == 0 || !on {
        return dxgi;
    }
    match dxgi {
        39 => 40,
        53 => 55,
        _ => dxgi,
    }
}

/// Whether [`image_dxgi`] gives 16-bit colour storage textures their
/// RGBA8 stand-in (`VICTORY_VK_STAND_INS`, on; `=0` off).
pub(crate) fn stand_ins_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_STAND_INS").map_or(true, |v| v != "0"))
}

/// Whether textures the title made with deny-shader-resource are still
/// made sampled (`VICTORY_VK_SAMPLE_DENIED`, on; `=0` off): see
/// [`texture_desc`].
pub(crate) fn sample_denied() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_SAMPLE_DENIED").map_or(true, |v| v != "0"))
}

/// `ImageUsageFlags` for the title's resource flags: sampled unless bit 3
/// (deny shader resource); bit 0 colour attachment (render target); bit 1
/// depth-stencil attachment; bit 2 storage (unordered access). The copy
/// bits are `tex::create`'s.
pub(crate) fn usage_of(flags: u32, dxgi: u32) -> vk::ImageUsageFlags {
    let mut usage = vk::ImageUsageFlags::empty();
    if flags & 8 == 0 {
        usage |= vk::ImageUsageFlags::SAMPLED;
    }
    if flags & 1 != 0 {
        usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    if flags & 2 != 0 {
        usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    }
    // A depth/stencil image can't be a storage image on the card (D24S8 and
    // D32S8 with STORAGE: VK_ERROR_FORMAT_NOT_SUPPORTED), and vkdesc refuses
    // UAV views of depth anyway: the title's UAV flag on one is dropped.
    if flags & 4 != 0 && !is_depth_stencil(flags, dxgi) {
        usage |= vk::ImageUsageFlags::STORAGE;
    }
    usage
}

/// Whether an image of these title `flags` and (PC) `dxgi` format is a
/// depth/stencil image: the depth/stencil attachment bit, or a format with a
/// depth or stencil aspect.
pub(crate) fn is_depth_stencil(flags: u32, dxgi: u32) -> bool {
    flags & 2 != 0
        || victory_vk::fmt::from_dxgi(dxgi).is_some_and(|f| {
            f.aspect
                .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
        })
}

// ---- keys -----------------------------------------------------------------

/// What a texture is looked up by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TexKey {
    /// R01 / R03: the resource object (its address, as `PLACED_TEXTURES`
    /// stores resources).
    Resource(usize),
    /// R04: a texture the title placed at an address, by address and
    /// description words ([`placed_key`]).
    Placed { address: u64, desc: [u32; 14] },
    /// A streamed texture under a handle of the engine hooks
    /// ([`mips`]: a mip handle, or a loaded texture's).
    Handle(u64),
}

/// The R04 key. Words 1 and 13 of the description are the filler of its
/// layout (what the title's stack held): zeroed, as `texture_at_asked` does,
/// unless `keep_filler` (`VICTORY_PLACED_FILLER=1`).
pub(crate) fn placed_key(address: u64, desc: &[u32; 14], keep_filler: bool) -> TexKey {
    let mut desc = *desc;
    if !keep_filler {
        desc[1] = 0;
        desc[13] = 0;
    }
    TexKey::Placed { address, desc }
}

// ---- the card seam ----------------------------------------------------------

/// Where `record_upload` records: the release hook's device and command
/// buffer. `device` is `None` only in the CPU tests (a fake card ignores it).
pub(crate) struct Rec<'a> {
    pub device: Option<&'a ash::Device>,
    pub cb: vk::CommandBuffer,
}

/// What the textures need from the Vulkan side. [`BackendTexCard`] is the
/// real one; the tests implement a fake.
pub(crate) trait TexCard: Send + Sync + 'static {
    /// `tex::create_present` (prelude transition and engine watch included):
    /// the image holds the levels the title has `present` (WP-M17); `None`
    /// is every level (residency off, or a texture it does not follow).
    fn create(
        &self,
        id: TextureId,
        desc: &tex::TextureDesc,
        present: Option<&[bool]>,
    ) -> Result<tex::Texture, String>;
    /// Wave 10: [`create`] with optional physical-page keys for render-target
    /// aliasing (`VICTORY_VK_ALIAS_TARGETS`, default on).
    fn create_aliased(
        &self,
        id: TextureId,
        desc: &tex::TextureDesc,
        present: Option<&[bool]>,
        _alias_keys: Option<&[(usize, usize)]>,
    ) -> Result<tex::Texture, String> {
        self.create(id, desc, present)
    }
    /// `tex::retire`: views and heap slots first, the image and its place
    /// after `last`.
    fn retire(&self, t: tex::Texture, last: GpuEpoch);
    /// [`Self::retire`] of several textures, each after its own `last`
    /// (vk-desc-sync-fast: the real card takes their heap slots out of the
    /// view cache's index in one pass, `tex::retire_many`).
    fn retire_batch(&self, ts: Vec<(tex::Texture, GpuEpoch)>) {
        for (t, last) in ts {
            self.retire(t, last);
        }
    }
    /// `tex::record_upload_ring` into the hook's command buffer. Returns the
    /// subresources not done (card-owned or unmapped pages, ring full) and
    /// whether this call's own ring take was refused for room (WP-M23b: the
    /// walk stops on it; other ring users' refusals don't count).
    fn record_upload(
        &self,
        rec: &Rec<'_>,
        t: &tex::Texture,
        subresources: &[u32],
        tickets: &mut Vec<Ticket>,
    ) -> Result<tex::Uploaded, String>;
    /// Whether this card supports two-phase parallel/batched texture uploads
    /// (`prepare_upload` + `emit_uploads`). Fake test cards leave this false.
    fn supports_batch_upload(&self) -> bool {
        false
    }
    /// Phase 1 of a batched upload: CPU/staging prep without touching `cb`.
    fn prepare_upload(
        &self,
        _t: &tex::Texture,
        _subresources: &[u32],
        _hash: Option<tex::HashPlan<'_>>,
    ) -> Result<tex::PreparedUpload, String> {
        Err("batched upload not supported on this card".into())
    }
    /// Phase 2 of a batched upload: emit all GPU detiles + copies with one
    /// set of barriers for the whole batch.
    fn emit_uploads(
        &self,
        _rec: &Rec<'_>,
        _batch: &[tex::PreparedUpload],
        _tickets: &mut Vec<Ticket>,
    ) {
    }
    /// `submit.handle().submitted()`: takes the submitter's lock.
    fn submitted(&self) -> GpuEpoch;
    /// Whether `image`'s creation transition is still queued in the prelude
    /// (no batch has recorded it): a swap waits (WP-20b).
    fn prelude_queued(&self, image: vk::Image) -> bool;
    /// Stops the engine watching `id`'s title range and the residency
    /// policy tracking it (`engine.textures.forget`, `policy.forget`), at
    /// Release: the title memory may be freed and reused long before the
    /// deferred `tex::retire`, whose own forgets are then no-ops. Takes no
    /// submitter lock. Default: nothing (a card without an engine).
    fn forget_watch(&self, id: TextureId) {
        let _ = id;
    }

    /// WP-M20a: texture `id` was made with its source at `address`, `bytes`
    /// long: which kind of title memory that is
    /// (`vk_heap::register_texture`: the watched kinds also join the set the
    /// CPU-write harvest reads). Default: unknown.
    fn register_source(&self, id: u64, address: u64, bytes: u64) -> SourceClass {
        let _ = (id, address, bytes);
        SourceClass::Unhomed
    }

    /// WP-M20a: texture `id` is released or gone: its range leaves the
    /// harvest (idempotent). Takes no submitter lock.
    fn forget_source(&self, id: u64) {
        let _ = id;
    }

    // ---- WP-M20b: texture-source guards ----

    /// Guards the title bytes of `id`'s `source` against the CPU's writes
    /// (`Engine::guard_texture_source`): a store to class B memory that
    /// nothing else watches marks the texture, and the release hook uploads
    /// it. Returns whether it is guarded (class B only). Takes the engine's
    /// `protect` lock and guard table, no submitter lock.
    fn guard_source(&self, id: TextureId, source: &tex::Source) -> bool {
        let _ = (id, source);
        false
    }

    /// Guards `id`'s source again (`Engine::rearm_texture_source`), **before**
    /// any byte of it is read for an upload: a store before the re-arm is in
    /// the read, one after faults and marks the texture again (the engine's
    /// `guard/watch.rs`). Runs under the submitter's lock (the release hook):
    /// `st` → `protect` → the guard table, the order `arm` has.
    fn rearm_source(&self, id: TextureId) {
        let _ = id;
    }
    /// H32: [`Self::rearm_source`] for every texture of `ids` at once
    /// (`Engine::rearm_texture_sources`: one guard-table hold, no protect
    /// shard when nothing is due, one OS call), with the same contract:
    /// before any byte of any of them is read. Default: one by one.
    fn rearm_sources(&self, ids: &[TextureId]) {
        for &id in ids {
            self.rearm_source(id);
        }
    }
    /// H32: whether the batched walk re-arms each batch's textures at once,
    /// before its turns (`VICTORY_VK_TEX_REARM_OPT`, the engine's). Default:
    /// no (each turn re-arms its own).
    fn rearm_batch_on(&self) -> bool {
        false
    }
    /// Remove a stale texture from the engine's texture-extent index and write
    /// guards so remaps and writes to overlapping live textures stop producing
    /// phantom `dirty_textures` marks.
    fn pause_source(&self, _id: TextureId) {}
    /// Re-register a woken stale texture in the engine's texture-extent index
    /// and write guards.
    fn resume_source(&self, id: TextureId, _source: &tex::Source) {
        self.rearm_source(id);
    }

    /// Ends the guard of `id` (`Engine::unguard_texture_source`): at Release
    /// (the title memory may be reused before the deferred retire) and again
    /// at the retire (a texture dropped without a Release). Idempotent.
    fn unguard_source(&self, id: TextureId) {
        let _ = id;
    }

    /// The engine's counters of the guards (zero without an engine).
    fn source_counters(&self) -> victory_mem::guard::TexSourceCounters {
        victory_mem::guard::TexSourceCounters::default()
    }

    /// Which of `rest` (subresources `record_upload` did not do) have a page
    /// of their bytes with nothing mapped (`tex::unmapped_subresources`,
    /// lock-free): they are not retried. Default: none.
    fn unmapped(&self, t: &tex::Texture, rest: &[u32]) -> Vec<u32> {
        let _ = (t, rest);
        Vec::new()
    }

    /// Marks `id`'s whole source for upload at the next submission
    /// (`Engine::mark_texture` over its extent): the title may have written
    /// the bytes before the texture existed, and nothing else would ever
    /// upload them. Returns the source bytes marked (0: nothing to mark).
    /// Takes the engine's `carry` lock only.
    fn mark_source(&self, id: TextureId, source: &tex::Source) -> u64 {
        let _ = (id, source);
        0
    }

    // ---- WP-20b: residency ----

    /// The residency policy (the backend's): use stamps, `wanted`,
    /// `to_grow_among`, `pick_evictions`, `set_resident`. The step reads and
    /// writes it; it takes only its own internal lock.
    fn policy(&self) -> &victory_mem::resid::ResidencyPolicy;

    /// Bytes of texture levels to give back now (`Budget::headroom`'s
    /// `pressure`: above the high watermark, usage minus the low one): 0 = no
    /// pressure, so no shrink. Takes no submitter lock.
    fn pressure(&self) -> u64;

    // ---- WP-M17: residency able to go live ----

    /// Which levels of `desc` the title has present now (`tex::presence`:
    /// every 64 KiB page of the level's source range mapped); `None` for a
    /// texture residency does not follow (no source, a render or storage
    /// usage). Lock-free reads of the page table.
    fn presence(&self, desc: &tex::TextureDesc) -> Option<Vec<bool>> {
        let _ = desc;
        None
    }

    /// WP-M23 (the budget audit): which levels have every page of their
    /// source mapped, for any texture with a source (`presence` leaves out the
    /// ones residency does not follow). `None` without a source or an engine.
    /// Lock-free reads of the page table.
    fn levels_present(&self, desc: &tex::TextureDesc) -> Option<Vec<bool>> {
        let _ = desc;
        None
    }

    /// WP-M25 (read only, the audit): per `(key, texture id)`, how many
    /// descriptor-heap slots name that texture now (`vkdesc::slots_naming`).
    /// An answer of another length than the question means "not known".
    /// Default: not known.
    fn slots_naming(&self, keys: &[(TexKey, u64)]) -> Vec<u32> {
        let _ = keys;
        Vec::new()
    }

    /// Reads title memory at `at` (`class_c_refresh`'s looks); false when a
    /// page of it is not readable now. Default: not readable.
    fn read_title(&self, at: u64, to: &mut [u8]) -> bool {
        let _ = (at, to);
        false
    }

    /// The textures xmem's maps and unmaps touched since the last call
    /// (`Engine::take_presence_changed`).
    fn take_presence_changed(&self) -> Vec<TextureId> {
        Vec::new()
    }

    /// Turns the engine's presence feed on or off (it queues only while on).
    fn presence_feed(&self, on: bool) {
        let _ = on;
    }

    /// Bytes a grow may add now: the device-local heap's low watermark minus
    /// its usage (`Budget::headroom`'s `room`); `u64::MAX` without a budget
    /// figure. Takes no submitter lock.
    fn grow_room(&self) -> u64 {
        u64::MAX
    }

    /// The last budget reading, for the counters (zero without one).
    fn reading(&self) -> feed::Reading {
        feed::Reading::default()
    }

    /// The frame the step's hysteresis counts in (`frame::current()`).
    fn frame(&self) -> u32 {
        0
    }

    /// Milliseconds on a monotonic clock (the ledger of shrinks in flight).
    fn now_ms(&self) -> u64 {
        feed::now_ms()
    }

    /// Phase 1's first half (vk-residency-batch): a new image of `t`'s
    /// texture holding levels `first..` (`Residency::prepare_grow` when
    /// `first < t.first_level`, `prepare_shrink` when above; with `mv`,
    /// `prepare_relocate`: the same levels in another place). Allocates
    /// (the arena's lock), never takes the submitter's; no card item. `t`
    /// is not touched.
    fn swap_prepare(&self, t: &tex::Texture, first: u32, mv: bool) -> Result<Prepared, String>;

    /// Phase 1's second half for every job (`Residency::begin`): **one**
    /// copy item (one `st`, one `vkQueueSubmit2`) for all of them, each
    /// swap's `E_copy` its epoch. One result per job, in order; a job that
    /// failed had its new image destroyed or retired. Nothing of ours held.
    fn swaps_begin(&self, jobs: Vec<(&tex::Texture, Prepared)>) -> Vec<Result<Swap, String>>;

    /// Like [`Self::swaps_begin`] for immutable mip-streaming batches whose
    /// source/old images are already complete and never written by graphics/compute.
    fn swaps_begin_mips(&self, jobs: Vec<(&tex::Texture, Prepared)>) -> Vec<Result<Swap, String>> {
        self.swaps_begin(jobs)
    }

    /// Whether every queue has reached `e` (the copy item's `E_copy`).
    /// Takes no submitter lock (`wait_epoch(e, 0)`).
    fn reached(&self, e: GpuEpoch) -> bool;

    /// vk-fix-slot-audit: `vkdesc::prepare_views` for a swap of `key`'s
    /// texture onto `new`: makes now every view [`Self::repoint`] would write
    /// into the slots naming the key, and returns how many it made (0: each
    /// existed). Phase 2 re-points only once everything submitted before
    /// those views were made has finished (`Pending::views_gate`): a list in
    /// flight reads a slot a re-point wrote, and a view made after the list
    /// was submitted is not one it can read (NVIDIA: the index's previous
    /// texture header, which may name a freed image; runs 1846-1850).
    fn prepare_views(
        &self,
        key: TexKey,
        image: vk::Image,
        desc: &tex::TextureDesc,
        first_level: u32,
        twinned: bool,
    ) -> usize;

    /// `vkdesc::repoint(key, t)`: every heap slot that names the texture
    /// `key` is re-decoded against `t.texture()` (the new image: the swap
    /// has been made), the views taken through the view cache (new views for
    /// the new image, never the old image's); a key it does not know (a
    /// released texture) is a no-op. Runs on a title thread, no `st`; the
    /// slots it writes are the title's, so a list in flight that reads one
    /// sees the old or the new descriptor: the old image is valid until
    /// `last`, the new one's views only for lists submitted after they were
    /// made (vk-fix-slot-audit: [`Self::prepare_views`] first, and the
    /// re-point once those lists are done).
    fn repoint(&self, key: TexKey, t: &VkTexture);

    /// Phase 2's end and release-while-pending: `old` was replaced (or is a
    /// pending image of a released texture) and is retired at `last`: its
    /// cached views (`ViewCache::forget_image`) and the image and its place.
    /// No engine or policy forget (the texture, if it lives, keeps both).
    fn retire_replaced(&self, old: tex::Texture, last: GpuEpoch);

    /// The image arena's draining blocks (`ImageArena::pick_drain`), picked
    /// anew; empty when the arena's slack is small. Main 12-04.
    fn drain_blocks(&self) -> Vec<u32> {
        Vec::new()
    }

    /// VRAM reclaim #1: for each of `places`, whether freeing it gives
    /// memory back to the driver (`ImageArena::frees_memory`: a dedicated
    /// block, or the last place of its block). One arena lock for all.
    /// Default: none does.
    fn frees_memory(&self, places: &[victory_vk::mem::image_arena::ImagePlace]) -> Vec<bool> {
        vec![false; places.len()]
    }

    /// Magenta fix (12-08, `vk_alias_own::readers_on`): an image of `t`'s
    /// description off the alias pool, with the plain creation transition
    /// and zero fill queued in the prelude (as any new texture's). Its
    /// contents are not `t`'s: `t` read another target's bytes anyway.
    fn create_private(&self, t: &tex::Texture) -> Result<tex::Texture, String> {
        let _ = t;
        Err("no private images on this card".into())
    }

    /// The engine hooks' images ([`mips`]): an image of `desc` holding
    /// levels `first..` off the arena (`tex::create_levels`: no watch, no
    /// policy). With `prelude`, its creation transition is queued for the
    /// next release (an image its first upload fills: a loaded texture's);
    /// without, the residency item that fills it makes it.
    fn handle_image(
        &self,
        id: TextureId,
        desc: &tex::TextureDesc,
        first: u32,
        prelude: bool,
    ) -> Result<tex::Texture, String> {
        let _ = (id, desc, first, prelude);
        Err("no handle images on this card".into())
    }

    /// Waits up to `timeout_ns` for every queue to reach `e`; whether it has.
    fn wait_reached(&self, e: GpuEpoch, timeout_ns: u64) -> bool {
        let _ = timeout_ns;
        self.reached(e)
    }

    /// vk-w20a: keeps the view cache's safe serial moving when no gate is
    /// read for a while (`vkdesc::w20a_tick`; the adopt step calls it).
    fn w20a_tick(&self) {}
}

/// The real card, over the process's backend.
pub(crate) struct BackendTexCard {
    backend: &'static victory_vk::backend::Backend,
    /// The device-local heap's budget, read at most every 250 ms.
    feed: feed::BudgetFeed,
    /// The gpu tests' frame clock (`u64::MAX`: the process's `frame::current`).
    #[cfg(test)]
    frame_override: AtomicU64,
    /// The gpu tests' own title heap (the real card otherwise uses the
    /// process-global one).
    #[cfg(test)]
    pub(crate) sources: OnceLock<Arc<crate::vk_heap::Heap>>,
}

impl BackendTexCard {
    pub(crate) fn new(backend: &'static victory_vk::backend::Backend) -> BackendTexCard {
        BackendTexCard {
            backend,
            feed: feed::BudgetFeed::new(
                Box::new(move || victory_vk::mem::budget(&backend.dev)),
                feed::BudgetFeed::marks_from_env(),
            ),
            #[cfg(test)]
            frame_override: AtomicU64::new(u64::MAX),
            #[cfg(test)]
            sources: OnceLock::new(),
        }
    }

    /// A test's own frame number for the presence shrink's hysteresis.
    #[cfg(test)]
    pub(crate) fn set_frame(&self, frame: u32) {
        self.frame_override.store(u64::from(frame), Relaxed);
    }
}

impl TexCard for BackendTexCard {
    fn create(
        &self,
        id: TextureId,
        desc: &tex::TextureDesc,
        present: Option<&[bool]>,
    ) -> Result<tex::Texture, String> {
        let b = self.backend;
        tex::create_present(
            &b.dev, &b.images, &b.prelude, &b.engine, &b.policy, id, desc, present,
        )
        .map_err(|e| e.to_string())
    }
    fn create_aliased(
        &self,
        id: TextureId,
        desc: &tex::TextureDesc,
        present: Option<&[bool]>,
        alias_keys: Option<&[(usize, usize)]>,
    ) -> Result<tex::Texture, String> {
        let b = self.backend;
        tex::create_present_aliased(
            &b.dev,
            &b.images,
            Some(&b.sparse),
            &b.prelude,
            &b.engine,
            &b.policy,
            id,
            desc,
            present,
            alias_keys,
            // Alias fix (12-08): with takeovers on, a pooled image's first
            // claim discards it ahead of its first use, so it gets no
            // creation transition (a write of its tiles at an arbitrary
            // point, over other targets' live data).
            crate::vk_alias_own::on(),
        )
        .map_err(|e| e.to_string())
    }
    fn presence(&self, desc: &tex::TextureDesc) -> Option<Vec<bool>> {
        tex::presence(&self.backend.engine, desc)
    }
    fn levels_present(&self, desc: &tex::TextureDesc) -> Option<Vec<bool>> {
        let src = desc.source.as_ref()?;
        Some(
            self.backend
                .engine
                .levels_present(src.address, &src.subresources, desc.mips),
        )
    }
    fn slots_naming(&self, keys: &[(TexKey, u64)]) -> Vec<u32> {
        crate::vkdesc::slots_naming(keys)
    }
    fn read_title(&self, at: u64, to: &mut [u8]) -> bool {
        crate::title_mem::read_into(at as *const u8, to)
    }
    fn take_presence_changed(&self) -> Vec<TextureId> {
        self.backend.engine.take_presence_changed()
    }
    fn presence_feed(&self, on: bool) {
        self.backend.engine.presence.set_on(on);
    }
    fn grow_room(&self) -> u64 {
        // Wave D (`VICTORY_VK_TEX_GROW_PRIORITY`): up to the grow line
        // between the watermarks, not only under the low one.
        let r = self.feed.poll(feed::now_ms());
        victory_vk::mem::grow_reserve::grow_room(&r.budget, &self.feed.marks(), r.headroom.room)
    }
    fn reading(&self) -> feed::Reading {
        self.feed.poll(feed::now_ms())
    }
    fn frame(&self) -> u32 {
        #[cfg(test)]
        {
            let f = self.frame_override.load(Relaxed);
            if f != u64::MAX {
                return f as u32;
            }
        }
        crate::frame::current() as u32
    }
    fn retire(&self, t: tex::Texture, last: GpuEpoch) {
        let b = self.backend;
        // A texture released before any batch flushed its creation
        // transition: the transition goes with it. If a batch already
        // recorded it, that batch may have been handed after `last` was
        // read: retire after it too (rung 1, run 1114).
        let last = if b.prelude.forget_image(t.image) {
            last
        } else {
            last.max(&b.submit.handle().submitted())
        };
        tex::retire(
            t,
            &b.dev,
            &b.views,
            &b.heap,
            &b.images,
            &b.engine,
            &b.policy,
            b.submit.retire(),
            last,
        );
    }
    fn retire_batch(&self, ts: Vec<(tex::Texture, GpuEpoch)>) {
        if !retire_batch_on() {
            for (t, last) in ts {
                self.retire(t, last);
            }
            return;
        }
        let b = self.backend;
        // As `retire`, each texture's `last` first (its prelude transition).
        let ts = ts
            .into_iter()
            .map(|(t, last)| {
                let last = if b.prelude.forget_image(t.image) {
                    last
                } else {
                    last.max(&b.submit.handle().submitted())
                };
                (t, last)
            })
            .collect();
        tex::retire_many(
            ts,
            &b.dev,
            &b.views,
            &b.heap,
            &b.images,
            &b.engine,
            &b.policy,
            b.submit.retire(),
        );
    }
    fn record_upload(
        &self,
        rec: &Rec<'_>,
        t: &tex::Texture,
        subresources: &[u32],
        tickets: &mut Vec<Ticket>,
    ) -> Result<tex::Uploaded, String> {
        let b = self.backend;
        let Some(d) = rec.device else {
            return Err("record_upload without a device".into());
        };
        tex::record_upload_ring(d, rec.cb, &b.staging, &b.engine, t, subresources, tickets)
            .map_err(|e| e.to_string())
    }
    fn supports_batch_upload(&self) -> bool {
        true
    }
    fn prepare_upload(
        &self,
        t: &tex::Texture,
        subresources: &[u32],
        hash: Option<tex::HashPlan<'_>>,
    ) -> Result<tex::PreparedUpload, String> {
        let b = self.backend;
        // Class B on the card (`VICTORY_VK_CLASS_B_GPU_DETILE`): the
        // dispatches go into the `emit_uploads` command buffer, on this device.
        let gpu = tex::gpu_detile_ready(&b.dev.device);
        tex::prepare_upload_ring_planned(&b.staging, &b.engine, gpu, t, subresources, hash)
            .map_err(|e| e.to_string())
    }
    fn emit_uploads(
        &self,
        rec: &Rec<'_>,
        batch: &[tex::PreparedUpload],
        tickets: &mut Vec<Ticket>,
    ) {
        if let Some(d) = rec.device {
            tex::emit_uploads(d, rec.cb, batch, tickets);
        }
    }
    fn submitted(&self) -> GpuEpoch {
        // vk-w20a: every gate read notes the views made before it.
        crate::vkdesc::w20a_gate_read(|| self.backend.submit.handle().submitted())
    }
    fn w20a_tick(&self) {
        let h = self.backend.submit.handle();
        crate::vkdesc::w20a_tick(|| h.submitted(), |e| h.reached(e));
    }
    fn prelude_queued(&self, image: vk::Image) -> bool {
        self.backend.prelude.queued(image)
    }
    fn forget_watch(&self, id: TextureId) {
        self.backend.engine.textures.forget(id);
        self.backend.policy.forget(id);
    }
    fn register_source(&self, id: u64, address: u64, bytes: u64) -> SourceClass {
        #[cfg(test)]
        if let Some(h) = self.sources.get() {
            return h.register_texture(id, address, bytes);
        }
        crate::vk_heap::register_texture(id, address, bytes)
    }
    fn forget_source(&self, id: u64) {
        #[cfg(test)]
        if let Some(h) = self.sources.get() {
            return h.forget_texture(id);
        }
        crate::vk_heap::forget_texture(id)
    }
    fn guard_source(&self, id: TextureId, source: &tex::Source) -> bool {
        // T3.2: class B is guarded; class C is registered for the card-side
        // refresh under `VICTORY_VK_CLASS_C_TEX=copy` (`vk_tex/class_c.rs`).
        class_c::guard(&self.backend.engine, id, source)
    }
    fn rearm_source(&self, id: TextureId) {
        self.backend.engine.rearm_texture_source(id);
    }
    fn rearm_sources(&self, ids: &[TextureId]) {
        self.backend.engine.rearm_texture_sources(ids);
    }
    fn rearm_batch_on(&self) -> bool {
        self.backend.engine.rearm_opt_on()
    }
    fn pause_source(&self, id: TextureId) {
        self.backend.engine.textures.forget(id);
        self.backend.engine.unguard_texture_source(id);
    }
    fn resume_source(&self, id: TextureId, source: &tex::Source) {
        let start = source.subresources.iter().map(|s| s.0).min();
        let end = source.subresources.iter().map(|s| s.0 + s.1).max();
        if let (Some(start), Some(end)) = (start, end) {
            self.backend.engine.textures.watch(
                id,
                Range {
                    start: source.address + start,
                    end: source.address + end,
                },
            );
        }
        self.guard_source(id, source);
    }
    fn unmapped(&self, t: &tex::Texture, rest: &[u32]) -> Vec<u32> {
        tex::unmapped_subresources(&self.backend.engine, t, rest)
    }
    fn mark_source(&self, id: TextureId, source: &tex::Source) -> u64 {
        let start = source.subresources.iter().map(|s| s.0).min();
        let end = source.subresources.iter().map(|s| s.0 + s.1).max();
        let bytes: u64 = source.subresources.iter().map(|s| s.1).sum();
        match (start, end) {
            (Some(start), Some(end)) if bytes > 0 => {
                self.backend.engine.mark_texture(
                    id,
                    Range {
                        start: source.address + start,
                        end: source.address + end,
                    },
                );
                bytes
            }
            _ => 0,
        }
    }
    fn unguard_source(&self, id: TextureId) {
        self.backend.engine.unguard_texture_source(id);
    }
    fn source_counters(&self) -> victory_mem::guard::TexSourceCounters {
        self.backend.engine.texture_source_counters()
    }
    fn policy(&self) -> &victory_mem::resid::ResidencyPolicy {
        &self.backend.policy
    }
    fn pressure(&self) -> u64 {
        // WP-M17: the device-local heap's budget (VK_EXT_memory_budget, and
        // the WDDM figure when it is smaller), through the watermarks.
        self.feed.poll(feed::now_ms()).headroom.pressure
    }
    fn swap_prepare(&self, t: &tex::Texture, first: u32, mv: bool) -> Result<Prepared, String> {
        let b = self.backend;
        let handle = b.submit.handle();
        let cx = victory_vk::mem::residency::ResidencyCtx {
            dev: &b.dev,
            arena: &b.images,
            views: &b.views,
            heap: &b.heap,
            retire: b.submit.retire(),
            ring: &b.staging,
            engine: &b.engine,
            policy: &b.policy,
            run: &handle,
        };
        let r = b.residency.lock().unwrap_or_else(|e| e.into_inner());
        if mv {
            r.prepare_relocate(&cx, t)
        } else if first < t.first_level {
            r.prepare_grow(&cx, t, first)
        } else {
            r.prepare_shrink(&cx, t, first)
        }
        .map_err(|e| e.to_string())
    }
    fn swaps_begin(&self, jobs: Vec<(&tex::Texture, Prepared)>) -> Vec<Result<Swap, String>> {
        let b = self.backend;
        let handle = b.submit.handle();
        let cx = victory_vk::mem::residency::ResidencyCtx {
            dev: &b.dev,
            arena: &b.images,
            views: &b.views,
            heap: &b.heap,
            retire: b.submit.retire(),
            ring: &b.staging,
            engine: &b.engine,
            policy: &b.policy,
            run: &handle,
        };
        let r = b.residency.lock().unwrap_or_else(|e| e.into_inner());
        r.begin_with_after(&cx, jobs, true)
            .into_iter()
            .map(|s| s.map_err(|e| e.to_string()))
            .collect()
    }
    fn swaps_begin_mips(&self, jobs: Vec<(&tex::Texture, Prepared)>) -> Vec<Result<Swap, String>> {
        let b = self.backend;
        let handle = b.submit.handle();
        let cx = victory_vk::mem::residency::ResidencyCtx {
            dev: &b.dev,
            arena: &b.images,
            views: &b.views,
            heap: &b.heap,
            retire: b.submit.retire(),
            ring: &b.staging,
            engine: &b.engine,
            policy: &b.policy,
            run: &handle,
        };
        let r = b.residency.lock().unwrap_or_else(|e| e.into_inner());
        r.begin_with_after(&cx, jobs, false)
            .into_iter()
            .map(|s| s.map_err(|e| e.to_string()))
            .collect()
    }
    fn reached(&self, e: GpuEpoch) -> bool {
        let r = self.backend.submit.handle().reached(e);
        if r {
            crate::vkdesc::w20a_reached(e);
        }
        r
    }
    fn prepare_views(
        &self,
        key: TexKey,
        image: vk::Image,
        desc: &tex::TextureDesc,
        first_level: u32,
        twinned: bool,
    ) -> usize {
        crate::vkdesc::prepare_views(key, image, desc, first_level, twinned)
    }
    fn repoint(&self, key: TexKey, t: &VkTexture) {
        // Every slot that names the key is decoded again against
        // `t.texture()` (the new image; the first-level offset of the views
        // is vkdesc's), the view cache's index moved first.
        crate::vkdesc::repoint(key, t);
    }
    fn retire_replaced(&self, old: tex::Texture, last: GpuEpoch) {
        let b = self.backend;
        let handle = b.submit.handle();
        let cx = victory_vk::mem::residency::ResidencyCtx {
            dev: &b.dev,
            arena: &b.images,
            views: &b.views,
            heap: &b.heap,
            retire: b.submit.retire(),
            ring: &b.staging,
            engine: &b.engine,
            policy: &b.policy,
            run: &handle,
        };
        let r = b.residency.lock().unwrap_or_else(|e| e.into_inner());
        r.retire_replaced(&cx, old, last);
    }
    fn drain_blocks(&self) -> Vec<u32> {
        let (slack_mb, fill) = drain_marks();
        self.backend
            .images
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pick_drain(slack_mb << 20, fill, DRAIN_BLOCKS)
    }
    fn frees_memory(&self, places: &[victory_vk::mem::image_arena::ImagePlace]) -> Vec<bool> {
        let a = self
            .backend
            .images
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        places.iter().map(|p| a.frees_memory(p)).collect()
    }
    fn create_private(&self, t: &tex::Texture) -> Result<tex::Texture, String> {
        let b = self.backend;
        let new =
            tex::create_levels(&b.dev, &b.images, t.id, &t.desc, 0).map_err(|e| e.to_string())?;
        b.prelude
            .add_image(new.image, alias_aspect(new.desc.dxgi), true);
        Ok(new)
    }
    fn handle_image(
        &self,
        id: TextureId,
        desc: &tex::TextureDesc,
        first: u32,
        prelude: bool,
    ) -> Result<tex::Texture, String> {
        let b = self.backend;
        let new =
            tex::create_levels(&b.dev, &b.images, id, desc, first).map_err(|e| e.to_string())?;
        if prelude {
            // Every level is uploaded: no zero fill (a block format has none).
            b.prelude
                .add_image(new.image, alias_aspect(new.desc.dxgi), false);
        }
        Ok(new)
    }
    fn wait_reached(&self, e: GpuEpoch, timeout_ns: u64) -> bool {
        let r = self
            .backend
            .submit
            .handle()
            .wait_epoch(e, timeout_ns)
            .unwrap_or(true);
        if r {
            crate::vkdesc::w20a_reached(e);
        }
        r
    }
}

/// Blocks drained at once.
const DRAIN_BLOCKS: usize = 8;
/// How often the drain set is picked again, ms.
pub(crate) const DRAIN_PICK_MS: u64 = 500;

/// `VICTORY_VK_DRAIN=<slack MB>,<fill %>` (e.g. 256,40; off by default:
/// runs 1319/1320/1323 device lost, an invalid read in a draw after ~7-16k
/// moves, with the emptied blocks quarantined 5 s too; 1321 with them kept
/// had none. Something still reads a moved image's old memory.) The arena's
/// free bytes in standard blocks above which its emptiest blocks under
/// <fill %> full are drained.
fn drain_marks() -> (u64, u64) {
    static M: OnceLock<(u64, u64)> = OnceLock::new();
    *M.get_or_init(|| {
        let v = std::env::var("VICTORY_VK_DRAIN").unwrap_or_default();
        let mut it = v.split(',').map(|s| s.trim().parse::<u64>().ok());
        let slack = it.next().flatten().unwrap_or(0);
        let fill = it.next().flatten().unwrap_or(40);
        (slack, fill)
    })
}

/// Whether the drain is on (`VICTORY_VK_DRAIN=0` turns it off).
fn drain_on() -> bool {
    drain_marks().0 > 0
}

// ---- the texture and its dead queue ---------------------------------------------

/// An image whose last Arc dropped, waiting for the card's retire.
struct Dead {
    tex: tex::Texture,
    /// The epoch stored at Release (a current image) or at the re-point (a
    /// replaced one); `None` if it never was (the drain then reads
    /// `submitted()`).
    last: Option<GpuEpoch>,
    /// The latest epoch any holder said it would use the image until
    /// ([`TexImage::used_until`]): the retire is at the later of the two.
    until: GpuEpoch,
    /// A swap replaced it (`TexCard::retire_replaced`: the texture lives on,
    /// so no engine or policy forget) rather than the texture dying.
    replaced: bool,
}

/// Images to retire. `q` is a leaf lock (see the module doc).
#[derive(Default)]
pub(crate) struct DeadQueue {
    /// Oldest first: a bounded drain ([`Textures::drain_dead`]) takes from
    /// the front.
    q: Mutex<std::collections::VecDeque<Dead>>,
    /// Textures' images in `q` (the counter; `created == live + dead_depth +
    /// retired`).
    depth: AtomicU64,
    /// Replaced images in `q`.
    depth_replaced: AtomicU64,
    /// Textures made whose current image has not dropped yet.
    live: AtomicU64,
}

impl DeadQueue {
    /// vk-repoint-res-cut: a replaced image no list ever named (a swap's new
    /// image whose texture was released meanwhile) queued with no `last`:
    /// the drain reads `submitted()` after taking it, which is after
    /// everything that came before this push.
    fn push_replaced(&self, tex: tex::Texture) {
        lock(&self.q).push_back(Dead {
            tex,
            last: None,
            until: GpuEpoch::default(),
            replaced: true,
        });
        self.depth_replaced.fetch_add(1, Relaxed);
    }
}

/// One image of a texture, shared: `VkTexture` holds the current one, and a
/// list (P5) holds the snapshot it recorded against, so the image outlives a
/// swap until the last list that names it is done (WP-20b). The final drop
/// pushes the image on the dead queue (a leaf lock: it may run under the
/// submitter's lock) and nothing else; [`Textures::drain_dead`] retires it.
///
/// Derefs to the `tex::Texture`.
pub(crate) struct TexImage {
    /// `Some` until `drop`.
    tex: Option<tex::Texture>,
    /// Set once: at Release for the image current then, at the re-point for a
    /// replaced one.
    last: OnceLock<GpuEpoch>,
    /// What holders asked for: raised, never lowered ([`TexImage::used_until`]).
    until: [AtomicU64; 3],
    /// Set at the re-point; also tells `drop` which counters to move.
    replaced: AtomicBool,
    dead: Arc<DeadQueue>,
    /// On the alias pool: its id and tiles there, for the per-tile
    /// ownership of `vk_alias_own` (main 12-07).
    alias: Option<crate::vk_alias_own::Alias>,
    /// Re-upload content hashes (main 12-07, [`reup_hash_on`]): per
    /// subresource, the digest of the title bytes this image was last given
    /// by the hook, kept only while nothing else could have changed them.
    /// Per image, not per texture: a residency swap's new image starts with
    /// none (its levels came from a copy, or are still to be uploaded), and
    /// an upload into an image a swap has just replaced never lands here for
    /// the new one. A leaf lock.
    hashes: Mutex<Vec<(u32, u64)>>,
    /// vk-reup-narrow: per subresource of more than one stripe, the stripe
    /// hashes behind its digest in `hashes` ([`tex::Narrow`]); kept and let
    /// go with it ([`settle_stripes`]), and also let go when an upload asked
    /// for the subresource and did not do it (its marks went with that ask).
    /// A leaf lock, never held with `hashes`.
    stripes: Mutex<Vec<(u32, Vec<u64>)>>,
    /// vk-tex-super-and-res-opt (`clobber`'s rule 3): the subresources the
    /// hook has given this image (uploaded, or found already held by hash).
    /// Per image, as `hashes`: a swap's new image starts with none. A leaf
    /// lock.
    filled: Mutex<BTreeSet<u32>>,
}

impl TexImage {
    fn new(tex: tex::Texture, dead: Arc<DeadQueue>) -> Arc<TexImage> {
        let alias = (tex.place.block == victory_vk::mem::image_arena::ALIAS_BLOCK)
            .then(|| victory_vk::mem::image_arena::alias_tiles(tex.place.offset))
            .flatten()
            .map(|tiles| {
                crate::vk_alias_own::Alias::new(
                    tex.place.offset,
                    tiles,
                    alias_aspect(tex.desc.dxgi),
                )
            });
        Arc::new(TexImage {
            tex: Some(tex),
            last: OnceLock::new(),
            until: Default::default(),
            replaced: AtomicBool::new(false),
            dead,
            alias,
            hashes: Mutex::new(Vec::new()),
            stripes: Mutex::new(Vec::new()),
            filled: Mutex::new(BTreeSet::new()),
        })
    }

    /// Its id and tiles on the alias pool, if it is on it.
    pub(crate) fn alias(&self) -> Option<&crate::vk_alias_own::Alias> {
        self.alias.as_ref()
    }

    /// A holder (a list that recorded against this image) will use it until
    /// `e` (the epoch it is submitted at, or any later one it knows): the
    /// final drop retires at the later of this and the stored `last`. Lock
    /// free; callable under the submitter's lock.
    pub(crate) fn used_until(&self, e: GpuEpoch) {
        for (slot, v) in self.until.iter().zip(e.0) {
            slot.fetch_max(v, Relaxed);
        }
    }

    /// The re-point is done and `last` was read after it: from here on this
    /// image is a replaced one (the texture names another).
    fn replace_at(&self, last: GpuEpoch) {
        let _ = self.last.set(last);
        self.replaced.store(true, Relaxed);
    }

    /// vk-repoint-res-cut: [`Self::replace_at`] without reading `last` here:
    /// the re-point is done, and the image's final drop (this caller's, or a
    /// later list's) queues it with no `last` (unless a Release stored one),
    /// so the drain reads `submitted()` once it has taken it out of the
    /// queue: after the re-point, so at or after the epoch the caller would
    /// have read.
    fn replace_later(&self) {
        self.replaced.store(true, Relaxed);
    }

    /// The epoch stored at Release or at the re-point, if any.
    pub(crate) fn last(&self) -> Option<GpuEpoch> {
        self.last.get().copied()
    }
}

/// The aspects a discard of an alias-pool image of host format `dxgi` names.
fn alias_aspect(dxgi: u32) -> vk::ImageAspectFlags {
    match dxgi {
        40 | 55 => vk::ImageAspectFlags::DEPTH,
        20 | 45 => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

impl std::ops::Deref for TexImage {
    type Target = tex::Texture;
    fn deref(&self) -> &tex::Texture {
        self.tex.as_ref().expect("a live image holds its texture")
    }
}

impl Drop for TexImage {
    /// Pushes `(image, last, until)` on the dead queue and does nothing else:
    /// no other lock, no card call. May run under the submitter's lock.
    fn drop(&mut self) {
        let Some(tex) = self.tex.take() else {
            return;
        };
        let replaced = self.replaced.load(Relaxed);
        let until = GpuEpoch(std::array::from_fn(|i| self.until[i].load(Relaxed)));
        lock(&self.dead.q).push_back(Dead {
            tex,
            last: self.last.get().copied(),
            until,
            replaced,
        });
        if replaced {
            self.dead.depth_replaced.fetch_add(1, Relaxed);
        } else {
            self.dead.depth.fetch_add(1, Relaxed);
            self.dead.live.fetch_sub(1, Relaxed);
        }
    }
}

/// One vk texture. Shared by `Arc`: the table's (the frontend's), and one
/// per list that names it (P5).
pub(crate) struct VkTexture {
    /// From a never-reused counter.
    id: u64,
    /// What the table knows it by: `repoint` names the texture by it.
    key: TexKey,
    /// The image lists name now; replaced only by [`VkTexture::swap_image`]
    /// (WP-20b phase 2). Its final drop (here or in a list's snapshot) is
    /// what puts it on the dead queue. The lock is a leaf: held for a clone
    /// or a swap, nothing else.
    cur: RwLock<Arc<TexImage>>,
    /// Wave 23: raw handle of `cur.image`, readable lock-free by `texture_view_fast`.
    cur_image: AtomicU64,
    /// T2.1b: [`VkTexture::swap_image`] calls so far (bumped before the
    /// image changes). XLAT-2's texture entries keep it with the image they
    /// wrote: a swap (even one back to a reused handle) drops them.
    swaps: AtomicU32,
    /// `cur`'s `first_level`, readable without the lock (`note_use`'s test
    /// "not fully resident").
    first: AtomicU32,
    /// In the grow set ([`Textures::note_use`]): the dedupe flag. Cleared
    /// when the step takes the texture out of the set.
    queued: AtomicBool,
    /// Set once, at Release ([`Textures::release`]).
    last: OnceLock<GpuEpoch>,
    dead: Arc<DeadQueue>,
    /// WP-M20a: where the source bytes were when the texture was made.
    class: SourceClass,
    /// WP-M20a: the subresources the hook has uploaded (to tell a first
    /// upload from a re-upload). A leaf lock, taken under the submitter's.
    uploaded: Mutex<BTreeSet<u32>>,
    /// Number of times this texture has been re-uploaded after its first
    /// upload; once `>= 4`, hot `sampled_only` textures coalesce same-frame
    /// re-uploads (`VICTORY_VK_TEX_COALESCE_FRAME=1`) to avoid mid-frame
    /// write-guard fault storms and 3x/frame uploads (e.g. Bink video planes).
    reup_count: AtomicU32,
    /// Frame index when this texture last uploaded bytes.
    last_upload_frame: AtomicU32,
    /// Set when a same-frame re-upload was deferred without calling
    /// `rearm_source`, so the next frame's upload re-arms BEFORE reading bytes.
    needs_rearm: AtomicBool,
    /// Re-upload hash gate ([`hash_gate`]): hashed re-uploads in a row that
    /// skipped nothing (the bytes really changed each time). Reset by a skip.
    hash_misses: AtomicU32,
    /// W39-1 ([`stream_write`]): the wasted-hash streak, or the bypass run
    /// under way.
    stream_write: AtomicU32,
    /// vk-dirty-stripe-upload ([`partial_offer`]): hashed changes in a row
    /// that were offered the image's stripes but changed too much to go in
    /// part (staged whole after a read of their own). Reset by a partial
    /// upload.
    partial_dense: AtomicU32,
    /// WP-M25: a newer live texture's source overlapped this one's at the
    /// last audit pass (`Textures::audit` sets it; the hook counts the marks
    /// and uploads that land on such textures).
    superseded: AtomicBool,
    /// Superseded AND named by zero descriptor heap slots at the last audit
    /// pass (cleared immediately on `on_named_with`). Required before
    /// `pause_source` can silence a texture's watch/guard, because `on_named`
    /// only fires when a slot transitions 0 -> 1.
    superseded_unslotted: AtomicBool,
    /// vk-tex-super-and-res-opt (`res_skip`): newer textures covered its
    /// whole source at the last audit pass (`audit::Item::covered`).
    covered_whole: AtomicBool,
    /// vk-tex-super-and-res-opt: the frame it was made in (`clobber`'s rule
    /// 4 compares an older texture's last naming with it).
    born: u32,
    /// vk-tex-sup-reup-opt (`vk_tex/eager_super.rs`): flagged superseded
    /// when a newer texture over its source was made, with the audit pass
    /// counter then (+1; 0: not, or the audit has seen it since).
    eager_gen: AtomicU32,
    /// In the eager stale-decision queue (its dedupe).
    eager_queued: AtomicBool,
    /// Frame of its last eager ask (0: never): a re-ask at a later overlap
    /// waits [`eager_super`]'s gap from it.
    eager_asked: AtomicU32,
    /// A newer texture with the same source range and shape superseded it
    /// (diagnostics: the 10 s split's `sup_same_mb`).
    sup_same: AtomicBool,
    /// A residency swap of it may be in flight (set with its `resid.pending`
    /// entry, under `resid`; cleared under `resid` by the hook's window note
    /// when it finds none): the note takes `resid` only when set.
    swap_maybe: AtomicBool,
    /// Main 12-03 (`VICTORY_VK_TEX_SHRINK_SUPERSEDED`): shrunk to its
    /// coarsest level as a superseded texture no slot names; no grow until a
    /// slot names it again ([`on_named`]).
    held_small: AtomicBool,
    /// WP-M28: sampled only at creation (no render, depth or storage usage;
    /// `tex::residency_eligible`).
    sampled_only: bool,
    /// WP-M28: sticky; a copy, resolve or present named the texture. Such a
    /// texture never goes stale (a list re-executed later reads it with no
    /// heap slot to say so).
    copy_src: AtomicBool,
    /// WP-M28: stale (see [`Textures::go_stale`]). Its own lock: the order is
    /// this → vkdesc's reverse map (the decision asks it) and this → `table`,
    /// never `cur` for writing while the map is asked. Held by the decision,
    /// [`Textures::on_named_with`] and `release`.
    stale: Mutex<bool>,
    /// Main 12-04: the colour twins of a depth texture the title writes as
    /// unordered access ([`twin`]).
    twin: Option<Arc<twin::Twin>>,
    /// Of a kind whose GPU writes are copied back into its title memory
    /// (`crate::vk_texback`; `VICTORY_TEXTURE_BACK`), with a source to land
    /// in. Fixed at creation.
    back_kind: bool,
    /// `crate::vk_texback`'s state bits: [`BACK_EXEMPT`], [`BACK_SEEN`].
    back: std::sync::atomic::AtomicU8,
    /// `crate::vk_texback`: the sequence number of the latest execution
    /// carrying a readback of it whose epoch has passed (its landing is
    /// queued or done: a landing of an earlier one is skipped, as the later
    /// one brings newer bytes).
    back_seq: AtomicU64,
    /// A streamed texture under a handle ([`mips`]): never superseded or
    /// stale, its uploads never hashed (no guard or watch to re-upload it).
    handle: bool,
}

/// [`VkTexture::back`]: a texback landing wrote the texture's source where
/// the write watch can't tell it from the title's own stores (class B: the
/// landing is logged like any producer's write, and the drain marks the
/// texture). From then on its dirty re-uploads are skipped
/// ([`Textures::visit`], [`Textures::defer`]): the card is the writer of
/// these textures, and a re-upload would put the landed (older) bytes back
/// over what it wrote since. Class A sources need no exemption: their
/// landing's own write-watch bits are dropped (`vk_heap::own_write`).
const BACK_EXEMPT: u8 = 1;

/// [`VkTexture::back`]: recorded by `crate::vk_texback` once (its first
/// recording logs it).
const BACK_SEEN: u8 = 2;

/// Dirty re-uploads skipped for [`BACK_EXEMPT`] textures, all time.
pub(crate) static BACK_EXEMPT_SKIPS: AtomicU64 = AtomicU64::new(0);

impl VkTexture {
    /// See [`VkTexture::back_kind`].
    #[inline]
    pub(crate) fn texback(&self) -> bool {
        self.back_kind
    }

    /// See [`BACK_EXEMPT`].
    pub(crate) fn set_back_exempt(&self) {
        if self.back.load(Relaxed) & BACK_EXEMPT == 0 {
            self.back.fetch_or(BACK_EXEMPT, Relaxed);
        }
    }

    /// See [`BACK_EXEMPT`].
    pub(crate) fn back_exempt(&self) -> bool {
        self.back.load(Relaxed) & BACK_EXEMPT != 0
    }

    /// See [`BACK_SEEN`]: `true` the first time only.
    pub(crate) fn back_first_seen(&self) -> bool {
        self.back.load(Relaxed) & BACK_SEEN == 0
            && self.back.fetch_or(BACK_SEEN, Relaxed) & BACK_SEEN == 0
    }

    /// See [`VkTexture::back_seq`].
    pub(crate) fn back_seq(&self) -> &AtomicU64 {
        &self.back_seq
    }

    /// Released by the title ([`Textures::release`] stored its `last`).
    pub(crate) fn released(&self) -> bool {
        self.last.get().is_some()
    }
    /// See the field.
    pub(crate) fn twin(&self) -> Option<&Arc<twin::Twin>> {
        self.twin.as_ref()
    }

    /// WP-M28: see the field. A relaxed load first: a texture copied from
    /// every frame pays one load.
    pub(crate) fn note_copy_src(&self) {
        if !self.copy_src.load(Relaxed) {
            self.copy_src.store(true, Relaxed);
        }
    }

    /// WP-M28: see the field.
    pub(crate) fn is_stale(&self) -> bool {
        *lock(&self.stale)
    }

    /// Diagnostic (`VICTORY_VK_SLOT_AUDIT`): (stale, superseded, superseded
    /// and unslotted at the last audit, re-uploads, held small).
    pub(crate) fn stale_state(&self) -> (bool, bool, bool, u32, bool) {
        (
            self.is_stale(),
            self.superseded.load(Relaxed),
            self.superseded_unslotted.load(Relaxed),
            self.reup_count.load(Relaxed),
            self.held_small.load(Relaxed),
        )
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// WP-M25: see the field.
    pub(crate) fn superseded(&self) -> bool {
        !self.handle && self.superseded.load(Relaxed)
    }

    /// WP-M20a: the kind of memory the source bytes lay in at creation.
    pub(crate) fn source_class(&self) -> SourceClass {
        self.class
    }

    pub(crate) fn key(&self) -> TexKey {
        self.key
    }

    /// The engine's id of it (the counter's value; it fits `u32`, or the
    /// create is refused: [`CreateError::IdsExhausted`]).
    pub(crate) fn texture_id(&self) -> TextureId {
        TextureId(u32::try_from(self.id).expect("ids are checked at creation"))
    }

    /// The image now (a snapshot: after a swap the next call returns the new
    /// one). A list takes it once, at record time and keeps the Arc until its
    /// epoch passes (calling [`TexImage::used_until`]): the image then
    /// retires after the list is done with it, whatever swapped meanwhile.
    pub(crate) fn texture(&self) -> Arc<TexImage> {
        self.cur.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Wave 23: current `vk::Image` handle readable lock-free.
    /// vk-repoint-res-cut: `SeqCst` (a plain load on x86), paired with
    /// [`Self::swap_image`]'s store and `vkdesc`'s shard mask: a writer that
    /// reads an old image here has its shard seen by the swap's re-point
    /// (`vkdesc::KEY_SHARDS`); one that reads the new one also sees the new
    /// `cur` (the store comes after its write lock).
    #[inline]
    pub(crate) fn current_image(&self) -> vk::Image {
        vk::Handle::from_raw(self.cur_image.load(std::sync::atomic::Ordering::SeqCst))
    }

    /// T2.1b: see the field (read before the image a translation is made
    /// from: a swap between the two leaves an old count with a new image).
    #[inline]
    pub(crate) fn swap_gen(&self) -> u32 {
        self.swaps.load(Acquire)
    }

    /// The finest level the current image holds (0: every level).
    pub(crate) fn first_level(&self) -> u32 {
        self.first.load(Relaxed)
    }

    /// Phase 2's swap: `new` becomes the image lists name; returns the one it
    /// replaces. The caller re-points, reads `last = submitted()`, calls
    /// `old.replace_at(last)` and drops its Arc: the image retires when the
    /// last list snapshot of it drops too.
    fn swap_image(&self, new: tex::Texture) -> Arc<TexImage> {
        let first = new.first_level;
        let raw_img = vk::Handle::as_raw(new.image);
        let new = TexImage::new(new, self.dead.clone());
        self.swaps.fetch_add(1, AcqRel);
        let old = std::mem::replace(
            &mut *self.cur.write().unwrap_or_else(|e| e.into_inner()),
            new,
        );
        // vk-repoint-res-cut: `SeqCst` ([`Self::current_image`]).
        self.cur_image
            .store(raw_img, std::sync::atomic::Ordering::SeqCst);
        self.first.store(first, Relaxed);
        if first > 0 {
            mark_shrunk(self.texture_id());
        } else {
            // Every level again: `note_use_id`'s `first_level() > 0` test
            // would refuse it, so the filter need not send it there.
            clear_shrunk(self.texture_id());
        }
        old
    }

    /// The epoch stored at Release, if released.
    pub(crate) fn last(&self) -> Option<GpuEpoch> {
        self.last.get().copied()
    }
}

/// One live texture as the audit sees it (WP-M23): its key kind, the extent
/// of its source in title memory, a hash of its description, the image's
/// bytes, and the source bytes of the levels the image holds that have pages
/// the title has unmapped now.
///
/// `full` (`VICTORY_VK_TEX_BUDGET_VERBOSE=1`): also the shape hash and the
/// unmapped-level figures (a page-table read per texture), which only the
/// log line's diagnostic parts use.
fn audit_item(card: Option<&dyn TexCard>, a: &VkTexture, full: bool) -> audit::Item {
    use std::hash::{Hash, Hasher};
    let image = a.texture();
    let d = &image.desc;
    let shape = if full {
        let mut shape = std::collections::hash_map::DefaultHasher::new();
        (
            d.dxgi,
            d.image_type.as_raw(),
            (d.extent.width, d.extent.height, d.extent.depth),
            d.mips,
            d.layers,
            d.samples.as_raw(),
            d.usage.as_raw(),
            d.source.as_ref().map(|s| s.tiling),
        )
            .hash(&mut shape);
        shape.finish()
    } else {
        0
    };
    let res_max_dim = d
        .extent
        .width
        .max(d.extent.height)
        .checked_shr(image.first_level)
        .unwrap_or(1)
        .max(1);
    let mut it = audit::Item {
        id: a.texture_id().0,
        placed: matches!(a.key(), TexKey::Placed { .. }),
        shape,
        image_bytes: image.place.size,
        eligible: tex::residency_eligible(d.usage),
        res_max_dim,
        is_handle: a.handle,
        ..audit::Item::default()
    };
    let Some(src) = &d.source else {
        return it;
    };
    let live = || src.subresources.iter().filter(|s| s.1 > 0);
    let start = live().map(|s| s.0).min();
    let end = live().map(|s| s.0 + s.1).max();
    if let (Some(start), Some(end)) = (start, end) {
        it.source = true;
        it.start = src.address + start;
        it.end = src.address + end;
    }
    if !full {
        return it;
    }
    // The levels the image holds, against the pages the title has mapped.
    let present = card.and_then(|c| c.levels_present(d));
    let mips = d.mips as usize;
    if mips != 0 {
        for (i, &(_, len)) in src.subresources.iter().enumerate() {
            let level = i % mips;
            if level < image.first_level as usize {
                continue;
            }
            it.held_src_bytes += len;
            if present
                .as_ref()
                .is_some_and(|p| p.get(level) == Some(&false))
            {
                it.unmapped_src_bytes += len;
            }
        }
    }
    it
}

/// WP-M25: fills `slots` and `last_use` of the items [`audit::analyse`]
/// marked old (`items[k]` is `live[k]`'s); with `!old_too` (the lean audit,
/// which has no clusters) of the superseded ones only, the ones every
/// decision reads. The slots in one call (the reverse map copies each shard
/// once for a large call, and holds each shard's lock for that copy only);
/// the last uses in chunks, so the policy's lock is held for a few hundred
/// lookups at a time (the title's descriptor writes take it).
fn read_old(card: &dyn TexCard, live: &[Arc<VkTexture>], items: &mut [audit::Item], old_too: bool) {
    const CHUNK: usize = 512;
    let old: Vec<usize> = (0..items.len())
        .filter(|&k| items[k].superseded || (old_too && items[k].old))
        .collect();
    let keys: Vec<(TexKey, u64)> = old.iter().map(|&k| (live[k].key(), live[k].id())).collect();
    let slots = card.slots_naming(&keys);
    let slots_ok = slots.len() == old.len();
    for (c, chunk) in old.chunks(CHUNK).enumerate() {
        let ids: Vec<TextureId> = chunk.iter().map(|&k| live[k].texture_id()).collect();
        let uses = card.policy().last_uses(&ids);
        for (n, &k) in chunk.iter().enumerate() {
            items[k].slots = slots_ok.then(|| slots[c * CHUNK + n]);
            items[k].last_use = uses.get(n).copied().flatten();
        }
    }
}

/// A lock that a panic elsewhere does not make unusable (every update under
/// these is a whole step).
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// ---- the table ----------------------------------------------------------------------

/// Why [`Textures::get_or_create`] made no texture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CreateError {
    /// No image to make (a buffer, or no usable extents): counted under the
    /// reason.
    NoTexture(NoSource),
    /// `tex::create` refused (unknown format, no memory …).
    Card(String),
    /// The id counter passed `u32::MAX` (`TextureId` is 32 bits).
    IdsExhausted,
    /// No card attached yet.
    NotAttached,
    /// A handle of the engine hooks with no image yet ([`mips::texture`]):
    /// its slots are re-pointed when it has one.
    Handle,
}

/// One entry of the key table: the texture, or its creation under way (the
/// first thread creates outside the table lock; the others wait on the cell).
enum Slot {
    Creating(Arc<OnceLock<Result<Arc<VkTexture>, CreateError>>>),
    Ready(Arc<VkTexture>),
}

/// One texture's turn in the release hook's walk: what an earlier release
/// left of it (`subs`), this release's dirty ranges for it, and whether the
/// plan named it dirty (so its source is guarded again before it is read).
struct Work {
    id: TextureId,
    subs: BTreeSet<u32>,
    ranges: Vec<Range>,
    dirty: bool,
}

/// What [`Textures::begin_visit_with`] made of one texture's turn.
enum Begun {
    /// Nothing to upload (released, stale, a texback or card-written
    /// texture, no subresource).
    Skip,
    /// The frame coalescing put these subresources back for a later
    /// release (into `pending`).
    Back(TextureId, BTreeSet<u32>),
    Item(BatchItem),
}

/// One texture of the walk, re-armed and planned ([`Textures::begin_visit`]):
/// ready for its CPU half (`TexCard::prepare_upload`, on any thread), then
/// its card half (`emit_uploads`, on the walk's thread) and its bookkeeping
/// ([`Textures::finish_visit`]). The serial walk and the batched one
/// (`VICTORY_VK_TEX_PAR`) both go through it, so they keep the same rules.
struct BatchItem {
    id: TextureId,
    t: Arc<VkTexture>,
    cur: Arc<TexImage>,
    subs: Vec<u32>,
    /// The plan named it dirty (not only `pending`).
    dirty: bool,
    /// The frame of the walk (`VkTexture::last_upload_frame` takes it).
    cur_frame: u32,
    prev_hashes: Option<Vec<(u32, u64)>>,
    /// How it is hashed (`Some` exactly when `prev_hashes` is).
    mode: Option<tex::HashMode>,
    /// vk-reup-narrow: the subresources hashed only where they were marked.
    narrow: Vec<tex::Narrow>,
    /// vk-dirty-stripe-upload: the image's stripe hashes of the large
    /// subresources asked, when offered ([`partial_offer`]).
    prev_stripes: Vec<(u32, Vec<u64>)>,
    offered: bool,
    /// W39-1: a hashed mode dropped for [`stream_write`] (`mode` is `None`).
    bypass: bool,
}

impl BatchItem {
    fn plan(&self) -> Option<tex::HashPlan<'_>> {
        Some(tex::HashPlan {
            prev: self.prev_hashes.as_deref()?,
            mode: self.mode?,
            stripes: false,
            keep: true,
            narrow: &self.narrow,
            prev_stripes: &self.prev_stripes,
        })
    }

    /// The source bytes asked (the batch prepares the biggest first).
    fn bytes(&self) -> u64 {
        let Some(src) = self.cur.desc.source.as_ref() else {
            return 0;
        };
        self.subs
            .iter()
            .filter_map(|&s| src.subresources.get(s as usize))
            .map(|sub| sub.1)
            .sum()
    }
}

/// What one texture's upload did, for [`Textures::finish_visit`]: from its
/// `PreparedUpload`, or a plain `record_upload` (nothing hashed).
struct VisitOutcome {
    up: tex::Uploaded,
    /// The hash mode it ran in (`None`: not hashed).
    mode: Option<tex::HashMode>,
    fresh_hashes: Vec<(u32, u64)>,
    hash_skipped: Vec<u32>,
    hash_skipped_b: u64,
    after_copy: u32,
    fresh_stripes: Vec<(u32, Vec<u64>)>,
    narrow_bytes: u64,
    narrow_full_bytes: u64,
    /// vk-dirty-stripe-upload: subresources staged in part, the staged
    /// bytes that saved, and changed ones offered but staged whole.
    part_subs: u32,
    part_saved: u64,
    part_dense: u32,
}

impl VisitOutcome {
    /// Takes the results out of `p` (which can still be emitted). `mode`:
    /// the plan's (`None` when it had none).
    fn of(p: &mut tex::PreparedUpload, mode: Option<tex::HashMode>) -> VisitOutcome {
        VisitOutcome {
            up: p.uploaded(),
            mode,
            fresh_hashes: std::mem::take(&mut p.new_hashes),
            hash_skipped: std::mem::take(&mut p.hash_skipped),
            hash_skipped_b: p.hash_skipped_bytes,
            after_copy: p.skipped_after_copy,
            fresh_stripes: std::mem::take(&mut p.stripe_hashes),
            narrow_bytes: p.narrow_bytes,
            narrow_full_bytes: p.narrow_full_bytes,
            part_subs: p.partial_subs,
            part_saved: p.partial_saved_bytes,
            part_dense: p.partial_dense,
        }
    }

    fn plain(up: tex::Uploaded) -> VisitOutcome {
        VisitOutcome {
            up,
            mode: None,
            fresh_hashes: Vec::new(),
            hash_skipped: Vec::new(),
            hash_skipped_b: 0,
            after_copy: 0,
            fresh_stripes: Vec::new(),
            narrow_bytes: 0,
            narrow_full_bytes: 0,
            part_subs: 0,
            part_saved: 0,
            part_dense: 0,
        }
    }
}

/// `emit_uploads` of a batch's prepared uploads in batch order: the runs of
/// plain images with one set of barriers each, an image on the alias pool
/// (`.0`) alone (its memory is shared: its copies are not left unordered
/// against another image's in one barrier pair).
fn emit_grouped(
    card: &dyn TexCard,
    rec: &Rec<'_>,
    ready: Vec<(bool, tex::PreparedUpload)>,
    uploads: &mut Vec<Ticket>,
) {
    let runs = emit_runs(&ready.iter().map(|r| r.0).collect::<Vec<_>>());
    let mut ready = ready.into_iter().map(|r| r.1);
    for run in runs {
        let group: Vec<tex::PreparedUpload> = ready.by_ref().take(run.len()).collect();
        card.emit_uploads(rec, &group, uploads);
    }
}

/// [`emit_grouped`]'s cut of a batch (`aliased[i]`: item `i`'s image is on
/// the alias pool) into consecutive `emit_uploads` calls: an aliased item
/// alone, the plain ones between them together.
fn emit_runs(aliased: &[bool]) -> Vec<std::ops::Range<usize>> {
    let mut runs = Vec::new();
    let mut start = 0;
    for (i, &a) in aliased.iter().enumerate() {
        if a {
            if start < i {
                runs.push(start..i);
            }
            runs.push(i..i + 1);
            start = i + 1;
        }
    }
    if start < aliased.len() {
        runs.push(start..aliased.len());
    }
    runs
}

/// `VICTORY_VK_TEX_PAR`: the release hook's walk prepares batches of
/// textures on the `vk-par` pool (on; `=0`: one texture at a time).
fn tex_par_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEX_PAR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_TEX_PAR").map_or(true, |v| v.trim() != "0"))
}

/// `VICTORY_VK_TEX_PAR_THREADS` (default from the host's topology, 6 on a
/// 12-thread CPU: `victory_mem::cpu`): threads preparing a batch.
fn tex_par_threads() -> usize {
    #[cfg(test)]
    if let Some(n) = TEX_PAR_THREADS_TEST.with(std::cell::Cell::get) {
        return n.max(1);
    }
    crate::cores::threads(victory_mem::cpu::Pool::TexPar)
}

/// `VICTORY_VK_TEX_PAR_BEGIN` (vk-tex-hook-round2): the batched walk runs
/// each texture's whole CPU turn (`begin_visit`, prepare, `finish_visit`)
/// on the pool, the walk's thread only takes items and records the card
/// halves (on; `=0`: begin and finish on the walk's thread, as 12-10).
fn tex_par_begin_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEX_PAR_BEGIN_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_TEX_PAR_BEGIN").map_or(true, |v| v.trim() != "0"))
}

/// `VICTORY_VK_CLASS_A_WC_SCRATCH` (Wave 40-5, on; `=0` off): a class A
/// source in an uncached import (`victory_vk::mem::host_import::uncached_at`)
/// is copied once into cached scratch with streaming loads and hashed and
/// detiled there (`victory_vk::tex`), and a batch's turns over 4 MiB of such
/// a source run on the walk's thread before the pool
/// ([`Textures::run_batch_par`]), so their hash and copy get the pool.
fn class_a_wc_scratch_on() -> bool {
    crate::toggled!("VICTORY_VK_CLASS_A_WC_SCRATCH", on)
}

/// Wave 40-5: a turn whose uncached class A source asks this much or more
/// runs before the batch's pool, on the walk's thread.
const WC_UNNEST_MIN: u64 = 4 << 20;

/// The frame coalescing (`VICTORY_VK_TEX_COALESCE_FRAME`, on): a sampled
/// texture re-uploaded 4+ times and already uploaded this frame is put back
/// for a later frame by its turn ([`Begun::Back`]), with no re-arm and no
/// read (its re-arm waits in `needs_rearm`).
fn coalesces_now(t: &VkTexture) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON
        .get_or_init(|| std::env::var("VICTORY_VK_TEX_COALESCE_FRAME").map_or(true, |v| v != "0"));
    on && t.sampled_only
        && !t.copy_src.load(Relaxed)
        && t.reup_count.load(Relaxed) >= 4
        && t.last_upload_frame.load(Relaxed) == crate::frame::current() as u32
}

/// `VICTORY_VK_TEX_EMIT_OVERLAP` (vk-tex-hook-round2): with
/// [`tex_par_begin_on`], a batch's card halves are recorded by the walk's
/// thread while the pool runs the next batch's turns (on; `=0`: right after
/// the batch's own turns).
fn tex_emit_overlap_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEX_EMIT_OVERLAP_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_TEX_EMIT_OVERLAP").map_or(true, |v| v.trim() != "0")
    })
}

/// `VICTORY_VK_TEX_BATCH` (64): textures a batch takes.
fn tex_batch_max() -> usize {
    #[cfg(test)]
    if let Some(n) = TEX_BATCH_TEST.with(std::cell::Cell::get) {
        return n.max(1);
    }
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_TEX_BATCH")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(64)
            .max(1)
    })
}

/// W42-2 (`VICTORY_VK_TEX_BUDGET_US`, default 8000; `=0` off): the µs a
/// frame's release hook walks may spend in all (the ~23 submissions of a
/// frame share it). Once spent, a walk stops before its next batch (the
/// serial walk: before its next texture). What it leaves waits in `pending`,
/// and the next walk starts where this one stopped (`Table::budget_cursor`).
/// The first walk of a frame always does one batch, so even a single giant
/// texture finishes. Off for the first 600 frames (boot and loading).
fn tex_budget_us() -> u64 {
    static US: OnceLock<u64> = OnceLock::new();
    *US.get_or_init(|| {
        std::env::var("VICTORY_VK_TEX_BUDGET_US")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(8000)
    })
}

/// The frame whose walks [`BUDGET_USED_US`] counts, and their µs so far.
static BUDGET_FRAME: AtomicU64 = AtomicU64::new(0);
static BUDGET_USED_US: AtomicU64 = AtomicU64::new(0);

/// One hook call's share of the frame's budget ([`tex_budget_us`]).
struct WalkBudget {
    /// When the call began; `None`: no budget for this call.
    start: Option<std::time::Instant>,
    limit_us: u64,
    /// What the frame's earlier calls spent.
    used_before: u64,
    /// The frame's first call: it always does one batch.
    first: bool,
    /// A test's budget: over after this many batches.
    #[cfg(test)]
    test_batches: Option<u32>,
    /// H31: a test's mid-batch budget: over once this many turns of a
    /// batch started (read on the caller's thread at `begin`; the pool's
    /// threads see the field).
    #[cfg(test)]
    test_mid: Option<usize>,
}

impl WalkBudget {
    fn begin() -> WalkBudget {
        #[cfg(test)]
        if let Some(n) = TEX_BUDGET_TEST.with(std::cell::Cell::get) {
            return WalkBudget {
                start: Some(std::time::Instant::now()),
                limit_us: u64::MAX,
                used_before: 0,
                first: true,
                test_batches: Some(n),
                test_mid: TEX_BUDGET_MID_TEST.with(std::cell::Cell::get),
            };
        }
        let limit_us = tex_budget_us();
        let frame = crate::frame::current();
        let mut b = WalkBudget {
            start: None,
            limit_us,
            used_before: 0,
            first: false,
            #[cfg(test)]
            test_batches: None,
            #[cfg(test)]
            test_mid: None,
        };
        if limit_us == 0 || frame <= 600 {
            return b;
        }
        if BUDGET_FRAME.swap(frame, Relaxed) != frame {
            BUDGET_USED_US.store(0, Relaxed);
            b.first = true;
        }
        b.used_before = BUDGET_USED_US.load(Relaxed);
        b.start = Some(std::time::Instant::now());
        b
    }

    fn on(&self) -> bool {
        self.start.is_some()
    }

    /// Whether the walk stops before its next batch (or texture), `done`
    /// of them done in this call.
    fn over(&self, done: u32) -> bool {
        let Some(t) = self.start else {
            return false;
        };
        if self.first && done == 0 {
            return false;
        }
        #[cfg(test)]
        if let Some(n) = self.test_batches {
            return done >= n;
        }
        self.used_before + t.elapsed().as_micros() as u64 >= self.limit_us
    }

    /// H31 (`VICTORY_VK_TEX_BUDGET_MID`): whether a batch starts no more
    /// turns, `done` batches done before it in this call and `started` of
    /// its turns started. As [`Self::over`], with the same progress rule:
    /// the frame's first batch always starts its first turn (so every frame
    /// uploads something, however big), and only a budget that is on stops.
    fn over_mid(&self, done: u32, started: usize) -> bool {
        let Some(t) = self.start else {
            return false;
        };
        if self.first && done == 0 && started == 0 {
            return false;
        }
        #[cfg(test)]
        if self.test_batches.is_some() {
            return self.test_mid.is_some_and(|k| started >= k);
        }
        self.used_before + t.elapsed().as_micros() as u64 >= self.limit_us
    }

    /// The call's time, into the frame's.
    fn end(&self) {
        #[cfg(test)]
        if self.test_batches.is_some() {
            return;
        }
        if let Some(t) = self.start {
            BUDGET_USED_US.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        }
    }
}

/// How a batch of the parallel walk ended ([`Textures::run_batch_par`]).
struct BatchEnd {
    /// The staging ring refused room: the walk stops.
    full: bool,
    /// H31: the budget stopped it before every turn started (the walk
    /// stops, as a budget stop between batches).
    mid_stop: bool,
    /// The lowest id of a texture the batch took and never started (put
    /// back for the next walk).
    first_unstarted: Option<TextureId>,
}

/// The walk's next pending texture. `rotate` (a budget is on): the first at
/// or after `*cursor`, else the first (wrapping round), and `*cursor` moves
/// past it, so a walk the budget stops leaves the cursor where the next
/// one starts, and every pending texture gets its turn in id order however
/// often lower ids are marked again. Otherwise the first, as ever.
fn pop_pending(
    pending: &mut BTreeMap<TextureId, BTreeSet<u32>>,
    cursor: &mut u32,
    rotate: bool,
) -> Option<(TextureId, BTreeSet<u32>)> {
    if !rotate {
        return pending.pop_first();
    }
    let at = pending
        .range(TextureId(*cursor)..)
        .next()
        .map(|(id, _)| *id);
    let entry = match at {
        Some(id) => pending.remove_entry(&id),
        None => pending.pop_first(),
    };
    if let Some((id, _)) = &entry {
        *cursor = id.0.wrapping_add(1);
    }
    entry
}

#[cfg(test)]
thread_local! {
    /// W42-2: a test's batch size, and its budget (over after this many
    /// batches; `None`: the env's).
    static TEX_BATCH_TEST: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static TEX_BUDGET_TEST: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    /// H31: with `TEX_BUDGET_TEST`, a batch starts no more turns once this
    /// many started (`WalkBudget::over_mid`; `None`: never).
    static TEX_BUDGET_MID_TEST: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    /// A test's choice of walk (`None`: the env's).
    static TEX_PAR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEX_PAR_THREADS_TEST: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    static TEX_PAR_BEGIN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEX_EMIT_OVERLAP_TEST: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// Wave 40-5: which of a batch's turns count as big uncached class A
    /// ones (`run_batch_par`): 1 every one, 2 every other one (`None`: the
    /// imports and [`WC_UNNEST_MIN`] say).
    static WC_UNNEST_TEST: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    /// Turns this thread took before a batch's pool (Wave 40-5).
    static WC_UNNEST_RAN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

struct TexHookStats {
    calls: AtomicU64,
    batches: AtomicU64,
    items: AtomicU64,
    collect_ns: AtomicU64,
    prep_ns: AtomicU64,
    emit_ns: AtomicU64,
    post_ns: AtomicU64,
    /// The whole walk (either kind), on the submitting thread.
    walk_ns: AtomicU64,
    /// vk-tex-hook-round2: textures a walk began (looked up and live), and
    /// the CPU time (summed over every thread) of their turns' parts:
    /// `begin_visit` (of it, the re-arm and the hash plan), the prepare,
    /// and `finish_visit` (the parallel walk only). Items never started
    /// (the ring refused room).
    visits: AtomicU64,
    begin_cpu_ns: AtomicU64,
    rearm_cpu_ns: AtomicU64,
    plan_cpu_ns: AtomicU64,
    prep_cpu_ns: AtomicU64,
    post_cpu_ns: AtomicU64,
    unstarted: AtomicU64,
    bytes: AtomicU64,
    reup_bytes: AtomicU64,
    super_bytes: AtomicU64,
    hash_skip_bytes: AtomicU64,
    /// Subresource uploads the re-upload hash skipped.
    hash_skip_subs: AtomicU64,
    /// Bytes hashed (skipped or uploaded after all).
    hashed_bytes: AtomicU64,
    /// W39-1 ([`stream_write`]): re-upload visits not hashed because the
    /// texture's hashes kept finding new bytes, and the bytes they staged.
    hash_bypass_n: AtomicU64,
    hash_bypass_bytes: AtomicU64,
    /// vk-reup-narrow: bytes read for [`tex::Narrow`] subresources, their
    /// whole size, and the visits made `First` for it.
    narrow_bytes: AtomicU64,
    narrow_full_bytes: AtomicU64,
    narrow_first: AtomicU64,
    /// vk-dirty-stripe-upload: subresources staged in part, the staged
    /// bytes that saved, and changed ones offered but staged whole (dense).
    part_subs: AtomicU64,
    part_saved: AtomicU64,
    part_dense: AtomicU64,
    /// vk-reup-killer: hook uploads by hash mode (`First`, `Fused`,
    /// `CopyOnly`, none).
    mode_n: [AtomicU64; 4],
    /// Skipped subresources the staging copy found (ring pieces given back).
    after_copy_subs: AtomicU64,
    /// Uploads not hashed because the texture is not sampled-only, the
    /// card wrote it, or its image is on the alias pool.
    gate_not_so: AtomicU64,
    gate_card_wrote: AtomicU64,
    gate_aliased: AtomicU64,
    /// Uploads not hashed because the source is class C (read on the card).
    gate_class_c: AtomicU64,
    /// vk-tex-sup-reup-opt: marks of stale textures dropped by the walk
    /// before a turn; turns the frame coalescing put back; bytes staged
    /// for superseded textures whose newer one had the same range and
    /// shape; and for textures flagged superseded at a creation, not yet
    /// by an audit pass.
    pre_stale: AtomicU64,
    coal_back: AtomicU64,
    sup_same_bytes: AtomicU64,
    sup_eager_bytes: AtomicU64,
    /// Wave 40-5: turns of big uncached class A textures taken on the
    /// walk's thread before the batch's pool ([`Textures::run_batch_par`]).
    wc_unnest: AtomicU64,
    /// W42-2 ([`tex_budget_us`]): walks the budget stopped, and the
    /// textures they left waiting.
    budget_stops: AtomicU64,
    budget_deferred: AtomicU64,
    last_ms: AtomicU64,
    hot: OnceLock<Mutex<HashMap<u32, HotTex>>>,
}

/// One texture's hook uploads in a 10 s split (the `top=` list).
#[derive(Clone, Debug, Default)]
struct HotTex {
    bytes: u64,
    /// Uploads that staged something.
    cnt: u32,
    w: u32,
    h: u32,
    m: u32,
    dxgi: u32,
    so: bool,
    sup: bool,
    unsl: bool,
    /// `SourceClass` index.
    class: u8,
    /// Visits by hash mode (`First`, `Fused`, `CopyOnly`, none).
    modes: [u32; 4],
    /// Subresources skipped by hash, and of them found by their copy.
    skips: u32,
    after_copy: u32,
    /// At the last visit: the miss streak, card-written, aliased.
    misses: u32,
    cw: bool,
    al: bool,
    /// Visits from a dirty mark / from `pending` only.
    dirty: u32,
    pend: u32,
    /// Stripes changed / compared over its hashed misses.
    chg: u64,
    tot: u64,
    /// vk-dirty-stripe-upload: subresources staged in part / offered but
    /// staged whole (dense).
    part: u32,
    pdense: u32,
    /// W39-1: visits not hashed for [`stream_write`].
    bypass: u32,
}

/// What one visit of the hook did, for [`TexHookStats::record_visit`].
struct Visit {
    bytes: u64,
    mode: Option<tex::HashMode>,
    /// Not hashed for [`stream_write`].
    bypass: bool,
    skips: u32,
    after_copy: u32,
    dirty: bool,
    chg: (u64, u64),
    /// Subresources staged in part, and offered but dense.
    part: (u32, u32),
}

fn mode_index(m: Option<tex::HashMode>) -> usize {
    match m {
        Some(tex::HashMode::First) => 0,
        Some(tex::HashMode::Fused) => 1,
        Some(tex::HashMode::CopyOnly) => 2,
        None => 3,
    }
}

static TEX_HOOK_STATS: TexHookStats = TexHookStats {
    calls: AtomicU64::new(0),
    batches: AtomicU64::new(0),
    items: AtomicU64::new(0),
    collect_ns: AtomicU64::new(0),
    prep_ns: AtomicU64::new(0),
    emit_ns: AtomicU64::new(0),
    post_ns: AtomicU64::new(0),
    walk_ns: AtomicU64::new(0),
    visits: AtomicU64::new(0),
    begin_cpu_ns: AtomicU64::new(0),
    rearm_cpu_ns: AtomicU64::new(0),
    plan_cpu_ns: AtomicU64::new(0),
    prep_cpu_ns: AtomicU64::new(0),
    post_cpu_ns: AtomicU64::new(0),
    unstarted: AtomicU64::new(0),
    bytes: AtomicU64::new(0),
    reup_bytes: AtomicU64::new(0),
    super_bytes: AtomicU64::new(0),
    hash_skip_bytes: AtomicU64::new(0),
    hash_skip_subs: AtomicU64::new(0),
    hashed_bytes: AtomicU64::new(0),
    hash_bypass_n: AtomicU64::new(0),
    hash_bypass_bytes: AtomicU64::new(0),
    narrow_bytes: AtomicU64::new(0),
    narrow_full_bytes: AtomicU64::new(0),
    narrow_first: AtomicU64::new(0),
    part_subs: AtomicU64::new(0),
    part_saved: AtomicU64::new(0),
    part_dense: AtomicU64::new(0),
    mode_n: [const { AtomicU64::new(0) }; 4],
    after_copy_subs: AtomicU64::new(0),
    gate_not_so: AtomicU64::new(0),
    gate_card_wrote: AtomicU64::new(0),
    gate_aliased: AtomicU64::new(0),
    gate_class_c: AtomicU64::new(0),
    pre_stale: AtomicU64::new(0),
    coal_back: AtomicU64::new(0),
    sup_same_bytes: AtomicU64::new(0),
    sup_eager_bytes: AtomicU64::new(0),
    wc_unnest: AtomicU64::new(0),
    budget_stops: AtomicU64::new(0),
    budget_deferred: AtomicU64::new(0),
    last_ms: AtomicU64::new(0),
    hot: OnceLock::new(),
};

impl TexHookStats {
    #[allow(dead_code)]
    fn record_tex(&self, t: &VkTexture, cur: &TexImage, bytes: u64) {
        self.record_visit(
            t,
            cur,
            &Visit {
                bytes,
                mode: None,
                bypass: false,
                skips: 0,
                after_copy: 0,
                dirty: false,
                chg: (0, 0),
                part: (0, 0),
            },
            false,
        );
    }

    /// One visit of `t` (bytes staged, hash mode, skips...). `full`: the
    /// visit's own counters too (not only the bytes).
    fn record_visit(&self, t: &VkTexture, cur: &TexImage, v: &Visit, full: bool) {
        let map = self.hot.get_or_init(|| Mutex::new(HashMap::new()));
        let mut g = lock(map);
        let e = g.entry(t.texture_id().0).or_insert_with(|| HotTex {
            w: cur.desc.extent.width,
            h: cur.desc.extent.height,
            m: cur.desc.mips,
            dxgi: cur.desc.dxgi,
            so: t.sampled_only,
            class: t.class.index() as u8,
            ..HotTex::default()
        });
        if v.bytes > 0 {
            e.bytes += v.bytes;
            e.cnt += 1;
        }
        e.sup = t.superseded();
        e.unsl = t.superseded_unslotted.load(Relaxed);
        if full {
            e.modes[mode_index(v.mode)] += 1;
            e.skips += v.skips;
            e.after_copy += v.after_copy;
            e.misses = t.hash_misses.load(Relaxed);
            e.cw = card_wrote(t);
            e.al = cur.alias().is_some();
            if v.dirty {
                e.dirty += 1;
            } else {
                e.pend += 1;
            }
            e.chg += v.chg.0;
            e.tot += v.chg.1;
            e.part += v.part.0;
            e.pdense += v.part.1;
            e.bypass += u32::from(v.bypass);
        }
    }

    fn maybe_report(&self) {
        static START: OnceLock<std::time::Instant> = OnceLock::new();
        let now = START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_millis() as u64
            + 1;
        let prev = self.last_ms.load(Relaxed);
        if now.saturating_sub(prev) < 10_000 {
            return;
        }
        if self
            .last_ms
            .compare_exchange(prev, now, Relaxed, Relaxed)
            .is_err()
        {
            return;
        }
        let calls = self.calls.swap(0, Relaxed);
        let batches = self.batches.swap(0, Relaxed);
        let items = self.items.swap(0, Relaxed);
        let col = self.collect_ns.swap(0, Relaxed) / 1_000_000;
        let prep = self.prep_ns.swap(0, Relaxed) / 1_000_000;
        let emit = self.emit_ns.swap(0, Relaxed) / 1_000_000;
        let post = self.post_ns.swap(0, Relaxed) / 1_000_000;
        let walk = self.walk_ns.swap(0, Relaxed) / 1_000_000;
        let visits = self.visits.swap(0, Relaxed);
        let begin_cpu = self.begin_cpu_ns.swap(0, Relaxed) / 1_000_000;
        let rearm_cpu = self.rearm_cpu_ns.swap(0, Relaxed) / 1_000_000;
        let plan_cpu = self.plan_cpu_ns.swap(0, Relaxed) / 1_000_000;
        let prep_cpu = self.prep_cpu_ns.swap(0, Relaxed) / 1_000_000;
        let post_cpu = self.post_cpu_ns.swap(0, Relaxed) / 1_000_000;
        let unstarted = self.unstarted.swap(0, Relaxed);
        let rearm_fast = victory_mem::engine::take_rearm_fast_skips();
        let mb = self.bytes.swap(0, Relaxed) >> 20;
        let reup_mb = self.reup_bytes.swap(0, Relaxed) >> 20;
        let sup_mb = self.super_bytes.swap(0, Relaxed) >> 20;
        let hash_skip_mb = self.hash_skip_bytes.swap(0, Relaxed) >> 20;
        let hash_skip_n = self.hash_skip_subs.swap(0, Relaxed);
        let hashed_mb = self.hashed_bytes.swap(0, Relaxed) >> 20;
        let hash_bypass_n = self.hash_bypass_n.swap(0, Relaxed);
        let hash_bypass_mb = self.hash_bypass_bytes.swap(0, Relaxed) >> 20;
        let narrow_mb = self.narrow_bytes.swap(0, Relaxed) >> 20;
        let narrow_full_mb = self.narrow_full_bytes.swap(0, Relaxed) >> 20;
        let narrow_first = self.narrow_first.swap(0, Relaxed);
        let part_n = self.part_subs.swap(0, Relaxed);
        let part_saved_mb = self.part_saved.swap(0, Relaxed) >> 20;
        let part_dense_n = self.part_dense.swap(0, Relaxed);
        let hash_skip_total_n = HASH_SKIP_TOTAL[0].load(Relaxed);
        let hash_skip_total_mb = HASH_SKIP_TOTAL[1].load(Relaxed) >> 20;
        let modes: Vec<u64> = self.mode_n.iter().map(|n| n.swap(0, Relaxed)).collect();
        let after_copy_n = self.after_copy_subs.swap(0, Relaxed);
        let gate_not_so = self.gate_not_so.swap(0, Relaxed);
        let gate_cw = self.gate_card_wrote.swap(0, Relaxed);
        let gate_al = self.gate_aliased.swap(0, Relaxed);
        let gate_cc = self.gate_class_c.swap(0, Relaxed);
        let pre_stale = self.pre_stale.swap(0, Relaxed);
        let coal_back = self.coal_back.swap(0, Relaxed);
        let sup_same_mb = self.sup_same_bytes.swap(0, Relaxed) >> 20;
        let sup_eager_mb = self.sup_eager_bytes.swap(0, Relaxed) >> 20;
        let (wc_scratch_n, wc_scratch_bytes) = victory_vk::tex::take_wc_scratch();
        let wc_unnest_n = self.wc_unnest.swap(0, Relaxed);
        let budget_stops = self.budget_stops.swap(0, Relaxed);
        let budget_deferred = self.budget_deferred.swap(0, Relaxed);
        let (imp_cached, imp_uncached, imp_live) = victory_vk::mem::host_import::uncached_counts();
        let eager = &global().eager;
        let eager_now = [
            eager.staled_retry.load(Relaxed),
            eager.marked.load(Relaxed),
            eager.same_shape.load(Relaxed),
            eager.asked.load(Relaxed),
            eager.staled.load(Relaxed),
            eager.named.load(Relaxed),
            eager.skipped.load(Relaxed),
            eager.reasked.load(Relaxed),
        ];
        static EAGER_LAST: Mutex<[u64; 8]> = Mutex::new([0; 8]);
        let eager_d: [u64; 8] = {
            let mut g = lock(&EAGER_LAST);
            let d = std::array::from_fn(|i| eager_now[i].saturating_sub(g[i]));
            *g = eager_now;
            d
        };
        let mut top: Vec<(u32, HotTex)> = self
            .hot
            .get()
            .map(|m| lock(m).drain().collect())
            .unwrap_or_default();
        top.sort_by_key(|b| std::cmp::Reverse(b.1.bytes));
        // The bytes' prefix as before; then (vk-reup-killer) the source
        // class, visits by hash mode First/Fused/CopyOnly/none, skips (and
        // of them found by the copy), the miss streak, card-written,
        // aliased, dirty/pending visits, stripes changed/compared; (W39-1)
        // visits not hashed for `stream_write`.
        let top_str: Vec<String> = top
            .into_iter()
            .take(8)
            .map(|(id, e)| {
                format!(
                    "#{id}:{}MB({}x,{}x{}m{}f{},so={},sup={},unsl={},c={},hm={}/{}/{}/{},sk={}/{},mi={},cw={},al={},dp={}/{},chg={}/{},pt={}/{},bp={})",
                    e.bytes >> 20,
                    e.cnt,
                    e.w,
                    e.h,
                    e.m,
                    e.dxgi,
                    u8::from(e.so),
                    u8::from(e.sup),
                    u8::from(e.unsl),
                    e.class,
                    e.modes[0],
                    e.modes[1],
                    e.modes[2],
                    e.modes[3],
                    e.skips,
                    e.after_copy,
                    e.misses,
                    u8::from(e.cw),
                    u8::from(e.al),
                    e.dirty,
                    e.pend,
                    e.chg,
                    e.tot,
                    e.part,
                    e.pdense,
                    e.bypass,
                )
            })
            .collect();
        tracing::info!(
            calls,
            batches,
            items,
            collect_ms = col,
            prep_ms = prep,
            emit_ms = emit,
            post_ms = post,
            walk_ms = walk,
            par_begin = tex_par_begin_on(),
            emit_overlap = tex_emit_overlap_on(),
            visits,
            begin_cpu_ms = begin_cpu,
            rearm_cpu_ms = rearm_cpu,
            rearm_fast,
            plan_cpu_ms = plan_cpu,
            prep_cpu_ms = prep_cpu,
            post_cpu_ms = post_cpu,
            unstarted,
            mb,
            reup_mb,
            sup_mb,
            hash_skip_mb,
            hash_skip_n,
            hashed_mb,
            hash_adaptive = stream_write::on(),
            hash_high_chg = stream_write::high_chg_on(),
            hash_bypass_n,
            hash_bypass_mb,
            narrow_mb,
            narrow_full_mb,
            narrow_first,
            part_n,
            part_saved_mb,
            part_dense_n,
            hashed_read_mb = (hashed_mb + narrow_mb).saturating_sub(narrow_full_mb),
            hash_skip_total_n,
            hash_skip_total_mb,
            hm_first = modes[0],
            hm_fused = modes[1],
            hm_copyonly = modes[2],
            hm_none = modes[3],
            after_copy_n,
            gate_not_so,
            gate_cw,
            gate_al,
            gate_cc,
            pre_stale,
            coal_back,
            sup_same_mb,
            sup_eager_mb,
            wc_scratch = class_a_wc_scratch_on(),
            wc_scratch_n,
            wc_scratch_mb = wc_scratch_bytes >> 20,
            wc_unnest_n,
            wc_imports = %format_args!("{imp_uncached}/{}/{imp_live}", imp_cached + imp_uncached),
            eager = %format_args!(
                "on={} marked={} same={} asked={} staled={} staled_retry={} named={} skipped={} reask={} reasked={} queued={} index={} worker={}",
                eager_super::on(),
                eager_d[1],
                eager_d[2],
                eager_d[3],
                eager_d[4],
                eager_d[0],
                eager_d[5],
                eager_d[6],
                eager_super::reask_on(),
                eager_d[7],
                eager.queued(),
                eager.entries.load(Relaxed),
                eager.worker.load(Relaxed)
            ),
            hold = coalesce_hold_on(),
            budget_us = tex_budget_us(),
            budget_defer = %format_args!("{budget_stops}/{budget_deferred}"),
            prep_split = %victory_vk::tex::take_prep_split_report(),
            top = %top_str.join(" "),
            "vk tex_hook 10s split"
        );
        clobber::report();
    }
}

#[derive(Default)]
struct Table {
    /// The frontend's lookups: one strong Arc per key.
    slots: HashMap<TexKey, Slot>,
    /// The release hook's lookup. Weak: a texture whose last Arc dropped is
    /// simply not found. Direct-indexed by id (vk-l3-desc-shrink: ids are
    /// dense and never reused; no hashing).
    by_id: id_map::IdMap<VkTexture>,
    /// Subresources `record_upload` did not do (card-owned or unmapped pages,
    /// a full ring): the hook adds them to its next call's work. An entry
    /// goes when its texture is released. Ordered by id (WP-M23b): the hook
    /// pops it from the front, oldest texture first, and a walk that stops
    /// leaves the rest in place.
    pending: BTreeMap<TextureId, BTreeSet<u32>>,
    /// vk-tex-sup-reup-opt (`VICTORY_VK_TEX_COALESCE_HOLD`, on): what the
    /// frame coalescing put back in frame `held_frame`, held out of the walk
    /// until a later frame's first hook call moves it into `pending` (it
    /// was put back on every call of the frame, each a visit for nothing).
    held: BTreeMap<TextureId, BTreeSet<u32>>,
    held_frame: u32,
    /// W42-2: where the next budgeted walk starts popping `pending` (the id
    /// after the last one a walk the budget stopped popped; [`pop_pending`]).
    budget_cursor: u32,
}

/// The counters (the house report logs them). `created`, `retired`,
/// `no_source`, the hook's and the heap/upload ones are all-time; `live` and
/// `dead_depth` are held now. `created == live + dead_depth + retired`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// Textures made (`tex::create` succeeded).
    pub created: u64,
    /// `VkTexture`s alive.
    pub live: u64,
    /// `tex::retire` calls made by the drain.
    pub retired: u64,
    /// Of those, textures dropped without a Release (their `last` was read
    /// at the drain).
    pub retired_unreleased: u64,
    /// Textures made with `source: None`, or refused, by reason (index:
    /// [`NoSource::index`]).
    pub no_source: [u64; 5],
    /// `tex::create` refused.
    pub create_failed: u64,
    /// Dead textures waiting for the drain.
    pub dead_depth: u64,
    /// Dirty ids the hook did not know (released, forgotten, never made).
    pub hook_skips: u64,
    /// Textures the hook called `record_upload` for.
    pub hook_uploads: u64,
    /// Subresources `record_upload` returned as not done (they are not
    /// retried by the hook: see the note on [`Textures::on_release`]).
    pub hook_not_done: u64,
    /// Of those, subresources dropped from the retry set because a page of
    /// their bytes is unmapped (xmem's map marks the texture again; WP-M20b).
    pub dropped_unmapped: u64,
    /// `record_upload` errors.
    pub hook_errors: u64,
    /// WP-M23b: releases whose upload walk stopped early because the staging
    /// ring refused a texture, and the textures that walk put back in
    /// `pending` without a visit (no `record_upload`, no `unmapped`).
    pub walk_stopped: u64,
    pub walk_skipped: u64,
    /// D2: `create_heap` calls and bytes; `allocate_upload` calls and bytes.
    pub heap_calls: u64,
    pub heap_bytes: u64,
    pub upload_calls: u64,
    pub upload_bytes: u64,
    /// WP-20b: images a swap replaced that have been retired.
    pub retired_replaced: u64,
    /// Swaps started (phase 1), by direction; finished (phase 2); refused.
    pub swaps_grown: u64,
    pub swaps_shrunk: u64,
    pub swaps_moved: u64,
    pub swaps_finished: u64,
    pub swaps_failed: u64,
    /// Swaps put off because the old image's creation transition was still
    /// queued in the prelude (retried at the next step).
    pub swap_waits_prelude: u64,
    /// Subresources phase 1 returned not done (the new image holds garbage
    /// for them until the next release uploads them).
    pub swap_not_done: u64,
    /// Swaps refused because the texture's usage has a render target, depth
    /// target or storage image (residency only touches sampled-only textures;
    /// the policy forgets the texture, so it is not offered again).
    pub swap_refused_usage: u64,
    /// Steps that asked for the pressure and got 0 (no pressure shrink was
    /// possible).
    pub pressure_zero_steps: u64,
    /// Textures made with the UAV flag whose STORAGE usage was dropped
    /// because the image is depth/stencil (WP-M18b).
    pub storage_dropped_depth: u64,
    // ---- WP-M20a: textures by where their source bytes are ----
    /// Textures made, and the bytes of their sources (the extent the
    /// subresources cover; the footprint for a texture with no source), by
    /// [`SourceClass`] (index: [`SourceClass::index`]).
    pub class_created: [u64; SourceClass::COUNT],
    pub class_bytes: [u64; SourceClass::COUNT],
    /// Subresource uploads the hook did, by class: the first upload of each
    /// subresource, and the ones after it (a class whose CPU writes the
    /// engine never learns of shows none: the planes of run 1120's intro
    /// movie were the question).
    pub class_uploads: [u64; SourceClass::COUNT],
    pub class_reuploads: [u64; SourceClass::COUNT],
    /// Textures logged in full (the first 16 of each class from
    /// `VICTORY_VK_PLANE_LOG_FROM_FRAME`, default 65).
    pub class_logged: [u64; SourceClass::COUNT],
    // ---- WP-M17: residency able to go live ----
    /// Textures whose presence the step recomputed (a map or unmap of their
    /// pages, or the one check after the create).
    pub presence_recomputed: u64,
    /// Presence grows queued (the title mapped finer levels) and shrinks
    /// started (it unmapped them and they stayed unmapped for the hysteresis).
    pub presence_grows_queued: u64,
    pub presence_shrinks_started: u64,
    /// Presence shrinks that were waiting out the hysteresis when the levels
    /// came back mapped (a streamer's churn the wait absorbed).
    pub presence_shrinks_cancelled: u64,
    /// Steps that ended with presence grows still waiting (the byte, count
    /// or time cap, or no room), and the longest waiting list seen.
    pub presence_backlog_steps: u64,
    pub presence_backlog_max: u64,
    /// The newest budget reading (bytes, the device-local heap): its budget,
    /// its usage, and the pressure it gave.
    pub budget_bytes: u64,
    pub usage_bytes: u64,
    pub pressure_bytes: u64,
    /// Steps that found pressure above zero.
    pub steps_under_pressure: u64,
    /// Grows put off because usage plus their bytes would pass the low
    /// watermark (counted once per step and texture; retried later).
    pub grows_deferred_headroom: u64,
    // ---- WP-M20b: texture-source guards ----
    /// Textures whose source the engine guards (class B), and textures whose
    /// guard ended (a Release, or a retire of a texture never released that
    /// had one).
    pub src_guarded: u64,
    pub src_unguarded: u64,
    /// Re-arms the release hook made before an upload (one for each dirty
    /// texture it found).
    pub src_rearms: u64,
    /// Textures marked whole at create (their source may hold bytes the title
    /// wrote before the texture existed: nothing else would ever upload them),
    /// and the source bytes those marks named.
    pub initial_marks: u64,
    pub initial_mark_bytes: u64,
    // ---- WP-M25: work that lands on superseded textures ----
    /// Textures the release hook found dirty (one per texture per release),
    /// and the ones among them that a newer live texture's source overlapped
    /// at the last audit pass (`VkTexture::superseded`).
    pub marks: u64,
    pub marks_superseded: u64,
    /// Subresources the hook uploaded, and their source bytes; the part of
    /// both that went to superseded textures.
    pub done_subs: u64,
    pub done_subs_superseded: u64,
    pub done_src_bytes: u64,
    pub done_src_bytes_superseded: u64,
    // ---- WP-M28: stale superseded textures (`VICTORY_VK_TEX_STALE=1`) ----
    /// Textures that went stale (superseded, sampled only, never a copy
    /// source, no heap slot names them, found dirty: their source is no longer
    /// guarded and their dirty subresources were dropped); the ones a slot
    /// named again (`on_named`: guard re-armed, every subresource queued); the
    /// source bytes of the subresources dropped; and the textures stale now.
    pub went_stale: u64,
    pub named_stale: u64,
    pub stale_bytes_skipped: u64,
    pub stale_now: u64,
    /// Main 12-03: superseded textures shrunk to their coarsest level, and
    /// those a slot named again after.
    pub super_shrinks: u64,
    pub super_named: u64,
    /// The engine's counters: textures guarded now and all-time, pages
    /// guarded, faults, collateral faults, marks the faults made, units
    /// opened, re-arms.
    pub src: victory_mem::guard::TexSourceCounters,
}

#[derive(Default)]
struct Counts {
    src_guarded: AtomicU64,
    src_unguarded: AtomicU64,
    src_rearms: AtomicU64,
    initial_marks: AtomicU64,
    initial_mark_bytes: AtomicU64,
    marks: AtomicU64,
    marks_superseded: AtomicU64,
    done_subs: AtomicU64,
    done_subs_superseded: AtomicU64,
    done_src_bytes: AtomicU64,
    done_src_bytes_superseded: AtomicU64,
    went_stale: AtomicU64,
    named_stale: AtomicU64,
    stale_bytes_skipped: AtomicU64,
    stale_now: AtomicU64,
    super_shrinks: AtomicU64,
    super_named: AtomicU64,
    /// vk-residency-batch: dirty subresources dropped by [`drop_unheld`].
    unheld_drops: AtomicU64,
    presence_recomputed: AtomicU64,
    presence_grows_queued: AtomicU64,
    presence_shrinks_started: AtomicU64,
    presence_shrinks_cancelled: AtomicU64,
    presence_backlog_steps: AtomicU64,
    presence_backlog_max: AtomicU64,
    budget_bytes: AtomicU64,
    usage_bytes: AtomicU64,
    pressure_bytes: AtomicU64,
    steps_under_pressure: AtomicU64,
    grows_deferred_headroom: AtomicU64,
    retired_replaced: AtomicU64,
    swaps_grown: AtomicU64,
    swaps_shrunk: AtomicU64,
    swaps_moved: AtomicU64,
    swaps_finished: AtomicU64,
    swaps_failed: AtomicU64,
    swap_waits_prelude: AtomicU64,
    swap_not_done: AtomicU64,
    swap_refused_usage: AtomicU64,
    pressure_zero_steps: AtomicU64,
    storage_dropped_depth: AtomicU64,
    class_created: [AtomicU64; SourceClass::COUNT],
    class_bytes: [AtomicU64; SourceClass::COUNT],
    class_uploads: [AtomicU64; SourceClass::COUNT],
    class_reuploads: [AtomicU64; SourceClass::COUNT],
    /// Textures logged in full so far, by class (the first 16 of each).
    class_logged: [AtomicU32; SourceClass::COUNT],
    created: AtomicU64,
    retired: AtomicU64,
    retired_unreleased: AtomicU64,
    no_source: [AtomicU64; 5],
    create_failed: AtomicU64,
    hook_skips: AtomicU64,
    hook_uploads: AtomicU64,
    hook_not_done: AtomicU64,
    dropped_unmapped: AtomicU64,
    hook_errors: AtomicU64,
    walk_stopped: AtomicU64,
    walk_skipped: AtomicU64,
    heap_calls: AtomicU64,
    heap_bytes: AtomicU64,
    upload_calls: AtomicU64,
    upload_bytes: AtomicU64,
}

/// Wave H14b: 64-way cache-line-aligned read-mostly `FxHashMap` shards for
/// `Textures::lookup` so 20+ concurrent sync/render threads never false-share
/// `SRWLOCK` reader-count cache lines across neighboring shards.
const FAST_SLOT_SHARDS: usize = 64;

#[repr(align(64))]
#[derive(Default)]
struct FastSlotShard(RwLock<victory_mem::fxhash::FxHashMap<TexKey, Arc<VkTexture>>>);

struct FastSlots(Box<[FastSlotShard; FAST_SLOT_SHARDS]>);

impl Default for FastSlots {
    fn default() -> Self {
        Self(Box::new(std::array::from_fn(|_| FastSlotShard::default())))
    }
}

/// The frontend's table of vk textures. The call sites use one
/// process-global instance through the free functions below; tests build
/// their own.
#[derive(Default)]
pub(crate) struct Textures {
    card: OnceLock<Arc<dyn TexCard>>,
    /// The last id given; ids start at 1 and are never reused.
    next_id: AtomicU64,
    dead: Arc<DeadQueue>,
    /// vk-wave4: `vk-dead-drain`, which drains `dead` off the title's
    /// threads once started ([`Textures::start_dead_drain`]).
    drainer: dead_drain::Drainer,
    /// See the module doc: map operations only.
    table: Mutex<Table>,
    /// Wave 13 + Wave H14b: 64-way cache-line-padded sharded read-mostly
    /// `FxHashMap` mirror of `Slot::Ready` entries so parallel `sync_pages`
    /// threads calling `lookup()` never serialize or false-share `SRWLOCK`s.
    fast_slots: FastSlots,
    /// The grow set and the swaps in flight (WP-20b; a leaf like `table`).
    resid: Mutex<Resid>,
    /// Release-hook calls so far ([`Textures::on_release_with`] bumps it per
    /// call): the sequence a swap's window starts after.
    hook_seq: AtomicU64,
    counts: Counts,
    /// WP-M17: the presence feed is on (`VICTORY_VK_RESIDENCY=1`): a texture
    /// is made at the levels the title has mapped and the step follows maps
    /// and unmaps. Off, a texture holds every level from create.
    presence_on: AtomicBool,
    /// The presence-shrink hysteresis in frames (0: [`presence::SHRINK_FRAMES`]).
    shrink_frames: AtomicU32,
    /// When the presence backlog was last logged (`card.now_ms()`, 0: never).
    backlog_logged_ms: AtomicU64,
    /// WP-M20a: the first 16 textures of each source class are logged only
    /// from this frame on ([`log_from_frame_from_env`]; 0 until `attach`).
    log_from_frame: AtomicU32,
    /// WP-M28: the stale decision runs ([`stale_on`], copied at `new`; the
    /// tests set it).
    stale_on: AtomicBool,
    /// vk-tex-super-and-res-opt (`clobber`): the rule on whatever its switch
    /// says (the tests set it).
    clobber_force: AtomicBool,
    /// The audit runs in full (overlap clusters, unmapped levels):
    /// [`budget_verbose`] at `new`, always in unit tests (they read those
    /// figures); else the lean pass ([`audit::analyse_lean`]).
    audit_full: AtomicBool,
    /// Opt-in retirement of dead superseded textures (`vk_tex/retire.rs`).
    retire: retire::Retire,
    /// Unit tests call `retire_pass` directly so `audit()` does not unlink
    /// fixtures out from under them before their assertions run.
    #[cfg(test)]
    retire_in_audit: AtomicBool,
    /// Sampled class C textures re-uploaded from the card once a frame while
    /// in use (`vk_tex/class_c_refresh.rs`: the UI glyph cache).
    class_c_refresh: class_c_refresh::Refresh,
    /// vk-tex-sup-reup-opt: superseded at creation (`vk_tex/eager_super.rs`).
    eager: eager_super::Index,
    /// vk-fix-slot-audit: alias-private moves whose new image's views were
    /// made and whose re-point waits for the gate read after them
    /// ([`Textures::alias_private_step`]): the texture, its new image, the
    /// gate, and the image the texture held when the move was made.
    private_wait: Mutex<Vec<(TextureId, tex::Texture, GpuEpoch, vk::Image)>>,
    /// vk-fix-slot-audit: adopts whose views were made (or found), each
    /// with the image they are of, the gate read after, and any kept old
    /// `TexImage`s held alive until `repoint` replaces them ([`Textures::adopt_step`]).
    adopt_wait: Mutex<
        Vec<(
            TexKey,
            Weak<VkTexture>,
            vk::Image,
            GpuEpoch,
            Vec<Arc<TexImage>>,
        )>,
    >,
}

// ---- residency (WP-20b) ---------------------------------------------------------

/// What one [`Textures::residency_step`] may spend: at most `max_items`
/// textures (a phase 1 or a phase 2 each), and, once one is done, no more
/// after `max_time` has passed. The first item of a call always runs (a
/// zero time budget still makes progress); the clock is read before each
/// further item, never inside one (a detile can be longer than the budget).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StepBudget {
    pub max_items: usize,
    pub max_time: Duration,
    /// WP-M17: the bytes of levels the grows of one call may add (the
    /// uploads' detile runs on the title thread). The first grow of a call
    /// always runs, whatever its size, as the first item does for the time.
    pub max_grow_bytes: u64,
}

impl StepBudget {
    /// The design note's call 5: ≤ 0.2 ms or 4 textures a call; and 8 MiB of
    /// new levels (a 2048² BC7 level 0 is 4 MiB; a burst of the title mapping
    /// hundreds of textures then takes a few frames, not one long one).
    pub(crate) const DEFAULT: StepBudget = StepBudget {
        max_items: 4,
        max_time: Duration::from_micros(200),
        max_grow_bytes: 8 << 20,
    };
}

/// What one step did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StepReport {
    /// Phase 1s started: grows and shrinks.
    pub grows: usize,
    pub shrinks: usize,
    /// Phase 2s done (re-pointed, old image retired).
    pub finished: usize,
    /// Swaps whose phase 1 the card refused (the texture is left as it was).
    pub failed: usize,
    /// Swaps refused for the texture's usage (counted, never started, and
    /// the texture is out of the policy so it is not offered again).
    pub refused: usize,
}

/// `VICTORY_VK_STALE_NAMED=1` (vk-fix-mottled-tex; default off): the 12-06
/// "hot" and "cold" superseded staling (w93-w100, 675c5475e) again: a
/// superseded texture went stale after two re-uploads, or once its
/// last-named stamp was [`COLD_SUPER_FRAMES`] old, even while live heap
/// slots named it. A stale texture's title writes are dropped until a slot
/// names it 0 -> 1, which a slot that stays never does: the texture kept
/// whatever its image held (runs 1813/1816/1817: a billboard showing other
/// textures, a generator in mottled BC blocks, until exit). Off, only a
/// texture no slot names goes stale. Kept for a perf A/B only: it is wrong.
pub(crate) fn stale_while_named_allowed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_STALE_NAMED").is_ok_and(|v| v.trim() == "1"))
}

/// WP-M28: `VICTORY_VK_STALE_SUPERSEDED` (on; `=0`: the stale decision asks
/// the card's reverse map at each decision instead of the audit's flag).
fn stale_all_super() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_STALE_SUPERSEDED").as_deref() != Ok("0"))
}

/// vk-tex-sup-reup-opt: `VICTORY_VK_TEX_COALESCE_HOLD` (on; `=0`: what the
/// frame coalescing puts back goes into `pending`, and every later hook call
/// of the frame visits it to put it back again). Flippable in an in-run A/B.
fn coalesce_hold_on() -> bool {
    crate::toggled!("VICTORY_VK_TEX_COALESCE_HOLD", on)
}

/// vk-tex-sup-reup-opt: `VICTORY_VK_TEX_STALE_PREFILTER` (on; `=0`: a mark
/// of a stale texture takes a turn on the pool to be dropped there).
/// Flippable in an in-run A/B.
fn stale_prefilter_on() -> bool {
    crate::toggled!("VICTORY_VK_TEX_STALE_PREFILTER", on)
}

/// [`stale_while_named_allowed`]'s "cold": frames since last named.
pub(crate) const COLD_SUPER_FRAMES: u32 = 15;

/// WP-M28: whether the audit marks a texture "superseded and unslotted"
/// (the stale decision's gate): superseded, and no heap slot names it
/// (`slots == Some(0)`; `None`, the card could not say, never). `cold`
/// (only with [`stale_while_named_allowed`]): also when its last-named
/// stamp is that many frames old, slots or not.
pub(crate) fn unslotted(
    superseded: bool,
    slots: Option<u32>,
    last_use: Option<u32>,
    now: u32,
    cold: Option<u32>,
) -> bool {
    if !superseded {
        return false;
    }
    if slots == Some(0) {
        return true;
    }
    cold.is_some_and(|frames| {
        last_use.is_none_or(|l| {
            let age = now.wrapping_sub(l);
            age >= frames && age <= i32::MAX as u32
        })
    })
}

/// vk-residency-batch: dirty subresources the hook dropped because the
/// image it took does not hold their level ([`drop_unheld`]), all time.
pub(crate) static UNHELD_DROPS: AtomicU64 = AtomicU64::new(0);

/// The release hook's rule for levels the image does not hold
/// (`level < first_level`; vk-residency-batch, run 1767: a 512x512 BC
/// texture holding from level 4 had its level 0 "uploaded" 185 times in
/// 10 s. `record_upload` records nothing for such a level and calls it
/// done, so every visit counted an upload of bytes never sent, bumped
/// `reup_count` and `last_upload_frame`, and the frame coalescing sent the
/// texture round `pending` on every release of the frame).
///
/// Drops them from `subs` (the image `cur` the hook took); false when none
/// is left (the visit ends: no upload, no counters). Exact, because:
/// - **no swap pending**: a later grow reads every level it adds from title
///   memory when its item is recorded, after this hook call (its `seq0` is
///   read after this call's number, and the title's store came before the
///   fault that marked it);
/// - **a swap pending**: the caller noted *all* of `subs` (held or not) in
///   the swap's window first, so phase 2 queues them for the new image;
/// - **a swap finished between the window note and `cur`**: `cur` is the
///   new image and holds what it holds; nothing is dropped wrongly.
///
/// The frame coalescing path, which puts `subs` back into `pending` without
/// a window note, keeps them all; the visit that takes them later drops them.
fn drop_unheld(counts: &Counts, cur: &tex::Texture, subs: &mut Vec<u32>) -> bool {
    if cur.first_level > 0 {
        let before = subs.len();
        subs.retain(|&s| cur.holds(s));
        let dropped = before - subs.len();
        if dropped > 0 {
            UNHELD_DROPS.fetch_add(dropped as u64, Relaxed);
            counts.unheld_drops.fetch_add(dropped as u64, Relaxed);
        }
    }
    !subs.is_empty()
}

/// Dirty re-uploads skipped over card-written bytes (see `visit`), all time.
pub(crate) static CARD_WRITTEN_SKIPS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

fn keep_card_written() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_KEEP_CARD_WRITTEN").is_ok_and(|v| v == "1"))
}

/// The card wrote `t`: a copy, draw or clear went into it. Off by default
/// (`VICTORY_VK_KEEP_CARD_WRITTEN=1`): run 1258 skipped two re-uploads and
/// changed nothing seen (orange sky, black skin stay).
fn card_wrote(t: &VkTexture) -> bool {
    // Draws, clears or copies recorded into it. Not `!sampled_only`: run
    // 1256 skipped uploads into storage-capable textures the card never
    // wrote (writes [0, 0, 0]) and lost the device.
    crate::vklist::flip::writes_of(t.id).iter().any(|n| *n > 0)
}

// ---- Re-upload content hashes (main 12-07) ----------------------------------
//
// Runs 1624/1628: 1.9-6.8 GB of re-uploads every 10 s, most of them static
// BC1/BC3 mip chains (1024x1024 m9 f71/f72 and the like) re-uploaded once a
// frame, level 0 each time, with `hash_skip_mb=0`. The marks are real marks:
// the title's streamer unmaps and maps pool pages under them all the time
// (`remaps` in the source line grew faster than `marks`), a hot neighbour
// shares a guarded unit (`collateral_faults`), DirectStorage writes the same
// bytes again. None of these change what the texture shows, and the old
// content-hash skip could not see it: it ran only for re-uploads of 4 MiB or
// more (a 1024x1024 BC1 level 0 is 512 KiB) after 4 of them, and kept one
// hash list per texture that only that path wrote, so a later plain upload
// (or a residency swap's new image) left hashes that no longer described
// the image.
//
// Now: every re-upload of a sampled-only texture is hashed (the bytes are
// read once more, before any staging, detile or copy), and a subresource
// whose bytes hash as the image's last upload of it is not uploaded. The
// rules that make the skip safe:
//
// - The hashes live on the image ([`TexImage::hashes`]); a swap's new image
//   has none.
// - After any hook upload, each subresource done either takes the hash of
//   the bytes staged for it, keeps its hash (skipped: the image has those
//   bytes), or loses it (uploaded without a hash): [`settle_hashes`].
// - Only sampled-only textures the card never wrote, off the alias pool
//   ([`hash_gate`]): nothing but the hook writes their image.
// - The guard is re-armed before the bytes are read (as for any upload), so
//   a store after the hash faults and marks the texture again.
//
// A texture whose bytes do change on every re-upload (a target the title
// reads through a sampled view of its memory) stops being hashed after
// [`HASH_MISS_LIMIT`] misses in a row and is probed once every
// [`HASH_PROBE_EVERY`] re-uploads after that.
//
// `VICTORY_VK_REUP_HASH=0`: no hashing, every marked subresource uploads.

/// Hashed re-uploads in a row that skipped nothing before a texture is only
/// probed ([`HASH_PROBE_EVERY`]).
pub(crate) const HASH_MISS_LIMIT: u32 = 8;
/// A texture past [`HASH_MISS_LIMIT`] is hashed once every this many
/// re-uploads.
pub(crate) const HASH_PROBE_EVERY: u32 = 16;

/// The re-upload content-hash skip (`VICTORY_VK_REUP_HASH`, on; `=0` off).
pub(crate) fn reup_hash_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_REUP_HASH").map_or(true, |v| v.trim() != "0"))
}

/// What [`hash_gate`] looks at, for one upload of one texture.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HashAsk {
    /// [`reup_hash_on`], and the card can hash (`supports_batch_upload`).
    pub on: bool,
    /// No render, depth or storage usage.
    pub sampled_only: bool,
    /// The card wrote the texture ([`card_wrote`]).
    pub card_wrote: bool,
    /// The image is on the alias pool (its memory is shared).
    pub aliased: bool,
    /// Some subresource asked was uploaded before (a re-upload).
    pub reupload: bool,
    /// `VkTexture::hash_misses`: hashed re-uploads in a row that skipped
    /// nothing, then (past [`HASH_MISS_LIMIT`]) one more for each re-upload
    /// let through unhashed.
    pub misses: u32,
}

/// Whether an upload is hashed (and may skip what is unchanged).
pub(crate) fn hash_gate(a: HashAsk) -> bool {
    hash_eligible(a) && !backing_off(a.misses)
}

/// Everything but the miss streak.
fn hash_eligible(a: HashAsk) -> bool {
    a.on && a.sampled_only && !a.card_wrote && !a.aliased && a.reupload
}

/// Past the miss limit, and not a probe's turn.
fn backing_off(misses: u32) -> bool {
    misses >= HASH_MISS_LIMIT && (misses - HASH_MISS_LIMIT) % HASH_PROBE_EVERY != 0
}

/// An image's hashes after a hook upload. `done`: the subresources the
/// upload did (asked, not left not done; skipped ones included); `fresh`:
/// the hashes of the bytes staged for them; `skipped`: the ones the hash
/// skipped. A done subresource in `fresh` takes that hash, a skipped one
/// keeps its own, any other loses its hash (its bytes went in unhashed).
/// Subresources not done keep theirs (the image was not written there).
pub(crate) fn settle_hashes(
    store: &mut Vec<(u32, u64)>,
    done: &[u32],
    fresh: &[(u32, u64)],
    skipped: &[u32],
) {
    store.retain(|(s, _)| {
        !done.contains(s) || skipped.contains(s) || fresh.iter().any(|(f, _)| f == s)
    });
    for &(s, h) in fresh {
        if !done.contains(&s) {
            continue;
        }
        match store.iter_mut().find(|(k, _)| *k == s) {
            Some(slot) => slot.1 = h,
            None => store.push((s, h)),
        }
    }
}

/// vk-reup-narrow: an image's kept stripe hashes after a hook upload that
/// asked for `asked` and did `done` (asked, not left not done; skipped ones
/// included), with `fresh` the stripe hashes of the bytes staged and
/// `skipped` the ones the hash skipped. Like [`settle_hashes`], and also a
/// subresource asked and not done loses its stripes: that ask took its
/// marks, so the next one may come with no range over the bytes that moved.
/// Only subresources of more than one stripe are kept (one stripe is the
/// whole hash).
pub(crate) fn settle_stripes(
    store: &mut Vec<(u32, Vec<u64>)>,
    asked: &[u32],
    done: &[u32],
    fresh: Vec<(u32, Vec<u64>)>,
    skipped: &[u32],
) {
    // Sorted sets: an array texture asks for thousands of subresources at
    // once (no scan of one list per entry of another).
    let sorted = |v: &[u32]| {
        let mut s = v.to_vec();
        s.sort_unstable();
        s
    };
    let (asked, done, skipped) = (sorted(asked), sorted(done), sorted(skipped));
    let has = |v: &[u32], s: u32| v.binary_search(&s).is_ok();
    // The new stripes taken: of subresources done and staged (not skipped).
    let mut fresh: Vec<(u32, Vec<u64>)> = fresh
        .into_iter()
        .filter(|(s, _)| has(&done, *s) && !has(&skipped, *s))
        .collect();
    fresh.sort_unstable_by_key(|e| e.0);
    let renewed = |s: u32| fresh.binary_search_by_key(&s, |e| e.0).is_ok();
    // Kept as they are: not asked, or asked and skipped (the image has the
    // bytes they describe). Anything renewed is put back below.
    store.retain(|(s, _)| {
        !renewed(*s) && (!has(&asked, *s) || (has(&done, *s) && has(&skipped, *s)))
    });
    store.extend(fresh.into_iter().filter(|(_, v)| v.len() > 1));
}

/// vk-reup-narrow: the [`tex::Narrow`]s of an upload of `subs` of `shape`,
/// asked through `ranges` (its marks) and `whole` (asked whole: pending,
/// deferred, a revived or first upload): each subresource not in `whole`
/// that `kept` (the image's [`settle_stripes`]) has stripes of, with the
/// marks over it.
pub(crate) fn narrow_plan(
    shape: &tex::Texture,
    subs: &[u32],
    whole: &BTreeSet<u32>,
    ranges: &[Range],
    kept: &[(u32, Vec<u64>)],
) -> Vec<tex::Narrow> {
    // A first upload (nothing kept) or one asked whole: nothing to narrow,
    // and no walk of the marks per subresource (a load uploads thousands).
    let Some(src) = shape.desc.source.as_ref().filter(|_| !kept.is_empty()) else {
        return Vec::new();
    };
    subs.iter()
        .filter(|s| !whole.contains(s))
        .filter_map(|&s| {
            let (_, stripes) = kept.iter().find(|(k, _)| *k == s)?;
            let (off, len) = *src.subresources.get(s as usize)?;
            let start = src.address.checked_add(off)?;
            let own = Range {
                start,
                end: start.checked_add(len)?,
            };
            let dirty: Vec<Range> = ranges
                .iter()
                .filter(|r| own.intersect(r).is_some())
                .copied()
                .collect();
            if dirty.is_empty() {
                return None;
            }
            Some(tex::Narrow {
                index: s,
                stripes: stripes.clone(),
                dirty,
            })
        })
        .collect()
}

// ---- vk-reup-killer (12-09): every eligible upload hashed ------------------
//
// Run 1762 (canal-fast): `hashed_mb` was 10-40% of `reup_mb`. Past
// `HASH_MISS_LIMIT` misses a texture was let through unhashed 15 times in
// 16, so an unchanged re-upload after a run of changes was copied anyway;
// a first upload was never hashed, so the first re-upload of unchanged
// bytes (DirectStorage writing the same bytes again) could not skip; and a
// hashed miss read its bytes twice (hash, then copy).
//
// Now (`VICTORY_VK_REUP_FUSED`, on; `=0`: the 12-07 gate above) every
// upload of an eligible texture (sampled-only, the card never wrote it,
// off the alias pool) is hashed, and the miss streak only picks *when*:
//
// - a first upload: `CopyOnly` (hashed by the staging copy itself, no read
//   of its own; a CPU detile from class A memory gets no hash);
// - a re-upload after a skip (or the first): `First` (hash, then copy only
//   what changed: a skip costs one read);
// - a re-upload after a miss: `Fused` (hash while copying: one read; a
//   match found by the copy gives its ring pieces back).
//
// The skip rule is the 12-07 one in every mode: a subresource whose digest
// is the image's own last-upload digest of it ([`settle_hashes`]).

/// `VICTORY_VK_REUP_FUSED` (on; `=0` off).
pub(crate) fn reup_fused_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_REUP_FUSED").map_or(true, |v| v.trim() != "0"))
}

/// How an upload is hashed (`None`: not at all). `fused`: [`reup_fused_on`].
pub(crate) fn hash_mode(a: HashAsk, fused: bool) -> Option<tex::HashMode> {
    if !fused {
        return hash_gate(a).then_some(tex::HashMode::First);
    }
    if !(a.on && a.sampled_only && !a.card_wrote && !a.aliased) {
        return None;
    }
    Some(if !a.reupload {
        tex::HashMode::CopyOnly
    } else if a.misses == 0 {
        tex::HashMode::First
    } else {
        tex::HashMode::Fused
    })
}

/// Whether a source of `class` can be hashed: its bytes are read on the CPU
/// (not class C, which the card reads).
pub(crate) fn hash_class_ok(class: SourceClass) -> bool {
    class != SourceClass::ClassC
}

/// W39-1: whether a re-upload (`reupload`) that would be hashed is let
/// through unhashed ([`stream_write`]; `on`: [`stream_write::on`]). Moves
/// the texture's bypass run on when it is.
fn hash_bypass(on: bool, state: &AtomicU32, reupload: bool) -> bool {
    on && reupload && stream_write::step(state) == stream_write::Step::Bypass
}

/// How `t`'s upload of `subs` into `cur` is hashed ([`hash_mode`]), and
/// whether a hashed mode was dropped for [`stream_write`] (W39-1). With
/// the 12-07 gate (`VICTORY_VK_REUP_FUSED=0`), an eligible upload let
/// through unhashed (backing off) moves the streak on, so the probe comes
/// round.
fn hash_decide(
    card: &dyn TexCard,
    t: &VkTexture,
    cur: &TexImage,
    subs: &[u32],
) -> (Option<tex::HashMode>, bool) {
    let mode = hash_decide_mode(card, t, cur, subs);
    // `First` / `Fused` are re-uploads (a first upload is `CopyOnly`); the
    // 12-07 gate backs off on its own.
    let hashed_reup = matches!(mode, Some(tex::HashMode::First | tex::HashMode::Fused));
    if reup_fused_on() && hash_bypass(stream_write::on(), &t.stream_write, hashed_reup) {
        TEX_HOOK_STATS.hash_bypass_n.fetch_add(1, Relaxed);
        return (None, true);
    }
    (mode, false)
}

/// [`hash_decide`] before the W39-1 bypass.
fn hash_decide_mode(
    card: &dyn TexCard,
    t: &VkTexture,
    cur: &TexImage,
    subs: &[u32],
) -> Option<tex::HashMode> {
    let on = reup_hash_on() && card.supports_batch_upload();
    if !on || t.handle {
        return None;
    }
    if !t.sampled_only {
        TEX_HOOK_STATS.gate_not_so.fetch_add(1, Relaxed);
        return None;
    }
    // vk-tex-hook-opt (run 1882: the UI glyph caches #47/#48, A8 2048x2048
    // and 1024x1024 in class C, refreshed every frame as `hm=First` with
    // `sk=0 mi=0`): a class C source is read on the card (`tex`'s class C
    // branch hashes nothing: a CPU read of the BAR runs at 3-11 MB/s), so a
    // hash mode only cloned the image's (empty) hashes, planned narrows and
    // logged a `First` that never ran. Not hashed, and counted as such.
    if !hash_class_ok(t.class) {
        TEX_HOOK_STATS.gate_class_c.fetch_add(1, Relaxed);
        return None;
    }
    let fused = reup_fused_on();
    let reupload = {
        let seen = lock(&t.uploaded);
        subs.iter().any(|s| seen.contains(s))
    };
    if !reupload && !fused {
        return None;
    }
    let a = HashAsk {
        on,
        sampled_only: true,
        card_wrote: card_wrote(t),
        aliased: cur.alias().is_some(),
        reupload,
        misses: t.hash_misses.load(Relaxed),
    };
    if a.card_wrote {
        TEX_HOOK_STATS.gate_card_wrote.fetch_add(1, Relaxed);
    } else if a.aliased {
        TEX_HOOK_STATS.gate_aliased.fetch_add(1, Relaxed);
    }
    let mode = hash_mode(a, fused);
    if mode.is_none() && !fused && hash_eligible(a) {
        t.hash_misses.fetch_add(1, Relaxed);
    }
    mode
}

/// Changed stripes of hot textures' re-uploads (diagnostics only): the
/// stripe hashes of each `(texture, subresource)`'s last hashed staging.
/// Bounded: emptied when it passes [`STRIPE_DIAG_MAX`] entries.
static STRIPE_DIAG: OnceLock<Mutex<HashMap<(u32, u32), Vec<u64>>>> = OnceLock::new();
const STRIPE_DIAG_MAX: usize = 1024;
/// A texture's re-uploads before its changed stripes are measured.
const STRIPE_DIAG_HOT: u32 = 8;

/// Compares `fresh` stripe hashes with the last ones kept for the same
/// subresources: `(changed, compared)` stripes. Keeps `fresh`.
fn stripe_changes(id: u32, fresh: Vec<(u32, Vec<u64>)>) -> (u64, u64) {
    let map = STRIPE_DIAG.get_or_init(|| Mutex::new(HashMap::new()));
    let mut g = lock(map);
    if g.len() > STRIPE_DIAG_MAX {
        g.clear();
    }
    let (mut chg, mut tot) = (0u64, 0u64);
    for (sub, new) in fresh {
        if let Some(old) = g.get(&(id, sub))
            && old.len() == new.len()
        {
            tot += new.len() as u64;
            chg += old.iter().zip(&new).filter(|(a, b)| a != b).count() as u64;
        }
        g.insert((id, sub), new);
    }
    (chg, tot)
}

/// After a hook upload of `t` into `cur`: the image's hashes
/// ([`settle_hashes`]), the miss streak, and the 10 s split's counters.
/// `prev`: the hashes the upload compared with (`None`: not hashed);
/// `fresh` / `skipped` / `skipped_bytes` from its `PreparedUpload`.
fn after_upload(
    t: &VkTexture,
    cur: &TexImage,
    done: &[u32],
    prev: Option<&[(u32, u64)]>,
    fresh: &[(u32, u64)],
    skipped: &[u32],
    skipped_bytes: u64,
) {
    {
        let mut store = lock(&cur.hashes);
        if !store.is_empty() || !fresh.is_empty() {
            settle_hashes(&mut store, done, fresh, skipped);
        }
    }
    let Some(prev) = prev else {
        return;
    };
    // A miss is a staged subresource that had a hash, and other bytes now
    // (one with no hash yet could not have been skipped).
    let missed = fresh.iter().any(|(s, _)| prev.iter().any(|(p, _)| p == s));
    let src = cur.desc.source.as_ref();
    let fresh_bytes: u64 = fresh
        .iter()
        .filter_map(|(s, _)| src.and_then(|src| src.subresources.get(*s as usize)))
        .map(|sub| sub.1)
        .sum();
    TEX_HOOK_STATS
        .hashed_bytes
        .fetch_add(fresh_bytes + skipped_bytes, Relaxed);
    if !skipped.is_empty() {
        t.hash_misses.store(0, Relaxed);
        TEX_HOOK_STATS
            .hash_skip_subs
            .fetch_add(skipped.len() as u64, Relaxed);
        TEX_HOOK_STATS
            .hash_skip_bytes
            .fetch_add(skipped_bytes, Relaxed);
        HASH_SKIP_TOTAL[0].fetch_add(skipped.len() as u64, Relaxed);
        HASH_SKIP_TOTAL[1].fetch_add(skipped_bytes, Relaxed);
    } else if missed {
        t.hash_misses.fetch_add(1, Relaxed);
    }
}

/// vk-reup-narrow: [`settle_stripes`] on `cur`'s kept stripes after a hook
/// upload that asked for `asked` (see [`after_upload`] for the rest).
fn keep_stripes(
    cur: &TexImage,
    asked: &[u32],
    done: &[u32],
    fresh: Vec<(u32, Vec<u64>)>,
    skipped: &[u32],
) {
    let mut store = lock(&cur.stripes);
    if !store.is_empty() || !fresh.is_empty() {
        settle_stripes(&mut store, asked, done, fresh, skipped);
    }
}

/// vk-reup-narrow: an upload of `subs` into `cur` failed: their marks are
/// gone with it, so their kept stripes go too (the digests stay: the image
/// still holds what they describe).
fn forget_stripes(cur: &TexImage, subs: &[u32]) {
    let mut store = lock(&cur.stripes);
    if !store.is_empty() {
        store.retain(|(s, _)| !subs.contains(s));
    }
}

/// `VICTORY_VK_REUP_NARROW` (on; `=0`: every hashed subresource is hashed
/// whole, as before vk-reup-narrow).
pub(crate) fn reup_narrow_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_REUP_NARROW").map_or(true, |v| v.trim() != "0"))
}

// ---- vk-dirty-stripe-upload (12-09): changed stripes only ------------------
//
// Run 1765's `chg=`: the biggest re-uploaded textures change 0.7-14% of
// their 64 KiB stripes between uploads (run 1882, house-pan: #58034,
// 2048x2048 R9G9B9E5, 1.1%, 1.3 GB a 10 s), yet a changed subresource was
// staged, detiled and copied whole. The image keeps the stripe hashes of
// what it holds (`TexImage::stripes`, settled with its digests:
// [`settle_stripes`]); the hashed upload offers those of its large
// subresources (`HashPlan::prev_stripes`), and `tex` stages only the
// rectangles over the stripes that changed (`tex::partial`;
// `VICTORY_VK_PARTIAL_UPLOAD=0`: off). `tex` uses a list only while it
// combines to the image's digest of that subresource (the digest the skip
// already trusts).

/// A texture whose last offers all changed too much: offered again once
/// every this many uploads (a probe), past this many in a row.
const PARTIAL_DENSE_LIMIT: u32 = 2;
const PARTIAL_PROBE_EVERY: u32 = 8;

/// Whether `t`'s hashed upload offers the image's stripe hashes. Free in
/// `First` mode (it hashes first anyway); otherwise a changed subresource
/// offered them is hashed before its copy instead of by it (a read of its
/// own when it changed too much to go in part), so a texture whose recent
/// offers all went whole is offered them only on a probe.
fn partial_offer(t: &VkTexture, mode: tex::HashMode) -> bool {
    if !tex::partial::on() {
        return false;
    }
    if mode == tex::HashMode::First {
        return true;
    }
    partial_offer_after(t.partial_dense.load(Relaxed))
}

/// [`partial_offer`] for a non-`First` mode after `dense` dense offers in a
/// row.
fn partial_offer_after(dense: u32) -> bool {
    dense < PARTIAL_DENSE_LIMIT || (dense - PARTIAL_DENSE_LIMIT) % PARTIAL_PROBE_EVERY == 0
}

/// The kept stripes (`kept`, the image's) of the subresources of `subs`
/// (ascending) large enough to go in part.
fn partial_stripes(kept: Vec<(u32, Vec<u64>)>, subs: &[u32]) -> Vec<(u32, Vec<u64>)> {
    let min = (tex::partial::MIN_BYTES >> 16) as usize;
    kept.into_iter()
        .filter(|(s, v)| v.len() >= min && subs.binary_search(s).is_ok())
        .collect()
}

/// After a hashed upload: the dense streak ([`partial_offer`]) and the 10 s
/// split's partial counters. `offered`: the upload had the image's stripes.
fn note_partial(t: &VkTexture, offered: bool, subs: u32, saved: u64, dense: u32) {
    if subs > 0 {
        t.partial_dense.store(0, Relaxed);
    } else if dense > 0 || (!offered && tex::partial::on()) {
        t.partial_dense.fetch_add(1, Relaxed);
    }
    TEX_HOOK_STATS.part_subs.fetch_add(u64::from(subs), Relaxed);
    TEX_HOOK_STATS.part_saved.fetch_add(saved, Relaxed);
    TEX_HOOK_STATS
        .part_dense
        .fetch_add(u64::from(dense), Relaxed);
}

/// Since the start: subresource uploads the re-upload hash skipped, and
/// their bytes.
pub(crate) static HASH_SKIP_TOTAL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// How a phase 1 went.
enum Started {
    Yes,
    Failed,
    Skipped,
    /// The texture's usage (render target, depth target or storage image)
    /// keeps it out of residency: counted, nothing started, and the policy
    /// has let it go.
    Refused,
    /// The old image's creation transition is still queued in the prelude: not
    /// this step (any batch flushes it); the candidate stays.
    Waits,
}

/// The phase-1 jobs of one step, begun together by
/// [`Textures::flush_swaps`] (vk-residency-batch, 12-09): one card item, so
/// one `st` and one `vkQueueSubmit2`, for every swap the step starts (run
/// 1767 / WPR 1763: ~700 separate items a second, mostly superseded shrinks;
/// 54% of the step's CPU and two thirds of its wall, much of it waiting for
/// `st`). Each job's pending entry was made, and its image allocated, when it
/// was queued; until the flush the entry has no `new` (as during the old
/// single-swap card call), so nothing else starts or finishes a swap of it.
pub(crate) struct SwapBatch {
    /// Begin each job as soon as it is queued (`VICTORY_VK_RESID_BATCH=0`,
    /// and [`Textures::start_swap`], the tests' single swap).
    immediate: bool,
    jobs: Vec<BatchJob>,
}

/// One queued phase 1.
struct BatchJob {
    id: TextureId,
    /// The image the swap copies from, held until the item has gone out
    /// (a release meanwhile stored a `last` from before the item: its
    /// `used_until` is raised to `E_copy` then, [`Textures::fill_swap`]).
    cur: Arc<TexImage>,
    prepared: Prepared,
    from: u32,
    to: u32,
    mv: bool,
}

impl SwapBatch {
    pub(crate) fn new(immediate: bool) -> SwapBatch {
        SwapBatch {
            immediate,
            jobs: Vec::new(),
        }
    }

    /// The step's batch: deferred unless `VICTORY_VK_RESID_BATCH=0`.
    fn for_step() -> SwapBatch {
        SwapBatch::new(!resid_batch_on())
    }

    pub(crate) fn len(&self) -> usize {
        self.jobs.len()
    }
}

/// `VICTORY_VK_RESID_BATCH` (default on; `=0` begins every swap on its own
/// item, as before).
pub(crate) fn resid_batch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VICTORY_VK_RESID_BATCH").is_ok_and(|v| v.trim() == "0"))
}

/// vk-repoint-res-cut: `VICTORY_VK_FIN_LAST_ASYNC` (default on; `0` off):
/// phase 2 ([`Textures::finish_swaps`]) leaves the replaced images' `last`
/// to `vk-dead-drain` instead of reading `submitted()` itself (only while
/// the drainer runs).
fn fin_last_async_on() -> bool {
    crate::toggled!("VICTORY_VK_FIN_LAST_ASYNC", on)
}

/// vk-repoint-res-cut: phase-2 batches that left `last` to the drainer (10 s).
static FIN_DEFERRED: AtomicU64 = AtomicU64::new(0);

/// vk-residency-batch: 10 s totals of the batches begun: items (card
/// calls), swaps in them, the largest, and ns spent beginning them; then the
/// phase-2 batches (one `submitted()` each) and the swaps they finished.
static RESID_BATCH: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Frames a use stays "fresh" for a grow: the step asks `to_grow_among` for
/// textures used within this many frames of the policy's clock.
pub(crate) const GROW_WINDOW: u32 = 8;
/// Frames a texture must have been unused before a shrink may take its
/// levels (`pick_evictions`' `min_age`).
pub(crate) const EVICT_MIN_AGE: u32 = 120;
/// The pressure shrink picks its evictions at most this often (main 12-04).
pub(crate) const EVICT_PICK_MS: u64 = 50;

/// VRAM reclaim #5 (`VICTORY_VK_EVICT_BURST`, default on; `=0` off;
/// lap-flippable): while the card is at or over its budget
/// ([`BURST_FILL_PM`]), the pressure shrink takes textures unused for
/// [`BURST_MIN_AGE`] frames (not [`EVICT_MIN_AGE`]), begins up to
/// [`BURST_BEGIN_CAP`] swaps a step (not 6), and the over-budget step
/// budget is [`BURST_STEP_ITEMS`] items in [`BURST_STEP_MS`]. The 12-18
/// playtest sat at 104.5 % of its budget in cutscenes: 6 swaps a step of
/// 120-frame-old textures could not bring it down.
fn evict_burst_on() -> bool {
    crate::toggled!("VICTORY_VK_EVICT_BURST", on)
}

/// The fill (per mille of the budget) from which #5's burst runs.
pub(crate) const BURST_FILL_PM: u64 = 1000;
/// #5: the frames a texture must be unused for during a burst.
pub(crate) const BURST_MIN_AGE: u32 = 30;
/// #5: swaps one step may begin during a burst.
pub(crate) const BURST_BEGIN_CAP: usize = 24;
/// #5: the over-budget step budget during a burst.
pub(crate) const BURST_STEP_ITEMS: usize = 64;
pub(crate) const BURST_STEP_MS: u64 = 3;

/// The card's fill in per mille of its budget (0 without a figure).
fn fill_pm(b: &victory_mem::Budget) -> u64 {
    b.device_usage
        .saturating_mul(1000)
        .checked_div(b.device_budget)
        .unwrap_or(0)
}

/// #5: whether this step runs the burst, at fill `fill`.
fn burst_now(fill: u64) -> bool {
    fill >= BURST_FILL_PM && evict_burst_on()
}

/// VRAM reclaim #1 (`VICTORY_VK_EVICT_PREFER_FREE`, default on; `=0` off;
/// lap-flippable): the pressure shrink asks the policy for twice the bytes
/// it needs and begins first the shrinks whose old image gives memory back
/// to the driver (a dedicated image, or the last place of its block), then
/// the rest in the policy's order: a shrink that only makes a hole in a
/// shared block lowers nothing WDDM counts.
fn evict_prefer_free_on() -> bool {
    crate::toggled!("VICTORY_VK_EVICT_PREFER_FREE", on)
}

/// #1: `q` with the entries whose `frees[i]` is set first, each group in
/// its order.
fn prefer_freeing<T>(q: Vec<T>, frees: &[bool]) -> Vec<T> {
    let (mut first, mut rest) = (Vec::with_capacity(q.len()), Vec::new());
    for (i, e) in q.into_iter().enumerate() {
        if frees.get(i).copied().unwrap_or(false) {
            first.push(e);
        } else {
            rest.push(e);
        }
    }
    first.extend(rest);
    first
}

/// #1: pressure picks reordered, and the entries put first (all time).
pub(crate) static EVICT_PREFERRED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// #5: steps that ran the burst (all time).
pub(crate) static EVICT_BURSTS: AtomicU64 = AtomicU64::new(0);

/// A swap in flight. The entry is made *before* phase 1 (with `new: None`) so
/// a release-hook call that lands while phase 1 is running is in its window.
struct Pending {
    id: TextureId,
    /// The hook sequence read before phase 1 started: every hook call numbered
    /// above it may have uploaded to the old image outside what the copy
    /// waits for (a release handed in between), so those subresources are
    /// re-marked on the new image.
    seq0: u64,
    /// The new image, invisible to lists until phase 2; `None` while phase 1
    /// is running, and again once phase 2 has claimed it.
    new: Option<tex::Texture>,
    /// The copy item's epoch: phase 2 waits for it.
    e_copy: GpuEpoch,
    /// vk-fix-slot-audit: `submitted()` read after phase 2 made the new
    /// image's views ([`TexCard::prepare_views`]); the re-point waits for it
    /// (`None`: not made yet).
    views_gate: Option<GpuEpoch>,
    /// The finest level the new image holds (the policy's resident level
    /// once phase 2 is done).
    to: u32,
    /// Bytes a shrink frees once done (0 for a grow): counted against the
    /// pressure while the swap is in flight.
    freed: u64,
    /// A grow (`to` finer than the image it replaces), not a shrink or a
    /// move: [`bake_flush`] waits only for these.
    grow: bool,
    /// Subresources the release hook handled for this texture in calls
    /// numbered above `seq0` (uploaded to the old image, or returned not
    /// done): outstanding for the new image at the swap.
    window: BTreeSet<u32>,
    /// What phase 1 itself returned as not done (the new image lacks them).
    not_done: Vec<u32>,
}

/// [`Textures::swap_views`]'s answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SwapViews {
    /// Re-point now.
    Ready,
    /// The gate is not reached yet.
    Wait,
    /// Views were made now: the gate is read after them.
    Made,
}

/// vk-fix-slot-audit: swaps whose re-point waited for their views' gate.
pub(crate) static SWAP_VIEWS_GATED: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_VK_SWAP_VIEWS_FIRST` (on; `=0` off, the escape hatch): a swap's
/// new image gets its views before its re-point, and the re-point waits until
/// everything submitted before they were made is done
/// ([`TexCard::prepare_views`]; runs 1846-1850's device losses).
pub(crate) fn swap_views_first_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_SWAP_VIEWS_FIRST").map_or(true, |v| v.trim() != "0")
    })
}

/// vk-fix-slot-audit (run 1851: the swaps gated, still a loss at 225 s): an
/// adopt (`vkdesc::finish_texture_slot`: a slot showed the texture of a key
/// other slots waited for, as nulls) re-points every slot of the key at
/// once, writing the texture's views (made just now by the sync, a view
/// cache hit or not) into slots lists in flight read. Queued here instead
/// and re-pointed by [`Textures::adopt_step`] once everything submitted
/// after its views were made is done; the waiting slots stay null until.
static ADOPT_QUEUE: Mutex<Vec<(TexKey, Weak<VkTexture>, Vec<Arc<TexImage>>)>> =
    Mutex::new(Vec::new());
/// Adopts queued, gated (a gate read for them), re-pointed.
pub(crate) static ADOPTS_QUEUED: AtomicU64 = AtomicU64::new(0);
pub(crate) static ADOPTS_GATED: AtomicU64 = AtomicU64::new(0);
pub(crate) static ADOPTS_REPOINTED: AtomicU64 = AtomicU64::new(0);
/// Something is queued or waiting: [`Textures::adopt_step`] has work.
static ADOPT_ANY: AtomicBool = AtomicBool::new(false);

/// `vkdesc`'s adopt: queues the re-point of `key` onto `t` (see
/// [`ADOPT_QUEUE`]). False when off (`VICTORY_VK_SWAP_VIEWS_FIRST=0`): the
/// caller re-points at once, as before.
pub(crate) fn queue_adopt(key: TexKey, t: &Arc<VkTexture>) -> bool {
    queue_adopt_keep(key, t, None)
}

/// Like [`queue_adopt`], holding an optional `keep` (`TexImage` currently still
/// shown in a deferred slot) alive until `adopt_step` completes `repoint`, so
/// `retire_image` cannot null the slot before `adopt` writes the new view.
pub(crate) fn queue_adopt_keep(
    key: TexKey,
    t: &Arc<VkTexture>,
    keep: Option<Arc<TexImage>>,
) -> bool {
    if !swap_views_first_on() {
        return false;
    }
    let mut q = ADOPT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, _, kept)) = q.iter_mut().find(|(k, ..)| *k == key) {
        if let Some(img) = keep
            && !kept.iter().any(|x| Arc::ptr_eq(x, &img))
        {
            kept.push(img);
        }
    } else {
        let mut kept = Vec::new();
        if let Some(img) = keep {
            kept.push(img);
        }
        q.push((key, Arc::downgrade(t), kept));
        ADOPTS_QUEUED.fetch_add(1, Relaxed);
    }
    ADOPT_ANY.store(true, Release);
    true
}

/// If `key` is currently queued in `ADOPT_QUEUE` (e.g. a `repoint` just
/// requeued it under `W20A_FILL_KEPT`), attaches `keep` so the old image
/// cannot retire and null deferred slots before `adopt_step` completes.
pub(crate) fn adopt_keep_if_queued(key: TexKey, keep: &Arc<TexImage>) {
    if !ADOPT_ANY.load(Acquire) {
        return;
    }
    let mut q = ADOPT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, _, kept)) = q.iter_mut().find(|(k, ..)| *k == key)
        && !kept.iter().any(|x| Arc::ptr_eq(x, keep))
    {
        kept.push(keep.clone());
    }
}

#[derive(Default)]
struct Resid {
    /// Grow candidates, deduped by `VkTexture::queued`.
    grow: Vec<TextureId>,
    /// Swaps in flight, oldest first; at most one per texture.
    pending: Vec<Pending>,
    /// WP-M17 (`vk_tex/presence.rs`): textures whose presence is to be
    /// recomputed at the next step (the engine's feed, drained into here, and
    /// each new texture once).
    recompute: BTreeSet<TextureId>,
    /// Presence grows: the title mapped finer levels, oldest first.
    presence_grow: Vec<TextureId>,
    /// The ids in `presence_grow` (its dedupe; main 12-04).
    presence_set: HashSet<TextureId>,
    /// When the last pressure pick that started nothing was made (`now_ms`;
    /// 0: none pending).
    evict_pick_ms: u64,
    /// Picked pressure shrinks not started yet (texture, to, freed).
    evict_queue: std::collections::VecDeque<(TextureId, u32, u64)>,
    /// Textures in the arena's draining blocks, to move (main 12-04).
    drain_queue: std::collections::VecDeque<TextureId>,
    /// When the drain set was last picked (`now_ms`).
    drain_pick_ms: u64,
    /// Presence shrinks waiting out the hysteresis, by texture.
    shrink_wait: HashMap<TextureId, presence::ShrinkWait>,
    /// `(frame, wait)` of the last walk of `shrink_wait` that left nothing
    /// due behind: until the frame or the wait changes nothing more can be
    /// due (a new entry waits from the current frame, and the wait is at
    /// least one frame), so the walk is skipped.
    shrinks_scanned: Option<(u32, u32)>,
    /// Superseded textures no slot names, to shrink to their coarsest level
    /// (the audit fills it; the step drains it).
    super_shrink: Vec<TextureId>,
    /// Bytes pressure shrinks freed, finished within the last second: they
    /// have not shown in the budget reading yet.
    freed_recent: Vec<(u64, u64)>,
}

impl Textures {
    /// The last texture id given (ids grow: a texture with a larger id was
    /// made later).
    pub(crate) fn id_watermark(&self) -> u64 {
        self.next_id.load(Relaxed)
    }

    pub(crate) fn new() -> Textures {
        let t = Textures::default();
        t.stale_on.store(stale_on(), Relaxed);
        t.audit_full.store(cfg!(test) || budget_verbose(), Relaxed);
        t
    }

    /// Gives the table its card (once; `false` if it had one).
    pub(crate) fn attach(&self, card: Arc<dyn TexCard>) -> bool {
        self.card.set(card).is_ok()
    }

    /// The texture for `key`, made on first use (R01/R03/R04): `desc` and
    /// `address` as [`texture_desc`] takes them. Exactly one thread makes it
    /// when several ask at once; the others wait for that result. The
    /// creation runs with no lock held. The Arc returned is the caller's; the
    /// table keeps its own.
    ///
    /// Counts `created`, or `create_failed`, and the no-source reason.
    /// Drains the dead queue first (a `Create*` entry point).
    pub(crate) fn get_or_create(
        &self,
        key: TexKey,
        desc: &Desc,
        address: u64,
    ) -> Result<Arc<VkTexture>, CreateError> {
        let card = self.card.get().ok_or(CreateError::NotAttached)?;
        // The engine hooks' handles: the handle's texture, made by `mips`
        // (whatever key the caller had for it: a resource object at a loaded
        // handle names the handle's texture).
        if mips::installed() {
            let handle = match key {
                TexKey::Handle(h) => Some(h),
                _ if mips::is_handle(address) => Some(address),
                _ => None,
            };
            if let Some(h) = handle {
                return mips::texture(h).ok_or(CreateError::Handle);
            }
        }
        self.drain_dead();
        // Under the table lock: the slot only. The creation itself runs in
        // the cell's initialiser with no lock held; threads that asked for
        // the same key meanwhile block on the cell (`OnceLock`).
        let cell = {
            let mut table = lock(&self.table);
            match table.slots.get(&key) {
                Some(Slot::Ready(a)) => return Ok(a.clone()),
                Some(Slot::Creating(cell)) => cell.clone(),
                None => {
                    let cell = Arc::new(OnceLock::new());
                    table.slots.insert(key, Slot::Creating(cell.clone()));
                    cell
                }
            }
        };
        cell.get_or_init(|| {
            let made = self.create(&**card, key, desc, address);
            let mut table = lock(&self.table);
            let ours = matches!(
                table.slots.get(&key),
                Some(Slot::Creating(c)) if Arc::ptr_eq(c, &cell)
            );
            match (&made, ours) {
                (Ok(a), true) => {
                    table.slots.insert(key, Slot::Ready(a.clone()));
                    table.by_id.insert(a.texture_id(), Arc::downgrade(a));
                    self.fast_shard(&key)
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(key, a.clone());
                }
                // Refused: the next ask tries again.
                (Err(_), true) => {
                    table.slots.remove(&key);
                }
                // Released while it was being made: it is in no lookup; the
                // caller's Arc is the only one and retires at its drop.
                (_, false) => {}
            }
            drop(table);
            // WP-M20b: the title may have written the source before this
            // texture existed (it is made at first use): DirectStorage loads,
            // CPU fills, the Bink planes. The image is zero; nothing would
            // ever mark those bytes. So the whole source is marked, and the
            // next submission's release hook uploads every subresource (what
            // the card cannot take yet comes back not done and is retried by
            // id). In this order: the guard came first (in `create`), so a
            // store racing this create faults and marks again; the texture is
            // findable by id (above), so a hook call on another thread that
            // drains the mark finds it instead of skipping it; and the
            // upload's read comes after both.
            if let (Ok(a), true, true) = (&made, ours, initial_marks_on()) {
                let src = a.texture().desc.source.clone();
                if let Some(src) = src {
                    let bytes = card.mark_source(a.texture_id(), &src);
                    if bytes > 0 {
                        self.counts.initial_marks.fetch_add(1, Relaxed);
                        self.counts.initial_mark_bytes.fetch_add(bytes, Relaxed);
                    }
                }
            }
            // WP-M17: a map that landed between the presence read before the
            // create and the engine's watch (made by the create) was not
            // queued: the step checks every new texture once.
            if let (Ok(a), true) = (&made, ours)
                && self.presence_on.load(Relaxed)
            {
                lock(&self.resid).recompute.insert(a.texture_id());
            }
            // vk-tex-sup-reup-opt: the older textures under its source are
            // superseded from now (`vk_tex/eager_super.rs`). No lock held.
            if let (Ok(a), true) = (&made, ours) {
                self.eager_supersede(a);
            }
            made
        })
        .clone()
    }

    /// One creation: the description, an id, `tex::create`, the counters.
    fn create(
        &self,
        card: &dyn TexCard,
        key: TexKey,
        desc: &Desc,
        address: u64,
    ) -> Result<Arc<VkTexture>, CreateError> {
        let (td, why) = texture_desc(desc, address).map_err(|reason| {
            self.counts.no_source[reason.index()].fetch_add(1, Relaxed);
            CreateError::NoTexture(reason)
        })?;
        let id = self.next_id.fetch_add(1, Relaxed) + 1;
        let engine_id = u32::try_from(id).map_err(|_| CreateError::IdsExhausted)?;
        // WP-M17: made at the levels the title has mapped, not all of them.
        let present = if self.presence_on.load(Relaxed) {
            card.presence(&td)
        } else {
            None
        };
        // A texture of a kind whose GPU writes are copied back into its title
        // memory (`crate::vk_texback`, `VICTORY_TEXTURE_BACK`): only with a
        // source to land in.
        let back_kind = td.source.is_some()
            && crate::texback::desc_wanted(
                desc.dimension,
                desc.sample_count,
                desc.width,
                desc.height,
                desc.format,
            );
        // Wave 10: alias transient 2D 1-mip 1-layer render/depth/UAV targets
        // over shared physical pages (`VICTORY_VK_ALIAS_TARGETS`, default on).
        // Not a texback texture: its readback, recorded at its list's close,
        // must read what its own writes left, and a pooled image's tiles can
        // be taken over (and discarded) by another target meanwhile.
        let alias_keys: Option<Vec<(usize, usize)>> = {
            // Not a depth texture shaders also write (main 12-07, as D3D12's
            // `resource.rs` keeps `flags & 6 == 6` off its pool): its colour
            // twin (`twin.rs`) is copied back into it whole after each such
            // dispatch, a write of every page the title's dispatch never
            // made, over whichever target the title has handed those pages
            // to (the 16x8 / 32x16 blocks of runs 1616/1619).
            // `VICTORY_VK_ALIAS_DEPTH_UAV=1` (diagnostic) pools them again.
            static DEPTH_UAV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let depth_uav_ok = *DEPTH_UAV.get_or_init(|| {
                std::env::var("VICTORY_VK_ALIAS_DEPTH_UAV").is_ok_and(|v| v == "1")
            });
            let twinned = desc.flags & 4 != 0 && is_depth_stencil(desc.flags, td.dxgi);
            let target_like =
                desc.flags & (1 | 2 | 4) != 0 && (depth_uav_ok || !twinned) && !back_kind;
            let shape_ok = td.image_type == vk::ImageType::TYPE_2D
                && td.mips == 1
                && td.layers == 1
                && td.samples == vk::SampleCountFlags::TYPE_1;
            let fp = if target_like && shape_ok && address != 0 && address % (64 << 10) == 0 {
                victory_decode::texture::footprint(desc).map_or(0, |a| a.size)
            } else {
                0
            };
            // Magenta fix (12-08): float HDR colour targets off the pool
            // (`VICTORY_VK_ALIAS_EXCLUDE_HDR`, all or chosen formats);
            // counted either way, per format.
            let fp = if fp > 0 && crate::vk_alias_own::hdr_float(td.dxgi) {
                use crate::vk_alias_own as own;
                let bytes = fp.div_ceil(64 << 10) * (64 << 10);
                let excluded = own::exclude_hdr_format(td.dxgi);
                own::note_hdr(td.dxgi, bytes, excluded);
                if excluded { 0 } else { fp }
            } else {
                fp
            };
            if fp > 0 {
                let pages = fp.div_ceil(64 << 10) as usize;
                let keys = crate::resource::physical_pages(address, fp);
                (keys.len() == pages).then_some(keys)
            } else {
                None
            }
        };
        let made = card
            .create_aliased(
                TextureId(engine_id),
                &td,
                present.as_deref(),
                alias_keys.as_deref(),
            )
            .map_err(|e| {
                self.counts.create_failed.fetch_add(1, Relaxed);
                CreateError::Card(e)
            })?;
        if let Some(reason) = why {
            self.counts.no_source[reason.index()].fetch_add(1, Relaxed);
        }
        self.counts.created.fetch_add(1, Relaxed);
        self.dead.live.fetch_add(1, Relaxed);
        // WP-M20b: a source in class B memory is guarded against the CPU's
        // writes (the kernel's write watch can't see them): the first store
        // to it marks the texture. Before the texture is findable by id, so
        // no hook call sees it unguarded. (A source that is not class B, or
        // the title's own heap, is the write watch's.)
        if let Some(src) = &td.source
            && source_guards_on()
            && card.guard_source(TextureId(engine_id), src)
        {
            self.counts.src_guarded.fetch_add(1, Relaxed);
        }
        // WP-M18b: the UAV flag on a depth/stencil image was dropped (counted;
        // the first few at debug).
        if desc.flags & 4 != 0 && is_depth_stencil(desc.flags, td.dxgi) {
            let n = self.counts.storage_dropped_depth.fetch_add(1, Relaxed) + 1;
            if n <= 4 {
                tracing::debug!(
                    flags = format_args!("{:#x}", desc.flags),
                    format = desc.format,
                    "vk texture: the unordered access flag on a depth/stencil image is dropped (no STORAGE usage)"
                );
            }
        }
        // WP-M18b: over the title heap's unwatched Buffer region, the CPU's
        // texel writes are never seen: counted and logged.
        let footprint = victory_decode::texture::footprint(desc).map_or(0, |a| a.size);
        crate::vk_heap::note_texture(address, footprint, desc.format);
        // WP-M20a: where the source bytes are (and, for the write-watched
        // kinds, the range joins the CPU-write harvest).
        let (class, bytes) = match &td.source {
            None => (SourceClass::NoSource, footprint),
            Some(s) => {
                let extent = s
                    .subresources
                    .iter()
                    .map(|&(o, l)| o + l)
                    .max()
                    .unwrap_or(0);
                let bytes = if extent == 0 { footprint } else { extent };
                (card.register_source(id, address, bytes), bytes)
            }
        };
        let k = class.index();
        self.counts.class_created[k].fetch_add(1, Relaxed);
        self.counts.class_bytes[k].fetch_add(bytes, Relaxed);
        // The first 16 of each class from `VICTORY_VK_PLANE_LOG_FROM_FRAME` on
        // (the cap counts from there: run 1121 filled every cap before the
        // intro movie began). A load first: once full a class pays no more
        // contended adds.
        let seen = &self.counts.class_logged[k];
        if card.frame() >= self.log_from_frame.load(Relaxed)
            && seen.load(Relaxed) < CLASS_LOGGED
            && seen.fetch_add(1, Relaxed) < CLASS_LOGGED
        {
            tracing::info!(
                class = class.name(),
                at = format_args!("{address:#x}"),
                bytes,
                format = desc.format,
                dxgi = td.dxgi,
                width = td.extent.width,
                height = td.extent.height,
                depth = td.extent.depth,
                mips = td.mips,
                layers = td.layers,
                tiling = td.source.as_ref().map(|s| s.tiling),
                flags = format_args!(
                    "{:#x} {}{}{}{}",
                    desc.flags,
                    if desc.flags & 1 != 0 { "RT " } else { "" },
                    if desc.flags & 2 != 0 { "DS " } else { "" },
                    if desc.flags & 4 != 0 { "UAV " } else { "" },
                    if desc.flags & 8 != 0 { "deny-SRV" } else { "" },
                ),
                frame = card.frame(),
                no_source = ?why,
                "vk texture by source class"
            );
        }
        let twin = if desc.flags & 4 != 0 && is_depth_stencil(desc.flags, td.dxgi) {
            twin::make(card, &td, desc.format, &self.next_id, &self.dead)
        } else {
            None
        };
        if made.first_level > 0 {
            mark_shrunk(TextureId(id as u32));
        }
        // The UI glyph cache (`class_c_refresh`): a sampled-only texture over
        // class C is re-read from the card while in use (its CPU writes cannot
        // be seen).
        let sampled_only = tex::residency_eligible(td.usage);
        if class == SourceClass::ClassC
            && sampled_only
            && class_c_refresh::on()
            && let Some(source) = td.source.as_ref()
            && let Some(h) = class_c_refresh::hull(source)
        {
            // Copied on the card out of the BAR arena (LINEAR, not 3D: the
            // upload's `bar_copy`), so refreshed every frame; else read on
            // the CPU, every `cpu_interval` frames.
            let card = td.image_type != vk::ImageType::TYPE_3D
                && class_c_refresh::on_card(
                    source,
                    victory_vk::vram::class_c_card_read(),
                    |start, end| victory_vk::vram::bar_home_buffer(start, end).is_some(),
                );
            self.class_c_refresh.register(TextureId(engine_id), h, card);
        }
        Ok(Arc::new(VkTexture {
            id,
            key,
            first: AtomicU32::new(made.first_level),
            cur_image: AtomicU64::new(vk::Handle::as_raw(made.image)),
            swaps: AtomicU32::new(0),
            queued: AtomicBool::new(false),
            cur: RwLock::new(TexImage::new(made, self.dead.clone())),
            last: OnceLock::new(),
            dead: self.dead.clone(),
            class,
            uploaded: Mutex::new(BTreeSet::new()),
            reup_count: AtomicU32::new(0),
            last_upload_frame: AtomicU32::new(u32::MAX),
            needs_rearm: AtomicBool::new(false),
            hash_misses: AtomicU32::new(0),
            stream_write: AtomicU32::new(0),
            partial_dense: AtomicU32::new(0),
            superseded: AtomicBool::new(false),
            superseded_unslotted: AtomicBool::new(false),
            eager_gen: AtomicU32::new(0),
            eager_queued: AtomicBool::new(false),
            eager_asked: AtomicU32::new(0),
            covered_whole: AtomicBool::new(false),
            born: crate::frame::current() as u32,
            sup_same: AtomicBool::new(false),
            swap_maybe: AtomicBool::new(false),
            held_small: AtomicBool::new(false),
            sampled_only,
            copy_src: AtomicBool::new(false),
            stale: Mutex::new(false),
            twin,
            back_kind,
            back: std::sync::atomic::AtomicU8::new(0),
            back_seq: AtomicU64::new(0),
            handle: false,
        }))
    }

    /// The texture a key has, if made and not released.
    #[inline]
    fn fast_shard(
        &self,
        key: &TexKey,
    ) -> &RwLock<victory_mem::fxhash::FxHashMap<TexKey, Arc<VkTexture>>> {
        use std::hash::{Hash, Hasher};
        let mut h = victory_mem::fxhash::FxHasher::default();
        key.hash(&mut h);
        &self.fast_slots.0[(h.finish() as usize) & (FAST_SLOT_SHARDS - 1)].0
    }

    #[cfg(test)]
    pub(crate) fn clear_slots_for_test(&self) {
        let mut table = lock(&self.table);
        table.slots.clear();
        table.by_id.clear();
        for shard in self.fast_slots.0.iter() {
            shard.0.write().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    pub(crate) fn lookup(&self, key: &TexKey) -> Option<Arc<VkTexture>> {
        self.fast_shard(key)
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .cloned()
    }

    /// If `res` is a live aliased render/depth/UAV target (`ALIAS_BLOCK`),
    /// returns `(Arc<VkTexture>, vk::Image, vk::ImageAspectFlags)` so aliasing
    /// and discard barriers can emit `UNDEFINED -> GENERAL` to reset hardware
    /// DCC metadata on shared physical tiles.
    pub(crate) fn aliased_target(
        &self,
        res: usize,
    ) -> Option<(Arc<VkTexture>, vk::Image, vk::ImageAspectFlags)> {
        let vk = self.lookup(&TexKey::Resource(res))?;
        let snap = vk.texture();
        if snap.place.block != victory_vk::mem::image_arena::ALIAS_BLOCK {
            return None;
        }
        let aspect = alias_aspect(snap.desc.dxgi);
        let image = snap.image;
        Some((vk, image, aspect))
    }

    /// Diagnostics (vk-lead r1l, the green movie): the live textures whose
    /// source starts at `address` (one allocation the title views in several
    /// formats is several textures under vk). No table lock: the live
    /// textures are [`Self::live_snapshot`]'s.
    pub(crate) fn at_source(&self, address: u64) -> Vec<Arc<VkTexture>> {
        self.live_snapshot()
            .into_iter()
            .filter(|a| {
                a.texture()
                    .desc
                    .source
                    .as_ref()
                    .is_some_and(|s| s.address == address)
            })
            .collect()
    }

    /// The live textures (every `Slot::Ready` of the table), for a walk
    /// outside every lock: read from the fast mirror (`fast_slots`, which
    /// the table's writers keep in step with its ready slots under the
    /// table's lock), never under `table`.
    ///
    /// vk-audit-spike-killer (run 1773, 63,590 live textures): the audit
    /// cloned every Arc under `table`, which every texture lookup, creation,
    /// release and `by_id` takes. Here each shard's keys are copied under its
    /// read lock (no Arc touched; lookups, which read, are not held up), then
    /// the Arcs are cloned [`LIVE_CHUNK`] at a time under a fresh read lock.
    /// A texture made or released between the two reads is in or out as it
    /// falls, as with any snapshot.
    pub(crate) fn live_snapshot(&self) -> Vec<Arc<VkTexture>> {
        let mut live = Vec::new();
        let mut keys: Vec<TexKey> = Vec::new();
        for shard in self.fast_slots.0.iter() {
            let shard = &shard.0;
            keys.clear();
            keys.extend(
                shard
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .keys()
                    .copied(),
            );
            live.reserve(keys.len());
            for chunk in keys.chunks(LIVE_CHUNK) {
                let s = shard.read().unwrap_or_else(|e| e.into_inner());
                live.extend(chunk.iter().filter_map(|k| s.get(k).cloned()));
            }
        }
        live
    }

    /// WP-M23: what the live textures are made of (`audit.rs`), with the
    /// upload backlog (textures and subresources in `table.pending`). The
    /// live textures come from [`Self::live_snapshot`] (no `table` lock);
    /// the table's lock is held for the backlog count only. Every texture is
    /// read after, with no lock of ours (the page table reads are
    /// lock-free). Cost: one pass over the live textures, so the audit's own
    /// thread runs it ([`audit_tick`]); each part's time goes to
    /// [`AUDIT_PHASE_US`] for the audit line.
    pub(crate) fn audit(&self) -> (audit::Report, u64, u64) {
        let t0 = std::time::Instant::now();
        // vk-tex-sup-reup-opt: an eager flag made from here on is newer than
        // this snapshot (`eager_super.rs`).
        let pass_gen = eager_super::AUDIT_GEN.fetch_add(1, AcqRel).wrapping_add(1);
        let live = {
            let _normal = audit_prio::Normal::raise();
            self.live_snapshot()
        };
        let (pending_textures, pending_subs) = {
            let table = lock(&self.table);
            let subs: u64 = table
                .pending
                .values()
                .chain(table.held.values())
                .map(|s| s.len() as u64)
                .sum();
            (table.pending.len() as u64 + table.held.len() as u64, subs)
        };
        let t1 = std::time::Instant::now();
        let card = self.card.get().map(|c| &**c);
        let full = self.audit_full.load(Relaxed);
        let mut items: Vec<audit::Item> = live.iter().map(|a| audit_item(card, a, full)).collect();
        let t2 = std::time::Instant::now();
        let mut report = if full {
            audit::analyse(&mut items)
        } else {
            audit::analyse_lean(&mut items)
        };
        let t3 = std::time::Instant::now();
        let mut t4 = t3;
        let mut t5 = t3;
        // WP-M25: the textures a newer one overlaps are flagged (the hook
        // counts what lands on them), and for the old ones of the overlap
        // clusters the heap slots that name them and their last use are read.
        for (a, it) in live.iter().zip(&items) {
            // vk-tex-sup-reup-opt: an eager flag made after the snapshot
            // stays (its newer texture is not in this pass); one made before
            // is this pass's to say, and its eager state ends.
            let g = a.eager_gen.load(Relaxed);
            let after = g != 0 && g.wrapping_sub(pass_gen) as i32 > 0;
            a.superseded.store(it.superseded || after, Relaxed);
            a.covered_whole.store(it.superseded && it.covered, Relaxed);
            if g != 0 && !after {
                let _ = a.eager_gen.compare_exchange(g, 0, Relaxed, Relaxed);
            }
        }
        if let Some(card) = card {
            {
                let _normal = audit_prio::Normal::raise();
                read_old(card, &live, &mut items, full);
            }
            t4 = std::time::Instant::now();
            let now = card.policy().clock();
            // vk-fix-mottled-tex: "unslotted" means what it says, no heap slot
            // names the texture. The 12-06 "cold superseded" rule (a last-named
            // stamp 15+ frames old) also flagged textures live slots still
            // name: a stamp is "last named", not "last sampled" (a bindless
            // slot written once is sampled every frame with an old stamp), so
            // such a texture went stale while drawn, never came back (only a
            // 0 -> 1 naming revives one) and showed whatever its image held
            // when it stopped (runs 1813/1816/1817: the wrong billboard and the
            // mottled generator). See [`stale_while_named_allowed`].
            let cold = stale_while_named_allowed().then_some(COLD_SUPER_FRAMES);
            for (a, it) in live.iter().zip(&items) {
                a.superseded_unslotted.store(
                    unslotted(it.superseded, it.slots, it.last_use, now, cold),
                    Relaxed,
                );
            }
            report.sup = audit::tally(&items, now);
            if super_shrink_on() {
                let min_age = super_shrink_frames();
                // vk-tex-super-and-res-opt (`res_skip`): what the retire
                // takes at this pass or the next is not shrunk first.
                let skip_retirable = res_skip::on() && retire::on();
                let mut skipped = 0u64;
                let ids: Vec<TextureId> = live
                    .iter()
                    .zip(&items)
                    .filter(|(a, it)| {
                        it.superseded
                            && it.eligible
                            && it.slots == Some(0)
                            && !a.held_small.load(Relaxed)
                            // A copy source is read by lists with no slot (run 1214).
                            && !a.copy_src.load(Relaxed)
                            && it.last_use.is_none_or(|l| {
                                let age = now.wrapping_sub(l);
                                age >= min_age && age <= i32::MAX as u32
                            })
                    })
                    .filter(|(a, it)| {
                        let retirable = skip_retirable
                            && (it.covered || retire::partial_on())
                            && a.sampled_only
                            && matches!(a.key(), TexKey::Resource(_));
                        skipped += u64::from(retirable);
                        !retirable
                    })
                    .map(|(a, _)| a.texture_id())
                    .collect();
                res_skip::SUPER_SKIPPED.fetch_add(skipped, Relaxed);
                if !ids.is_empty() {
                    let mut r = lock(&self.resid);
                    r.super_shrink = ids;
                }
            }
            t5 = std::time::Instant::now();
            #[cfg(test)]
            let run_retire = retire::on() && self.retire_in_audit.load(Relaxed);
            #[cfg(not(test))]
            let run_retire = retire::on();
            if run_retire {
                let cands = retire::candidates(&live, &items, now);
                let _normal = audit_prio::Normal::raise();
                self.retire_pass(card, cands);
            }
        }
        if eager_super::on() {
            self.eager.prune();
        }
        if report.split_bytes[0] >= (2048 << 20) {
            static DUMPED_NON_ELIG: Once = Once::new();
            DUMPED_NON_ELIG.call_once(|| {
                let mut by_shape: HashMap<
                    (u32, i32, u32, u32, u32, u32, u32, u32, bool),
                    (u32, u64),
                > = HashMap::new();
                for a in &live {
                    let img = a.texture();
                    let d = &img.desc;
                    if tex::residency_eligible(d.usage) {
                        continue;
                    }
                    let aliased = img.place.block == victory_vk::mem::image_arena::ALIAS_BLOCK;
                    let key = (
                        d.dxgi,
                        d.image_type.as_raw(),
                        d.extent.width,
                        d.extent.height,
                        d.extent.depth,
                        d.layers,
                        d.mips,
                        d.usage.as_raw(),
                        aliased,
                    );
                    let e = by_shape.entry(key).or_default();
                    e.0 += 1;
                    e.1 += img.place.size;
                }
                let mut rows: Vec<_> = by_shape.into_iter().collect();
                rows.sort_unstable_by_key(|a| std::cmp::Reverse(a.1.1));
                let summary: Vec<String> = rows
                    .into_iter()
                    .take(20)
                    .map(|((dxgi, ty, w, h, d, l, m, u, al), (n, bytes))| {
                        format!(
                            "dxgi={dxgi} t={ty} {w}x{h}x{d} L{l} M{m} u={u:#x} al={} n={n}={}MB",
                            u8::from(al),
                            bytes >> 20
                        )
                    })
                    .collect();
                tracing::info!(
                    total_mb = report.split_bytes[0] >> 20,
                    top = %summary.join(" | "),
                    "vk texture non_elig top groups"
                );
            });
        }
        let t6 = std::time::Instant::now();
        drop(items);
        drop(live);
        let t7 = std::time::Instant::now();
        let us = |a: std::time::Instant, b: std::time::Instant| {
            b.saturating_duration_since(a).as_micros() as u64
        };
        for (slot, v) in AUDIT_PHASE_US.iter().zip([
            us(t0, t1),
            us(t1, t2),
            us(t2, t3),
            us(t3, t4),
            us(t4, t5),
            us(t5, t6),
            us(t6, t7),
        ]) {
            slot.store(v, Relaxed);
        }
        (report, pending_textures, pending_subs)
    }

    /// Magenta fix (12-08, `vk_alias_own::readers_on`): the textures queued
    /// at submission as readers after a takeover get an image of their own
    /// off the alias pool, as a residency swap's phase 2 does (swap, re-point,
    /// `last`, the old image retires when its last holder lets go), with no
    /// copy: the old image held another target's bytes. Lists recorded from
    /// here name the new image; one recorded before reads the old once more.
    /// Up to `VICTORY_VK_ALIAS_PRIVATE_MB` in all; past it, counted. A title
    /// entry point, no backend lock held.
    ///
    /// vk-fix-slot-audit: the new image's views are made before the
    /// re-point and the re-point waits for the gate read after them (as a
    /// residency swap's, [`Self::swap_views`]): the move is parked in
    /// `private_wait` and finished by a later call.
    pub(crate) fn alias_private_step(&self) {
        use crate::vk_alias_own as own;
        let ids = own::take_private();
        let parked = !lock(&self.private_wait).is_empty();
        if ids.is_empty() && !parked {
            return;
        }
        let Some(card) = self.card.get() else {
            return;
        };
        let card: &dyn TexCard = &**card;
        if parked {
            self.private_finish_parked(card);
        }
        for id in ids {
            if lock(&self.private_wait)
                .iter()
                .any(|(w, _, _, _)| w.0 == id)
            {
                continue;
            }
            let Some(vk) = self.by_id(TextureId(id)) else {
                continue;
            };
            let cur = vk.texture();
            if cur.alias().is_none() {
                continue;
            }
            let bytes = cur.place.size;
            let moved = own::PRIVATE_NOW[own::PRIV_BYTES].load(Relaxed);
            if moved.saturating_add(bytes) > own::private_cap_bytes() {
                let n = own::PRIVATE_NOW[own::PRIV_CAPPED].fetch_add(1, Relaxed);
                if n == 0 {
                    tracing::warn!(
                        texture = id,
                        mb = bytes >> 20,
                        moved_mb = moved >> 20,
                        "vk alias readers: the private cap is reached (VICTORY_VK_ALIAS_PRIVATE_MB); readers stay on the pool"
                    );
                }
                continue;
            }
            let new = match card.create_private(&cur) {
                Ok(n) => n,
                Err(e) => {
                    tracing::warn!(texture = id, error = %e, "vk alias readers: no private image");
                    continue;
                }
            };
            let was = cur.image;
            drop(cur);
            // The bytes count from here: a parked move holds its image.
            own::PRIVATE_NOW[own::PRIV_BYTES].fetch_add(bytes, Relaxed);
            if swap_views_first_on()
                && card.prepare_views(
                    vk.key(),
                    new.image,
                    &new.desc,
                    new.first_level,
                    vk.twin().is_some(),
                ) > 0
            {
                let gate = card.submitted();
                SWAP_VIEWS_GATED.fetch_add(1, Relaxed);
                lock(&self.private_wait).push((TextureId(id), new, gate, was));
                continue;
            }
            Self::private_finish(card, id, &vk, new);
        }
    }

    /// The parked alias-private moves whose gate is reached: each is
    /// finished, or parked again when its views needed making once more
    /// (a slot gained one meanwhile), or its new image retired when the
    /// texture went or no longer holds the image the move was made for.
    fn private_finish_parked(&self, card: &dyn TexCard) {
        use crate::vk_alias_own as own;
        let due: Vec<_> = {
            let mut w = lock(&self.private_wait);
            let (due, keep): (Vec<_>, Vec<_>) =
                w.drain(..).partition(|(_, _, g, _)| card.reached(*g));
            *w = keep;
            due
        };
        let mut again = Vec::new();
        for (id, new, _, was) in due {
            let vk = self.by_id(id).filter(|vk| vk.texture().image == was);
            let Some(vk) = vk else {
                own::PRIVATE_NOW[own::PRIV_BYTES].fetch_sub(new.place.size, Relaxed);
                card.retire_replaced(new, card.submitted());
                continue;
            };
            if card.prepare_views(
                vk.key(),
                new.image,
                &new.desc,
                new.first_level,
                vk.twin().is_some(),
            ) > 0
            {
                again.push((id, new, was));
                continue;
            }
            Self::private_finish(card, id.0, &vk, new);
        }
        if !again.is_empty() {
            let gate = card.submitted();
            lock(&self.private_wait).extend(again.into_iter().map(|(i, n, w)| (i, n, gate, w)));
        }
    }

    /// An alias-private move's swap, re-point and `last` (its new image's
    /// views made before a gate the card has passed, or the switch off).
    fn private_finish(card: &dyn TexCard, id: u32, vk: &Arc<VkTexture>, new: tex::Texture) {
        use crate::vk_alias_own as own;
        let bytes = new.place.size;
        {
            let old = vk.swap_image(new);
            card.repoint(vk.key(), vk);
            // After the re-point: a list submitted before it read the old image.
            let last = card.submitted();
            old.replace_at(last);
            let n = own::PRIVATE_NOW[own::PRIV_MOVED].fetch_add(1, Relaxed) + 1;
            if n <= 64 {
                tracing::info!(
                    texture = id,
                    format = old.desc.dxgi,
                    width = old.desc.extent.width,
                    height = old.desc.extent.height,
                    mb = format_args!("{:.1}", bytes as f64 / f64::from(1u32 << 20)),
                    "vk alias readers: a target read after another took its tiles goes off the pool"
                );
            }
            drop(old);
        }
    }

    /// vk-fix-slot-audit: the adopts [`queue_adopt`] queued get their views
    /// made (or found) and a gate read after; a waiting one whose gate the
    /// card has reached is re-pointed, or gated again when its texture's
    /// image changed meanwhile, or dropped when the texture went (its slots
    /// stay waiting for the next). A key queued again while waiting starts over (its new
    /// slot's view may be newer than the gate). A title entry point, no
    /// backend lock held.
    pub(crate) fn adopt_step(&self) {
        // vk-w20a: the safe serial moves on even with no adopt waiting.
        if let Some(card) = self.card.get() {
            card.w20a_tick();
        }
        if !ADOPT_ANY.load(Acquire) {
            return;
        }
        let Some(card) = self.card.get() else {
            return;
        };
        let card: &dyn TexCard = &**card;
        let mut queued =
            std::mem::take(&mut *ADOPT_QUEUE.lock().unwrap_or_else(|e| e.into_inner()));
        let due: Vec<_> = {
            let mut w = lock(&self.adopt_wait);
            let mut remaining = Vec::with_capacity(w.len());
            for item in w.drain(..) {
                if let Some((_, _, qkept)) = queued.iter_mut().find(|(q, ..)| *q == item.0) {
                    for img in item.4 {
                        if !qkept.iter().any(|x| Arc::ptr_eq(x, &img)) {
                            qkept.push(img);
                        }
                    }
                } else {
                    remaining.push(item);
                }
            }
            let (due, keep): (Vec<_>, Vec<_>) = remaining
                .into_iter()
                .partition(|(.., g, _)| card.reached(*g));
            *w = keep;
            due
        };
        // The texture's image and how many views were made now.
        let prepare = |key: TexKey, t: &Arc<VkTexture>| -> (vk::Image, usize) {
            let cur = t.texture();
            let made = card.prepare_views(
                key,
                cur.image,
                &cur.desc,
                cur.first_level,
                t.twin().is_some(),
            );
            (cur.image, made)
        };
        let mut gate_now: Vec<(TexKey, Weak<VkTexture>, vk::Image, Vec<Arc<TexImage>>)> =
            Vec::new();
        for (key, weak, kept) in queued {
            let Some(t) = weak.upgrade() else {
                continue;
            };
            let (image, _) = prepare(key, &t);
            gate_now.push((key, weak, image, kept));
        }
        for (key, weak, image, _, kept) in due {
            let Some(t) = weak.upgrade() else {
                continue;
            };
            // vk-w16b: a slot that named the key since the gate was read may
            // need a view made now: gated again, as an image change is.
            let (now, made) = prepare(key, &t);
            if now != image || made > 0 {
                gate_now.push((key, weak, now, kept));
                continue;
            }
            card.repoint(key, &t);
            ADOPTS_REPOINTED.fetch_add(1, Relaxed);
            drop(kept);
        }
        if !gate_now.is_empty() {
            let g = card.submitted();
            ADOPTS_GATED.fetch_add(gate_now.len() as u64, Relaxed);
            lock(&self.adopt_wait).extend(
                gate_now
                    .into_iter()
                    .map(|(k, w, i, kept)| (k, w, i, g, kept)),
            );
        }
        let q = ADOPT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let any = !q.is_empty() || !lock(&self.adopt_wait).is_empty();
        ADOPT_ANY.store(any, Release);
        drop(q);
    }

    /// `VICTORY_DLSS_PROBE=1`: the live single-level 2D textures of at most
    /// 4x4 texels in a float format (the title's exposure values).
    pub(crate) fn tiny_float(&self) -> Vec<Arc<VkTexture>> {
        use ash::vk::Format as F;
        let weak: Vec<_> = lock(&self.table)
            .by_id
            .iter()
            .map(|(_, w)| w.clone())
            .collect();
        weak.into_iter()
            .filter_map(|w| w.upgrade())
            .filter(|t| {
                let d = &t.texture().desc;
                d.extent.width <= 8
                    && d.extent.height <= 8
                    && d.extent.depth <= 1
                    && matches!(
                        t.texture().format,
                        F::R32G32B32A32_SFLOAT
                            | F::R32G32_SFLOAT
                            | F::R32_SFLOAT
                            | F::R16G16B16A16_SFLOAT
                    )
            })
            .collect()
    }

    /// The release hook's lookup: the live texture with this engine id.
    pub(crate) fn by_id(&self, id: TextureId) -> Option<Arc<VkTexture>> {
        // The table is let go before the upgrade: the Arc may be the last
        // one (a release that raced) and its drop takes the dead queue's lock.
        let weak = lock(&self.table).by_id.get(&id).cloned()?;
        weak.upgrade()
    }

    /// Retires dead textures, oldest first, a bounded batch a call
    /// ([`dead_batch`]: `VICTORY_VK_DEAD_BATCH`, 64, or an eighth of the
    /// queue if that is more; 0: all). Title-thread entry points (Release,
    /// `ExecuteCommandLists`, `Create*`, the residency step) call it, 20-40
    /// times a frame, so a burst of thousands of drops is spread over a few
    /// calls instead of one multi-ms stall (run 1749: `drain_dead_ms` up to
    /// 2.1 s / 10 s in bursts). [`Self::drain_dead_all`] empties the queue.
    ///
    /// vk-wave4: with `vk-dead-drain` running ([`Self::start_dead_drain`],
    /// `VICTORY_VK_DEAD_ASYNC`, default on) this only wakes it when the
    /// queue holds something, and returns 0: no lock, no card call on the
    /// caller's thread (`dead_drain.rs`).
    pub(crate) fn drain_dead(&self) -> usize {
        if self.drainer.running() {
            if self.dead_depth_now() > 0 {
                self.drainer.kick();
            }
            return 0;
        }
        self.drain_dead_up_to(dead_batch())
    }

    /// Retires every dead texture (shutdown, tests).
    #[allow(dead_code)]
    pub(crate) fn drain_dead_all(&self) -> usize {
        self.drain_dead_up_to(usize::MAX)
    }

    /// Retires up to `batch` dead textures (or an eighth of the queue if
    /// more; `usize::MAX`: all): `card.retire(texture, last)` with the `last`
    /// stored at Release, or `card.submitted()` read now for one never
    /// released. Takes them out of the queue under its leaf lock and calls
    /// the card with nothing held. Returns how many textures (not replaced
    /// images) retired. Never from a `Retire` closure, the watcher or the hook.
    fn drain_dead_up_to(&self, batch: usize) -> usize {
        self.drain_dead_batch(batch).0
    }

    /// [`Self::drain_dead_up_to`]'s body: returns (textures retired, images
    /// taken out of the queue, replaced ones included). `vk-dead-drain`
    /// calls it until nothing is taken.
    fn drain_dead_batch(&self, batch: usize) -> (usize, usize) {
        if self.dead_depth_now() == 0 {
            return (0, 0);
        }
        let Some(card) = self.card.get() else {
            return (0, 0);
        };
        let items: std::collections::VecDeque<Dead> = {
            let mut q = lock(&self.dead.q);
            let n = q.len();
            // A backlog larger than 8 batches drains by an eighth a call, so
            // it can never grow without bound.
            let take = batch.max(n / 8);
            if take >= n {
                std::mem::take(&mut *q)
            } else {
                q.drain(..take).collect()
            }
        };
        let taken = items.len();
        let mut gone = Vec::with_capacity(items.len());
        let mut retiring = Vec::with_capacity(items.len());
        // vk-wave4: `submitted()` (the submitter's `st`) once a batch, not
        // once a never-released image: every image here was dead when it
        // was taken out of the queue above, so one read after that covers
        // the uses of all of them, as a read per image did.
        let mut now: Option<GpuEpoch> = None;
        for Dead {
            tex,
            last,
            until,
            replaced,
        } in items
        {
            let last = last.unwrap_or_else(|| {
                // Never released: nothing named it any more, so everything
                // submitted so far covers its uses.
                if !replaced {
                    self.counts.retired_unreleased.fetch_add(1, Relaxed);
                }
                *now.get_or_insert_with(|| card.submitted())
            });
            // A list that recorded against the image may be submitted after
            // `last` was read: the later of the two.
            let last = last.max(&until);
            if replaced {
                card.retire_replaced(tex, last);
                self.counts.retired_replaced.fetch_add(1, Relaxed);
                self.dead.depth_replaced.fetch_sub(1, Relaxed);
                continue;
            }
            gone.push(tex.id);
            // A texture dropped without a Release still has its range.
            card.forget_source(u64::from(tex.id.0));
            // WP-M20b: a texture dropped without a Release still has its
            // guard (idempotent for one that was released).
            card.unguard_source(tex.id);
            retiring.push((tex, last));
        }
        // vk-desc-sync-fast: the batch's textures retire together (one pass
        // of the view cache's index for all their slots).
        let n = retiring.len();
        if n != 0 {
            card.retire_batch(retiring);
            self.counts.retired.fetch_add(n as u64, Relaxed);
            self.dead.depth.fetch_sub(n as u64, Relaxed);
        }
        // A texture that dropped without a Release left its id lookup behind.
        // (Only replaced images: the table is not taken.)
        if !gone.is_empty() {
            let mut table = lock(&self.table);
            for id in &gone {
                if table.by_id.get(id).is_some_and(|w| w.strong_count() == 0) {
                    table.by_id.remove(id);
                    table.pending.remove(id);
                    table.held.remove(id);
                }
            }
        }
        (gone.len(), taken)
    }

    /// Release (R09) of the texture of `key`, in D4's order (module doc).
    /// The three closures are the frontend's own steps: `remove_lookups` is
    /// step 1's part that is not ours (`PLACED_TEXTURES`, `TARGETS_AT`, the
    /// table of textures: it runs first, then this table and the id lookup
    /// are emptied of the key; all before `submitted()`),
    /// `forget_descriptors` step 3 and `free_title_memory` step 5. All three
    /// run, in that order, even when `key` has no texture (a resource no draw
    /// ever used). Returns whether there was one.
    pub(crate) fn release(
        &self,
        key: &TexKey,
        remove_lookups: impl FnOnce(),
        forget_descriptors: impl FnOnce(),
        free_title_memory: impl FnOnce(),
    ) -> bool {
        // 1. Out of every lookup.
        remove_lookups();
        let taken = {
            let mut table = lock(&self.table);
            let slot = table.slots.remove(key);
            self.fast_shard(key)
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove(key);
            if let Some(Slot::Ready(a)) = &slot {
                let id = a.texture_id();
                table.by_id.remove(&id);
                table.pending.remove(&id);
                table.held.remove(&id);
            }
            slot
        };
        let held = match taken {
            Some(Slot::Ready(a)) => Some(a),
            _ => None,
        };
        // WP-20b: a swap in flight is dropped here; its new image (if phase 1
        // has returned it) retires at `last` below. A phase 1 still running
        // finds its entry gone and retires the image itself.
        let pending_swap = held
            .as_ref()
            .and_then(|a| self.take_pending(a.texture_id()));
        if let Some(a) = &held {
            self.forget_presence(a.texture_id());
        }
        // 1b, 2. The engine and the policy stop watching it now (the title
        // memory may be reused before the deferred retire); then `last`.
        // `submitted()` takes the submitter's lock: nothing of ours is held.
        let last = held.as_ref().and_then(|a| {
            let card = self.card.get()?;
            card.forget_watch(a.texture_id());
            // WP-M20a: the title memory may be reused before the deferred
            // retire: its source range leaves the CPU-write harvest now.
            card.forget_source(a.id());
            // WP-M20b: the source's pages are let go now, not at the deferred
            // retire (the title may free and reuse them first).
            card.unguard_source(a.texture_id());
            self.counts.src_unguarded.fetch_add(1, Relaxed);
            Some(card.submitted())
        });
        // 3.
        forget_descriptors();
        // 4. Store `last`, drop the table's Arc (a list's Arc, if any, queues
        // the texture later; `last` is stored by then).
        let had = held.is_some();
        if let Some(a) = held {
            if let Some(last) = last {
                let _ = a.last.set(last);
                // WP-M28: a stale texture leaves the gauge (`last` is set
                // first: the decision looks at it under the same lock).
                if self.stale_on.load(Relaxed) {
                    let mut stale = lock(&a.stale);
                    if std::mem::take(&mut *stale) {
                        self.counts.stale_now.fetch_sub(1, Relaxed);
                    }
                }
                // The image current now retires at `last` whoever drops it
                // last (a list's snapshot included).
                let _ = a.texture().last.set(last);
            }
            drop(a);
        }
        // 4b. The swap's new image: no list ever named it.
        if let (Some(p), Some(last), Some(card)) = (pending_swap, last, self.card.get())
            && let Some(new) = p.new
        {
            card.retire_replaced(new, last);
            self.counts.retired_replaced.fetch_add(1, Relaxed);
        }
        // 5. The retire is queued (or waits for a list), then the memory.
        self.drain_dead();
        free_title_memory();
        had
    }

    /// `class_c_refresh`: the sampled class C textures used lately, once a
    /// frame (the first release hook call of it), each over its whole
    /// source. Textures gone from the table leave the set here. One the card
    /// copies out of the BAR every frame (`CARD_INTERVAL`); one whose BAR is
    /// read on the CPU at most every `cpu_interval()` frames
    /// (`CPU_INTERVAL`, or `VICTORY_VK_CLASS_C_REFRESH_INTERVAL`).
    fn class_c_refresh_due(&self, card: &dyn TexCard) -> Vec<(TextureId, Range)> {
        if !class_c_refresh::on() {
            return Vec::new();
        }
        let frame = crate::frame::current() as u32;
        let interval = class_c_refresh::cpu_interval();
        let mut due = self.class_c_refresh.due(frame, interval, |ids| {
            residency_on().then(|| card.policy().last_uses(ids))
        });
        due.retain(|(id, _)| {
            let live = self.by_id(*id).is_some();
            if !live {
                self.class_c_refresh.forget(*id);
            }
            live
        });
        if frame % 1200 == 0 && !due.is_empty() {
            let (registered, marks, bytes, excluded) = self.class_c_refresh.counts();
            tracing::info!(
                registered,
                marks,
                mb = bytes >> 20,
                excluded,
                now = due.len(),
                on_card = self.class_c_refresh.on_card_now(),
                written = self.class_c_refresh.written_now(),
                card_interval = class_c_refresh::CARD_INTERVAL,
                cpu_interval = interval,
                bar_copy_subs = tex::BAR_COPY_SUBS.load(Relaxed),
                bar_copy_mb = tex::BAR_COPY_BYTES.load(Relaxed) >> 20,
                card_detile_subs = victory_vk::vram::CLASS_C_CARD_SUBS.load(Relaxed),
                cpu_read_mb = victory_vk::vram::CLASS_C_CPU_BYTES.load(Relaxed) >> 20,
                "vk class C sampled textures refreshed from the card (VICTORY_VK_CLASS_C_REFRESH; totals)"
            );
        }
        due
    }

    /// The card copied into texture `id` (`vklist::copies`): a class C one
    /// is no longer refreshed from its title bytes (`class_c_refresh`).
    pub(crate) fn note_card_copy(&self, id: TextureId) {
        self.class_c_refresh.exclude(id);
    }

    /// The `ReleaseHook` body, split from [`Textures::on_release`] so a test
    /// can call it: for each distinct id of `dirty` (in order of first
    /// appearance), look it up (`table`, released at once); an id nothing has
    /// is skipped and counted (`forget` may land after the plan was taken);
    /// otherwise `tex::dirty_subresources` over all its ranges (ascending,
    /// no repeats), and one `record_upload` call for them. Tickets go to
    /// `uploads` (appended). A known texture with no dirty subresource (no
    /// source, or the range misses them) gets no call and counts nothing.
    /// Nothing else is done with the card: no create, no retire, no
    /// `submitted`.
    pub(crate) fn on_release_with(
        &self,
        rec: &Rec<'_>,
        dirty: &[(TextureId, Range)],
        uploads: &mut Vec<Ticket>,
    ) {
        let Some(card) = self.card.get() else {
            return;
        };
        // H31: this call's wall and parts (`vk h31 tex_hook:`), counted when
        // it ends.
        let _h31 = h31::Call::begin();
        // This call's sequence number (the release it is part of): a swap's
        // phase 1 reads the counter before its copy is ordered, and every
        // call numbered above that is outside what the copy carries.
        let seq = self.hook_seq.fetch_add(1, AcqRel) + 1;
        // vk-tex-sup-reup-opt: what the frame coalescing held in an earlier
        // frame joins the work now (`Table::held`).
        let hold = coalesce_hold_on();
        let hold_frame = crate::frame::current() as u32;
        {
            let mut table = h31::lock_timed(&self.table);
            if !table.held.is_empty() && table.held_frame != hold_frame {
                let held = std::mem::take(&mut table.held);
                for (id, subs) in held {
                    if table.by_id.contains_key(&id) {
                        table.pending.entry(id).or_default().extend(subs);
                    }
                }
            }
        }
        // The work, in this order: the subresources an earlier call left
        // (`table.pending`, ascending id: the oldest first, as ever), each with
        // this release's dirty ranges for the same id merged in; then the
        // textures only this release's dirty list names, by first appearance.
        //
        // **WP-M23b: the walk stops at the first texture the up staging ring
        // refuses.** Run 1139 walked all ~48k pending textures every release
        // with the ring full, each time shaping and mapping the pieces of
        // every subresource, to be refused (48,644 refusals). The textures
        // not yet visited stay in `pending` as they are (it is popped from
        // the front, so they were never taken out); the dirty ones among them
        // are only re-armed and have their subresources worked out (cheap:
        // arithmetic on the description), then wait in `pending` too. The
        // refused texture's own not-done set goes back as before, and being
        // the lowest id still waiting, it is the first tried next time.
        // The sampled class C textures in use, once a frame
        // (`class_c_refresh`: the UI glyph cache), as dirty in full.
        let class_c = self.class_c_refresh_due(&**card);
        let mut fresh: HashMap<TextureId, Vec<Range>> = HashMap::new();
        let mut fresh_order: Vec<TextureId> = Vec::new();
        for &(id, range) in dirty.iter().chain(class_c.iter()) {
            fresh
                .entry(id)
                .or_insert_with(|| {
                    fresh_order.push(id);
                    Vec::new()
                })
                .push(range);
        }
        // What the visited textures leave pending, and what the stop defers;
        // both go into `table.pending` at the end (the walk pops from it).
        let mut back: BTreeMap<TextureId, BTreeSet<u32>> = BTreeMap::new();
        let mut deferred: BTreeMap<TextureId, BTreeSet<u32>> = BTreeMap::new();
        // vk-tex-sup-reup-opt: what the frame coalescing puts back, held to
        // a later frame (`hold`), else into `back` as before.
        let mut held: BTreeMap<TextureId, BTreeSet<u32>> = BTreeMap::new();
        let mut stopped = false;
        // W42-2: the frame's upload budget ([`tex_budget_us`]), on every
        // walk. `done`: batches (the serial walk: textures) this call did;
        // `budget_stop`: the budget stopped it; `cursor`: where it pops
        // `pending` from ([`pop_pending`], rotating while a budget is on).
        let budget = WalkBudget::begin();
        let rotate = budget.on();
        let mut done = 0u32;
        let mut budget_stop = false;
        let mut cursor = if rotate {
            h31::lock_timed(&self.table).budget_cursor
        } else {
            0
        };
        // vk-tex-hook-opt: the batched walk (`VICTORY_VK_TEX_PAR`, on) has
        // the serial one's rules (`begin_visit` / `finish_visit`); only the
        // CPU halves run on the pool, the card halves stay on this thread.
        let use_batch = card.supports_batch_upload() && tex_par_on();
        let t_walk = std::time::Instant::now();
        if use_batch && tex_par_begin_on() {
            // vk-tex-hook-round2: this thread takes the items (one `table`
            // lock a batch: the pops and the lookups) and records the card
            // halves; every texture's turn runs on the pool
            // ([`Self::run_batch_par`]).
            let batch_max = tex_batch_max();
            let mut fresh_iter = fresh_order.into_iter();
            let mut emit: Vec<(bool, tex::PreparedUpload)> = Vec::new();
            TEX_HOOK_STATS.calls.fetch_add(1, Relaxed);
            while !stopped {
                // W42-2: the budget is looked at before each batch.
                if budget.over(done) {
                    stopped = true;
                    budget_stop = true;
                    break;
                }
                let t_col = std::time::Instant::now();
                let mut took: Vec<(Work, Option<std::sync::Weak<VkTexture>>)> = Vec::new();
                {
                    let mut table = h31::lock_timed(&self.table);
                    while took.len() < batch_max {
                        let Some((id, subs)) = pop_pending(&mut table.pending, &mut cursor, rotate)
                        else {
                            break;
                        };
                        let ranges = fresh.remove(&id);
                        let weak = table.by_id.get(&id).cloned();
                        took.push((
                            Work {
                                id,
                                subs,
                                dirty: ranges.is_some(),
                                ranges: ranges.unwrap_or_default(),
                            },
                            weak,
                        ));
                    }
                    while took.len() < batch_max {
                        let Some(id) = fresh_iter.next() else {
                            break;
                        };
                        let Some(ranges) = fresh.remove(&id) else {
                            continue; // merged into a pending one above
                        };
                        let weak = table.by_id.get(&id).cloned();
                        took.push((
                            Work {
                                id,
                                subs: BTreeSet::new(),
                                ranges,
                                dirty: true,
                            },
                            weak,
                        ));
                    }
                }
                // Upgraded with the table let go (as `by_id`).
                let n_took = took.len();
                let pre = stale_prefilter_on() && self.stale_on.load(Relaxed);
                let mut items: Vec<(Work, Option<Arc<VkTexture>>)> = Vec::with_capacity(n_took);
                for (w, weak) in took {
                    let t = weak.and_then(|x| x.upgrade());
                    // vk-tex-sup-reup-opt: a mark on a texture already stale
                    // is dropped here, as its turn would ([`Self::go_stale`]'s
                    // fast path: no re-arm, nothing uploaded), without a turn
                    // on the pool.
                    if pre
                        && w.dirty
                        && let Some(t) = &t
                        && self.stale_fast(t)
                    {
                        self.count_mark(t);
                        TEX_HOOK_STATS.pre_stale.fetch_add(1, Relaxed);
                        continue;
                    }
                    items.push((w, t));
                }
                let col_ns = t_col.elapsed().as_nanos() as u64;
                TEX_HOOK_STATS.collect_ns.fetch_add(col_ns, Relaxed);
                h31::add(h31::C::CollectNs, col_ns);
                if n_took == 0 {
                    break;
                }
                if items.is_empty() {
                    continue;
                }
                let end = self.run_batch_par(
                    &**card,
                    rec,
                    seq,
                    items,
                    &mut emit,
                    uploads,
                    &mut back,
                    &mut deferred,
                    if hold { Some(&mut held) } else { None },
                    &budget,
                    done,
                );
                done += 1;
                if end.full {
                    stopped = true;
                }
                if end.mid_stop {
                    // H31: as a budget stop before the next batch; the turns
                    // it never started are the first the next walk pops.
                    stopped = true;
                    budget_stop = true;
                    if let Some(id) = end.first_unstarted {
                        cursor = id.0;
                    }
                }
            }
            if !emit.is_empty() {
                let t_emit = std::time::Instant::now();
                emit_grouped(&**card, rec, std::mem::take(&mut emit), uploads);
                let ns = t_emit.elapsed().as_nanos() as u64;
                TEX_HOOK_STATS.emit_ns.fetch_add(ns, Relaxed);
                h31::add(h31::C::EmitNs, ns);
            }
            if stopped {
                for id in fresh_iter {
                    let Some(ranges) = fresh.remove(&id) else {
                        continue;
                    };
                    self.defer(&**card, seq, id, ranges, &mut deferred);
                }
            }
            TEX_HOOK_STATS
                .walk_ns
                .fetch_add(t_walk.elapsed().as_nanos() as u64, Relaxed);
            TEX_HOOK_STATS.maybe_report();
        } else if use_batch {
            let batch_max = tex_batch_max();
            let mut fresh_iter = fresh_order.into_iter().peekable();
            TEX_HOOK_STATS.calls.fetch_add(1, Relaxed);
            while !stopped {
                // W42-2: the budget is looked at before each batch.
                if budget.over(done) {
                    stopped = true;
                    budget_stop = true;
                    break;
                }
                let t_col = std::time::Instant::now();
                let mut batch: Vec<BatchItem> = Vec::new();
                while batch.len() < batch_max {
                    let Some((id, subs)) =
                        pop_pending(&mut lock(&self.table).pending, &mut cursor, rotate)
                    else {
                        break;
                    };
                    let ranges = fresh.remove(&id);
                    let item = Work {
                        id,
                        subs,
                        dirty: ranges.is_some(),
                        ranges: ranges.unwrap_or_default(),
                    };
                    if let Some(b) = self.begin_visit(
                        &**card,
                        seq,
                        item,
                        &mut back,
                        if hold { Some(&mut held) } else { None },
                    ) {
                        batch.push(b);
                    }
                }
                while batch.len() < batch_max {
                    let Some(id) = fresh_iter.next() else {
                        break;
                    };
                    let Some(ranges) = fresh.remove(&id) else {
                        continue; // merged into a pending one above
                    };
                    let item = Work {
                        id,
                        subs: BTreeSet::new(),
                        ranges,
                        dirty: true,
                    };
                    if let Some(b) = self.begin_visit(
                        &**card,
                        seq,
                        item,
                        &mut back,
                        if hold { Some(&mut held) } else { None },
                    ) {
                        batch.push(b);
                    }
                }
                TEX_HOOK_STATS
                    .collect_ns
                    .fetch_add(t_col.elapsed().as_nanos() as u64, Relaxed);
                if batch.is_empty() {
                    break;
                }
                let full = self.run_batch(&**card, rec, uploads, batch, &mut back);
                done += 1;
                if full {
                    stopped = true;
                }
            }
            if stopped {
                for id in fresh_iter {
                    let Some(ranges) = fresh.remove(&id) else {
                        continue;
                    };
                    self.defer(&**card, seq, id, ranges, &mut deferred);
                }
            }
            TEX_HOOK_STATS
                .walk_ns
                .fetch_add(t_walk.elapsed().as_nanos() as u64, Relaxed);
            TEX_HOOK_STATS.maybe_report();
        } else {
            let t_ser = std::time::Instant::now();
            TEX_HOOK_STATS.calls.fetch_add(1, Relaxed);
            loop {
                if budget.over(done) {
                    stopped = true;
                    budget_stop = true;
                    break;
                }
                let Some((id, subs)) =
                    pop_pending(&mut lock(&self.table).pending, &mut cursor, rotate)
                else {
                    break;
                };
                let ranges = fresh.remove(&id);
                let item = Work {
                    id,
                    subs,
                    dirty: ranges.is_some(),
                    ranges: ranges.unwrap_or_default(),
                };
                done += 1;
                if self.visit(
                    &**card,
                    rec,
                    seq,
                    uploads,
                    item,
                    &mut back,
                    if hold { Some(&mut held) } else { None },
                ) {
                    stopped = true;
                    break;
                }
            }
            for id in fresh_order {
                let Some(ranges) = fresh.remove(&id) else {
                    continue; // merged into a pending one above
                };
                if !stopped && budget.over(done) {
                    stopped = true;
                    budget_stop = true;
                }
                if stopped {
                    self.defer(&**card, seq, id, ranges, &mut deferred);
                    continue;
                }
                let item = Work {
                    id,
                    subs: BTreeSet::new(),
                    ranges,
                    dirty: true,
                };
                done += 1;
                if self.visit(
                    &**card,
                    rec,
                    seq,
                    uploads,
                    item,
                    &mut back,
                    if hold { Some(&mut held) } else { None },
                ) {
                    stopped = true;
                }
            }
            TEX_HOOK_STATS
                .emit_ns
                .fetch_add(t_ser.elapsed().as_nanos() as u64, Relaxed);
            TEX_HOOK_STATS
                .walk_ns
                .fetch_add(t_walk.elapsed().as_nanos() as u64, Relaxed);
            TEX_HOOK_STATS.maybe_report();
        }
        budget.end();
        let mut skipped = 0;
        {
            let mut table = h31::lock_timed(&self.table);
            if budget_stop {
                // The next budgeted walk starts after the last texture this
                // one popped (W42-2: no texture waits behind ids marked
                // again every frame).
                table.budget_cursor = cursor;
            }
            let waiting = table.pending.len() as u64;
            if stopped {
                skipped = waiting;
            }
            for (id, subs) in deferred {
                match table.pending.entry(id) {
                    std::collections::btree_map::Entry::Vacant(v) => {
                        skipped += 1;
                        v.insert(subs);
                    }
                    std::collections::btree_map::Entry::Occupied(mut o) => o.get_mut().extend(subs),
                }
            }
            for (id, subs) in back {
                // Retried at the next release, unless it is released by then
                // (the entry goes with the texture).
                if table.by_id.contains_key(&id) {
                    table.pending.entry(id).or_default().extend(subs);
                }
            }
            if !held.is_empty() {
                // Everything held is of this call's frame (an older frame's
                // was moved into `pending` at its start).
                table.held_frame = hold_frame;
                for (id, subs) in held {
                    if table.by_id.contains_key(&id) {
                        table.held.entry(id).or_default().extend(subs);
                    }
                }
            }
        }
        if stopped && skipped > 0 {
            self.counts.walk_stopped.fetch_add(1, Relaxed);
            self.counts.walk_skipped.fetch_add(skipped, Relaxed);
        }
        if budget_stop {
            TEX_HOOK_STATS.budget_stops.fetch_add(1, Relaxed);
            TEX_HOOK_STATS.budget_deferred.fetch_add(skipped, Relaxed);
        }
    }

    /// WP-M28: the stale decision, made where the walk would guard a dirty
    /// texture's source again (`visit`, `defer`). True when the texture is
    /// stale: its source is **not** armed again (the caller skips the
    /// re-arm), the dirty subresources and what was pending for it are
    /// dropped, and the walk does nothing more with it. The title's later
    /// stores to it go unseen on purpose, until a heap slot names it again
    /// ([`Textures::on_named_with`] queues all of it).
    ///
    /// The texture goes stale when the gate is on and it is superseded (the
    /// audit's flag), sampled only, never a copy, resolve or present source,
    /// and no heap slot names it. The last is asked of the card
    /// (`vkdesc::slots_naming`) **with the stale lock held**: a slot written
    /// before the answer is in it; one written after calls `on_named`, which
    /// waits for the lock and finds the texture stale. A card that answers
    /// nothing never makes a texture stale. Already stale (a store the guard
    /// faulted on before, or a mark from a map): dropped again, no second
    /// decision; if a slot names it by now, `on_named` is on its way.
    ///
    /// `pending` (the stop's path): the texture's entry in `table.pending` is
    /// still in the table and goes too, under the stale lock, so a naming
    /// that follows queues into an empty entry. `subs` and `ranges` are what
    /// the walk popped and this release's dirty ranges.
    ///
    /// Locks: the order is stale → card (the map) and stale → `table`; the
    /// caller holds the submitter's `st` (the hook), nothing of ours.
    /// `on_named` runs under vkdesc's outer locks (`descriptor::SYNCING`,
    /// `SHADER_HEAPS`, a heap's state) and takes stale → `table` there. So
    /// **never call into `descriptor::` (or wait on anything that holds those
    /// locks) while holding the stale lock or `table`**.
    fn go_stale(
        &self,
        card: &dyn TexCard,
        t: &VkTexture,
        subs: &BTreeSet<u32>,
        ranges: &[Range],
        pending: bool,
    ) -> bool {
        if !t.superseded() || !t.sampled_only || t.copy_src.load(Relaxed) {
            return false;
        }
        let stale_all_super = stale_all_super();
        let mut stale = lock(&t.stale);
        if t.last.get().is_some() {
            return false; // released: nothing to keep
        }
        let was_stale = *stale;
        if !was_stale {
            // Only stale (and `pause_source`) textures that have ZERO live
            // descriptor heap slots (`superseded_unslotted` from `audit()`,
            // zero `Rev` shard locks on the hot path). Staling a texture that
            // a live heap slot still names skips `on_named_with` (which only
            // fires on 0 -> 1 slot transitions) and causes stale/magenta texels!
            if stale_all_super {
                // vk-fix-mottled-tex: the 12-06 "hot superseded" rule (two
                // re-uploads) staled textures whatever slots named them; only
                // with `VICTORY_VK_STALE_NAMED=1` now.
                let hot_super = stale_while_named_allowed() && t.reup_count.load(Relaxed) >= 2;
                if !t.superseded_unslotted.load(Relaxed) && !hot_super {
                    return false;
                }
            } else if !matches!(card.slots_naming(&[(t.key, t.id)]).as_slice(), [0]) {
                return false;
            }
            *stale = true;
            self.counts.went_stale.fetch_add(1, Relaxed);
            self.counts.stale_now.fetch_add(1, Relaxed);
            card.pause_source(t.texture_id());
        } else if !pending && stale_all_super {
            // Wave 31 fast-path: already stale — skip cloning `subs`, locking
            // `t.texture()` twice, and walking `dirty_subresources` on 10M+
            // repeat marks of superseded textures.
            return true;
        }
        let mut dropped = subs.clone();
        {
            let shape = t.texture();
            for &r in ranges {
                dropped.extend(tex::dirty_subresources(&shape, r));
            }
        }
        if pending {
            let mut table = lock(&self.table);
            if let Some(p) = table.pending.remove(&t.texture_id()) {
                dropped.extend(p);
            }
            if let Some(h) = table.held.remove(&t.texture_id()) {
                dropped.extend(h);
            }
        }
        let bytes: u64 = {
            let cur = t.texture();
            let src = cur.desc.source.as_ref();
            dropped
                .iter()
                .map(|&s| {
                    src.and_then(|src| src.subresources.get(s as usize))
                        .map_or(0, |sub| sub.1)
                })
                .sum()
        };
        self.counts.stale_bytes_skipped.fetch_add(bytes, Relaxed);
        true
    }

    /// vk-tex-sup-reup-opt: a dirty mark of `t` that [`Self::go_stale`]
    /// would drop on its fast path (stale already: no re-arm, nothing
    /// uploaded, what the turn popped dropped with it), so the walk need not
    /// give it a turn. The same tests, in the same order.
    fn stale_fast(&self, t: &VkTexture) -> bool {
        if !stale_all_super() || !t.superseded() || !t.sampled_only || t.copy_src.load(Relaxed) {
            return false;
        }
        let stale = lock(&t.stale);
        *stale && t.last.get().is_none()
    }

    /// WP-M28: a heap slot names texture `id` of `key` for the first time
    /// (vkdesc, after it let go of its reverse map; callable with no vkdesc
    /// lock held). A stale texture is live again: its source is guarded
    /// again, **then** every subresource is queued, so the next release's
    /// walk uploads them all before the list that reads them is handed
    /// (vkdesc's sync of the title's slot writes comes before that release).
    /// Any other texture: nothing.
    ///
    /// The stale lock is held across the re-arm and the queueing, and `table`
    /// is taken under it (stale → `table`, as the decision's); nothing that
    /// holds `table` takes the stale lock. The card's re-arm is called with
    /// `table` not held.
    pub(crate) fn on_named_with(&self, key: TexKey, id: u64) {
        let Some(card) = self.card.get() else {
            return;
        };
        let Some(t) = u32::try_from(id)
            .ok()
            .and_then(|i| self.by_id(TextureId(i)))
        else {
            return;
        };
        if t.key != key {
            return;
        }
        t.superseded_unslotted.store(false, Relaxed);
        let mut stale = lock(&t.stale);
        if !*stale {
            return;
        }
        *stale = false;
        self.counts.stale_now.fetch_sub(1, Relaxed);
        self.counts.named_stale.fetch_add(1, Relaxed);
        let tid = t.texture_id();
        let cur = t.texture();
        if let Some(src) = cur.desc.source.as_ref() {
            card.resume_source(tid, src);
        } else {
            card.rearm_source(tid);
        }
        let n = cur
            .desc
            .source
            .as_ref()
            .map_or(0, |s| s.subresources.len() as u32);
        if n > 0 {
            let mut table = lock(&self.table);
            // Released meanwhile: the entry would outlive the texture.
            if table.by_id.contains_key(&tid) {
                table.pending.entry(tid).or_default().extend(0..n);
            }
        }
    }

    /// WP-M25: a dirty texture in a release's plan, and whether a newer live
    /// texture had overlapped its source at the last audit pass.
    fn count_mark(&self, t: &VkTexture) {
        self.counts.marks.fetch_add(1, Relaxed);
        if t.superseded() {
            self.counts.marks_superseded.fetch_add(1, Relaxed);
        }
    }

    /// WP-M23b: the stop's cheap half for a texture the walk did not visit,
    /// when this release's plan named it dirty: its source is guarded again
    /// (the same re-arm the visit makes), its subresources are worked out from
    /// the description, the swap window is told, and they wait in `deferred`
    /// (then `pending`). No `record_upload`, no pieces, no `unmapped`.
    ///
    /// False when the texture is gone or went stale (what it had goes with
    /// it); true otherwise.
    fn defer(
        &self,
        card: &dyn TexCard,
        seq: u64,
        id: TextureId,
        ranges: Vec<Range>,
        deferred: &mut BTreeMap<TextureId, BTreeSet<u32>>,
    ) -> bool {
        let Some(t) = self.by_id(id) else {
            self.counts.hook_skips.fetch_add(1, Relaxed);
            return false;
        };
        // WP-M28: a superseded texture no slot names goes stale instead: no
        // re-arm, and what it had pending goes too.
        self.count_mark(&t);
        if self.stale_on.load(Relaxed) && self.go_stale(card, &t, &BTreeSet::new(), &ranges, true) {
            return false;
        }
        let t_rearm = std::time::Instant::now();
        card.rearm_source(id);
        h31::note_rearm(t_rearm.elapsed().as_nanos() as u64);
        self.counts.src_rearms.fetch_add(1, Relaxed);
        // As in `visit`: the marks of a [`BACK_EXEMPT`] texture are its
        // texback landings'.
        if t.back_exempt() {
            BACK_EXEMPT_SKIPS.fetch_add(1, Relaxed);
            return true;
        }
        let mut subs = BTreeSet::new();
        {
            let shape = t.texture();
            for r in ranges {
                subs.extend(tex::dirty_subresources(&shape, r));
            }
        }
        if subs.is_empty() {
            return true;
        }
        let v: Vec<u32> = subs.iter().copied().collect();
        self.note_window(&t, seq, &v);
        deferred.entry(id).or_default().extend(subs);
        true
    }

    /// vk-tex-hook-round2: a texture the parallel walk took for a batch and
    /// never started (the ring refused room first). As the stop does for
    /// what it never took: a dirty one is deferred ([`Self::defer`]: its
    /// re-arm, its marks into subresources), and what `pending` had for it
    /// goes back whole. As a batch item not started before, its kept
    /// stripes go (its marks were taken with this ask).
    fn unstart(
        &self,
        card: &dyn TexCard,
        seq: u64,
        w: Work,
        deferred: &mut BTreeMap<TextureId, BTreeSet<u32>>,
    ) {
        let Work {
            id,
            subs,
            ranges,
            dirty,
        } = w;
        TEX_HOOK_STATS.unstarted.fetch_add(1, Relaxed);
        if dirty && !self.defer(card, seq, id, ranges, deferred) {
            return;
        }
        let Some(t) = self.by_id(id) else {
            return;
        };
        if !subs.is_empty() {
            deferred.entry(id).or_default().extend(subs);
        }
        if let Some(all) = deferred.get(&id) {
            let all: Vec<u32> = all.iter().copied().collect();
            forget_stripes(&t.texture(), &all);
        }
    }

    /// One texture of the release hook's walk, serially: [`Self::begin_visit`],
    /// its upload (prepared and emitted at once), [`Self::finish_visit`].
    /// True when the up ring refused it for room: the walk stops.
    fn visit(
        &self,
        card: &dyn TexCard,
        rec: &Rec<'_>,
        seq: u64,
        uploads: &mut Vec<Ticket>,
        item: Work,
        back: &mut BTreeMap<TextureId, BTreeSet<u32>>,
        held: Option<&mut BTreeMap<TextureId, BTreeSet<u32>>>,
    ) -> bool {
        let Some(b) = self.begin_visit(card, seq, item, back, held) else {
            return false;
        };
        let outcome = match b.plan() {
            Some(plan) => match card.prepare_upload(&b.cur, &b.subs, Some(plan)) {
                Ok(mut prepared) => {
                    let o = VisitOutcome::of(&mut prepared, b.mode);
                    card.emit_uploads(rec, &[prepared], uploads);
                    Ok(o)
                }
                Err(_) => card
                    .record_upload(rec, &b.cur, &b.subs, uploads)
                    .map(VisitOutcome::plain),
            },
            None => card
                .record_upload(rec, &b.cur, &b.subs, uploads)
                .map(VisitOutcome::plain),
        };
        self.finish_visit(card, b, outcome, back)
    }

    /// The first half of one texture's turn in the release hook's walk, the
    /// same for the serial walk ([`Self::visit`]) and the batched one
    /// ([`Self::run_batch`]): its re-arm (or its stale decision), the
    /// subresources asked, the swap window, the levels the image holds and
    /// how it is hashed (with its [`tex::Narrow`]s). `None`: nothing to
    /// upload (released, stale, coalesced into `back`, a texback or
    /// card-written texture, no subresource).
    fn begin_visit(
        &self,
        card: &dyn TexCard,
        seq: u64,
        item: Work,
        back: &mut BTreeMap<TextureId, BTreeSet<u32>>,
        held: Option<&mut BTreeMap<TextureId, BTreeSet<u32>>>,
    ) -> Option<BatchItem> {
        // The table is held only inside `by_id`, not across the upload.
        let t = self.by_id(item.id);
        match self.begin_visit_with(card, seq, item, t, false) {
            Begun::Item(b) => Some(b),
            Begun::Back(id, subs) => {
                TEX_HOOK_STATS.coal_back.fetch_add(1, Relaxed);
                // vk-tex-sup-reup-opt: held to a later frame (`Table::held`).
                held.unwrap_or(back).entry(id).or_default().extend(subs);
                None
            }
            Begun::Skip => None,
        }
    }

    /// [`Self::begin_visit`] with the texture already looked up (`t`:
    /// `None` when the table had none) and what the frame coalescing puts
    /// back returned instead of added to `back`: callable on any thread
    /// (vk-tex-hook-round2: the parallel walk's pool), one texture at a
    /// time per thread, as the walk takes each texture once.
    ///
    /// H32: `prearmed`: the batch re-armed this texture's source already,
    /// before any turn of it began ([`Self::prearm_batch`]), so the turn
    /// does not again (everything else is as for any texture).
    fn begin_visit_with(
        &self,
        card: &dyn TexCard,
        seq: u64,
        item: Work,
        t: Option<Arc<VkTexture>>,
        prearmed: bool,
    ) -> Begun {
        let Some(t) = t else {
            // Released, forgotten, or never ours (the plan may be older
            // than the Release).
            if item.dirty {
                self.counts.hook_skips.fetch_add(1, Relaxed);
            }
            return Begun::Skip;
        };
        TEX_HOOK_STATS.visits.fetch_add(1, Relaxed);
        // WP-M20b: the source's guard goes back on **before any byte of
        // it is read** (the detile in the upload below). A store before the
        // re-arm is in what is read; one after faults and marks the texture
        // for the next plan. Reading first and re-arming after would lose a
        // store that lands between the two (the engine's `guard/watch.rs`).
        // Whether or not the range hits a subresource: the units a fault
        // opened must be guarded again whatever came of it, or the
        // texture's later writes go unseen.
        //
        // WP-M28 (gated): the one place a superseded texture no slot names
        // is let go of instead. The re-arm is skipped on purpose: the
        // title's later stores to it are not seen until a slot names it
        // again (`on_named_with` queues all of it). What this call popped
        // (`item.subs`) and the dirty ranges are dropped with it.
        let cur_frame = crate::frame::current() as u32;
        if coalesces_now(&t) {
            let mut subs = item.subs;
            {
                let shape = t.texture();
                for r in item.ranges {
                    subs.extend(tex::dirty_subresources(&shape, r));
                }
            }
            if item.dirty {
                t.needs_rearm.store(true, Relaxed);
            }
            if !subs.is_empty() {
                return Begun::Back(item.id, subs);
            }
            return Begun::Skip;
        }
        let rearm_deferred = t.needs_rearm.swap(false, Relaxed);
        if item.dirty || rearm_deferred {
            if item.dirty {
                self.count_mark(&t);
                if self.stale_on.load(Relaxed)
                    && self.go_stale(card, &t, &item.subs, &item.ranges, false)
                {
                    return Begun::Skip;
                }
            }
            // H32: a prearmed texture's re-arm was the batch's, before this
            // turn (and every other) began; counted there.
            if !prearmed {
                let t_rearm = std::time::Instant::now();
                card.rearm_source(item.id);
                let rearm_ns = t_rearm.elapsed().as_nanos() as u64;
                TEX_HOOK_STATS.rearm_cpu_ns.fetch_add(rearm_ns, Relaxed);
                h31::note_rearm(rearm_ns);
                self.counts.src_rearms.fetch_add(1, Relaxed);
            }
            // Main 12-03 (runs 1250/1253: the HUD glyphs drawn early in
            // the load lost, a different set each run; the sky LUTs once
            // per run): a texture the card wrote (a copy, draw or clear
            // into it, or a render, depth or storage image) holds bytes
            // only the card has. The title's memory under it is older, so
            // a re-upload from it on a CPU store nearby put stale bytes
            // over the card's. The card's writes win: no re-upload.
            // `VICTORY_VK_KEEP_CARD_WRITTEN=0`: as before.
            // A texback texture whose landings the write watch can't
            // tell from the title's stores ([`BACK_EXEMPT`]): its marks
            // are ours; the card holds the newer bytes.
            if item.dirty && t.back_exempt() {
                let n = BACK_EXEMPT_SKIPS.fetch_add(1, Relaxed) + 1;
                if n == 1 {
                    tracing::info!(
                        id = item.id.0,
                        class = t.class.name(),
                        "vk texback: a dirty re-upload over a texture the card writes and texback lands, skipped (first)"
                    );
                }
                return Begun::Skip;
            }
            if item.dirty && keep_card_written() && card_wrote(&t) {
                let n = CARD_WRITTEN_SKIPS.fetch_add(1, Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!(
                        count = n,
                        id = item.id.0,
                        sampled_only = t.sampled_only,
                        writes = ?crate::vklist::flip::writes_of(t.id),
                        "vk: a dirty re-upload over bytes the card wrote, skipped"
                    );
                }
                return Begun::Skip;
            }
        }
        let t_plan = std::time::Instant::now();
        // The subresources come from the description (the same for every
        // image of the texture). vk-reup-narrow: those asked whole are
        // kept apart from those only the marks (`item.ranges`) name.
        let whole = item.subs;
        let mut subs = whole.clone();
        {
            let shape = t.texture();
            for &r in &item.ranges {
                subs.extend(tex::dirty_subresources(&shape, r));
            }
        }
        if subs.is_empty() {
            return Begun::Skip;
        }
        let mut subs: Vec<u32> = subs.into_iter().collect();
        // The dirty-set rule's window, noted BEFORE the image is taken
        // (WP-20b): if a swap is pending it will re-mark these on the new
        // image; if the swap lands between this note and the snapshot
        // below, the snapshot is the new image and the re-mark is a
        // harmless repeat; if the entry is already gone, the swap was made
        // before and the snapshot is the new image.
        self.note_window(&t, seq, &subs);
        let cur = t.texture();
        // vk-residency-batch: the levels the snapshot does not hold are
        // dropped here, after the window has them (all of them).
        if !drop_unheld(&self.counts, &cur, &mut subs) {
            return Begun::Skip;
        }
        // vk-tex-super-and-res-opt: subresources newer textures own
        // (`clobber`; off by default, classified for its line).
        if !self.clobber_filter(card, &t, &cur, &mut subs) {
            return Begun::Skip;
        }
        // Main 12-07: a re-upload of bytes the image already holds is
        // skipped by content hash (`hash_gate`, the section above it);
        // vk-reup-killer: every upload of an eligible texture is hashed
        // (`hash_mode`).
        //
        // vk-tex-hook-round2: only the asked subresources' digests and
        // kept stripes are copied out of the image (`subs` is ascending):
        // the plan, the narrows, the partial offer and `after_upload` look
        // up nothing else, and an array texture keeps thousands.
        let asked = |s: &u32| subs.binary_search(s).is_ok();
        let (decided, bypass) = hash_decide(card, &t, &cur, &subs);
        let (prev_hashes, mode, narrow, prev_stripes, offered) = match decided {
            Some(m) => {
                let prev: Vec<(u32, u64)> = lock(&cur.hashes)
                    .iter()
                    .filter(|(s, _)| asked(s))
                    .copied()
                    .collect();
                let kept: Vec<(u32, Vec<u64>)> = if reup_narrow_on() || tex::partial::on() {
                    lock(&cur.stripes)
                        .iter()
                        .filter(|(s, _)| asked(s))
                        .cloned()
                        .collect()
                } else {
                    Vec::new()
                };
                // vk-reup-narrow: the subresources only marks name,
                // hashed only where they were marked ([`tex::Narrow`]).
                // When every one is, hash first (a skip reads a stripe
                // or two) rather than while copying (a skip copies it
                // all to find out).
                let narrow = if reup_narrow_on() {
                    narrow_plan(&cur, &subs, &whole, &item.ranges, &kept)
                } else {
                    Vec::new()
                };
                let m = if m == tex::HashMode::Fused
                    && !narrow.is_empty()
                    && narrow.len() == subs.len()
                {
                    TEX_HOOK_STATS.narrow_first.fetch_add(1, Relaxed);
                    tex::HashMode::First
                } else {
                    m
                };
                // vk-dirty-stripe-upload: the kept stripes of the large
                // subresources asked, for `tex` to stage only what
                // changed.
                let offered = partial_offer(&t, m);
                let prev_stripes = if offered {
                    partial_stripes(kept, &subs)
                } else {
                    Vec::new()
                };
                (Some(prev), Some(m), narrow, prev_stripes, offered)
            }
            None => (None, None, Vec::new(), Vec::new(), false),
        };
        TEX_HOOK_STATS
            .plan_cpu_ns
            .fetch_add(t_plan.elapsed().as_nanos() as u64, Relaxed);
        Begun::Item(BatchItem {
            id: item.id,
            t,
            cur,
            subs,
            dirty: item.dirty,
            cur_frame,
            prev_hashes,
            mode,
            narrow,
            prev_stripes,
            offered,
            bypass,
        })
    }

    /// The second half of one texture's turn (after its upload was
    /// prepared and emitted, or failed): the image's hashes and kept
    /// stripes, the counters, and what it leaves pending (into `back`).
    /// True when the upload's own ring take was refused for room.
    fn finish_visit(
        &self,
        card: &dyn TexCard,
        b: BatchItem,
        outcome: Result<VisitOutcome, String>,
        back: &mut BTreeMap<TextureId, BTreeSet<u32>>,
    ) -> bool {
        let id = b.id;
        let (full, rest) = self.finish_visit_out(card, b, outcome);
        if !rest.is_empty() {
            back.entry(id).or_default().extend(rest);
        }
        full
    }

    /// [`Self::finish_visit`] returning what it leaves pending instead of
    /// adding it to `back`: callable on any thread (the parallel walk).
    fn finish_visit_out(
        &self,
        card: &dyn TexCard,
        b: BatchItem,
        outcome: Result<VisitOutcome, String>,
    ) -> (bool, Vec<u32>) {
        let BatchItem {
            id,
            t,
            cur,
            subs,
            dirty,
            cur_frame,
            prev_hashes,
            offered,
            bypass,
            ..
        } = b;
        let o = match outcome {
            Ok(o) => o,
            Err(e) => {
                TEX_HOOK_STATS.mode_n[mode_index(None)].fetch_add(1, Relaxed);
                self.counts.hook_errors.fetch_add(1, Relaxed);
                forget_stripes(&cur, &subs);
                tracing::warn!(texture = id.0, error = %e, "vk texture upload failed");
                return (false, Vec::new());
            }
        };
        let VisitOutcome {
            up:
                tex::Uploaded {
                    not_done: rest,
                    ring_full,
                },
            mode,
            fresh_hashes,
            hash_skipped,
            hash_skipped_b,
            after_copy,
            fresh_stripes,
            narrow_bytes,
            narrow_full_bytes,
            part_subs,
            part_saved,
            part_dense,
        } = o;
        TEX_HOOK_STATS.mode_n[mode_index(mode)].fetch_add(1, Relaxed);
        if mode.is_some() {
            note_partial(&t, offered, part_subs, part_saved, part_dense);
        }
        TEX_HOOK_STATS
            .after_copy_subs
            .fetch_add(u64::from(after_copy), Relaxed);
        TEX_HOOK_STATS.narrow_bytes.fetch_add(narrow_bytes, Relaxed);
        TEX_HOOK_STATS
            .narrow_full_bytes
            .fetch_add(narrow_full_bytes, Relaxed);
        // The hashes compared with, when a hashed prepare went through.
        let compared = mode.and(prev_hashes.as_deref());
        let chg = if !fresh_stripes.is_empty() && t.reup_count.load(Relaxed) >= STRIPE_DIAG_HOT {
            stripe_changes(id.0, fresh_stripes.clone())
        } else {
            (0, 0)
        };
        self.counts.hook_uploads.fetch_add(1, Relaxed);
        let done: Vec<u32> = subs.iter().copied().filter(|s| !rest.contains(s)).collect();
        // Kept whatever the switch says: an A/B that turns the rule on finds
        // the images' fills already known.
        if !done.is_empty() {
            lock(&cur.filled).extend(done.iter().copied());
        }
        after_upload(
            &t,
            &cur,
            &done,
            compared,
            &fresh_hashes,
            &hash_skipped,
            hash_skipped_b,
        );
        // W39-1: what this hash bought, for the texture's bypass streak.
        if mode.is_some() && reup_fused_on() && stream_write::on() {
            let missed = compared.is_some_and(|prev| {
                fresh_hashes
                    .iter()
                    .any(|(s, _)| prev.iter().any(|(p, _)| p == s))
            });
            stream_write::note(
                &t.stream_write,
                stream_write::seen_of(hash_skipped.len(), part_subs, missed),
            );
        }
        keep_stripes(&cur, &subs, &done, fresh_stripes, &hash_skipped);
        // WP-M20a: first upload of a subresource, or another.
        {
            let k = t.class.index();
            let mut seen = lock(&t.uploaded);
            let (mut n_done, mut bytes, mut reup_bytes) = (0u64, 0u64, 0u64);
            for &s in &done {
                let sb = cur
                    .desc
                    .source
                    .as_ref()
                    .and_then(|src| src.subresources.get(s as usize))
                    .map_or(0, |sub| sub.1);
                if seen.insert(s) {
                    self.counts.class_uploads[k].fetch_add(1, Relaxed);
                } else {
                    self.counts.class_reuploads[k].fetch_add(1, Relaxed);
                    reup_bytes += sb;
                }
                n_done += 1;
                bytes += sb;
            }
            drop(seen);
            // WP-M25: what was uploaded, and the part that went to a
            // texture a newer one has superseded.
            self.counts.done_subs.fetch_add(n_done, Relaxed);
            self.counts.done_src_bytes.fetch_add(bytes, Relaxed);
            // Skipped, and (vk-dirty-stripe-upload) left out of a partial
            // subresource: not staged.
            let unstaged = hash_skipped_b + part_saved;
            let actual_bytes = bytes.saturating_sub(unstaged);
            let actual_reup = reup_bytes.saturating_sub(unstaged);
            if actual_bytes > 0 {
                t.last_upload_frame.store(cur_frame, Relaxed);
                if actual_reup > 0 {
                    t.reup_count.fetch_add(1, Relaxed);
                    TEX_HOOK_STATS.reup_bytes.fetch_add(actual_reup, Relaxed);
                }
                TEX_HOOK_STATS.items.fetch_add(1, Relaxed);
                TEX_HOOK_STATS.bytes.fetch_add(actual_bytes, Relaxed);
                h31::add(h31::C::Uploads, 1);
                h31::add(h31::C::Bytes, actual_bytes);
                if bypass {
                    TEX_HOOK_STATS
                        .hash_bypass_bytes
                        .fetch_add(actual_bytes, Relaxed);
                }
                if t.superseded() {
                    TEX_HOOK_STATS.super_bytes.fetch_add(actual_bytes, Relaxed);
                    if t.sup_same.load(Relaxed) {
                        TEX_HOOK_STATS
                            .sup_same_bytes
                            .fetch_add(actual_bytes, Relaxed);
                    }
                    if t.eager_gen.load(Relaxed) != 0 {
                        TEX_HOOK_STATS
                            .sup_eager_bytes
                            .fetch_add(actual_bytes, Relaxed);
                    }
                }
            }
            TEX_HOOK_STATS.record_visit(
                &t,
                &cur,
                &Visit {
                    bytes: actual_bytes,
                    mode,
                    bypass,
                    skips: hash_skipped.len() as u32,
                    after_copy,
                    dirty,
                    chg,
                    part: (part_subs, part_dense),
                },
                true,
            );
            if t.superseded() {
                self.counts.done_subs_superseded.fetch_add(n_done, Relaxed);
                self.counts
                    .done_src_bytes_superseded
                    .fetch_add(bytes, Relaxed);
            }
        }
        if rest.is_empty() {
            return (ring_full, rest);
        }
        self.counts
            .hook_not_done
            .fetch_add(rest.len() as u64, Relaxed);
        // WP-M20b: a subresource with a page nothing maps needs no
        // retry: xmem's map of its pages marks the texture again
        // (`Engine::mark_textures`). Kept, it would be tried at every
        // release for as long as the title leaves it unmapped (a
        // streamed texture's finer mips: tens of thousands of
        // textures). One on a page the card owns stays: those pages
        // come back to the CPU with no map event. So does one the ring
        // had no room for.
        let unmapped = card.unmapped(&cur, &rest);
        let rest: Vec<u32> = rest.into_iter().filter(|s| !unmapped.contains(s)).collect();
        if !unmapped.is_empty() {
            self.counts
                .dropped_unmapped
                .fetch_add(unmapped.len() as u64, Relaxed);
        }
        // Retried at the next release, unless it is released by then
        // (the walk checks when it puts `back` into the table).
        (ring_full, rest)
    }

    /// vk-tex-hook-round2 (`VICTORY_VK_TEX_PAR_BEGIN`, on; `=0`: the
    /// 12-10 batch, [`Self::run_batch`]): one batch of the walk with each
    /// texture's whole CPU turn on the `vk-par` pool, one thread a texture,
    /// biggest first: [`Self::begin_visit_with`] (its re-arm before any of
    /// its bytes are read, the stale and coalescing decisions, the window,
    /// the hash plan), its `prepare_upload` and its
    /// [`Self::finish_visit_out`]. The walk's thread only took the items
    /// (`items`, in walk order, each with its texture looked up) and, as
    /// the pool's first thread, records the previous batch's card halves
    /// (`emit`, in that batch's order) before it takes textures too.
    ///
    /// The same rules as the serial walk, per texture: a texture is in the
    /// walk once, so no two threads hold the same texture's turn, and
    /// nothing a turn does reads another texture's turn of this walk. Each
    /// turn's bookkeeping (`finish_visit_out`: digests, kept stripes,
    /// counters) is made before its copies are recorded, but in the same
    /// release and with nothing between that reads it.
    ///
    /// After the pool: what the coalescing put back and what was not done
    /// go into `back`; a texture whose hashed prepare failed is uploaded
    /// plain here (after this batch's prepared ones are recorded, as the
    /// serial order has it); one never started (the ring refused room)
    /// goes back by [`Self::unstart`]. This batch's prepared uploads are
    /// left in `emit` for the next batch's first thread
    /// (`VICTORY_VK_TEX_EMIT_OVERLAP`, on; `=0`: recorded here). True if the
    /// ring refused room (the walk stops).
    ///
    /// H31: the turns run on the texture claim pool
    /// (`VICTORY_VK_TEX_POOL`, [`h31`]; the previous batch's card halves are
    /// its caller's lead), and (`VICTORY_VK_TEX_BUDGET_MID`) a turn starts
    /// only while `budget` (`done` batches before this one in the call)
    /// allows it; turns not started go back as the ring's do, and the end
    /// says so ([`BatchEnd`]).
    /// H32 (`VICTORY_VK_TEX_REARM_OPT`, on: [`TexCard::rearm_batch_on`]):
    /// the re-arms the batch's turns would make, made at once on the walk's
    /// thread before any turn starts ([`TexCard::rearm_sources`]: one
    /// guard-table hold, no protect shard when nothing is due, no wait on a
    /// busy one, one OS call), instead of one by one on the pool's threads,
    /// where they contended for the same shards and table. Which textures:
    /// those whose turn would re-arm (dirty, or a re-arm left waiting in
    /// `needs_rearm`), less those the turn may let go of with no re-arm on
    /// purpose (the frame coalescing's put-backs, a superseded one that may
    /// go stale). Returns, per item, whether it was re-armed here (its turn
    /// then does not again).
    ///
    /// **Guards before any byte is read**: every turn starts after this
    /// returns, so each texture's re-arm comes before its read, as in its
    /// own turn. Earlier is no weaker: a store after the re-arm faults (or,
    /// for a unit left open, is in the marks it left) and is read by a later
    /// visit. A turn that never starts (the ring, the budget) leaves its
    /// texture re-armed and its `needs_rearm` as it was.
    fn prearm_batch(
        &self,
        card: &dyn TexCard,
        items: &[(Work, Option<Arc<VkTexture>>)],
    ) -> Vec<bool> {
        let mut pre = vec![false; items.len()];
        if items.is_empty() || !card.rearm_batch_on() {
            return pre;
        }
        let stale_on = self.stale_on.load(Relaxed);
        let mut ids = Vec::with_capacity(items.len());
        for (i, (w, t)) in items.iter().enumerate() {
            let Some(t) = t else {
                continue;
            };
            if !(w.dirty || t.needs_rearm.load(Relaxed)) || coalesces_now(t) {
                continue;
            }
            if w.dirty && stale_on && t.superseded() {
                continue;
            }
            pre[i] = true;
            ids.push(w.id);
        }
        if ids.is_empty() {
            return pre;
        }
        let t0 = std::time::Instant::now();
        card.rearm_sources(&ids);
        let ns = t0.elapsed().as_nanos() as u64;
        TEX_HOOK_STATS.rearm_cpu_ns.fetch_add(ns, Relaxed);
        h31::note_rearm_batch(ids.len() as u64, ns);
        self.counts.src_rearms.fetch_add(ids.len() as u64, Relaxed);
        pre
    }

    #[allow(clippy::too_many_arguments)]
    fn run_batch_par(
        &self,
        card: &dyn TexCard,
        rec: &Rec<'_>,
        seq: u64,
        items: Vec<(Work, Option<Arc<VkTexture>>)>,
        emit: &mut Vec<(bool, tex::PreparedUpload)>,
        uploads: &mut Vec<Ticket>,
        back: &mut BTreeMap<TextureId, BTreeSet<u32>>,
        deferred: &mut BTreeMap<TextureId, BTreeSet<u32>>,
        mut held: Option<&mut BTreeMap<TextureId, BTreeSet<u32>>>,
        budget: &WalkBudget,
        done: u32,
    ) -> BatchEnd {
        /// One texture's turn on the pool.
        enum Out {
            Skip,
            Back(TextureId, BTreeSet<u32>),
            Done {
                ready: Option<(bool, tex::PreparedUpload)>,
                full: bool,
                id: TextureId,
                rest: Vec<u32>,
            },
            /// Its hashed prepare failed: a plain upload on the walk's
            /// thread, as `visit` does.
            Retry(BatchItem),
        }
        let n = items.len();
        // One thread a texture (`cpu::par_threads` with a grain of 1).
        let threads = victory_mem::cpu::par_threads(n, 1, tex_par_threads());
        // Wave 40-5: big uncached class A turns go first, on this thread,
        // when it is not in the pool itself (their nested `run_parallel`s
        // then get the pool).
        let unnest = threads > 1 && class_a_wc_scratch_on() && !victory_vk::mem::release::in_pool();
        // Largest first (the source bytes asked, as far as the walk can
        // tell before the turn: what `pending` had and the marks).
        let mut order: Vec<usize> = (0..n).collect();
        let mut big_wc = vec![false; n];
        {
            let size: Vec<u64> = items
                .iter()
                .enumerate()
                .map(|(i, (w, t))| {
                    let Some(t) = t else { return 0 };
                    let cur = t.texture();
                    let Some(src) = cur.desc.source.as_ref() else {
                        return 0;
                    };
                    let total: u64 = src.subresources.iter().map(|s| s.1).sum();
                    let pend: u64 = w
                        .subs
                        .iter()
                        .filter_map(|&s| src.subresources.get(s as usize))
                        .map(|s| s.1)
                        .sum();
                    let marked: u64 = w.ranges.iter().map(|r| r.end.saturating_sub(r.start)).sum();
                    let size = (pend + marked).min(total);
                    big_wc[i] = unnest
                        && size >= WC_UNNEST_MIN
                        && victory_vk::mem::host_import::uncached_at(src.address);
                    #[cfg(test)]
                    if let Some(k) = WC_UNNEST_TEST.with(std::cell::Cell::get) {
                        big_wc[i] = unnest && (k == 1 || i % 2 == 0);
                    }
                    size
                })
                .collect();
            order.sort_by_key(|&i| std::cmp::Reverse(size[i]));
        }
        // H32: the batch's re-arms, at once, before any turn reads a byte.
        let pre = self.prearm_batch(card, &items);
        let work: Vec<Mutex<Option<(Work, Option<Arc<VkTexture>>)>>> =
            items.into_iter().map(|w| Mutex::new(Some(w))).collect();
        let outs: Vec<Mutex<Option<Out>>> = (0..n).map(|_| Mutex::new(None)).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let ring_full = AtomicBool::new(false);
        let overlap = tex_emit_overlap_on();
        // The previous batch's card halves, for the first thread.
        let pending_emit = Mutex::new(if overlap {
            std::mem::take(emit)
        } else {
            Vec::new()
        });
        let uploads_cell = Mutex::new(&mut *uploads);
        // H31: whether a turn may start (the ring had room so far, and the
        // budget allows it, `VICTORY_VK_TEX_BUDGET_MID`); counts it started.
        let mid_on = h31::budget_mid_on();
        let started = std::sync::atomic::AtomicUsize::new(0);
        let mid_stopped = AtomicBool::new(false);
        let may_start = || -> bool {
            if ring_full.load(Relaxed) || mid_stopped.load(Relaxed) {
                return false;
            }
            if mid_on && budget.over_mid(done, started.load(Relaxed)) {
                mid_stopped.store(true, Relaxed);
                return false;
            }
            started.fetch_add(1, Relaxed);
            true
        };
        // The previous batch's card halves, on the walk's thread (the
        // pool's lead, or `run_parallel`'s share 0).
        let emit_prev = || {
            let prev = std::mem::take(&mut *lock(&pending_emit));
            if !prev.is_empty() {
                let t_emit = std::time::Instant::now();
                emit_grouped(card, rec, prev, &mut lock(&uploads_cell));
                let ns = t_emit.elapsed().as_nanos() as u64;
                TEX_HOOK_STATS.emit_ns.fetch_add(ns, Relaxed);
                h31::add(h31::C::EmitNs, ns);
            }
        };
        let turn = |i: usize| -> Out {
            let Some((w, t)) = lock(&work[i]).take() else {
                return Out::Skip;
            };
            h31::add(h31::C::Turns, 1);
            let t0 = std::time::Instant::now();
            let begun = self.begin_visit_with(card, seq, w, t, pre[i]);
            let t1 = std::time::Instant::now();
            TEX_HOOK_STATS
                .begin_cpu_ns
                .fetch_add((t1 - t0).as_nanos() as u64, Relaxed);
            let b = match begun {
                Begun::Skip => return Out::Skip,
                Begun::Back(id, s) => return Out::Back(id, s),
                Begun::Item(b) => b,
            };
            let res = card.prepare_upload(&b.cur, &b.subs, b.plan());
            let t2 = std::time::Instant::now();
            TEX_HOOK_STATS
                .prep_cpu_ns
                .fetch_add((t2 - t1).as_nanos() as u64, Relaxed);
            let id = b.id;
            let out = match res {
                Ok(mut p) => {
                    if p.ring_full {
                        ring_full.store(true, Relaxed);
                    }
                    let o = VisitOutcome::of(&mut p, b.mode);
                    let aliased = b.cur.alias().is_some();
                    let (full, rest) = self.finish_visit_out(card, b, Ok(o));
                    Out::Done {
                        ready: Some((aliased, p)),
                        full,
                        id,
                        rest,
                    }
                }
                Err(_) if b.mode.is_some() => Out::Retry(b),
                Err(e) => {
                    let (full, rest) = self.finish_visit_out(card, b, Err(e));
                    Out::Done {
                        ready: None,
                        full,
                        id,
                        rest,
                    }
                }
            };
            TEX_HOOK_STATS
                .post_cpu_ns
                .fetch_add(t2.elapsed().as_nanos() as u64, Relaxed);
            out
        };
        let t_prep = std::time::Instant::now();
        // Wave 40-5: the big uncached class A turns, biggest first, here;
        // the pool takes the rest in the same order (what a full ring left
        // unstarted stays unstarted, as in the pool).
        if big_wc.iter().any(|&b| b) {
            let (first, rest): (Vec<usize>, Vec<usize>) = order.iter().partition(|&&i| big_wc[i]);
            for i in first {
                if !may_start() {
                    break;
                }
                let o = turn(i);
                *lock(&outs[i]) = Some(o);
                TEX_HOOK_STATS.wc_unnest.fetch_add(1, Relaxed);
                #[cfg(test)]
                WC_UNNEST_RAN.with(|c| c.set(c.get() + 1));
            }
            order = rest;
        }
        // Nothing left for the pool: its first thread's emit only.
        let threads = threads.min(order.len().max(1));
        if threads > 1 && h31::tex_pool_on() {
            // H31: one share a turn, biggest first, claimed by the caller
            // (after its lead) and the helpers that are running; the caller
            // waits only for turns under way.
            victory_vk::tex::pool::run_lead(order.len(), emit_prev, |s, _| {
                let Some(&i) = order.get(s) else {
                    return;
                };
                if !may_start() {
                    return;
                }
                let o = turn(i);
                *lock(&outs[i]) = Some(o);
            });
        } else {
            let job = |tid: usize, _nt: usize| {
                if tid == 0 {
                    emit_prev();
                }
                loop {
                    let k = next.fetch_add(1, Relaxed);
                    let Some(&i) = order.get(k) else {
                        break;
                    };
                    if !may_start() {
                        break;
                    }
                    let o = turn(i);
                    *lock(&outs[i]) = Some(o);
                }
            };
            if threads > 1 {
                victory_vk::mem::release::run_parallel(threads, job);
            } else {
                job(0, 1);
            }
        }
        let prep_ns = t_prep.elapsed().as_nanos() as u64;
        TEX_HOOK_STATS.prep_ns.fetch_add(prep_ns, Relaxed);
        TEX_HOOK_STATS.batches.fetch_add(1, Relaxed);
        h31::add(h31::C::PoolNs, prep_ns);
        h31::add(h31::C::Batches, 1);
        let mid_stop = mid_stopped.load(Relaxed);
        let _ = uploads_cell;
        // Emitted on the first thread (or nothing to emit).
        debug_assert!(
            pending_emit
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty()
        );

        let t_post = std::time::Instant::now();
        let mut full = ring_full.load(Relaxed);
        let mut ready: Vec<(bool, tex::PreparedUpload)> = Vec::with_capacity(n);
        let mut retries: Vec<BatchItem> = Vec::new();
        let mut unstarted: Vec<Work> = Vec::new();
        for (w, o) in work.into_iter().zip(outs) {
            let o = o
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match o {
                None => {
                    if let Some((w, _)) = w
                        .into_inner()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                    {
                        unstarted.push(w);
                    }
                }
                Some(Out::Skip) => {}
                Some(Out::Back(id, s)) => {
                    TEX_HOOK_STATS.coal_back.fetch_add(1, Relaxed);
                    match held.as_deref_mut() {
                        Some(h) => h.entry(id).or_default().extend(s),
                        None => back.entry(id).or_default().extend(s),
                    }
                }
                Some(Out::Done {
                    ready: r,
                    full: f,
                    id,
                    rest,
                }) => {
                    full |= f;
                    if let Some(r) = r {
                        ready.push(r);
                    }
                    if !rest.is_empty() {
                        back.entry(id).or_default().extend(rest);
                    }
                }
                Some(Out::Retry(b)) => retries.push(b),
            }
        }
        TEX_HOOK_STATS
            .post_ns
            .fetch_add(t_post.elapsed().as_nanos() as u64, Relaxed);
        if !retries.is_empty() || !overlap {
            // This batch's prepared uploads before the plain ones (the
            // serial order), or no overlap: recorded now.
            let t_emit = std::time::Instant::now();
            emit_grouped(card, rec, std::mem::take(&mut ready), uploads);
            let ns = t_emit.elapsed().as_nanos() as u64;
            TEX_HOOK_STATS.emit_ns.fetch_add(ns, Relaxed);
            h31::add(h31::C::EmitNs, ns);
            for b in retries {
                let outcome = card
                    .record_upload(rec, &b.cur, &b.subs, uploads)
                    .map(VisitOutcome::plain);
                full |= self.finish_visit(card, b, outcome, back);
            }
        }
        let first_unstarted = unstarted.iter().map(|w| w.id).min();
        if mid_stop {
            h31::add(h31::C::MidStops, 1);
            h31::add(h31::C::MidDeferred, unstarted.len() as u64);
        }
        for w in unstarted {
            self.unstart(card, seq, w, deferred);
        }
        *emit = ready;
        BatchEnd {
            full,
            mid_stop,
            first_unstarted,
        }
    }

    /// The batched walk's step (`VICTORY_VK_TEX_PAR`, on): the CPU halves
    /// of a batch of distinct textures (read, hash, detile into the ring:
    /// `TexCard::prepare_upload`) on the `vk-par` pool, the biggest first;
    /// then, on this thread, every card half in batch order with one set of
    /// barriers for the batch (`emit_uploads`), and each texture's
    /// [`Self::finish_visit`]. An image on the alias pool is emitted alone
    /// (its own barriers): its memory is shared with other images, so its
    /// copies keep the order the serial walk gives them. True if the
    /// staging ring refused room (the walk stops; what was not started is
    /// left pending, whole).
    fn run_batch(
        &self,
        card: &dyn TexCard,
        rec: &Rec<'_>,
        uploads: &mut Vec<Ticket>,
        batch: Vec<BatchItem>,
        back: &mut BTreeMap<TextureId, BTreeSet<u32>>,
    ) -> bool {
        let n = batch.len();
        // One thread a texture (`cpu::par_threads` with a grain of 1).
        let threads = victory_mem::cpu::par_threads(n, 1, tex_par_threads());
        let slots: Vec<Mutex<Option<Result<tex::PreparedUpload, String>>>> =
            (0..n).map(|_| Mutex::new(None)).collect();
        // Largest first: one big texture started last would hold the
        // whole batch up on one thread.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_cached_key(|&i| std::cmp::Reverse(batch[i].bytes()));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let ring_full = AtomicBool::new(false);
        let prepare_next = || {
            loop {
                if ring_full.load(Relaxed) {
                    break;
                }
                let k = next.fetch_add(1, Relaxed);
                let Some(&i) = order.get(k) else {
                    break;
                };
                let b = &batch[i];
                let res = card.prepare_upload(&b.cur, &b.subs, b.plan());
                if matches!(&res, Ok(p) if p.ring_full) {
                    ring_full.store(true, Relaxed);
                }
                *lock(&slots[i]) = Some(res);
            }
        };
        let t_prep = std::time::Instant::now();
        if threads > 1 {
            victory_vk::mem::release::run_parallel(threads, |_, _| prepare_next());
        } else {
            prepare_next();
        }
        TEX_HOOK_STATS
            .prep_ns
            .fetch_add(t_prep.elapsed().as_nanos() as u64, Relaxed);
        TEX_HOOK_STATS.batches.fetch_add(1, Relaxed);

        // Per item: not started (`None`), its outcome, or a hashed prepare
        // that failed (a plain upload is tried, as `visit` does).
        enum Got {
            NotStarted,
            Prepared(VisitOutcome),
            Retry,
            Failed(String),
        }
        let mut got: Vec<Got> = Vec::with_capacity(n);
        let mut ready: Vec<(bool, tex::PreparedUpload)> = Vec::with_capacity(n);
        for (slot, b) in slots.into_iter().zip(&batch) {
            match slot
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
            {
                None => got.push(Got::NotStarted),
                Some(Ok(mut p)) => {
                    got.push(Got::Prepared(VisitOutcome::of(&mut p, b.mode)));
                    ready.push((b.cur.alias().is_some(), p));
                }
                Some(Err(_)) if b.mode.is_some() => got.push(Got::Retry),
                Some(Err(e)) => got.push(Got::Failed(e)),
            }
        }

        let t_emit = std::time::Instant::now();
        emit_grouped(card, rec, ready, uploads);
        TEX_HOOK_STATS
            .emit_ns
            .fetch_add(t_emit.elapsed().as_nanos() as u64, Relaxed);

        let t_post = std::time::Instant::now();
        let mut full = ring_full.load(Relaxed);
        for (b, g) in batch.into_iter().zip(got) {
            let outcome = match g {
                Got::NotStarted => {
                    // Its marks were taken with this ask: it waits whole
                    // (and so loses its kept stripes, as `settle_stripes`
                    // does for a subresource asked and not done).
                    forget_stripes(&b.cur, &b.subs);
                    back.entry(b.id).or_default().extend(b.subs.iter().copied());
                    continue;
                }
                Got::Prepared(o) => Ok(o),
                Got::Retry => card
                    .record_upload(rec, &b.cur, &b.subs, uploads)
                    .map(VisitOutcome::plain),
                Got::Failed(e) => Err(e),
            };
            full |= self.finish_visit(card, b, outcome, back);
        }
        TEX_HOOK_STATS
            .post_ns
            .fetch_add(t_post.elapsed().as_nanos() as u64, Relaxed);
        full
    }

    /// The `ReleaseHook` (`submit::ReleaseHook`): `Prepared::dirty_textures`
    /// into uploads. Runs inside the release, under the submitter's lock.
    ///
    /// Subresources `record_upload` does not do (card-owned or unmapped
    /// pages, a full ring) are counted (`hook_not_done`) and kept in the
    /// table (`pending`): the next call adds them to its work, before its own
    /// dirty list, until they are done or the texture is released.
    pub(crate) fn on_release(
        &self,
        d: &ash::Device,
        cb: vk::CommandBuffer,
        p: &mut victory_vk::mem::release::Prepared,
    ) {
        let rec = Rec {
            device: Some(d),
            cb,
        };
        // The submit path's switches, as the in-run A/B has them now (each
        // takes effect from the next pump; a plain run reads the default).
        victory_vk::submit::set_pump_mem(crate::toggled!("VICTORY_VK_PUMP_MEM", on));
        victory_vk::submit_hold::set_pump_hold(crate::toggled!("VICTORY_VK_PUMP_HOLD", on));
        victory_vk::submit_busy::set_busy_stamps(crate::toggled!("VICTORY_VK_BUSY_STAMPS", on));
        victory_vk::feed_prio::set(crate::toggled!("VICTORY_VK_FEED_PRIO", on));
        victory_mem::ceiling::set(crate::toggled!("VICTORY_LOCK_CEILING", on));
        victory_vk::mem::release::set_par_join(crate::toggled!("VICTORY_VK_PAR_JOIN", on));
        victory_vk::tex::set_class_b_gpu_detile(crate::toggled!(
            "VICTORY_VK_CLASS_B_GPU_DETILE",
            on
        ));
        victory_mem::guard::set_keep_open(crate::toggled!("VICTORY_VK_KEEP_OPEN", on));
        victory_vk::tex::set_class_a_wc_scratch(class_a_wc_scratch_on());
        // H24: the submitter's 10 s `hook_split` (the ring sync with its
        // wait for the write-watch prefetch; the texture walk, with work or
        // with none).
        let t_ring = std::time::Instant::now();
        let ww_wait = crate::vk_arenas::sync_ring_vram(d, cb, p);
        victory_vk::submit::note_ring_sync(ww_wait, t_ring.elapsed().as_nanos() as u64);
        let t_tex = std::time::Instant::now();
        let uploads_before = p.uploads.len();
        self.on_release_with(&rec, &p.dirty_textures, &mut p.uploads);
        victory_vk::submit::note_tex_walk(
            t_tex.elapsed().as_nanos() as u64,
            p.dirty_textures.is_empty() && p.uploads.len() == uploads_before,
        );
    }

    /// `on_release` as the submitter takes it.
    pub(crate) fn release_hook(self: &Arc<Self>) -> victory_vk::submit::ReleaseHook {
        let me = Arc::clone(self);
        Box::new(move |d, cb, p| me.on_release(d, cb, p))
    }

    // ---- WP-20b: residency ----

    /// The release hook handled `subs` of texture `id` (uploaded to the image
    /// it named, or returned them not done): when a swap of `id` is pending,
    /// they join its window. Called under the submitter's lock: takes `resid`
    /// (a leaf) and nothing else.
    fn note_window(&self, t: &VkTexture, seq: u64, subs: &[u32]) {
        // vk-tex-sup-reup-opt: no swap of it in flight (its flag is set with
        // its entry, under `resid`), no lock. One set after this look was
        // pushed after it; the swap's copy then waits for this release (its
        // card call takes the submitter's lock this hook holds), as when the
        // locked walk below finds no entry.
        if !t.swap_maybe.load(std::sync::atomic::Ordering::SeqCst) {
            return;
        }
        let id = t.texture_id();
        let mut r = lock(&self.resid);
        match r.pending.iter_mut().find(|p| p.id == id) {
            Some(p) => {
                if seq > p.seq0 {
                    p.window.extend(subs);
                }
            }
            // Under `resid`, so no push of an entry for it is missed.
            None => t
                .swap_maybe
                .store(false, std::sync::atomic::Ordering::SeqCst),
        }
    }

    /// Removes and returns the swap in flight of `id`, if any.
    fn take_pending(&self, id: TextureId) -> Option<Pending> {
        let mut r = lock(&self.resid);
        let at = r.pending.iter().position(|p| p.id == id)?;
        Some(r.pending.remove(at))
    }

    /// P5's recorder, at record time, for each texture a list names: a
    /// texture that does not hold every level (`first_level() > 0`) and is
    /// not already in the set joins the grow set (the `queued` flag dedupes;
    /// a texture with a swap pending is not added). Cheap on the common path:
    /// a fully resident texture costs one relaxed load. Takes `resid` only,
    /// never `table`; safe on any thread, with or without `st`.
    pub(crate) fn note_use(&self, t: &Arc<VkTexture>) {
        if t.first_level() == 0 || t.queued.load(Relaxed) {
            return;
        }
        let id = t.texture_id();
        let mut r = lock(&self.resid);
        if r.pending.iter().any(|p| p.id == id) || t.queued.swap(true, Relaxed) {
            return;
        }
        r.grow.push(id);
    }

    /// Grow candidates waiting for a step (the set's size).
    pub(crate) fn grow_candidates(&self) -> usize {
        lock(&self.resid).grow.len()
    }

    /// Presence grows waiting for the step's caps.
    pub(crate) fn presence_backlog(&self) -> usize {
        lock(&self.resid).presence_grow.len()
    }

    /// Swaps between phase 1 and phase 2.
    pub(crate) fn pending_swaps(&self) -> usize {
        lock(&self.resid).pending.len()
    }

    /// Grow swaps between phase 1 and phase 2 (shrinks and moves left out).
    pub(crate) fn pending_grows(&self) -> usize {
        lock(&self.resid).pending.iter().filter(|p| p.grow).count()
    }

    /// The room a grow may take now (`TexCard::grow_room`; 0 with no card).
    /// Presence grows start nothing without it ([`Self::presence_grows`]).
    pub(crate) fn grow_room_now(&self) -> u64 {
        self.card.get().map_or(0, |c| c.grow_room())
    }

    /// One pass of the residency mechanism, within `budget` (module doc):
    ///
    /// 1. **Phase 2 first**, for pending swaps (oldest first) whose
    ///    `E_copy` the card has reached: swap, `repoint`, `last =
    ///    submitted()`, `retire_replaced`, the dirty-set rule,
    ///    `policy.set_resident`. A pending swap whose texture was released is
    ///    retired instead (the new image at `submitted()`).
    /// 2. **Grow phase 1s** from the grow set, through
    ///    `policy.to_grow_among(now - GROW_WINDOW, n, set)`, `now` the policy's
    ///    clock; each candidate leaves the set (and its flag is cleared) when
    ///    taken; one with a swap already pending, or nothing to gain, is
    ///    dropped.
    /// 3. **Shrink phase 1s**, only if `card.pressure() > 0`: the evictions
    ///    `policy.pick_evictions(now, EVICT_MIN_AGE, pressure - what the
    ///    pending shrinks already free)` names, one swap per texture (to the
    ///    largest `new_first` it names for it), skipping textures with a swap
    ///    pending. A pressure the pending swaps cover starts nothing.
    ///
    /// Each phase counts one item against the budget. Never takes `table` or
    /// `resid` across a card call; never runs on the watcher or in a hook.
    pub(crate) fn residency_step(&self, budget: StepBudget) -> StepReport {
        let mut rep = StepReport::default();
        let Some(card) = self.card.get() else {
            return rep;
        };
        let card: &dyn TexCard = &**card;
        let start = std::time::Instant::now();
        let mut done = 0usize;
        // The first item of a call always runs; the clock is read before
        // each further one.
        let may = |done: usize| {
            done < budget.max_items && (done == 0 || start.elapsed() < budget.max_time)
        };
        // The budget, read once a step (the card's reading is at most 250 ms
        // old): the pressure to free, and the room a grow may take.
        let pressure = card.pressure();
        let mut room = card.grow_room();
        self.note_budget(card, pressure);
        // VRAM reclaim: the card's fill (per mille of its budget), for the
        // arena's quarantine under pressure (#3) and this step's burst (#5).
        let fill = {
            let b = card.reading().budget;
            if b.device_budget > 0 {
                victory_vk::mem::image_arena::note_fill(b.device_usage, b.device_budget);
            }
            fill_pm(&b)
        };
        let burst = pressure > 0 && burst_now(fill);
        if burst {
            EVICT_BURSTS.fetch_add(1, Relaxed);
        }
        let begin_max = if burst {
            BURST_BEGIN_CAP.max(begin_cap())
        } else {
            begin_cap()
        };
        // Bytes the grows of this call have added (the cap in `budget`).
        let mut spent = 0u64;
        // vk-residency-batch: every phase 1 this step starts, begun on one
        // card item at the end ([`Self::flush_swaps`]).
        let mut batch = SwapBatch::for_step();

        // 1. Phase 2 for the swaps whose copy the card has finished.
        let ts0 = std::time::Instant::now();
        let ready: Vec<(TextureId, GpuEpoch)> = lock(&self.resid)
            .pending
            .iter()
            .filter(|p| p.new.is_some())
            .map(|p| (p.id, p.e_copy))
            .collect();
        // vk-residency-batch: the re-points first, then one `submitted()`
        // (the submitter's lock) for all of them ([`Self::finish_swaps`]).
        let mut reached = Vec::new();
        // vk-fix-slot-audit: swaps whose views were made this step.
        let mut gate: Vec<TextureId> = Vec::new();
        // vk-audit-spike-killer: an epoch at or past one the card has not
        // reached is not reached either; it is not asked (each `reached`
        // that says no reads the three timeline semaphores from the driver,
        // and the step asked once for every pending swap, every entry).
        let mut not_yet: Vec<GpuEpoch> = Vec::new();
        for (id, e_copy) in ready {
            if !may(done) {
                break;
            }
            if not_yet.iter().any(|n| n.passed(&e_copy)) {
                continue;
            }
            if !card.reached(e_copy) {
                if not_yet.len() < 8 {
                    not_yet.push(e_copy);
                }
                continue;
            }
            // vk-fix-slot-audit: the new image's views are made first, and
            // the re-point waits until the lists in flight then are done.
            match self.swap_views(card, id) {
                SwapViews::Ready => {}
                SwapViews::Wait => continue,
                SwapViews::Made => {
                    gate.push(id);
                    continue;
                }
            }
            if resid_batch_on() {
                reached.push(id);
            } else if self.finish_swap(card, id) {
                rep.finished += 1;
            }
            done += 1;
        }
        rep.finished += self.finish_swaps(card, &reached);
        // One `submitted()` (the submitter's lock) for every swap whose views
        // were made this step: read after they were made.
        if !gate.is_empty() {
            let g = card.submitted();
            let mut r = lock(&self.resid);
            for p in r.pending.iter_mut().filter(|p| gate.contains(&p.id)) {
                p.views_gate = Some(g);
            }
            SWAP_VIEWS_GATED.fetch_add(gate.len() as u64, Relaxed);
        }
        let ts1 = std::time::Instant::now();

        // 1b. Presence (WP-M17): what the title mapped and unmapped since the
        // last step, recomputed for those textures only; then the grows it
        // asked for, which come before the use-driven ones.
        let (ts2, ts3) = if self.presence_on.load(Relaxed) {
            self.presence_recompute(card, &start, budget.max_time);
            let t_mid = std::time::Instant::now();
            self.presence_grows(
                card, &may, &mut done, &mut spent, &mut room, budget, &mut rep, &mut batch,
            );
            (t_mid, std::time::Instant::now())
        } else {
            (ts1, ts1)
        };

        // 2. Grow: the recorder's candidates, through the policy.
        // (The VRAM-neutral active-draw grow, `VICTORY_VK_ACTIVE_GROW_PCT`, was off in every
        // production run 2072..2089 and is gone: with `room == 0` nothing grows here.)
        let mut active_room = room;
        // Wave D: candidates waiting with no room are textures wanting room
        // (the sparse pool's reclaim then holds it under the grow line).
        if active_room == 0 && !lock(&self.resid).grow.is_empty() {
            victory_vk::mem::grow_reserve::note_grow_deferred();
        }
        if may(done) && active_room > 0 {
            let cands: Vec<TextureId> = std::mem::take(&mut lock(&self.resid).grow);
            if !cands.is_empty() {
                let now = card.policy().clock();
                let hits =
                    card.policy()
                        .to_grow_among(now.wrapping_sub(GROW_WINDOW), cands.len(), &cands);
                // Not a hit (not fresh, nothing to gain): out of the set.
                let hit: HashSet<TextureId> = hits.iter().map(|h| h.0).collect();
                for id in &cands {
                    if !hit.contains(id) {
                        self.clear_queued(*id);
                    }
                }
                let mut back = Vec::new();
                for (id, to) in hits {
                    if !may(done) {
                        back.push(id); // still a candidate, flag kept
                        continue;
                    }
                    let started = match self.try_grow(
                        card,
                        id,
                        to,
                        budget,
                        &mut spent,
                        &mut active_room,
                        &mut batch,
                    ) {
                        Grow::Started(s) => s,
                        // No room under the low watermark, or the byte cap:
                        // still a candidate, flag kept.
                        Grow::Cap | Grow::NoRoom => {
                            back.push(id);
                            continue;
                        }
                    };
                    match started {
                        // Not this step: still a candidate, flag kept.
                        Started::Waits => {
                            back.push(id);
                            continue;
                        }
                        Started::Yes => {
                            rep.grows += 1;
                            done += 1;
                        }
                        Started::Failed => {
                            rep.failed += 1;
                            done += 1;
                        }
                        // Costs nothing: no card call was made.
                        Started::Refused => rep.refused += 1,
                        Started::Skipped => {}
                    }
                    self.clear_queued(id);
                }
                if !back.is_empty() {
                    lock(&self.resid).grow.extend(back);
                }
            }
        }
        let ts4 = std::time::Instant::now();
        // 3a. Presence shrinks (WP-M17): the title unmapped the levels and
        // they stayed unmapped for the hysteresis. No pressure needed.
        if self.presence_on.load(Relaxed) && may(done) {
            self.presence_shrinks(card, &may, &mut done, &mut rep, &mut batch);
        }
        let ts5 = std::time::Instant::now();

        // 3b. Superseded textures no slot names (main 12-03): to their
        // coarsest level, so the title's live textures have room.
        if may(done) {
            // Taken from the back, so what is left stays in place: the old
            // loop copied the whole rest of the list (~100k+ ids in run 1624)
            // back into a new Vec on every step (`ss`, up to ~330 ms / 10 s).
            let mut list = std::mem::take(&mut lock(&self.resid).super_shrink);
            let mut keep = Vec::new();
            let cap = begin_max;
            while let Some(id) = list.pop() {
                if !may(done) || batch.len() >= cap {
                    list.push(id);
                    break;
                }
                let Some(vk) = self.by_id(id) else { continue };
                if vk.last().is_some() || !vk.superseded.load(Relaxed) || self.has_pending(id) {
                    continue;
                }
                let to = vk.texture().desc.mips.saturating_sub(1);
                if vk.first_level() >= to {
                    vk.held_small.store(true, Relaxed);
                    continue;
                }
                vk.held_small.store(true, Relaxed);
                match self.queue_swap(card, id, to, 0, false, &mut batch) {
                    Started::Yes => {
                        rep.shrinks += 1;
                        done += 1;
                        self.counts.super_shrinks.fetch_add(1, Relaxed);
                    }
                    Started::Failed => {
                        vk.held_small.store(false, Relaxed);
                        rep.failed += 1;
                        done += 1;
                    }
                    Started::Waits => {
                        keep.push(id);
                    }
                    Started::Refused | Started::Skipped => vk.held_small.store(false, Relaxed),
                }
            }
            // The ones that wait go first next step (taken from the back).
            list.extend(keep);
            if !list.is_empty() {
                let mut r = lock(&self.resid);
                if r.super_shrink.is_empty() {
                    r.super_shrink = list;
                }
            }
        }

        let ts6 = std::time::Instant::now();
        // 3. Shrink under pressure.
        // Frame pacing (12-10): pressure shrinks that free nothing the
        // budget sees pause (`calm`, `VICTORY_VK_RES_CALM=1`; off by default).
        let mut kept_trim_pressure: Option<u64> = (pressure == 0).then_some(0);
        // W27B: whether a trim's pressure is acute (over 94% of the budget).
        let mut kept_trim_acute = false;
        // #2: whether the pressure shrinks ran dry this step.
        let mut kept_exhausted = false;
        let calm_ok = pressure == 0 || !may(done) || calm_allows(card);
        if may(done) {
            if pressure == 0 {
                self.counts.pressure_zero_steps.fetch_add(1, Relaxed);
            } else if !calm_ok {
                CALM_SKIPS.fetch_add(1, Relaxed);
            } else {
                // Shrinks in flight, and the ones finished a moment ago (the
                // reading has not seen their bytes go), already free theirs.
                let covered = self.covered_pressure(card);
                let want = pressure.saturating_sub(covered);
                // main 12-04 (WPR runs 1298/1299): picking walks and sorts
                // every texture, and a step starts at most `max_items`
                // swaps. The picked list is kept (`evict_queue`) and used up
                // over the next steps; a new pick is made when it is empty,
                // and a pick that started nothing is not repeated for
                // EVICT_PICK_MS (the reading it answers is up to 250 ms old).
                let now_ms = card.now_ms();
                let (mut q, due) = {
                    let mut r = lock(&self.resid);
                    let due = r.evict_pick_ms == 0
                        || now_ms.wrapping_sub(r.evict_pick_ms) >= EVICT_PICK_MS;
                    (std::mem::take(&mut r.evict_queue), due)
                };
                if want == 0 {
                    q.clear();
                }
                let mut picked = false;
                if want > 0 && q.is_empty() && due {
                    picked = true;
                    let now = card.policy().clock();
                    let p0 = std::time::Instant::now();
                    // #5: younger textures may go in a burst; #1: twice the
                    // bytes are asked, so the shrinks that free memory can
                    // come first and still cover the pressure.
                    let min_age = if burst { BURST_MIN_AGE } else { EVICT_MIN_AGE };
                    let prefer = evict_prefer_free_on();
                    let ask = if prefer { want.saturating_mul(2) } else { want };
                    let picked_evs = card.policy().pick_evictions(now, min_age, ask);
                    let pick_ns = p0.elapsed().as_nanos() as u64;
                    EV_PICKS[0].fetch_add(1, Relaxed);
                    EV_PICKS[1].fetch_add(pick_ns, Relaxed);
                    EV_PICKS[2].fetch_max(pick_ns, Relaxed);
                    EV_PICKS[3].fetch_add(picked_evs.len() as u64, Relaxed);
                    // The picked levels by texture, in the policy's order.
                    let mut at: HashMap<TextureId, usize> = HashMap::new();
                    let mut groups: Vec<(TextureId, Vec<(u32, u64)>)> = Vec::new();
                    for ev in picked_evs {
                        let i = *at.entry(ev.texture).or_insert_with(|| {
                            groups.push((ev.texture, Vec::new()));
                            groups.len() - 1
                        });
                        groups[i].1.push((ev.new_first, ev.freed));
                    }
                    if prefer && !groups.is_empty() {
                        // The current place of each picked texture (no lock
                        // of ours held), then one arena lock for all.
                        use victory_vk::mem::image_arena::{ALIAS_BLOCK, ImagePlace};
                        // A texture gone meanwhile: a place that frees nothing.
                        let gone = ImagePlace {
                            memory: vk::DeviceMemory::null(),
                            offset: 0,
                            size: 0,
                            block: ALIAS_BLOCK,
                        };
                        let places: Vec<ImagePlace> = groups
                            .iter()
                            .map(|(id, _)| self.by_id(*id).map_or(gone, |vk| vk.texture().place))
                            .collect();
                        let frees = card.frees_memory(&places);
                        let n = frees.iter().filter(|&&f| f).count() as u64;
                        EVICT_PREFERRED[0].fetch_add(1, Relaxed);
                        EVICT_PREFERRED[1].fetch_add(n, Relaxed);
                        groups = prefer_freeing(groups, &frees);
                    }
                    // One swap per texture, to the coarsest level named, the
                    // levels taken in order until they cover `want` (with
                    // nothing preferred: exactly the pick of `want`).
                    let mut acc = 0u64;
                    'pick: for (id, levels) in groups {
                        for (new_first, freed) in levels {
                            match q.back_mut() {
                                Some(g) if g.0 == id => {
                                    g.1 = g.1.max(new_first);
                                    g.2 += freed;
                                }
                                _ => q.push_back((id, new_first, freed)),
                            }
                            acc = acc.saturating_add(freed);
                            if acc >= want {
                                break 'pick;
                            }
                        }
                    }
                }
                let mut started = false;
                let mut left = want;
                let mut waits = Vec::new();
                let cap = begin_max;
                while left > 0 {
                    if !may(done) || batch.len() >= cap {
                        break;
                    }
                    let Some((id, to, freed)) = q.pop_front() else {
                        break;
                    };
                    match self.queue_swap(card, id, to, freed, false, &mut batch) {
                        Started::Yes => {
                            rep.shrinks += 1;
                            done += 1;
                            started = true;
                            left = left.saturating_sub(freed);
                            lock(&calm::CALM).started(freed);
                        }
                        Started::Failed => {
                            rep.failed += 1;
                            done += 1;
                            started = true;
                        }
                        Started::Refused => rep.refused += 1,
                        // The prelude has its creation transition: next step.
                        Started::Waits => waits.push((id, to, freed)),
                        Started::Skipped => {}
                    }
                }
                for w in waits.into_iter().rev() {
                    q.push_front(w);
                }
                let mut r = lock(&self.resid);
                if picked {
                    r.evict_pick_ms = if started { 0 } else { now_ms.max(1) };
                }
                // Only trim mip-handle `kept_mb` when normal eviction actually
                // ran dry (or usage crossed 97% of device budget). Steady-state
                // touches at HIGH are handled by normal cold-texture shrinks;
                // note `card.pressure()` is `usage - LOW` (~917 MiB at HIGH),
                // and a 94% acute threshold tripped constantly during normal 4K
                // driving (usage ~13.2-13.6 / 14.0 GB), ratcheting kept down to
                // 512 MB and causing ~87k evictions / +2.7 GB dstorage re-reads.
                let rd = card.reading();
                let acute_budget = rd.budget.device_budget > 0
                    && rd.budget.device_usage > (rd.budget.device_budget * 97 / 100);
                let evict_exhausted = picked && want > 0 && !started && q.is_empty();
                // #5 tells #2 the shrinks ran dry while over the budget too:
                // a burst that left pressure with nothing queued.
                kept_exhausted = evict_exhausted || (burst && left > 0 && q.is_empty());
                if evict_exhausted || acute_budget {
                    // #2: over the budget the peak trim needs the card's
                    // pressure, not what the shrinks in flight leave of it.
                    kept_trim_pressure = Some(if fill >= mips::PEAK_FILL_PM {
                        want.max(pressure)
                    } else {
                        want
                    });
                    kept_trim_acute = acute_budget;
                }
                r.evict_queue = q;
            }
        }
        if let Some(p) = kept_trim_pressure {
            mips::note_vram_pressure_at(p, card.now_ms(), kept_trim_acute, fill, kept_exhausted);
        }
        let ts7 = std::time::Instant::now();
        // 4. Drain (main 12-04, run 1317): under pressure, the textures in
        // the arena's emptiest blocks move to fuller ones, so those blocks
        // empty and go back to the driver (shrinks alone leave holes).
        if pressure > 0 && drain_on() && may(done) {
            self.drain_step(card, &may, &mut done, &mut batch);
        }
        let ts8 = std::time::Instant::now();
        RESID_SUB_NS[0].fetch_add(
            ts1.saturating_duration_since(ts0).as_nanos() as u64,
            Relaxed,
        );
        RESID_SUB_NS[1].fetch_add(
            ts2.saturating_duration_since(ts1).as_nanos() as u64,
            Relaxed,
        );
        RESID_SUB_NS[2].fetch_add(
            ts3.saturating_duration_since(ts2).as_nanos() as u64,
            Relaxed,
        );
        RESID_SUB_NS[3].fetch_add(
            ts4.saturating_duration_since(ts3).as_nanos() as u64,
            Relaxed,
        );
        RESID_SUB_NS[4].fetch_add(
            ts5.saturating_duration_since(ts4).as_nanos() as u64,
            Relaxed,
        );
        RESID_SUB_NS[5].fetch_add(
            ts6.saturating_duration_since(ts5).as_nanos() as u64,
            Relaxed,
        );
        RESID_SUB_NS[6].fetch_add(
            ts7.saturating_duration_since(ts6).as_nanos() as u64,
            Relaxed,
        );
        RESID_SUB_NS[7].fetch_add(
            ts8.saturating_duration_since(ts7).as_nanos() as u64,
            Relaxed,
        );
        // Every phase 1 this step queued, on one card item. A job that fails
        // here was counted as started by its phase; it is a failure too.
        for s in self.flush_swaps(card, &mut batch) {
            if matches!(s, Started::Failed) {
                rep.failed += 1;
            }
        }
        // The images this step replaced retire now unless a list holds them.
        self.drain_dead();
        rep
    }

    /// Step 4: picks the draining blocks every `DRAIN_PICK_MS` (their
    /// textures found by one walk of the table), then starts moves.
    fn drain_step(
        &self,
        card: &dyn TexCard,
        may: &dyn Fn(usize) -> bool,
        done: &mut usize,
        batch: &mut SwapBatch,
    ) {
        let now_ms = card.now_ms();
        let repick = {
            let mut r = lock(&self.resid);
            let due =
                r.drain_queue.is_empty() && now_ms.wrapping_sub(r.drain_pick_ms) >= DRAIN_PICK_MS;
            if due {
                r.drain_pick_ms = now_ms;
            }
            due
        };
        let mut q = {
            if repick {
                let blocks = card.drain_blocks();
                let mut ids = std::collections::VecDeque::new();
                if !blocks.is_empty() {
                    let weak: Vec<(TextureId, Weak<VkTexture>)> = lock(&self.table)
                        .by_id
                        .iter()
                        .map(|(k, w)| (k, w.clone()))
                        .collect();
                    for (id, w) in weak {
                        let Some(v) = w.upgrade() else { continue };
                        let t = v.texture();
                        if blocks.contains(&t.place.block) && tex::residency_eligible(t.desc.usage)
                        {
                            ids.push_back(id);
                        }
                    }
                }
                lock(&self.resid).drain_queue = ids;
            }
            std::mem::take(&mut lock(&self.resid).drain_queue)
        };
        let mut waits = Vec::new();
        while may(*done) {
            let Some(id) = q.pop_front() else { break };
            let Some(v) = self.by_id(id) else { continue };
            let to = v.first_level();
            drop(v);
            match self.queue_swap(card, id, to, 0, true, batch) {
                Started::Yes | Started::Failed => *done += 1,
                Started::Waits => waits.push(id),
                Started::Refused | Started::Skipped => {}
            }
        }
        for w in waits.into_iter().rev() {
            q.push_front(w);
        }
        lock(&self.resid).drain_queue = q;
    }

    /// Takes `id` out of the grow set's dedupe (its flag).
    fn clear_queued(&self, id: TextureId) {
        if let Some(v) = self.by_id(id) {
            v.queued.store(false, Relaxed);
        }
    }

    /// Phase 1 for `id`: levels `to..`. The pending entry is made first (so
    /// hook calls during the card call are in its window), the card called
    /// with nothing held, the entry filled in. `freed` is what a shrink will
    /// free, for the pressure accounting.
    /// Begun on its own item at once (the tests' single swap; the step
    /// queues into its batch with [`Self::queue_swap`]).
    fn start_swap(&self, card: &dyn TexCard, id: TextureId, to: u32, freed: u64) -> Started {
        self.queue_swap(card, id, to, freed, false, &mut SwapBatch::new(true))
    }

    /// `start_swap` into `batch` (begun at its flush, or at once if it is
    /// immediate), or with `mv` a move: same levels, another place. Queued
    /// is `Started::Yes`; a job whose item then fails is counted at the
    /// flush ([`Self::flush_swaps`]).
    fn queue_swap(
        &self,
        card: &dyn TexCard,
        id: TextureId,
        to: u32,
        freed: u64,
        mv: bool,
        batch: &mut SwapBatch,
    ) -> Started {
        let Some(vk) = self.by_id(id) else {
            return Started::Skipped;
        };
        let from = vk.first_level();
        if vk.last().is_some() || (to == from) != mv {
            return Started::Skipped;
        }
        // Held small (superseded, no slot): no grow until a slot names it.
        if to < from && vk.held_small.load(Relaxed) {
            return Started::Skipped;
        }
        let cur = vk.texture();
        // Residency only touches sampled-only textures: `tex::create` does
        // not track the others, so this is a texture the policy was made to
        // hold anyway. Counted, not retried (the policy lets it go, so
        // neither `to_grow` nor the evictions offer it again). Before the
        // prelude check: that wait would be for nothing.
        if !tex::residency_eligible(cur.desc.usage) {
            self.counts.swap_refused_usage.fetch_add(1, Relaxed);
            card.policy().forget(id);
            tracing::warn!(
                texture = id.0,
                usage = ?cur.desc.usage,
                "vk texture residency: refused (render, depth or storage usage)"
            );
            return Started::Refused;
        }
        // The old image must have had its creation transition recorded by a
        // batch (the prelude flushes at any release): that was handed to the
        // card before this returns `false`, and `submitted()` (read inside
        // `swaps_begin`, after this) covers it.
        if card.prelude_queued(cur.image) {
            self.counts.swap_waits_prelude.fetch_add(1, Relaxed);
            return Started::Waits;
        }
        // Read before the card call (which reads `submitted()` inside): every
        // hook call numbered up to here is a release already handed, so its
        // uploads are in what the copy waits for.
        let seq0 = self.hook_seq.load(Acquire);
        {
            let mut r = lock(&self.resid);
            if r.pending.iter().any(|p| p.id == id) {
                return Started::Skipped;
            }
            vk.swap_maybe
                .store(true, std::sync::atomic::Ordering::SeqCst);
            r.pending.push(Pending {
                id,
                seq0,
                new: None,
                e_copy: GpuEpoch::default(),
                views_gate: None,
                to,
                freed,
                grow: to < from,
                window: BTreeSet::new(),
                not_done: Vec::new(),
            });
        }
        let prepared = match card.swap_prepare(&cur, to, mv) {
            Ok(p) => p,
            Err(e) => {
                self.take_pending(id);
                self.counts.swaps_failed.fetch_add(1, Relaxed);
                tracing::warn!(texture = id.0, error = %e, "vk texture residency: phase 1 failed");
                return Started::Failed;
            }
        };
        batch.jobs.push(BatchJob {
            id,
            cur,
            prepared,
            from,
            to,
            mv,
        });
        if batch.immediate {
            return self
                .flush_swaps(card, batch)
                .pop()
                .unwrap_or(Started::Failed);
        }
        Started::Yes
    }

    /// Begins every job of `batch` on one card item (phase 1's second
    /// half) and fills in their pending entries: one result per job, in
    /// order (`Yes`; `Skipped` when the texture was released meanwhile, its
    /// new image retired; `Failed`, the entry dropped). Nothing held across
    /// the card call.
    fn flush_swaps(&self, card: &dyn TexCard, batch: &mut SwapBatch) -> Vec<Started> {
        let jobs = std::mem::take(&mut batch.jobs);
        if jobs.is_empty() {
            return Vec::new();
        }
        let t0 = std::time::Instant::now();
        let mut metas = Vec::with_capacity(jobs.len());
        let mut preps = Vec::with_capacity(jobs.len());
        for j in jobs {
            preps.push(j.prepared);
            metas.push((j.id, j.cur, j.from, j.to, j.mv));
        }
        let n = metas.len();
        let begun = card.swaps_begin(metas.iter().zip(preps).map(|(m, p)| (&**m.1, p)).collect());
        debug_assert_eq!(begun.len(), n);
        RESID_BATCH[0].fetch_add(1, Relaxed);
        RESID_BATCH[1].fetch_add(n as u64, Relaxed);
        RESID_BATCH[2].fetch_max(n as u64, Relaxed);
        let mut out = Vec::with_capacity(n);
        let mut begun = begun.into_iter();
        for (id, cur, from, to, mv) in metas {
            let r = begun
                .next()
                .unwrap_or_else(|| Err("the card returned no result for the swap".into()));
            out.push(self.fill_swap(card, id, &cur, from, to, mv, r));
        }
        RESID_BATCH[3].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        out
    }

    /// One job's result: its pending entry gets the new image and `E_copy`.
    #[allow(clippy::too_many_arguments)]
    fn fill_swap(
        &self,
        card: &dyn TexCard,
        id: TextureId,
        cur: &TexImage,
        from: u32,
        to: u32,
        mv: bool,
        begun: Result<Swap, String>,
    ) -> Started {
        match begun {
            Ok(swap) => {
                let mut r = lock(&self.resid);
                self.counts
                    .swap_not_done
                    .fetch_add(swap.not_done.len() as u64, Relaxed);
                if let Some(p) = r.pending.iter_mut().find(|p| p.id == id) {
                    p.new = Some(swap.new);
                    p.e_copy = swap.e_copy;
                    p.not_done = swap.not_done;
                    drop(r);
                    if mv {
                        self.counts.swaps_moved.fetch_add(1, Relaxed);
                    } else if to < from {
                        self.counts.swaps_grown.fetch_add(1, Relaxed);
                    } else {
                        self.counts.swaps_shrunk.fetch_add(1, Relaxed);
                    }
                    Started::Yes
                } else {
                    // Released while phase 1 ran: nothing ever named the new
                    // image, so everything submitted so far covers it. The
                    // release read its `last` before the item went out, and
                    // the item reads `cur` until `E_copy` (a release after
                    // this check reads a later `last`: it takes the entry
                    // first, then `submitted()`).
                    drop(r);
                    cur.used_until(swap.e_copy);
                    card.retire_replaced(swap.new, card.submitted());
                    self.counts.retired_replaced.fetch_add(1, Relaxed);
                    Started::Skipped
                }
            }
            Err(e) => {
                self.take_pending(id);
                self.counts.swaps_failed.fetch_add(1, Relaxed);
                // A shrink that did not happen: the texture is not held
                // small (the superseded shrink set the flag when it queued).
                if !mv
                    && to > from
                    && let Some(vk) = self.by_id(id)
                    && vk.first_level() < to
                {
                    vk.held_small.store(false, Relaxed);
                }
                tracing::warn!(texture = id.0, error = %e, "vk texture residency: phase 1 failed");
                Started::Failed
            }
        }
    }

    /// vk-fix-slot-audit: whether swap `id` (its copy reached) may re-point
    /// now. Its new image's views are made first ([`TexCard::prepare_views`],
    /// no lock of ours held): `Made` when that made any (the caller reads
    /// the gate, `submitted()`, after), `Wait` while the gate is not reached,
    /// `Ready` when every view the re-point writes was made before a gate
    /// the card has passed (or none is needed: no slot names the key, or the
    /// texture went, which `finish_swaps` handles).
    fn swap_views(&self, card: &dyn TexCard, id: TextureId) -> SwapViews {
        if !swap_views_first_on() {
            return SwapViews::Ready;
        }
        let Some(vk) = self.by_id(id) else {
            return SwapViews::Ready;
        };
        let (gate, new) = {
            let r = lock(&self.resid);
            let Some(p) = r.pending.iter().find(|p| p.id == id) else {
                return SwapViews::Ready;
            };
            let Some(n) = p.new.as_ref() else {
                return SwapViews::Ready;
            };
            (p.views_gate, (n.image, n.desc.clone(), n.first_level))
        };
        if let Some(g) = gate
            && !card.reached(g)
        {
            return SwapViews::Wait;
        }
        let twinned = vk.twin().is_some();
        if card.prepare_views(vk.key(), new.0, &new.1, new.2, twinned) > 0 {
            SwapViews::Made
        } else {
            SwapViews::Ready
        }
    }

    /// Phase 2 for `id` (its copy is reached): swap, re-point, `last`, the
    /// old image's retire, the dirty set, the policy. `false` when the texture
    /// was released meanwhile (the new image is retired instead).
    fn finish_swap(&self, card: &dyn TexCard, id: TextureId) -> bool {
        self.finish_swaps(card, &[id]) == 1
    }

    /// Phase 2 for every texture of `ids` (each copy reached), counting the
    /// ones finished: each swap and re-point in turn, then **one** `last =
    /// submitted()` read after all the re-points for all the old images
    /// (vk-residency-batch: `submitted()` takes the submitter's lock, which
    /// the step waited for once per swap behind `vk-pipe-submit`; a later
    /// `last` only retires an old image later), then each texture's dirty
    /// set and policy. A texture released meanwhile has its new image
    /// retired instead (not counted).
    fn finish_swaps(&self, card: &dyn TexCard, ids: &[TextureId]) -> usize {
        if ids.is_empty() {
            return 0;
        }
        let t0 = std::time::Instant::now();
        // Claim the new images: another thread's step skips an entry without
        // one. vk-audit-spike-killer: one `resid` lock and one walk of the
        // swaps in flight for all of `ids` (was a lock and a walk each), and
        // one `table` lock for their textures (was `by_id` each).
        let claimed: Vec<(TextureId, tex::Texture, u32)> = {
            let mut r = lock(&self.resid);
            let mut out = Vec::with_capacity(ids.len());
            for &id in ids {
                if let Some(p) = r.pending.iter_mut().find(|p| p.id == id)
                    && let Some(n) = p.new.take()
                {
                    out.push((id, n, p.to));
                }
            }
            out
        };
        if claimed.is_empty() {
            return 0;
        }
        let weaks: Vec<Option<Weak<VkTexture>>> = {
            let table = lock(&self.table);
            claimed
                .iter()
                .map(|(id, _, _)| table.by_id.get(id).cloned())
                .collect()
        };
        // Upgraded with the table let go (an Arc may be the last one).
        let mut gone: Vec<(TextureId, tex::Texture)> = Vec::new();
        let mut to_swap: Vec<(TextureId, tex::Texture, u32, Arc<VkTexture>)> =
            Vec::with_capacity(claimed.len());
        for ((id, new, to), w) in claimed.into_iter().zip(weaks) {
            match w.and_then(|w| w.upgrade()) {
                Some(v) if v.last().is_none() => to_swap.push((id, new, to, v)),
                _ => gone.push((id, new)),
            }
        }
        let t1 = std::time::Instant::now();
        let mut swapped = Vec::with_capacity(to_swap.len());
        for (id, new, to, vk) in to_swap {
            // The swap first, then the entry's window is read (a hook call
            // that noted itself before the swap is in it; one after sees the
            // new image).
            let old = vk.swap_image(new);
            card.repoint(vk.key(), &vk);
            swapped.push((id, to, old));
        }
        let t2 = std::time::Instant::now();
        // After every re-point: a list submitted before one read its old
        // image. A texture released meanwhile has its new image retired at
        // the same `last` (was one `submitted()` each).
        // vk-repoint-res-cut: with `vk-dead-drain` running, not read here
        // (`submitted()` waits for the submitter's `st`: 133-950 ms a 10 s
        // window on the title's threads in run 1792); the drain reads it
        // after taking the images out of its queue, which they enter after
        // these re-points ([`TexImage::replace_later`]).
        let defer = fin_last_async_on() && self.drainer.running();
        let last = (!defer).then(|| card.submitted());
        let t3 = std::time::Instant::now();
        for (id, new) in gone {
            match last {
                Some(last) => {
                    card.retire_replaced(new, last);
                    self.counts.retired_replaced.fetch_add(1, Relaxed);
                }
                None => self.dead.push_replaced(new),
            }
            self.take_pending(id);
        }
        if defer {
            FIN_DEFERRED.fetch_add(1, Relaxed);
        }
        if swapped.is_empty() {
            FIN_SUB_NS[0].fetch_add(t1.saturating_duration_since(t0).as_nanos() as u64, Relaxed);
            FIN_SUB_NS[2].fetch_add(t3.saturating_duration_since(t2).as_nanos() as u64, Relaxed);
            if defer {
                self.drain_dead();
            }
            return 0;
        }
        let n = swapped.len();
        // Their entries, under one `resid` lock.
        let taken: Vec<Option<Pending>> = {
            let mut r = lock(&self.resid);
            swapped
                .iter()
                .map(|(id, _, _)| {
                    let at = r.pending.iter().position(|p| p.id == *id)?;
                    Some(r.pending.remove(at))
                })
                .collect()
        };
        let mut freed: Vec<u64> = Vec::new();
        let mut outstanding_all: Vec<(TextureId, BTreeSet<u32>)> = Vec::new();
        let mut resident: Vec<(TextureId, Option<u32>)> = Vec::with_capacity(n);
        for ((id, to, old), p) in swapped.into_iter().zip(taken) {
            match last {
                Some(last) => old.replace_at(last),
                None => old.replace_later(),
            }
            drop(old);
            // The new image's outstanding subresources: what the old image
            // had outstanding stays in `table.pending[id]` (not-done ones
            // count); to it come what the hook handled after the copy was
            // ordered and what phase 1 itself left not done.
            if let Some(p) = p {
                // A pressure shrink's bytes are still in the budget reading
                // for a moment: the ledger keeps them "covered"
                // ([`RETIRE_LAG_MS`]).
                if p.freed > 0 {
                    freed.push(p.freed);
                }
                let mut outstanding = p.window;
                outstanding.extend(p.not_done);
                if !outstanding.is_empty() {
                    outstanding_all.push((id, outstanding));
                }
            }
            resident.push((id, Some(to)));
        }
        if !outstanding_all.is_empty() {
            let mut table = lock(&self.table);
            for (id, outstanding) in outstanding_all {
                if table.by_id.contains_key(&id) {
                    table.pending.entry(id).or_default().extend(outstanding);
                }
            }
        }
        card.policy().set_resident_many(&resident);
        self.counts.swaps_finished.fetch_add(n as u64, Relaxed);
        {
            let presence = self.presence_on.load(Relaxed);
            if presence || !freed.is_empty() {
                let at = if freed.is_empty() { 0 } else { card.now_ms() };
                let mut r = lock(&self.resid);
                r.freed_recent.extend(freed.into_iter().map(|b| (at, b)));
                // The title may have mapped or unmapped more while the swap
                // ran (the step compared its presence with the image of that
                // time): look once more, with the image it has now.
                if presence {
                    r.recompute.extend(resident.iter().map(|&(id, _)| id));
                }
            }
        }
        let t4 = std::time::Instant::now();
        FIN_SUB_NS[0].fetch_add(t1.saturating_duration_since(t0).as_nanos() as u64, Relaxed);
        FIN_SUB_NS[1].fetch_add(t2.saturating_duration_since(t1).as_nanos() as u64, Relaxed);
        FIN_SUB_NS[2].fetch_add(t3.saturating_duration_since(t2).as_nanos() as u64, Relaxed);
        FIN_SUB_NS[3].fetch_add(t4.saturating_duration_since(t3).as_nanos() as u64, Relaxed);
        RESID_BATCH[4].fetch_add(1, Relaxed);
        RESID_BATCH[5].fetch_add(n as u64, Relaxed);
        if defer {
            // The old images whose last Arc this was are queued: wake the
            // drainer (an atomic swap when it is already woken).
            self.drain_dead();
        }
        n
    }

    /// WP-M20a: the frame (`TexCard::frame`) from which textures are logged
    /// in full per source class.
    pub(crate) fn set_log_from_frame(&self, frame: u32) {
        self.log_from_frame.store(frame, Relaxed);
    }

    /// D2: a `create_heap` call of `bytes`.
    pub(crate) fn note_heap(&self, bytes: u64) {
        self.counts.heap_calls.fetch_add(1, Relaxed);
        self.counts.heap_bytes.fetch_add(bytes, Relaxed);
    }

    /// D2: an `allocate_upload` call of `bytes`.
    pub(crate) fn note_allocate_upload(&self, bytes: u64) {
        self.counts.upload_calls.fetch_add(1, Relaxed);
        self.counts.upload_bytes.fetch_add(bytes, Relaxed);
    }

    pub(crate) fn counters(&self) -> Counters {
        let c = &self.counts;
        Counters {
            created: c.created.load(Relaxed),
            live: self.dead.live.load(Relaxed),
            retired: c.retired.load(Relaxed),
            retired_unreleased: c.retired_unreleased.load(Relaxed),
            no_source: std::array::from_fn(|i| c.no_source[i].load(Relaxed)),
            create_failed: c.create_failed.load(Relaxed),
            dead_depth: self.dead.depth.load(Relaxed),
            hook_skips: c.hook_skips.load(Relaxed),
            hook_uploads: c.hook_uploads.load(Relaxed),
            hook_not_done: c.hook_not_done.load(Relaxed),
            dropped_unmapped: c.dropped_unmapped.load(Relaxed),
            hook_errors: c.hook_errors.load(Relaxed),
            walk_stopped: c.walk_stopped.load(Relaxed),
            walk_skipped: c.walk_skipped.load(Relaxed),
            heap_calls: c.heap_calls.load(Relaxed),
            heap_bytes: c.heap_bytes.load(Relaxed),
            upload_calls: c.upload_calls.load(Relaxed),
            upload_bytes: c.upload_bytes.load(Relaxed),
            retired_replaced: c.retired_replaced.load(Relaxed),
            swaps_grown: c.swaps_grown.load(Relaxed),
            swaps_shrunk: c.swaps_shrunk.load(Relaxed),
            swaps_moved: c.swaps_moved.load(Relaxed),
            swaps_finished: c.swaps_finished.load(Relaxed),
            swaps_failed: c.swaps_failed.load(Relaxed),
            swap_waits_prelude: c.swap_waits_prelude.load(Relaxed),
            swap_not_done: c.swap_not_done.load(Relaxed),
            swap_refused_usage: c.swap_refused_usage.load(Relaxed),
            pressure_zero_steps: c.pressure_zero_steps.load(Relaxed),
            storage_dropped_depth: c.storage_dropped_depth.load(Relaxed),
            class_created: std::array::from_fn(|i| c.class_created[i].load(Relaxed)),
            class_bytes: std::array::from_fn(|i| c.class_bytes[i].load(Relaxed)),
            class_uploads: std::array::from_fn(|i| c.class_uploads[i].load(Relaxed)),
            class_reuploads: std::array::from_fn(|i| c.class_reuploads[i].load(Relaxed)),
            class_logged: std::array::from_fn(|i| {
                u64::from(c.class_logged[i].load(Relaxed).min(CLASS_LOGGED))
            }),
            presence_recomputed: c.presence_recomputed.load(Relaxed),
            presence_grows_queued: c.presence_grows_queued.load(Relaxed),
            presence_shrinks_started: c.presence_shrinks_started.load(Relaxed),
            presence_shrinks_cancelled: c.presence_shrinks_cancelled.load(Relaxed),
            presence_backlog_steps: c.presence_backlog_steps.load(Relaxed),
            presence_backlog_max: c.presence_backlog_max.load(Relaxed),
            budget_bytes: c.budget_bytes.load(Relaxed),
            usage_bytes: c.usage_bytes.load(Relaxed),
            pressure_bytes: c.pressure_bytes.load(Relaxed),
            steps_under_pressure: c.steps_under_pressure.load(Relaxed),
            grows_deferred_headroom: c.grows_deferred_headroom.load(Relaxed),
            src_guarded: c.src_guarded.load(Relaxed),
            src_unguarded: c.src_unguarded.load(Relaxed),
            src_rearms: c.src_rearms.load(Relaxed),
            initial_marks: c.initial_marks.load(Relaxed),
            initial_mark_bytes: c.initial_mark_bytes.load(Relaxed),
            marks: c.marks.load(Relaxed),
            marks_superseded: c.marks_superseded.load(Relaxed),
            done_subs: c.done_subs.load(Relaxed),
            done_subs_superseded: c.done_subs_superseded.load(Relaxed),
            done_src_bytes: c.done_src_bytes.load(Relaxed),
            done_src_bytes_superseded: c.done_src_bytes_superseded.load(Relaxed),
            went_stale: c.went_stale.load(Relaxed),
            named_stale: c.named_stale.load(Relaxed),
            stale_bytes_skipped: c.stale_bytes_skipped.load(Relaxed),
            stale_now: c.stale_now.load(Relaxed),
            super_shrinks: c.super_shrinks.load(Relaxed),
            super_named: c.super_named.load(Relaxed),
            src: self
                .card
                .get()
                .map(|c| c.source_counters())
                .unwrap_or_default(),
        }
    }
}

// ---- the process-global instance ----------------------------------------------------------

/// The process-global instance, made on first use.
pub(crate) fn global() -> &'static Arc<Textures> {
    static GLOBAL: OnceLock<Arc<Textures>> = OnceLock::new();
    GLOBAL.get_or_init(|| Arc::new(Textures::new()))
}

/// Whether this process runs the Vulkan backend (the call sites' `if vk`).
pub(crate) fn active() -> bool {
    crate::backend::selected() == crate::backend::Backend::Vk
        && (!cfg!(test) || crate::backend::vk_if_made().is_some())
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

/// The dead textures one [`Textures::drain_dead`] call retires at least
/// (`VICTORY_VK_DEAD_BATCH`, 64; 0: all of them, the old drain).
/// `VICTORY_VK_RETIRE_BATCH` (default on; `0`: each dead texture's image
/// retires on its own, a pass of the view cache's 64 index shards each, as
/// before vk-desc-sync-fast). Flippable in an in-run A/B.
fn retire_batch_on() -> bool {
    crate::toggled!("VICTORY_VK_RETIRE_BATCH", on)
}

fn dead_batch() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        match std::env::var("VICTORY_VK_DEAD_BATCH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
        {
            Some(0) => usize::MAX,
            Some(n) => n,
            None => 64,
        }
    })
}

/// Lightweight `Create*` entry point (Wave 121): retires dead textures only,
/// without running `residency_step()` on high-frequency streaming-thread
/// `CreatePlacedResource` / `CreateCommittedResource` calls (~42 calls/frame
/// in `canal-fast`). Full `title_entry()` (including `residency_step()`) still
/// runs on every `ExecuteCommandLists` (~20×/frame).
#[allow(dead_code)]
pub fn drain_dead_entry() {
    if active() {
        register();
        global().drain_dead();
    }
}

/// Wave 126: 10 s sub-phase ns totals inside `residency_step`:
/// `[finish, recompute, pgrow, grow, pshrink, sshrink, evict, drain]`.
static RESID_SUB_NS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// vk-audit-spike-killer: 10 s ns totals of [`Textures::finish_swaps`]'
/// parts: `[claim (resid + table reads), swap + repoint, submitted(),
/// tail (entries, policy, ledger)]`.
static FIN_SUB_NS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// vk-audit-spike-killer: 10 s figures of the pressure picks
/// (`pick_evictions`): `[picks, ns in all, the longest ns, evictions named]`.
static EV_PICKS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Call site: a title-thread entry point with no backend lock held
/// (`ExecuteCommandLists`). Under vk: retires dead textures and advances
/// residency. Nothing under D3D12.
pub fn title_entry() {
    entry_steps(true, true, true);
}

/// T2.3 v2 (`VICTORY_VK_PIPE_SUBMIT=1`; `STRUCTURAL-REWRITES-PLAN-2026-12-08`
/// §3.2 A5): the steps of [`title_entry`] that may overlap a release running
/// on `vk-pipe-submit`: `drain_dead` (already concurrent with `Create*`,
/// [`drain_dead_entry`]), `source_tick`, `kernel_writes::reap_done` and
/// `vk_hostmem::tick`.
pub fn title_entry_light() {
    entry_steps(true, false, false);
}

/// T2.3 v2: the steps of [`title_entry`] that change texture residency,
/// aliases and the descriptor reverse map (`retire_drops`,
/// `alias_private_step`, `bake_flush`, `residency_step`, `audit_tick`). The
/// pipe glue runs them only when no flush job is queued or running
/// (invariant I1): their swaps take `repoint` then the submitter's `st`,
/// the reverse of a release's hook.
pub fn title_entry_mutate() {
    entry_steps(false, true, true);
}

/// vk-pipe-entry-opt (`VICTORY_VK_ENTRY_ON_PIPE`, on): the mutating steps
/// of [`title_entry_mutate`] run as a job on `vk-pipe-submit`, between two
/// flush jobs, instead of a title thread draining the pipe for them. The
/// worker runs its jobs one at a time and holds no lock between them, so no
/// release hook overlaps them there (I1) and no title thread waits. All but
/// [`bake_flush`]: it may wait up to `VICTORY_BAKE_TEXTURES_MS` for grows,
/// which must not hold up the pipe, and the bake's submit must wait for it,
/// so a pending bake ([`bake_pending`]) stays for the title thread.
pub fn title_entry_mutate_on_pipe() {
    entry_steps(false, true, false);
}

/// A decoration-bake draw was recorded and its [`bake_flush`] has not run.
pub fn bake_pending() -> bool {
    BAKE_SEEN.load(Relaxed)
}

/// The title entry's steps in their order: the light ones with `light`,
/// the mutating ones with `mutate` (both: [`title_entry`]); `bake`: a
/// mutating entry runs a pending [`bake_flush`] (all but the pipe's).
fn entry_steps(light: bool, mutate: bool, bake: bool) {
    if active() {
        static SUB_NS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
        static CALLS: AtomicU64 = AtomicU64::new(0);
        static LAST_LOG: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        register();
        let t0 = std::time::Instant::now();
        // Retired superseded textures (opt-in): a few dropped per entry, so
        // their retires (by the drain just below) never come in one burst.
        if mutate && retire::on() {
            global().retire_drops(retire::drops_per_entry());
        }
        if light {
            global().drain_dead();
        }
        if mutate && crate::vk_alias_own::readers_on() {
            global().alias_private_step();
        }
        // vk-tex-sup-reup-opt: the stale decisions of textures superseded
        // since (`vk_tex/eager_super.rs`); asks the reverse map, as
        // `alias_private_step`'s re-point does.
        if mutate && !global().eager.worker.load(Relaxed) {
            global().eager_decide_step();
        }
        // vk-fix-slot-audit: queued adopts re-point once their views' gate
        // is reached.
        if mutate {
            global().adopt_step();
        }
        let t1 = std::time::Instant::now();
        if mutate && residency_on() {
            if bake && BAKE_SEEN.swap(false, Relaxed) {
                bake_flush(global());
            }
            global().residency_step(pressure_budget(global()).unwrap_or(StepBudget::DEFAULT));
        }
        let t2 = std::time::Instant::now();
        if light {
            source_tick(global());
        }
        let t3 = std::time::Instant::now();
        // WP-M20e: the overlapped reads that have completed since: their
        // writes end here (no backend lock is held at a title entry point).
        if light {
            crate::kernel_writes::reap_done();
        }
        let t4 = std::time::Instant::now();
        if light {
            crate::vk_hostmem::tick();
        }
        if mutate {
            audit_tick();
        }
        let t5 = std::time::Instant::now();
        crate::frame_trace::add(
            crate::frame_trace::G::EntryStepsNs,
            t5.saturating_duration_since(t0).as_nanos() as u64,
        );
        crate::frame_trace::add(
            crate::frame_trace::G::ResidencyNs,
            t2.saturating_duration_since(t1).as_nanos() as u64,
        );
        SUB_NS[0].fetch_add(t1.saturating_duration_since(t0).as_nanos() as u64, Relaxed);
        SUB_NS[1].fetch_add(t2.saturating_duration_since(t1).as_nanos() as u64, Relaxed);
        SUB_NS[2].fetch_add(t3.saturating_duration_since(t2).as_nanos() as u64, Relaxed);
        SUB_NS[3].fetch_add(t4.saturating_duration_since(t3).as_nanos() as u64, Relaxed);
        SUB_NS[4].fetch_add(t5.saturating_duration_since(t4).as_nanos() as u64, Relaxed);
        // One per entry (a split entry runs the light half once).
        if light {
            CALLS.fetch_add(1, Relaxed);
        }
        if let Ok(mut g) = LAST_LOG.try_lock()
            && g.is_none_or(|t| t5.saturating_duration_since(t).as_secs() >= 10)
        {
            *g = Some(t5);
            let calls = CALLS.swap(0, Relaxed);
            let d = SUB_NS[0].swap(0, Relaxed) as f64 / 1e6;
            let r = SUB_NS[1].swap(0, Relaxed) as f64 / 1e6;
            let s = SUB_NS[2].swap(0, Relaxed) as f64 / 1e6;
            let k = SUB_NS[3].swap(0, Relaxed) as f64 / 1e6;
            let o = SUB_NS[4].swap(0, Relaxed) as f64 / 1e6;
            let rs: [f64; 8] =
                std::array::from_fn(|i| RESID_SUB_NS[i].swap(0, Relaxed) as f64 / 1e6);
            let rb: [u64; 6] = std::array::from_fn(|i| RESID_BATCH[i].swap(0, Relaxed));
            let fs: [f64; 4] = std::array::from_fn(|i| FIN_SUB_NS[i].swap(0, Relaxed) as f64 / 1e6);
            let ep: [u64; 4] = std::array::from_fn(|i| EV_PICKS[i].swap(0, Relaxed));
            // vk-wave4: `vk-dead-drain`'s share of the 10 s (its own thread).
            static DD_LAST: Mutex<dead_drain::DrainerCounts> =
                Mutex::new(dead_drain::DrainerCounts {
                    wakes: 0,
                    passes: 0,
                    drained: 0,
                    dropped: 0,
                    busy_ms: 0.0,
                });
            let dd = global().dead_drain_counts();
            let dd_prev = std::mem::replace(&mut *lock(&DD_LAST), dd);
            tracing::info!(
                calls,
                drain_dead_ms = %format_args!("{d:.1}"),
                dead_async = global().drainer.running(),
                dead_drain = %format_args!(
                    "wakes={} passes={} images={} drops={} busy_ms={:.1} depth={}",
                    dd.wakes - dd_prev.wakes,
                    dd.passes - dd_prev.passes,
                    dd.drained - dd_prev.drained,
                    dd.dropped - dd_prev.dropped,
                    dd.busy_ms - dd_prev.busy_ms,
                    global().dead_depth_now()
                ),
                residency_ms = %format_args!("{r:.1}"),
                resid_split = %format_args!(
                    "fin={:.0} rec={:.0} pg={:.0} g={:.0} ps={:.0} ss={:.0} ev={:.0} dr={:.0}",
                    rs[0], rs[1], rs[2], rs[3], rs[4], rs[5], rs[6], rs[7]
                ),
                resid_batch = %format_args!(
                    "on={} items={} swaps={} max={} begin_ms={:.1} fin_batches={} fin_swaps={}",
                    resid_batch_on(),
                    rb[0],
                    rb[1],
                    rb[2],
                    rb[3] as f64 / 1e6,
                    rb[4],
                    rb[5]
                ),
                fin_split = %format_args!(
                    "claim={:.1} repoint={:.1} submitted={:.1} tail={:.1}",
                    fs[0], fs[1], fs[2], fs[3]
                ),
                // vk-repoint-res-cut: phase-2 batches whose `last` the
                // drainer reads; `repoint`/`forget_key` shard locking.
                fin_last_deferred = FIN_DEFERRED.swap(0, Relaxed),
                key_shards = %{
                    let k = crate::vkdesc::take_key_shard_locks();
                    format_args!(
                        "on={} calls={} shards={} per_call={:.2} retries={} none={}",
                        crate::vkdesc::repoint_mask_enabled(),
                        k[0],
                        k[1],
                        k[1] as f64 / k[0].max(1) as f64,
                        k[2],
                        k[3]
                    )
                    .to_string()
                },
                ev_picks = %format_args!(
                    "n={} ms={:.1} max_ms={:.2} named={}",
                    ep[0],
                    ep[1] as f64 / 1e6,
                    ep[2] as f64 / 1e6,
                    ep[3]
                ),
                unheld_drops = UNHELD_DROPS.swap(0, Relaxed),
                // Texture slots that showed an image written a null.
                live_to_null = crate::vkdesc::take_live_to_null(),
                // W40-1: of the title's writes, by what the slot named.
                live_to_null_split = %{
                    let s = crate::vkdesc::take_live_to_null_split();
                    format_args!("same_tex={} reuse_or_first={} non_mip={}", s[0], s[1], s[2])
                        .to_string()
                },
                source_tick_ms = %format_args!("{s:.1}"),
                reap_done_ms = %format_args!("{k:.1}"),
                other_ms = %format_args!("{o:.1}"),
                "vk title_entry split (10 s totals)"
            );
        }
    }
}

/// A draw of the title's decoration bake was recorded since the last title
/// entry ([`note_bake_draw`]).
static BAKE_SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// main 12-03 (Neon's review, run 1231: the character's skin baked black):
/// the recording of a list drew with one of the title's decoration-bake
/// pixel shaders (`draw::BAKE_PIXEL_SHADERS`). The title bakes skin and
/// decorations once while it loads, sampling its sources by index: what is
/// not on the card then is baked as nothing for the run. D3D12 uploads them
/// first (`VICTORY_BAKE_TEXTURES_MS`); here the next title entry (the
/// `ExecuteCommandLists` that submits the bake) runs [`bake_flush`].
pub(crate) fn note_bake_draw() {
    if !BAKE_SEEN.swap(true, Relaxed) {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 8 {
            tracing::info!(
                "vk: a decoration-bake draw was recorded: the textures' grows run before its submit"
            );
        }
    }
}

/// Whether [`bake_flush`] waits for grows only (`VICTORY_VK_BAKE_GROWS_ONLY`,
/// on; `=0`: the old loop, which waited for every swap).
fn bake_grows_only() -> bool {
    crate::toggled!("VICTORY_VK_BAKE_GROWS_ONLY", on)
}

/// Runs the residency step with a wide budget until the presence grows'
/// backlog and the pending grows are gone, or no grow started and none is in
/// flight, or `VICTORY_BAKE_TEXTURES_MS` (1500; 0: never) has passed.
///
/// main 12-09 (run 1749, canal-pan): with the card near its budget no
/// presence grow can start (`grow_room() == 0`), yet the old loop ran until no
/// swap at all was pending. Each wide step finished the shrinks the step
/// before had started and started up to 256 more, so a bake draw held the
/// title thread for 14-106 steps (26-847 ms) with `grows=0`. The bake only
/// needs its sources' grows: shrinks, evictions and moves are left to the
/// ordinary per-entry step. With no room and no grow in flight the wide step
/// is not run at all.
fn bake_flush(t: &Textures) {
    let (_, ms) = crate::draw::early_budgets();
    if ms == 0 {
        return;
    }
    let grows_only = bake_grows_only();
    let start = std::time::Instant::now();
    let wide = StepBudget {
        max_items: 256,
        max_time: Duration::from_millis(50),
        max_grow_bytes: 512 << 20,
    };
    let mut steps = 0u32;
    let mut rep = StepReport::default();
    let before = (t.presence_backlog(), t.pending_swaps(), t.grow_candidates());
    let skipped = grows_only && t.grow_room_now() == 0 && t.pending_grows() == 0;
    if !skipped {
        let mut grows_before = t.pending_grows();
        loop {
            let r = t.residency_step(wide);
            steps += 1;
            rep.grows += r.grows;
            rep.finished += r.finished;
            rep.failed += r.failed;
            let stop = if grows_only {
                // The old rule, counting grows only (shrinks and moves do not
                // keep the bake waiting): stop when no grow started, none
                // finished this step and none is in flight. A step that
                // finished grows goes on (run 1755: the boot bake's second
                // step finished its 256 grows and started none, and stopped
                // with 3,934 left; the next step would have started more).
                let grows = t.pending_grows();
                let grows_finished = (grows_before + r.grows).saturating_sub(grows);
                grows_before = grows;
                (t.presence_backlog() == 0 && grows == 0)
                    || (r.grows == 0 && grows_finished == 0 && grows == 0)
            } else {
                (t.presence_backlog() == 0 && t.pending_swaps() == 0)
                    || (r.grows == 0 && r.finished == 0 && t.pending_swaps() == 0)
            };
            if stop || start.elapsed() >= Duration::from_millis(ms) {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    let ms_taken = start.elapsed().as_millis() as u64;
    BAKE_FLUSH_MAX_MS.fetch_max(ms_taken, Relaxed);
    tracing::info!(
        ms = ms_taken,
        steps,
        skipped,
        grows = rep.grows,
        finished = rep.finished,
        failed = rep.failed,
        before_backlog = before.0,
        before_pending = before.1,
        before_candidates = before.2,
        after_backlog = t.presence_backlog(),
        after_pending = t.pending_swaps(),
        max_ms = BAKE_FLUSH_MAX_MS.load(Relaxed),
        "vk: the bake flush (VICTORY_BAKE_TEXTURES_MS)"
    );
}

/// The step budget for a title entry while the card is over its budget: at
/// most once every [`PRESSURE_STEP_EVERY_MS`], `VICTORY_VK_PRESSURE_STEP_ITEMS`
/// (32; 0: never) items in up to 1 ms, else `None` (the default step).
///
/// main 12-09 (run 1754): the old [`bake_flush`] stalls were also where most
/// of the pressure shrinks ran (1749: 80,936 superseded shrinks, 107k shrinks
/// in all; with the flush skipped: 14,560 and 32k, and the card ended 1 GB
/// further over its budget). The default step (4 items, 0.2 ms) spends its
/// items on phase 2 and the presence grows first, so the shrinks starve. This
/// gives the shrinks the same throughput as a steady trickle (≤ 1 ms every
/// 4 ms of entries, never a multi-ms stall).
fn pressure_budget(t: &Textures) -> Option<StepBudget> {
    static ITEMS: OnceLock<usize> = OnceLock::new();
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    let items = *ITEMS.get_or_init(|| {
        std::env::var("VICTORY_VK_PRESSURE_STEP_ITEMS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(32)
    });
    if items == 0 {
        return None;
    }
    // Milliseconds since the first call, +1 so 0 means "never".
    let now = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
        + 1;
    let last = LAST_MS.load(Relaxed);
    if last != 0 && now.saturating_sub(last) < PRESSURE_STEP_EVERY_MS {
        return None;
    }
    let card = t.card.get().filter(|c| c.pressure() > 0)?;
    if LAST_MS
        .compare_exchange(last, now, Relaxed, Relaxed)
        .is_err()
    {
        return None;
    }
    // VRAM reclaim #5: over the budget, a bigger step.
    let burst = burst_now(fill_pm(&card.reading().budget));
    Some(pressure_step_budget(items, burst))
}

/// [`pressure_budget`]'s budget: `items` in 1 ms, or #5's burst budget
/// (at least [`BURST_STEP_ITEMS`] in [`BURST_STEP_MS`]).
fn pressure_step_budget(items: usize, burst: bool) -> StepBudget {
    let (max_items, ms) = if burst {
        (items.max(BURST_STEP_ITEMS), BURST_STEP_MS)
    } else {
        (items, 1)
    };
    StepBudget {
        max_items,
        max_time: Duration::from_millis(ms),
        max_grow_bytes: StepBudget::DEFAULT.max_grow_bytes,
    }
}

/// Frame pacing (12-10, run 1879): the swaps one residency step may begin
/// in its pressure and superseded phases (always capped since the Stage 0
/// cleanup, runs 2072..2089; `VICTORY_VK_RES_BEGIN_MAX`, default 6). The swaps a step queues
/// are begun together at its end (`flush_swaps`, on the title's submission
/// path) and the step's time limit is read only before each item, so a
/// pressure step (32 items every 4 ms) that took 32 superseded shrinks spent
/// 13-35 ms beginning them: the long frames' `resid` spikes. Superseded
/// shrinks came in bursts of thousands (the audit's pick), ~97% of all
/// shrinks at house-still; they are not urgent, and title entries run many
/// steps a frame.
fn begin_cap() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("VICTORY_VK_RES_BEGIN_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(6)
    })
}

/// Pressure steps that [`calm`] paused (all time).
pub(crate) static CALM_SKIPS: AtomicU64 = AtomicU64::new(0);

/// Whether the pressure shrinks may run now ([`calm`]); logs a pause as it
/// begins.
fn calm_allows(card: &dyn TexCard) -> bool {
    if !crate::toggled!("VICTORY_VK_RES_CALM") {
        return true;
    }
    // Both card calls before the calm's lock (no lock of ours over a card call).
    let b = card.reading().budget;
    let now = card.now_ms();
    let v = lock(&calm::CALM).may_shrink(now, b.device_usage, b.device_budget);
    match v {
        calm::Verdict::Shrink => true,
        calm::Verdict::Paused => false,
        calm::Verdict::PauseNow {
            freed,
            fell,
            shrinks,
        } => {
            tracing::info!(
                shrinks,
                freed_mb = freed >> 20,
                usage_fell_mb = fell >> 20,
                usage_mb = b.device_usage >> 20,
                budget_mb = b.device_budget >> 20,
                pause_ms = calm::PAUSE_MS,
                skips = CALM_SKIPS.load(Relaxed),
                "vk texture residency calm: pressure shrinks paused (they freed nothing the budget sees)"
            );
            false
        }
    }
}

/// How often a title entry may run the wider pressure step ([`pressure_budget`]).
const PRESSURE_STEP_EVERY_MS: u64 = 4;

/// The longest [`bake_flush`] so far, ms (its log line carries it).
static BAKE_FLUSH_MAX_MS: AtomicU64 = AtomicU64::new(0);

/// Once a period (`VICTORY_VK_HOSTMEM_SECS`, default 15 s: the same knob as
/// the host-memory line, so a short run still shows it), from
/// [`title_entry`]: the texture-source guards' counters (WP-M20b), totals so
/// far. Nothing until a source has been guarded or refused.
fn source_tick(t: &Textures) {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs();
    let last = LAST.load(Relaxed);
    if !crate::vk_hostmem::due(now, last, crate::vk_hostmem::period_secs())
        || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err()
    {
        return;
    }
    log_sources(t, "periodic", false);
}

/// The same line now, whatever the counters say, with the reason (a device
/// loss, the exit): `vk_hostmem::log_now` calls it.
pub(crate) fn log_sources_now(reason: &str) {
    log_sources(global(), reason, true);
    log_audit(global(), reason);
    sparse_dup::log(reason);
}

/// WP-M23: the card-budget audit line (`audit.rs`), now.
fn log_audit(t: &Textures, reason: &str) {
    let started = std::time::Instant::now();
    let (report, pending_textures, pending_subs) = t.audit();
    let audit_ms = started.elapsed().as_millis() as u64;
    crate::frame_trace::add_since(crate::frame_trace::G::TexAuditNs, started);
    crate::frame_trace::add(crate::frame_trace::G::TexAudits, 1);
    let c = t.counters();
    let life = audit::Life {
        created: c.created,
        released: c.src_unguarded,
        retired: c.retired,
    };
    // The card's own books, if no lock is busy (a loss may hold one): the
    // image arena's blocks and the sparse pool's.
    let mut card = audit::Arenas::default();
    if let Some(b) = crate::backend::vk() {
        if let Ok(images) = b.images.try_lock() {
            let (driver, used) = images.counters();
            card.image_driver = Some(driver);
            card.image_used = Some(used);
        }
        if let Ok(pool) = b.sparse.try_lock() {
            let (blocks, free) = pool.bytes();
            card.pool_blocks = Some(blocks);
            card.pool_free = Some(free);
        }
    }
    let p: [u64; 7] = std::array::from_fn(|i| AUDIT_PHASE_US[i].load(Relaxed));
    tracing::info!(
        reason,
        parts_us = %format_args!(
            "snap={} items={} analyse={} read_old={} marks={} retire={} drop={}",
            p[0], p[1], p[2], p[3], p[4], p[5], p[6]
        ),
        "{}{}",
        audit::format_line(
            &report,
            pending_textures,
            pending_subs,
            life,
            card,
            audit_ms
        ),
        if t.audit_full.load(Relaxed) {
            ""
        } else {
            " (lean: no overlap clusters or unmapped levels; VICTORY_VK_TEX_BUDGET_VERBOSE=1 for them)"
        }
    );
    if retire::on() {
        t.log_retire(reason);
    }
    // Main 12-03: the residency step's own books (nothing logged them).
    tracing::info!(
        reason,
        budget_mb = c.budget_bytes >> 20,
        usage_mb = c.usage_bytes >> 20,
        pressure_mb = c.pressure_bytes >> 20,
        steps_under_pressure = c.steps_under_pressure,
        pressure_zero_steps = c.pressure_zero_steps,
        swaps_grown = c.swaps_grown,
        swaps_shrunk = c.swaps_shrunk,
        swaps_moved = c.swaps_moved,
        swaps_finished = c.swaps_finished,
        swaps_failed = c.swaps_failed,
        swap_waits_prelude = c.swap_waits_prelude,
        swap_refused_usage = c.swap_refused_usage,
        grows_deferred_headroom = c.grows_deferred_headroom,
        presence_grows_queued = c.presence_grows_queued,
        presence_shrinks_started = c.presence_shrinks_started,
        presence_backlog_max = c.presence_backlog_max,
        super_shrinks = c.super_shrinks,
        super_named = c.super_named,
        skips = %res_skip::books(),
        evict_prefer_picks = EVICT_PREFERRED[0].load(Relaxed),
        evict_prefer_first = EVICT_PREFERRED[1].load(Relaxed),
        evict_bursts = EVICT_BURSTS.load(Relaxed),
        "vk texture residency books"
    );
    // vk-fix-slot-audit: re-points whose views were made first and gated.
    let tc = crate::vkdesc::tex_counts();
    tracing::info!(
        reason,
        on = swap_views_first_on(),
        views_made_first = crate::vkdesc::PREPARED_VIEWS.load(Relaxed),
        swaps_gated = SWAP_VIEWS_GATED.load(Relaxed),
        adopts_queued = ADOPTS_QUEUED.load(Relaxed),
        adopts_gated = ADOPTS_GATED.load(Relaxed),
        adopts_repointed = ADOPTS_REPOINTED.load(Relaxed),
        adopts_waiting = lock(&t.adopt_wait).len(),
        private_waiting = lock(&t.private_wait).len(),
        retire_gated = t.retire_gated(),
        mips_jobs_gated = mips::MIPS_VIEWS_GATED.load(Relaxed),
        mips_views_made = mips::MIPS_VIEWS_MADE.load(Relaxed),
        mips_gate_waits = mips::MIPS_GATE_WAITS.load(Relaxed),
        mips_late_views = mips::MIPS_LATE_VIEWS.load(Relaxed),
        mips_gate_timeouts = mips::MIPS_GATE_TIMEOUTS.load(Relaxed),
        title_fresh_live = crate::vkdesc::SYNC_FRESH_LIVE.load(Relaxed),
        title_fresh_deferred = crate::vkdesc::SYNC_FRESH_DEFERRED.load(Relaxed),
        repoints = tc.repoints,
        repointed_slots = tc.repointed_slots,
        "vk re-points, views first (VICTORY_VK_SWAP_VIEWS_FIRST)"
    );
    crate::vkdesc::w20a_log(reason);
}

/// The Arcs [`Textures::live_snapshot`] clones under one read lock of a
/// fast-mirror shard (~10-30 µs of hold).
const LIVE_CHUNK: usize = 256;

/// The last audit pass's parts, µs: `[snapshot, items, analyse, read_old,
/// marks, retire, drop]` (the audit line's `parts`).
static AUDIT_PHASE_US: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// vk-audit-spike-killer: the audit thread's priority. It runs below normal
/// (`THREAD_PRIORITY_BELOW_NORMAL`, so its ~60-90 ms of CPU every period
/// yields to the title's and our own threads), and at the locks' ceiling
/// (`victory_mem::ceiling`; off, normal, as before) while it takes locks the
/// title's threads also take ([`Normal::raise`]): a holder that is preempted
/// would keep them waiting (no SRW lock passes its waiters' priority on).
pub(crate) mod audit_prio {
    /// Puts the calling thread below normal (the audit thread, at start).
    pub(crate) fn lower_this_thread() {
        #[cfg(windows)]
        set(windows_sys::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL);
    }

    #[cfg(windows)]
    fn set(p: windows_sys::Win32::System::Threading::THREAD_PRIORITY) {
        // SAFETY: the pseudo-handle of the calling thread; no memory is passed.
        unsafe {
            windows_sys::Win32::System::Threading::SetThreadPriority(
                windows_sys::Win32::System::Threading::GetCurrentThread(),
                p,
            );
        }
    }

    /// The ceiling (or normal priority) until dropped, on the audit thread
    /// only (any other thread: nothing).
    pub(crate) struct Normal(
        bool,
        #[allow(dead_code)] Option<victory_mem::ceiling::Ceiling>,
    );

    impl Normal {
        pub(crate) fn raise() -> Normal {
            let on = super::on_audit_thread();
            if on && victory_mem::ceiling::on() {
                return Normal(false, Some(victory_mem::ceiling::raise()));
            }
            #[cfg(windows)]
            if on {
                set(windows_sys::Win32::System::Threading::THREAD_PRIORITY_NORMAL);
            }
            Normal(on, None)
        }
    }

    impl Drop for Normal {
        fn drop(&mut self) {
            #[cfg(windows)]
            if self.0 {
                set(windows_sys::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL);
            }
        }
    }
}

thread_local! {
    static AUDIT_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the calling thread is the audit's own ([`audit_tick`]).
fn on_audit_thread() -> bool {
    AUDIT_THREAD.with(|c| c.get())
}

/// WP-M23: the audit line once a period (the host-memory knob), on the
/// audit's own thread, one at a time: the pass reads every live texture
/// (48k in run 1139, 63k in 1773), which the title thread must not wait for.
///
/// vk-audit-spike-killer: one persistent thread (`vk-tex-audit`, made at the
/// first tick, below normal priority: [`audit_prio`]) that a tick wakes,
/// in place of a new OS thread every period.
///
/// vk-vram-fast-retire-and-reback: a pass every [`audit_period_ms`] (2 s;
/// was 5 s), its budget line about every 5 s (`VICTORY_VK_AUDIT_SECS`), and
/// between passes the retire's limbo check every [`limbo_tick`] (the
/// superseded textures' images go back seconds sooner: `vk_tex/retire.rs`).
fn audit_tick() {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(0);
    static LAST_LOG: AtomicU64 = AtomicU64::new(0);
    static BUSY: AtomicBool = AtomicBool::new(false);
    static WORKER: OnceLock<Option<std::sync::mpsc::SyncSender<bool>>> = OnceLock::new();
    let now = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64;
    let period = audit_period_ms();
    let last = LAST.load(Relaxed);
    if !crate::vk_hostmem::due(now, last, period)
        || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err()
        || BUSY.swap(true, Relaxed)
    {
        return;
    }
    // The line once a log period: the first pass at least that long after
    // the last logged one, less half a pass period (so a 5 s line over 2 s
    // passes comes every 4 s, not 6).
    let log_every = audit_log_ms().saturating_sub(period / 2).max(period);
    let last_log = LAST_LOG.load(Relaxed);
    let log = crate::vk_hostmem::due(now, last_log, log_every);
    let worker = WORKER.get_or_init(|| {
        // One tick waiting at most: a tick while a pass runs is dropped
        // (BUSY), as before.
        let (tx, rx) = std::sync::mpsc::sync_channel::<bool>(1);
        let t = global().clone();
        std::thread::Builder::new()
            .name("vk-tex-audit".into())
            .spawn(move || {
                AUDIT_THREAD.with(|c| c.set(true));
                audit_prio::lower_this_thread();
                let tick = limbo_tick();
                loop {
                    match rx.recv_timeout(tick) {
                        Ok(log) => {
                            if log {
                                log_audit(&t, "periodic");
                                sparse_dup::log("periodic");
                            } else {
                                quiet_audit(&t);
                            }
                            BUSY.store(false, Relaxed);
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => t.retire_tick(),
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
            })
            .ok()
            .map(|_| tx)
    });
    match worker {
        Some(tx) if tx.try_send(log).is_ok() => {
            if log {
                LAST_LOG.store(now, Relaxed);
            }
        }
        _ => BUSY.store(false, Relaxed),
    }
}

/// The audit pass's period: `VICTORY_VK_AUDIT_MS`, else
/// `VICTORY_VK_AUDIT_SECS` (the old knob, whole seconds), else 2000 ms (was
/// 5 s; a pass is ~50-80 ms on the below-normal audit thread).
fn audit_period_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        let num = |k: &str| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
        };
        num("VICTORY_VK_AUDIT_MS")
            .or_else(|| num("VICTORY_VK_AUDIT_SECS").map(|s| s.saturating_mul(1000)))
            .unwrap_or(2000)
            .max(100)
    })
}

/// How often the audit line is logged: `VICTORY_VK_AUDIT_SECS` (default 5 s).
fn audit_log_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_VK_AUDIT_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(5)
            .saturating_mul(1000)
    })
}

/// The audit thread's wait between passes, at whose end it runs the retire's
/// limbo check: half the limbo time, 50..250 ms (an hour while the retire or
/// its limbo check is off).
fn limbo_tick() -> std::time::Duration {
    let ms = retire::limbo_ms();
    if !retire::on() || ms == 0 {
        return std::time::Duration::from_secs(3600);
    }
    std::time::Duration::from_millis((ms / 2).clamp(50, 250))
}

/// An audit pass without its line (the passes between two logged ones).
fn quiet_audit(t: &Textures) {
    let started = std::time::Instant::now();
    let _ = t.audit();
    crate::frame_trace::add_since(crate::frame_trace::G::TexAuditNs, started);
    crate::frame_trace::add(crate::frame_trace::G::TexAudits, 1);
}

impl Textures {
    /// The audit thread between passes: which class C textures a heap slot
    /// names (`class_c_refresh`), and the retire's limbo check.
    fn retire_tick(&self) {
        let Some(card) = self.card.get() else {
            return;
        };
        self.class_c_refresh_ask(&**card);
        if !retire::on() {
            return;
        }
        let _normal = audit_prio::Normal::raise();
        self.retire_limbo_tick(&**card);
    }
}

/// The texture-source totals line; `force` prints it even before any source
/// was guarded or refused.
fn log_sources(t: &Textures, reason: &str, force: bool) {
    let c = t.counters();
    let (card_owned, unmapped) = victory_vk::tex::not_done_counts();
    let (homeless_up, homeless_back) = victory_vk::tex::homeless_counts();
    if !force
        && c.src.registered == 0
        && c.src.refused == 0
        && c.initial_marks == 0
        && c.hook_not_done == 0
    {
        return;
    }
    tracing::info!(
        reason,
        initial_marks = c.initial_marks,
        initial_mark_bytes = c.initial_mark_bytes,
        guarded_now = c.src.live,
        registered = c.src.registered,
        refused_not_class_b = c.src.refused,
        units = c.src.units,
        unmapped_units = c.src.unmapped_units,
        pages_guarded = c.src.pages_guarded,
        faults = c.src.faults,
        collateral_faults = c.src.collateral_faults,
        marked_by_faults = c.src.marked,
        units_opened = c.src.units_opened,
        rearms = c.src_rearms,
        engine_rearm_calls = c.src.rearm_calls,
        units_rearmed = c.src.rearmed_units,
        remaps = c.src.remaps,
        remap_deferred = c.src.remap_deferred,
        remap_deferred_units = c.src.remap_deferred_units,
        lazy_kept = c.src.lazy_kept,
        lazy_empty = c.src.lazy_empty,
        lazy_faults = c.src.lazy_faults,
        released = c.src_unguarded,
        marks = c.marks,
        marks_superseded = c.marks_superseded,
        done_subs = c.done_subs,
        done_subs_superseded = c.done_subs_superseded,
        done_src_bytes = c.done_src_bytes,
        done_src_bytes_superseded = c.done_src_bytes_superseded,
        went_stale = c.went_stale,
        named_stale = c.named_stale,
        stale_bytes_skipped = c.stale_bytes_skipped,
        stale_now = c.stale_now,
        stale_on = stale_on(),
        hook_not_done = c.hook_not_done,
        walk_stopped = c.walk_stopped,
        walk_skipped = c.walk_skipped,
        dropped_unmapped = c.dropped_unmapped,
        record_upload_card_owned = card_owned,
        record_upload_unmapped = unmapped,
        homeless_uploads = homeless_up,
        homeless_readbacks = homeless_back,
        guards_on = source_guards_on(),
        initial_marks_on = initial_marks_on(),
        "vk texture sources (class B write guards, totals)"
    );
}

/// `VICTORY_VK_TEX_GUARDS=0`: class B texture sources are not write-guarded
/// (WP-M20b). **On by default** again since run 1140: the logo stall of runs
/// 1127-1131 (a ReadFile into a guarded page failed and the title retried it
/// forever) is fixed by WP-M20e (kernel writes announced to the engine), and
/// 1140 streamed 41k guarded textures with less host pressure than 1139 with
/// them off.
pub(crate) fn source_guards_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_TEX_GUARDS").map_or(true, |v| v != "0"))
}

/// `VICTORY_VK_INITIAL_MARK=0`: a new texture's source is not marked for its
/// first upload (WP-M20b's initial mark off; the other A/B switch). On by
/// default.
pub(crate) fn initial_marks_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_INITIAL_MARK").map_or(true, |v| v != "0"))
}

/// WP-M28 (always on since the Stage 0 cleanup, runs 2072..2089): a superseded
/// texture no heap slot names goes stale when the release hook finds it dirty
/// (its source is not guarded again, its dirty subresources are dropped), and
/// uploads in full when a slot names it again ([`on_named`]). Each table copies
/// the answer when it is made (`Textures::stale_on`), so a test can set its own.
pub(crate) fn stale_on() -> bool {
    true
}

/// WP-M28: heap slot writes (vkdesc, after its reverse-map lock is let go)
/// tell the table that a slot now names texture `texture_id` of `key` for the
/// first time (a first slot, another texture of the key, a copy's new entry).
/// A stale texture is made live again. Off: returns at once.
pub(crate) fn on_named(key: TexKey, texture_id: u64) {
    let t = global();
    if super_shrink_on()
        && let Some(v) = u32::try_from(texture_id)
            .ok()
            .and_then(|i| t.by_id(TextureId(i)))
        && v.key == key
        && v.held_small.swap(false, Relaxed)
    {
        // Named again: it may grow back (presence decides, next step).
        t.counts.super_named.fetch_add(1, Relaxed);
        lock(&t.resid).recompute.insert(v.texture_id());
    }
    if !t.stale_on.load(Relaxed) {
        return;
    }
    t.on_named_with(key, texture_id);
}

/// `VICTORY_VK_TEX_BUDGET_VERBOSE=1` (read once): the periodic texture-budget
/// audit runs in full (overlap clusters, levels over unmapped pages). Off by
/// default since run 1624, where the full pass took ~0.7-1.1 s of a worker
/// every 5 s over ~227k textures; the lean pass keeps every figure a decision
/// reads (superseded flags, slots and last use of the superseded).
pub(crate) fn budget_verbose() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_TEX_BUDGET_VERBOSE").is_ok_and(|v| v == "1"))
}

/// Superseded, sampled-only textures no heap slot names are shrunk to their
/// coarsest level (main 12-03; always on since the Stage 0 cleanup, runs
/// 2072..2089).
pub(crate) fn super_shrink_on() -> bool {
    true
}

/// Frames since a superseded texture was last named before it is shrunk
/// (`VICTORY_VK_TEX_SHRINK_FRAMES`, default 60).
fn super_shrink_frames() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_TEX_SHRINK_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(15)
    })
}

/// `VICTORY_VK_RESIDENCY=1`: the residency step runs from [`title_entry`], a
/// texture is made at the levels the title has mapped, the step follows the
/// title's maps and unmaps, and the device-local budget drives the pressure
/// shrink (WP-M17). Always on (Stage 0 cleanup, runs 2072..2089).
pub(crate) fn residency_on() -> bool {
    true
}

/// Lock-free filter of the texture ids whose image does not hold every level
/// (made or swapped with `first_level > 0`; cleared by a swap back to level
/// 0). Lets `note_use_id` (throttled to once per 8-frame epoch) skip
/// `self.by_id` (the `table` lock) for full-res textures while queueing
/// actively-drawn shrunk textures (e.g. player clothing, nearby trees) into
/// `resid.grow` so they can promote back to mip 0. One bit per id, dense
/// (vk-note-use-lockfree: the old 64K-bit table aliased ids 64Ki apart, and
/// with ~230k ids in a run most of its bits were set). Ids past the dense
/// table always read "maybe" (the old filter's safe side).
static SHRUNK_BITS: victory_mem::dense::DenseAtomic<AtomicU64> =
    victory_mem::dense::DenseAtomic::new();

#[inline]
pub(super) fn mark_shrunk(id: TextureId) {
    if let Some(w) = SHRUNK_BITS.entry(u64::from(id.0 >> 6)) {
        w.fetch_or(1u64 << (id.0 & 63), Relaxed);
    }
}

#[inline]
pub(super) fn clear_shrunk(id: TextureId) {
    if let Some(w) = SHRUNK_BITS.get(u64::from(id.0 >> 6)) {
        let bit = 1u64 << (id.0 & 63);
        if w.load(Relaxed) & bit != 0 {
            w.fetch_and(!bit, Relaxed);
        }
    }
}

#[inline]
pub(super) fn is_maybe_shrunk(id: TextureId) -> bool {
    let wi = u64::from(id.0 >> 6);
    if wi >= victory_mem::dense::CAP {
        return true;
    }
    SHRUNK_BITS
        .get(wi)
        .is_some_and(|w| w.load(Relaxed) & (1u64 << (id.0 & 63)) != 0)
}

/// `crate::trace`: the title memory the sources of textures `ids` span
/// (one range each, from its first subresource to its last).
pub(crate) fn trace_sources(ids: &[u32]) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    for &id in ids {
        let Some(t) = global().by_id(TextureId(id)) else {
            continue;
        };
        let cur = t.texture();
        if let Some(src) = cur.desc.source.as_ref() {
            let lo = src.subresources.iter().map(|s| s.0).min().unwrap_or(0);
            let hi = src
                .subresources
                .iter()
                .map(|s| s.0 + s.1)
                .max()
                .unwrap_or(0);
            if hi > lo {
                out.push((src.address + lo, hi - lo));
            }
        }
    }
    out
}

/// Frames per use-stamp epoch, as a shift: [`note_use`] stamps a texture at
/// most once per `1 << USE_EPOCH_SHIFT` frames (Wave 6A's 8). The eviction's
/// horizon is 60-600 frames and the grow window [`GROW_WINDOW`] is 8, so a
/// stamp up to 7 frames old changes neither.
pub(crate) const USE_EPOCH_SHIFT: u32 = 3;

/// `VICTORY_VK_NOTE_USE_LOCKFREE=0`: [`note_use`] goes back to the per-thread
/// 2048-slot cache in front of `note_use_id` (the escape hatch).
fn note_use_lockfree() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_NOTE_USE_LOCKFREE").as_deref() != Ok("0"))
}

/// A use of texture `id` in `frame`, for the pressure eviction's order (the
/// policy's last-use stamp) and the grow set: vkdesc's slot sync calls it
/// for each texture view in a slot (changed or not), and a list's
/// `Held::new` for each texture it holds. **Lock-free**: one relaxed load of
/// the texture's own word in the policy's dense stamp table when it was
/// already stamped this epoch (the ~30k+ unchanged slots a frame), a store
/// once an epoch. Safe on any title thread. Nothing under D3D12, with
/// residency off, or before the backend exists.
#[inline]
pub fn note_use(id: TextureId, frame: u32) {
    // `VICTORY_TRACE_OUT`: a texture the frame uses (its source's pages).
    crate::trace::content::note_texture(id.0);
    if !residency_on() {
        return;
    }
    // vk-note-use-lockfree (uProf 1737: this was #6 of the process, IPC
    // 0.38, 35 misaligned loads PTI): the per-thread 2048-slot cache below
    // (32 KiB, all of L1D) thrashed against ~53k live textures and fell
    // through to `note_use_id` most of the time. The policy's dense,
    // id-indexed stamp table is now the dedupe itself.
    if note_use_lockfree() {
        // The backend's policy, cached at `attach` (the same object as
        // `card.policy()`, without the two `Arc`s and the dyn call).
        if let Some(p) = POLICY.get()
            && p.note_use_epoch(id, frame, USE_EPOCH_SHIFT)
        {
            global().note_use_shrunk(id);
        }
        return;
    }
    note_use_cached(id, frame);
}

/// The attached backend's residency policy ([`attach`]), for [`note_use`].
static POLICY: OnceLock<&'static victory_mem::resid::ResidencyPolicy> = OnceLock::new();

/// The escape hatch's path (`VICTORY_VK_NOTE_USE_LOCKFREE=0`): Wave 6A's
/// per-thread 2048-slot direct-mapped cache of `(id, epoch)` in front of
/// `note_use_id`.
#[cold]
fn note_use_cached(id: TextureId, frame: u32) {
    let epoch = frame >> USE_EPOCH_SHIFT;
    thread_local! {
        static CACHE: std::cell::RefCell<Box<[(u64, u32)]>> =
            std::cell::RefCell::new(vec![(0u64, u32::MAX); 2048].into_boxed_slice());
    }
    let key = u64::from(id.0);
    let already = CACHE
        .try_with(|c| {
            let mut tbl = c.borrow_mut();
            let slot = (key as usize) & 2047;
            if tbl[slot] == (key, epoch) {
                true
            } else {
                tbl[slot] = (key, epoch);
                false
            }
        })
        .unwrap_or(false);
    if !already {
        global().note_use_id(id, frame);
    }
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

/// The counters of the global instance (the house report).
pub fn counters() -> Counters {
    global().counters()
}

#[cfg(test)]
mod tests;
