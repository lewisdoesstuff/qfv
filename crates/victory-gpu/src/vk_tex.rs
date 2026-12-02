//! Textures of the Vulkan backend (`VICTORY_BACKEND=vk`): the frontend half
//! of package P2b (vk-mem). Spec: victory-notes/vk/p2-design-2026-12-02.md
//! (D2, D3, D4, "vk-lead's answers"), p2-memory-research-2026-12-02.md §2-4,
//! frontend-surface-2026-12-02.md §3.7 (R01-R09) and §5 P2. The tests are in
//! `vk_tex/tests.rs`.
//!
//! **Phase 1: tests and skeleton.** Every body that has logic is
//! `todo!("P2b")`; the tests (all `#[ignore = "P2b: …"]`) pin the spec. The
//! body comes in phase 2, after vk-mem's review.
//!
//! # What it is
//!
//! - [`texture_desc`] turns the title's resource description into victory-vk's
//!   `tex::TextureDesc` (D3: the layout half is `victory_decode::texture::
//!   source_layout`, P2a; this adds `usage` and decides `source`, counting
//!   each no-source reason, [`NoSource`]).
//! - [`VkTexture`] is one vk texture: a never-reused id, the `tex::Texture`,
//!   and the epoch of its last use (set at Release). It lives in an `Arc`.
//!   Its `Drop` never retires: it pushes `(texture, last)` onto the
//!   [`DeadQueue`], and [`Textures::drain_dead`] retires, on a title thread
//!   with no backend lock held (D4).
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
//!   nothing held** (no table, no `q`).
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
//! # Call sites (phase 2; markers `// P2b:` today)
//!
//! `resource.rs`: `create_heap` and `allocate_upload` in `list.rs` count
//! ([`note_heap`], [`note_allocate_upload`], D2); `hand_out_resource` and
//! `texture_at_asked` call [`Textures::get_or_create`] at first use
//! (R01/R03/R04); `Drop for Resource` calls [`Textures::release`].
//! `drain_dead` at `ExecuteCommandLists` and the `Create*` entry points.

use std::collections::HashMap;
use std::mem::ManuallyDrop;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use ash::vk;
use victory_decode::texture::Desc;
use victory_mem::{GpuEpoch, Range, TextureId};
use victory_vk::mem::staging::Ticket;
use victory_vk::tex;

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
/// - `dxgi` is the console's format number; extent, layers and samples are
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
    let _ = (desc, address);
    todo!("P2b")
}

/// `ImageUsageFlags` for the title's resource flags: sampled unless bit 3
/// (deny shader resource); bit 0 colour attachment (render target); bit 1
/// depth-stencil attachment; bit 2 storage (unordered access). The copy
/// bits are `tex::create`'s.
pub(crate) fn usage_of(flags: u32) -> vk::ImageUsageFlags {
    let _ = flags;
    todo!("P2b")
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
}

/// The R04 key. Words 1 and 13 of the description are the filler of its
/// layout (what the title's stack held): zeroed, as `texture_at_asked` does,
/// unless `keep_filler` (`VICTORY_PLACED_FILLER=1`).
pub(crate) fn placed_key(address: u64, desc: &[u32; 14], keep_filler: bool) -> TexKey {
    let _ = (address, desc, keep_filler);
    todo!("P2b")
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
    /// `tex::create` (prelude transition and engine watch included).
    fn create(&self, id: TextureId, desc: &tex::TextureDesc) -> Result<tex::Texture, String>;
    /// `tex::retire`: views and heap slots first, the image and its place
    /// after `last`.
    fn retire(&self, t: tex::Texture, last: GpuEpoch);
    /// `tex::record_upload` into the hook's command buffer. Returns the
    /// subresources not done (card-owned or unmapped pages, ring full).
    fn record_upload(
        &self,
        rec: &Rec<'_>,
        t: &tex::Texture,
        subresources: &[u32],
        tickets: &mut Vec<Ticket>,
    ) -> Result<Vec<u32>, String>;
    /// `submit.handle().submitted()`: takes the submitter's lock.
    fn submitted(&self) -> GpuEpoch;
}

/// The real card, over the process's backend.
pub(crate) struct BackendTexCard {
    backend: &'static victory_vk::backend::Backend,
}

impl BackendTexCard {
    pub(crate) fn new(backend: &'static victory_vk::backend::Backend) -> BackendTexCard {
        BackendTexCard { backend }
    }
}

impl TexCard for BackendTexCard {
    fn create(&self, id: TextureId, desc: &tex::TextureDesc) -> Result<tex::Texture, String> {
        let b = self.backend;
        tex::create(
            &b.dev, &b.images, &b.prelude, &b.engine, &b.policy, id, desc,
        )
        .map_err(|e| e.to_string())
    }
    fn retire(&self, t: tex::Texture, last: GpuEpoch) {
        let b = self.backend;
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
    fn record_upload(
        &self,
        rec: &Rec<'_>,
        t: &tex::Texture,
        subresources: &[u32],
        tickets: &mut Vec<Ticket>,
    ) -> Result<Vec<u32>, String> {
        let b = self.backend;
        let Some(d) = rec.device else {
            return Err("record_upload without a device".into());
        };
        tex::record_upload(d, rec.cb, &b.staging, &b.engine, t, subresources, tickets)
            .map_err(|e| e.to_string())
    }
    fn submitted(&self) -> GpuEpoch {
        self.backend.submit.handle().submitted()
    }
}

// ---- the texture and its dead queue ---------------------------------------------

/// A texture whose last Arc dropped, waiting for `tex::retire`.
struct Dead {
    tex: tex::Texture,
    /// The epoch stored at Release; `None` if it never was released (the
    /// drain then reads `submitted()`).
    last: Option<GpuEpoch>,
}

/// Textures to retire. `q` is a leaf lock (see the module doc).
#[derive(Default)]
pub(crate) struct DeadQueue {
    q: Mutex<Vec<Dead>>,
    /// `q`'s length, readable without the lock (the counter).
    depth: AtomicU64,
    /// `VkTexture`s alive (created, not yet pushed here).
    live: AtomicU64,
}

/// One vk texture. Shared by `Arc`: the table's (the frontend's), and one
/// per list that names it (P5).
pub(crate) struct VkTexture {
    /// From a never-reused counter.
    id: u64,
    /// Moved out in `drop`.
    tex: ManuallyDrop<tex::Texture>,
    /// Set once, at Release ([`Textures::release`]).
    last: OnceLock<GpuEpoch>,
    dead: Arc<DeadQueue>,
}

impl VkTexture {
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The engine's id of it (the counter's value; it fits `u32`, or the
    /// create is refused: [`CreateError::IdsExhausted`]).
    pub(crate) fn texture_id(&self) -> TextureId {
        TextureId(u32::try_from(self.id).expect("ids are checked at creation"))
    }

    pub(crate) fn texture(&self) -> &tex::Texture {
        &self.tex
    }

    /// The epoch stored at Release, if released.
    pub(crate) fn last(&self) -> Option<GpuEpoch> {
        self.last.get().copied()
    }
}

impl Drop for VkTexture {
    /// Pushes `(texture, last)` on the dead queue and does nothing else: no
    /// other lock, no `tex::retire`. May run under the submitter's lock.
    fn drop(&mut self) {
        todo!("P2b")
    }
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
}

/// One entry of the key table: the texture, or its creation under way (the
/// first thread creates outside the table lock; the others wait on the cell).
enum Slot {
    Creating(Arc<OnceLock<Result<Arc<VkTexture>, CreateError>>>),
    Ready(Arc<VkTexture>),
}

#[derive(Default)]
struct Table {
    /// The frontend's lookups: one strong Arc per key.
    slots: HashMap<TexKey, Slot>,
    /// The release hook's lookup. Weak: a texture whose last Arc dropped is
    /// simply not found.
    by_id: HashMap<TextureId, Weak<VkTexture>>,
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
    /// `record_upload` errors.
    pub hook_errors: u64,
    /// D2: `create_heap` calls and bytes; `allocate_upload` calls and bytes.
    pub heap_calls: u64,
    pub heap_bytes: u64,
    pub upload_calls: u64,
    pub upload_bytes: u64,
}

#[derive(Default)]
struct Counts {
    created: AtomicU64,
    retired: AtomicU64,
    retired_unreleased: AtomicU64,
    no_source: [AtomicU64; 5],
    create_failed: AtomicU64,
    hook_skips: AtomicU64,
    hook_uploads: AtomicU64,
    hook_not_done: AtomicU64,
    hook_errors: AtomicU64,
    heap_calls: AtomicU64,
    heap_bytes: AtomicU64,
    upload_calls: AtomicU64,
    upload_bytes: AtomicU64,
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
    /// See the module doc: map operations only.
    table: Mutex<Table>,
    counts: Counts,
}

impl Textures {
    pub(crate) fn new() -> Textures {
        Textures::default()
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
        let _ = (key, desc, address);
        todo!("P2b")
    }

    /// The texture a key has, if made and not released.
    pub(crate) fn lookup(&self, key: &TexKey) -> Option<Arc<VkTexture>> {
        let _ = key;
        todo!("P2b")
    }

    /// The release hook's lookup: the live texture with this engine id.
    pub(crate) fn by_id(&self, id: TextureId) -> Option<Arc<VkTexture>> {
        let _ = id;
        todo!("P2b")
    }

    /// Retires every dead texture: `card.retire(texture, last)` with the
    /// `last` stored at Release, or `card.submitted()` read now for one
    /// never released. Swaps the queue out under its leaf lock and calls the
    /// card with nothing held. Returns how many. Title-thread entry points
    /// (Release, `ExecuteCommandLists`, `Create*`) call it; never from a
    /// `Retire` closure, the watcher or the hook.
    pub(crate) fn drain_dead(&self) -> usize {
        todo!("P2b")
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
        let _ = (key, remove_lookups, forget_descriptors, free_title_memory);
        todo!("P2b")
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
        let _ = (rec, dirty, uploads);
        todo!("P2b")
    }

    /// The `ReleaseHook` (`submit::ReleaseHook`): `Prepared::dirty_textures`
    /// into uploads. Runs inside the release, under the submitter's lock.
    ///
    /// Subresources `record_upload` does not do (card-owned or unmapped
    /// pages, a full ring) are counted (`hook_not_done`), not retried: the
    /// write log was drained, so a retry needs a re-mark (open question for
    /// vk-mem; `// P2b: retry`).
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
        self.on_release_with(&rec, &p.dirty_textures, &mut p.uploads);
    }

    /// `on_release` as the submitter takes it.
    pub(crate) fn release_hook(self: &Arc<Self>) -> victory_vk::submit::ReleaseHook {
        let me = Arc::clone(self);
        Box::new(move |d, cb, p| me.on_release(d, cb, p))
    }

    /// D2: a `create_heap` call of `bytes`.
    pub(crate) fn note_heap(&self, bytes: u64) {
        let _ = bytes;
        todo!("P2b")
    }

    /// D2: an `allocate_upload` call of `bytes`.
    pub(crate) fn note_allocate_upload(&self, bytes: u64) {
        let _ = bytes;
        todo!("P2b")
    }

    pub(crate) fn counters(&self) -> Counters {
        todo!("P2b")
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
}

/// Call site (`create_heap`), under vk only.
pub fn note_heap(bytes: u64) {
    global().note_heap(bytes);
}

/// Call site (`allocate_upload`), under vk only.
pub fn note_allocate_upload(bytes: u64) {
    global().note_allocate_upload(bytes);
}

/// The backend exists: the table gets its card and the release hook goes in.
pub fn attach(backend: &'static victory_vk::backend::Backend) {
    let t = global();
    t.attach(Arc::new(BackendTexCard::new(backend)));
    // P2b: set_release_hook: `backend.set_release_hook(t.release_hook())`
    // once vk-lead's setter lands (after WP-22).
    let _ = t.release_hook();
}

/// The counters of the global instance (the house report).
pub fn counters() -> Counters {
    global().counters()
}

#[cfg(test)]
mod tests;
