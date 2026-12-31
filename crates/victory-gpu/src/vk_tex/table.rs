//! The frontend's table of textures: keys, creation (one creator per key,
//! the others wait), lookups and the lock-free mirror in front of the table.

use super::*;

/// A lock that a panic elsewhere does not make unusable (every update under
/// these is a whole step).
pub(super) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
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
pub(super) enum Slot {
    Creating(Arc<OnceLock<Result<Arc<VkTexture>, CreateError>>>),
    Ready(Arc<VkTexture>),
}

#[derive(Default)]
pub(super) struct Table {
    /// The frontend's lookups: one strong Arc per key.
    pub(super) slots: HashMap<TexKey, Slot>,
    /// The textures `retire.rs` took out of the lookups above and has not
    /// put back or let go: what the release hook finds a mark's texture by
    /// when the id lookup has none ([`Textures::missed`]).
    pub(super) limbo: HashMap<TextureId, std::sync::Weak<VkTexture>>,
    /// Subresources `record_upload` did not do (card-owned or unmapped pages,
    /// a full ring): the hook adds them to its next call's work. An entry
    /// goes when its texture is released. Ordered by id (WP-M23b): the hook
    /// pops it from the front, oldest texture first, and a walk that stops
    /// leaves the rest in place.
    pub(super) pending: BTreeMap<TextureId, BTreeSet<u32>>,
    /// vk-tex-sup-reup-opt (`VICTORY_VK_TEX_COALESCE_HOLD`, on): what the
    /// frame coalescing put back in frame `held_frame`, held out of the walk
    /// until a later frame's first hook call moves it into `pending` (it
    /// was put back on every call of the frame, each a visit for nothing).
    pub(super) held: BTreeMap<TextureId, BTreeSet<u32>>,
    pub(super) held_frame: u32,
    /// `VICTORY_VK_TEX_PARK_HOMELESS` (on; `=0` off): subresources whose
    /// source currently has no home inside the page table window, parked out
    /// of `pending` until a dirty mark or periodic recheck
    /// (`HOMELESS_RECHECK_FRAMES`) sees the source homed again.
    pub(super) homeless: BTreeMap<TextureId, BTreeSet<u32>>,
    pub(super) homeless_frame: u32,
    /// W42-2: where the next budgeted walk starts popping `pending` (the id
    /// after the last one a walk the budget stopped popped; [`pop_pending`]).
    pub(super) budget_cursor: u32,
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
    pub(super) card: OnceLock<Arc<dyn TexCard>>,
    /// The last id given; ids start at 1 and are never reused.
    pub(super) next_id: AtomicU64,
    pub(super) dead: Arc<DeadQueue>,
    /// vk-wave4: `vk-dead-drain`, which drains `dead` off the title's
    /// threads once started ([`Textures::start_dead_drain`]).
    pub(super) drainer: dead_drain::Drainer,
    /// See the module doc: map operations only.
    pub(super) table: Mutex<Table>,
    /// The lookup by engine id ([`Textures::by_id`]). Weak: a texture whose
    /// last Arc dropped is simply not found. Changed under `table`'s lock, in
    /// step with it, and read without it: the lookup is the submit thread's
    /// at every step of the entry, and the audit, the retire passes and the
    /// release hook's walk hold `table` meanwhile. Its own locks are leaves.
    pub(super) ids: id_map::IdMap<VkTexture>,
    /// Wave 13 + Wave H14b: 64-way cache-line-padded sharded read-mostly
    /// `FxHashMap` mirror of `Slot::Ready` entries so parallel `sync_pages`
    /// threads calling `lookup()` never serialize or false-share `SRWLOCK`s.
    fast_slots: FastSlots,
    /// The grow set and the swaps in flight (WP-20b; a leaf like `table`).
    pub(super) resid: Mutex<Resid>,
    /// Release-hook calls so far ([`Textures::on_release_with`] bumps it per
    /// call): the sequence a swap's window starts after.
    pub(super) hook_seq: AtomicU64,
    pub(super) counts: Counts,
    /// WP-M17: the presence feed is on (`VICTORY_VK_RESIDENCY=1`): a texture
    /// is made at the levels the title has mapped and the step follows maps
    /// and unmaps. Off, a texture holds every level from create.
    pub(super) presence_on: AtomicBool,
    /// The presence-shrink hysteresis in frames (0: [`presence::SHRINK_FRAMES`]).
    pub(super) shrink_frames: AtomicU32,
    /// When the presence backlog was last logged (`card.now_ms()`, 0: never).
    pub(super) backlog_logged_ms: AtomicU64,
    /// WP-M20a: the first 16 textures of each source class are logged only
    /// from this frame on ([`log_from_frame_from_env`]; 0 until `attach`).
    pub(super) log_from_frame: AtomicU32,
    /// WP-M28: the stale decision runs ([`stale_on`], copied at `new`; the
    /// tests set it).
    pub(super) stale_on: AtomicBool,
    /// vk-tex-super-and-res-opt (`clobber`): the rule on whatever its switch
    /// says (the tests set it).
    pub(super) clobber_force: AtomicBool,
    /// The audit runs in full (overlap clusters, unmapped levels):
    /// [`budget_verbose`] at `new`, always in unit tests (they read those
    /// figures); else the lean pass ([`audit::analyse_lean`]).
    pub(super) audit_full: AtomicBool,
    /// The retirement of dead superseded textures (`vk_tex/retire.rs`).
    pub(super) retire: retire::Retire,
    /// Sampled class C textures re-uploaded from the card once a frame while
    /// in use (`vk_tex/class_c_refresh.rs`: the UI glyph cache).
    pub(crate) class_c_refresh: class_c_refresh::Refresh,
    /// vk-tex-sup-reup-opt: superseded at creation (`vk_tex/eager_super.rs`).
    pub(super) eager: eager_super::Index,
    /// vk-fix-slot-audit: alias-private moves whose new image's views were
    /// made and whose re-point waits for the gate read after them
    /// ([`Textures::alias_private_step`]): the texture, its new image, the
    /// gate, and the image the texture held when the move was made.
    pub(super) private_wait: Mutex<Vec<(TextureId, tex::Texture, GpuEpoch, vk::Image)>>,
    /// vk-fix-slot-audit: adopts whose views were made (or found), each
    /// with the image they are of, the gate read after, and any kept old
    /// `TexImage`s held alive until `repoint` replaces them ([`Textures::adopt_step`]).
    pub(super) adopt_wait: Mutex<
        Vec<(
            TexKey,
            Weak<VkTexture>,
            vk::Image,
            GpuEpoch,
            Vec<Arc<TexImage>>,
        )>,
    >,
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
        // Nearly every ask: each target a draw binds and each copy's texture.
        // The mirror has a key only while its slot is `Ready` (both change
        // under the table's lock), and the release hook's walk holds that lock
        // batch by batch meanwhile.
        if let Some(a) = self.lookup(&key) {
            return Ok(a);
        }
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
                    self.ids.insert(a.texture_id(), Arc::downgrade(a));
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
                let cur = a.texture();
                if let Some(src) = &cur.desc.source {
                    let bytes = card.mark_source(a.texture_id(), src);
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
    pub(super) fn create(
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
        let footprint = victory_decode::texture::footprint(desc).map_or(0, |a| a.size);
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
                footprint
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
        crate::vk_heap::note_texture(address, footprint, desc.format);
        let sampled_only = tex::residency_eligible(td.usage);
        // `VICTORY_VK_LARGE_SKIP_TEXBACK` (default ON, `=0` off): GPU-written
        // `vk_texback` targets (`RT|DS|UAV`) are owned by the card and read
        // back into title memory for CPU reads; exempt them from `TitleLarge`
        // content-print harvesting while keeping ordinary Class-A textures
        // (e.g. sampled-only 1D LUTs) watched.
        let skip_large_texback =
            back_kind && !sampled_only && crate::vk_heap::large_skip_texback_on();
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
                (
                    card.register_source(id, address, bytes, skip_large_texback),
                    bytes,
                )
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
        let cur_img = TexImage::new(made, self.dead.clone());
        let cur_aliased = cur_img.alias().is_some();
        let cur_raw = vk::Handle::as_raw(cur_img.image);
        let cur_first = cur_img.first_level;
        Ok(Arc::new(VkTexture {
            id,
            key,
            first: AtomicU32::new(cur_first),
            cur_image: AtomicU64::new(cur_raw),
            cur_aliased: AtomicBool::new(cur_aliased),
            swaps: AtomicU32::new(0),
            queued: AtomicBool::new(false),
            cur: RwLock::new(cur_img),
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
            host_decommitted: AtomicBool::new(false),
        }))
    }

    /// The texture a key has, if made and not released.
    #[inline]
    pub(super) fn fast_shard(
        &self,
        key: &TexKey,
    ) -> &RwLock<victory_mem::fxhash::FxHashMap<TexKey, Arc<VkTexture>>> {
        use std::hash::{Hash, Hasher};
        let mut h = victory_mem::fxhash::FxHasher::default();
        key.hash(&mut h);
        // Shift out low bits: aligned `TexKey::Resource(addr)` pointers share
        // low bits after FxHash's multiply (256 B-aligned keys all mapped to
        // shard 0!), and hashbrown also uses the low bits for its bucket index.
        &self.fast_slots.0[((h.finish() >> 24) as usize) & (FAST_SLOT_SHARDS - 1)].0
    }

    #[cfg(test)]
    pub(crate) fn clear_slots_for_test(&self) {
        let mut table = lock(&self.table);
        table.slots.clear();
        self.ids.clear();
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

    /// `VICTORY_DLSS_PROBE=1`: the live single-level 2D textures of at most
    /// 4x4 texels in a float format (the title's exposure values).
    pub(crate) fn tiny_float(&self) -> Vec<Arc<VkTexture>> {
        use ash::vk::Format as F;
        self.ids
            .entries()
            .into_iter()
            .filter_map(|(_, w)| w.upgrade())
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
        // Upgraded with no lock held: the Arc may be the last one (a release
        // that raced) and its drop takes the dead queue's lock.
        self.ids.get(&id)?.upgrade()
    }
}
