//! The seam to the Vulkan side ([`TexCard`]): the CPU tests run against a
//! fake, the process against [`BackendTexCard`].

use super::*;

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
    /// Wave 10: [`TexCard::create`] with optional physical-page keys for render-target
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
    /// CPU-write harvest reads; when `skip_large` is `true`, `TitleLarge`
    /// sources are classified without joining content-print harvesting).
    fn register_source(&self, id: u64, address: u64, bytes: u64, skip_large: bool) -> SourceClass {
        let _ = (id, address, bytes, skip_large);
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

    /// Whether `t`'s source currently lies inside the page table window with
    /// no home (`tex::is_source_homeless`, lock-free). Default: false.
    fn is_homeless(&self, t: &tex::Texture) -> bool {
        let _ = t;
        false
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
    /// `desc.source` may be left out: no view depends on it.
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

    /// Synchronously reads back all slices of title mip `level` from `t`'s
    /// uploaded `VkImage` into tight rows (`total_bytes`). Used as a lossless
    /// fallback by `mips::level_image` if a `mips::loaded` texture's host
    /// backing in a `hybrid_geom` slab was post-upload `MEM_DECOMMIT`ed.
    fn read_image_level(
        &self,
        t: &tex::Texture,
        level: u32,
        total_bytes: usize,
    ) -> Option<Vec<u8>> {
        let _ = (t, level, total_bytes);
        None
    }

    /// Sub-allocates a host-visible, BDA-enabled Vulkan slab block for `mips`
    /// zero-copy GPU detile (`VICTORY_VK_MIPS_GPU_DETILE`). `None` falls back
    /// to `mips::pool` / `os_alloc`.
    fn alloc_mips_block(&self, _cap: usize) -> Option<victory_vk::mem::mips_slab::MipsBlock> {
        None
    }

    /// Returns a [`MipsBlock`] to its slab's free list.
    fn free_mips_block(&self, _block: victory_vk::mem::mips_slab::MipsBlock) {}

    /// Releases completely empty idle mips slabs above the idle floor (called
    /// off title threads by `mips::pool_service`).
    fn trim_mips_slabs(&self) {}

    /// Defers dropping `keep` until GPU epoch `after` has passed (safety net if
    /// `wait_reached` ever times out so a `MipsBlock` is never reused while an
    /// in-flight GPU item can read it).
    fn retire_after(&self, _after: GpuEpoch, _keep: Box<dyn std::any::Any + Send>) {}

    /// Snapshot of `MipsSlabPool` usage/counters for the 10 s `mips` log line.
    fn mips_slab_stats(&self) -> Option<victory_vk::mem::mips_slab::MipsSlabStats> {
        None
    }
}

/// The real card, over the process's backend.
pub(crate) struct BackendTexCard {
    pub(super) backend: &'static victory_vk::backend::Backend,
    /// The device-local heap's budget, read at most every 250 ms.
    pub(super) feed: feed::BudgetFeed,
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
        // Class B and C on the card (`VICTORY_VK_CLASS_B_GPU_DETILE`,
        // `VICTORY_VK_CLASS_C_GPU_DETILE`): the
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
    fn register_source(&self, id: u64, address: u64, bytes: u64, skip_large: bool) -> SourceClass {
        #[cfg(test)]
        if let Some(h) = self.sources.get() {
            return h.register_texture_with_opts(id, address, bytes, skip_large);
        }
        crate::vk_heap::register_texture(id, address, bytes, skip_large)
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
    fn is_homeless(&self, t: &tex::Texture) -> bool {
        tex::is_source_homeless(&self.backend.engine, t)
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
        let r = &b.residency;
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
        b.residency
            .begin_with_after(&cx, jobs, true)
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
        b.residency
            .begin_with_after(&cx, jobs, false)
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
        b.residency.retire_replaced(&cx, old, last);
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
    fn read_image_level(
        &self,
        t: &tex::Texture,
        level: u32,
        total_bytes: usize,
    ) -> Option<Vec<u8>> {
        if level < t.first_level || level >= t.desc.mips || total_bytes == 0 {
            return None;
        }
        if alias_aspect(t.desc.dxgi) != vk::ImageAspectFlags::COLOR {
            return None;
        }
        let b = self.backend;
        let staged = b
            .staging
            .take(
                victory_vk::mem::staging::Direction::Down,
                total_bytes as u64,
                256,
            )
            .ok()?;
        let image_mip = level - t.first_level;
        let three_d = t.desc.image_type == vk::ImageType::TYPE_3D;
        let at = |v: u32| (v >> level.min(31)).max(1);
        let extent = vk::Extent3D {
            width: at(t.desc.extent.width),
            height: at(t.desc.extent.height),
            depth: if three_d { at(t.desc.extent.depth) } else { 1 },
        };
        let layer_count = if three_d { 1 } else { t.desc.layers.max(1) };
        let region = vk::BufferImageCopy::default()
            .buffer_offset(staged.offset)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .mip_level(image_mip)
                    .base_array_layer(0)
                    .layer_count(layer_count),
            )
            .image_offset(vk::Offset3D::default())
            .image_extent(extent);
        let handle = b.submit.handle();
        let ran = handle.run_item_ex(
            victory_vk::submit::QueueKind::Transfer,
            GpuEpoch([u64::MAX; 3]),
            &mut |d, cb| {
                let pre = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
                let post = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                // SAFETY: `cb` is recording outside a render pass; `t.image`
                // and `staged.buffer` live until `full_epoch` completes.
                unsafe {
                    d.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().memory_barriers(&pre),
                    );
                    d.cmd_copy_image_to_buffer(
                        cb,
                        t.image,
                        vk::ImageLayout::GENERAL,
                        staged.buffer,
                        &[region],
                    );
                    d.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().memory_barriers(&post),
                    );
                }
            },
        );
        let (ran_q, ran_v, full_epoch) = match ran {
            Ok(x) => x,
            Err(e) => {
                b.staging.cancel(&[staged.ticket]);
                tracing::warn!(
                    texture = t.id.0,
                    level,
                    error = %e,
                    "vk: GPU level readback submission failed"
                );
                return None;
            }
        };
        const TIMEOUT_NS: u64 = 5_000_000_000;
        let waited = handle.wait_queue(ran_q, ran_v, TIMEOUT_NS).unwrap_or(false);
        let out = if waited {
            // SAFETY: `staged` is `HOST_VISIBLE | HOST_COHERENT` and the GPU
            // copy + `HOST_READ` barrier finished on `(ran_q, ran_v)`.
            Some(unsafe { std::slice::from_raw_parts(staged.ptr, total_bytes) }.to_vec())
        } else {
            tracing::warn!(texture = t.id.0, level, "vk: GPU level readback timed out");
            None
        };
        b.staging.commit(&[staged.ticket], full_epoch);
        out
    }
    fn alloc_mips_block(&self, cap: usize) -> Option<victory_vk::mem::mips_slab::MipsBlock> {
        self.backend.mips_slabs.alloc(cap)
    }
    fn free_mips_block(&self, block: victory_vk::mem::mips_slab::MipsBlock) {
        self.backend.mips_slabs.free(block);
    }
    fn trim_mips_slabs(&self) {
        self.backend.mips_slabs.trim();
    }
    fn retire_after(&self, after: GpuEpoch, keep: Box<dyn std::any::Any + Send>) {
        self.backend
            .submit
            .retire()
            .after(after, Box::new(move || drop(keep)));
    }
    fn mips_slab_stats(&self) -> Option<victory_vk::mem::mips_slab::MipsSlabStats> {
        Some(self.backend.mips_slabs.stats())
    }
}
