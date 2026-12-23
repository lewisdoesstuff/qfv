//! The table's counters, for the house report.

use super::*;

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
pub(super) struct Counts {
    pub(super) src_guarded: AtomicU64,
    pub(super) src_unguarded: AtomicU64,
    pub(super) src_rearms: AtomicU64,
    pub(super) initial_marks: AtomicU64,
    pub(super) initial_mark_bytes: AtomicU64,
    pub(super) marks: AtomicU64,
    pub(super) marks_superseded: AtomicU64,
    pub(super) done_subs: AtomicU64,
    pub(super) done_subs_superseded: AtomicU64,
    pub(super) done_src_bytes: AtomicU64,
    pub(super) done_src_bytes_superseded: AtomicU64,
    pub(super) went_stale: AtomicU64,
    pub(super) named_stale: AtomicU64,
    pub(super) stale_bytes_skipped: AtomicU64,
    pub(super) stale_now: AtomicU64,
    pub(super) super_shrinks: AtomicU64,
    pub(super) super_named: AtomicU64,
    /// vk-residency-batch: dirty subresources dropped by [`drop_unheld`].
    pub(super) unheld_drops: AtomicU64,
    pub(super) presence_recomputed: AtomicU64,
    pub(super) presence_grows_queued: AtomicU64,
    pub(super) presence_shrinks_started: AtomicU64,
    pub(super) presence_shrinks_cancelled: AtomicU64,
    pub(super) presence_backlog_steps: AtomicU64,
    pub(super) presence_backlog_max: AtomicU64,
    pub(super) budget_bytes: AtomicU64,
    pub(super) usage_bytes: AtomicU64,
    pub(super) pressure_bytes: AtomicU64,
    pub(super) steps_under_pressure: AtomicU64,
    pub(super) grows_deferred_headroom: AtomicU64,
    pub(super) retired_replaced: AtomicU64,
    pub(super) swaps_grown: AtomicU64,
    pub(super) swaps_shrunk: AtomicU64,
    pub(super) swaps_moved: AtomicU64,
    pub(super) swaps_finished: AtomicU64,
    pub(super) swaps_failed: AtomicU64,
    pub(super) swap_waits_prelude: AtomicU64,
    pub(super) swap_not_done: AtomicU64,
    pub(super) swap_refused_usage: AtomicU64,
    pub(super) pressure_zero_steps: AtomicU64,
    pub(super) storage_dropped_depth: AtomicU64,
    pub(super) class_created: [AtomicU64; SourceClass::COUNT],
    pub(super) class_bytes: [AtomicU64; SourceClass::COUNT],
    pub(super) class_uploads: [AtomicU64; SourceClass::COUNT],
    pub(super) class_reuploads: [AtomicU64; SourceClass::COUNT],
    /// Textures logged in full so far, by class (the first 16 of each).
    pub(super) class_logged: [AtomicU32; SourceClass::COUNT],
    pub(super) created: AtomicU64,
    pub(super) retired: AtomicU64,
    pub(super) retired_unreleased: AtomicU64,
    pub(super) no_source: [AtomicU64; 5],
    pub(super) create_failed: AtomicU64,
    pub(super) hook_skips: AtomicU64,
    pub(super) hook_uploads: AtomicU64,
    pub(super) hook_not_done: AtomicU64,
    pub(super) dropped_unmapped: AtomicU64,
    pub(super) hook_errors: AtomicU64,
    pub(super) walk_stopped: AtomicU64,
    pub(super) walk_skipped: AtomicU64,
    pub(super) heap_calls: AtomicU64,
    pub(super) heap_bytes: AtomicU64,
    pub(super) upload_calls: AtomicU64,
    pub(super) upload_bytes: AtomicU64,
}
impl Textures {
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

/// The counters of the global instance (the house report).
pub fn counters() -> Counters {
    global().counters()
}
