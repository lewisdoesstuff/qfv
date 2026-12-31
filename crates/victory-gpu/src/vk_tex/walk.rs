//! What the release hook's walk works with: a texture's turn, a batch, the
//! outcome of an upload, the frame's time budget, and the switches of each.

use super::*;

/// One texture's turn in the release hook's walk: what an earlier release
/// left of it (`subs`), this release's dirty ranges for it, and whether the
/// plan named it dirty (so its source is guarded again before it is read).
pub(super) struct Work {
    pub(super) id: TextureId,
    pub(super) subs: BTreeSet<u32>,
    pub(super) ranges: Vec<Range>,
    pub(super) dirty: bool,
}

/// What [`Textures::begin_visit_with`] made of one texture's turn.
pub(super) enum Begun {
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
pub(super) struct BatchItem {
    pub(super) id: TextureId,
    pub(super) t: Arc<VkTexture>,
    pub(super) cur: Arc<TexImage>,
    pub(super) subs: Vec<u32>,
    /// The plan named it dirty (not only `pending`).
    pub(super) dirty: bool,
    /// The frame of the walk (`VkTexture::last_upload_frame` takes it).
    pub(super) cur_frame: u32,
    pub(super) prev_hashes: Option<Vec<(u32, u64)>>,
    /// How it is hashed (`Some` exactly when `prev_hashes` is).
    pub(super) mode: Option<tex::HashMode>,
    /// vk-reup-narrow: the subresources hashed only where they were marked.
    pub(super) narrow: Vec<tex::Narrow>,
    /// vk-dirty-stripe-upload: the image's stripe hashes of the large
    /// subresources asked, when offered ([`partial_offer`]).
    pub(super) prev_stripes: Vec<(u32, Vec<u64>)>,
    pub(super) offered: bool,
    /// W39-1: a hashed mode dropped for [`stream_write`] (`mode` is `None`).
    pub(super) bypass: bool,
}

impl BatchItem {
    pub(super) fn plan(&self) -> Option<tex::HashPlan<'_>> {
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
    pub(super) fn bytes(&self) -> u64 {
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
pub(super) struct VisitOutcome {
    pub(super) up: tex::Uploaded,
    /// The hash mode it ran in (`None`: not hashed).
    pub(super) mode: Option<tex::HashMode>,
    pub(super) fresh_hashes: Vec<(u32, u64)>,
    pub(super) hash_skipped: Vec<u32>,
    pub(super) hash_skipped_b: u64,
    pub(super) after_copy: u32,
    pub(super) fresh_stripes: Vec<(u32, Vec<u64>)>,
    pub(super) narrow_bytes: u64,
    pub(super) narrow_full_bytes: u64,
    /// vk-dirty-stripe-upload: subresources staged in part, the staged
    /// bytes that saved, and changed ones offered but staged whole.
    pub(super) part_subs: u32,
    pub(super) part_saved: u64,
    pub(super) part_dense: u32,
}

impl VisitOutcome {
    /// Takes the results out of `p` (which can still be emitted). `mode`:
    /// the plan's (`None` when it had none).
    pub(super) fn of(p: &mut tex::PreparedUpload, mode: Option<tex::HashMode>) -> VisitOutcome {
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

    pub(super) fn plain(up: tex::Uploaded) -> VisitOutcome {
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
pub(super) fn emit_grouped(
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
pub(super) fn emit_runs(aliased: &[bool]) -> Vec<std::ops::Range<usize>> {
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
pub(super) fn tex_par_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEX_PAR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_TEX_PAR").map_or(true, |v| v.trim() != "0"))
}

/// `VICTORY_VK_TEX_PARK_HOMELESS` (on; `=0` off): subresources whose source
/// currently has no home inside the page table window (`SourceAt::Homeless`)
/// are parked in `Table::homeless` instead of spinning in `Table::pending` on
/// every release hook call. They wake immediately on a dirty mark or when the
/// periodic recheck (`HOMELESS_RECHECK_FRAMES`) sees their source homed again.
pub(super) fn park_homeless_on() -> bool {
    #[cfg(test)]
    if let Some(on) = PARK_HOMELESS_TEST.with(std::cell::Cell::get) {
        return on;
    }
    crate::toggled!("VICTORY_VK_TEX_PARK_HOMELESS", on)
}

/// Frames between periodic rechecks of `Table::homeless`.
pub(super) const HOMELESS_RECHECK_FRAMES: u32 = 60;

/// `VICTORY_VK_TEX_PAR_THREADS` (default from the host's topology, 6 on a
/// 12-thread CPU: `victory_mem::cpu`): threads preparing a batch.
pub(super) fn tex_par_threads() -> usize {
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
pub(super) fn tex_par_begin_on() -> bool {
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
pub(super) fn class_a_wc_scratch_on() -> bool {
    crate::toggled!("VICTORY_VK_CLASS_A_WC_SCRATCH", on)
}

/// Wave 40-5: a turn whose uncached class A source asks this much or more
/// runs before the batch's pool, on the walk's thread.
pub(super) const WC_UNNEST_MIN: u64 = 4 << 20;

/// The frame coalescing (`VICTORY_VK_TEX_COALESCE_FRAME`, on): a sampled
/// texture re-uploaded 4+ times and already uploaded this frame is put back
/// for a later frame by its turn ([`Begun::Back`]), with no re-arm and no
/// read (its re-arm waits in `needs_rearm`).
pub(super) fn coalesces_now(t: &VkTexture) -> bool {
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
pub(super) fn tex_emit_overlap_on() -> bool {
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
pub(super) fn tex_batch_max() -> usize {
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
pub(super) fn tex_budget_us() -> u64 {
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
pub(super) struct WalkBudget {
    /// When the call began; `None`: no budget for this call.
    pub(super) start: Option<std::time::Instant>,
    limit_us: u64,
    /// What the frame's earlier calls spent.
    used_before: u64,
    /// The frame's first call: it always does one batch.
    pub(super) first: bool,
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
    pub(super) fn begin() -> WalkBudget {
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

    pub(super) fn on(&self) -> bool {
        self.start.is_some()
    }

    /// Whether the walk stops before its next batch (or texture), `done`
    /// of them done in this call.
    pub(super) fn over(&self, done: u32) -> bool {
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
    pub(super) fn over_mid(&self, done: u32, started: usize) -> bool {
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
    pub(super) fn end(&self) {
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
pub(super) struct BatchEnd {
    /// The staging ring refused room: the walk stops.
    pub(super) full: bool,
    /// H31: the budget stopped it before every turn started (the walk
    /// stops, as a budget stop between batches).
    pub(super) mid_stop: bool,
    /// The lowest id of a texture the batch took and never started (put
    /// back for the next walk).
    pub(super) first_unstarted: Option<TextureId>,
}

/// The walk's next pending texture. `rotate` (a budget is on): the first at
/// or after `*cursor`, else the first (wrapping round), and `*cursor` moves
/// past it, so a walk the budget stops leaves the cursor where the next
/// one starts, and every pending texture gets its turn in id order however
/// often lower ids are marked again. Otherwise the first, as ever.
pub(super) fn pop_pending(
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
