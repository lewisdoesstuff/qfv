//! One texture's turn in the walk: re-armed, planned, uploaded, settled.

use super::*;

/// Minimum source extent (64 KiB = one `hybrid_geom` page) required before
/// post-upload host `MEM_DECOMMIT` is attempted.
pub(super) const MIN_HOST_DECOMMIT_BYTES: u64 = 64 * 1024;

/// Returns `true` for DXGI block-compressed texture formats (BC1–BC7):
/// BC1 (`70..=72`), BC2 (`73..=75`), BC3 (`76..=78`), BC4 (`79..=81`),
/// BC5 (`82..=84`), BC6H (`94..=96`), BC7 (`97..=99`).
/// Excludes uncompressed/ramp/LUT/Bink2/depth formats (`R8`, `RGBA8`, `R16F`,
/// `RGBA16F`, `D32`, etc.).
#[inline]
pub(super) fn is_bc_format(dxgi: u32) -> bool {
    matches!(dxgi, 70..=84 | 94..=99)
}

/// Returns `true` iff `t` is safe for post-upload host `MEM_DECOMMIT` inside
/// a `hybrid_geom` slab:
/// - sampled-only (`t.sampled_only` & `residency_eligible`, never RT/DS/UAV),
/// - never aliased (`!is_aliased`), never `vk_texback`, never superseded,
/// - never CPU-rewritten (`reup_count == 0`),
/// - tiled (`src.tiling != 0`, excludes `LINEAR` Bink2/dynamic textures),
/// - block-compressed BC1–BC7 (`is_bc_format`),
/// - `>= 64 KiB` (`extent >= MIN_HOST_DECOMMIT_BYTES`),
/// - full mip chain resident in the `VkImage` (`cur.first_level == 0`),
/// - either a `mips::loaded` handle (`t.handle`) or a non-handle `ClassB`
///   texture with no pending residency swap, not held small, and not stale.
pub(super) fn host_decommit_eligible(
    t: &VkTexture,
    cur: &TexImage,
    src: &tex::Source,
    extent: u64,
) -> bool {
    if t.host_decommitted.load(Acquire) {
        return false;
    }
    if !(t.handle || t.class == SourceClass::ClassB) {
        return false;
    }
    if !t.sampled_only || !tex::residency_eligible(cur.desc.usage) {
        return false;
    }
    if t.is_aliased() || cur.alias().is_some() || t.back_kind || t.superseded() {
        return false;
    }
    if t.reup_count.load(Relaxed) != 0 || cur.first_level != 0 {
        return false;
    }
    if src.address == 0
        || src.tiling == 0
        || extent < MIN_HOST_DECOMMIT_BYTES
        || !is_bc_format(cur.desc.dxgi)
    {
        return false;
    }
    if !t.handle && (t.swap_maybe.load(Acquire) || t.held_small.load(Relaxed) || t.is_stale()) {
        return false;
    }
    true
}

impl Textures {
    /// One texture of the release hook's walk, serially: [`Self::begin_visit`],
    /// its upload (prepared and emitted at once), [`Self::finish_visit`].
    /// True when the up ring refused it for room: the walk stops.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn visit(
        &self,
        card: &dyn TexCard,
        rec: &Rec<'_>,
        seq: u64,
        uploads: &mut Vec<Ticket>,
        item: Work,
        back: &mut BTreeMap<TextureId, BTreeSet<u32>>,
        homeless_back: &mut BTreeMap<TextureId, BTreeSet<u32>>,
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
        self.finish_visit(card, b, outcome, back, homeless_back)
    }

    /// The first half of one texture's turn in the release hook's walk, the
    /// same for the serial walk ([`Self::visit`]) and the batched one
    /// ([`Self::run_batch`]): its re-arm (or its stale decision), the
    /// subresources asked, the swap window, the levels the image holds and
    /// how it is hashed (with its [`tex::Narrow`]s). `None`: nothing to
    /// upload (released, stale, coalesced into `back`, a texback or
    /// card-written texture, no subresource).
    pub(super) fn begin_visit(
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
    pub(super) fn begin_visit_with(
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
            self.missed(card, item.id);
            return Begun::Skip;
        };
        TEX_HOOK_STATS.visits.fetch_add(1, Relaxed);
        if t.host_decommitted
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return Begun::Skip;
        }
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
        if !drop_unheld(&cur, &mut subs) {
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
    pub(super) fn finish_visit(
        &self,
        card: &dyn TexCard,
        b: BatchItem,
        outcome: Result<VisitOutcome, String>,
        back: &mut BTreeMap<TextureId, BTreeSet<u32>>,
        homeless_back: &mut BTreeMap<TextureId, BTreeSet<u32>>,
    ) -> bool {
        let id = b.id;
        let (full, rest, homeless) = self.finish_visit_out(card, b, outcome);
        if !rest.is_empty() {
            if homeless {
                homeless_back.entry(id).or_default().extend(rest);
            } else {
                back.entry(id).or_default().extend(rest);
            }
        }
        full
    }

    /// [`Self::finish_visit`] returning what it leaves pending (and whether
    /// those subresources are parked as homeless) instead of adding it to
    /// `back`: callable on any thread (the parallel walk).
    pub(super) fn finish_visit_out(
        &self,
        card: &dyn TexCard,
        b: BatchItem,
        outcome: Result<VisitOutcome, String>,
    ) -> (bool, Vec<u32>, bool) {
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
                return (false, Vec::new(), false);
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
            stripe_changes(id.0, &fresh_stripes)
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
            // subresource: not staged. A tiled subresource's source range
            // (`bytes`, from `src.subresources`) is aligned larger than its
            // linear pixel size (`hash_skipped_b`, from `Sub::bytes`), so
            // when every done subresource was skipped by hash, nothing was
            // staged: do not count the alignment padding as an upload or
            // stamp `last_upload_frame` / `reup_count` (which would falsely
            // trigger same-frame coalescing on a real write later in the
            // same frame).
            let all_skipped = !done.is_empty() && hash_skipped.len() == done.len();
            let unstaged = hash_skipped_b + part_saved;
            let actual_bytes = if all_skipped {
                0
            } else {
                bytes.saturating_sub(unstaged)
            };
            let actual_reup = if all_skipped {
                0
            } else {
                reup_bytes.saturating_sub(unstaged)
            };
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
            );
            if t.superseded() {
                self.counts.done_subs_superseded.fetch_add(n_done, Relaxed);
                self.counts
                    .done_src_bytes_superseded
                    .fetch_add(bytes, Relaxed);
            }
        }
        if rest.is_empty() {
            if let Some(src) = cur.desc.source.as_ref() {
                let extent = src
                    .subresources
                    .iter()
                    .map(|&(o, n)| o.saturating_add(n))
                    .max()
                    .unwrap_or(0);
                if host_decommit_eligible(&t, &cur, src, extent) {
                    let expected = src.subresources.len();
                    let uploaded_len = lock(&t.uploaded).len();
                    if expected > 0 && uploaded_len >= expected {
                        if t.handle {
                            if mips::notify_loaded_uploaded(src.address, extent) {
                                t.host_decommitted.store(true, Release);
                            }
                        } else {
                            // Synchronize with `queue_swap` under `self.resid` so a
                            // non-handle texture can never be shrunk after host
                            // decommit (preventing `prepare_grow` from ever reading
                            // decommitted host pages).
                            let decommitted = {
                                let r = lock(&self.resid);
                                !r.pending.iter().any(|p| p.id == id)
                                    && t.first_level() == 0
                                    && mips::notify_loaded_uploaded(src.address, extent)
                                    && {
                                        t.host_decommitted.store(true, Release);
                                        true
                                    }
                            };
                            if decommitted {
                                card.policy().forget(id);
                                card.pause_source(id);
                            }
                        }
                    }
                }
            }
            return (ring_full, rest, false);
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
        let homeless =
            !rest.is_empty() && !ring_full && park_homeless_on() && card.is_homeless(&cur);
        if homeless {
            TEX_HOOK_STATS.homeless_parked.fetch_add(1, Relaxed);
        }
        // Retried at the next release, unless it is released by then
        // (the walk checks when it puts `back` into the table), or parked
        // in `table.homeless` when its source has no home.
        (ring_full, rest, homeless)
    }
}
