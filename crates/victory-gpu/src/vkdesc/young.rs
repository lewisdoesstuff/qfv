//! Views made ahead of a re-point, and the gates (vk-w20a) that keep a view
//! made after a list was recorded out of the slots that list still reads.

use super::*;

/// vk-fix-slot-audit (runs 1846-1850, house-pan device losses): makes, ahead
/// of a [`repoint()`] of `key` onto `image` (`desc`, finest level held
/// `first_level`), every view that repoint will write into the slots naming
/// the key now. Returns how many it made now (0: each was made before, or no
/// slot names the key).
///
/// Why: on NVIDIA an image descriptor is an index into the driver's texture
/// header pool, and an index is reused once its view is destroyed. A view
/// made *after* a list was submitted is not seen by that list: when the list
/// reads a slot that a re-point has just given the new view's index, it may
/// read the index's previous header, that of a view destroyed long ago,
/// which names an image whose arena block may be freed by then (1850: the
/// indices of a block's images, destroyed 30-57 s before, reused by one
/// burst of swaps' new views 1-3 s before the loss; the faulting address in
/// one of those images). A re-point that waits until everything submitted
/// before its views were made has finished writes only views every list in
/// flight can see (`vk_tex`'s `finish_swaps`).
pub(crate) fn prepare_views(
    key: TexKey,
    image: vk::Image,
    desc: &tex::TextureDesc,
    first_level: u32,
    twinned: bool,
) -> usize {
    let Some(b) = active() else { return 0 };
    let mut wanted: Vec<(View, bool)> = Vec::new();
    {
        let Some(shards) = lock_key_shards(key_ref_bucket(&key)) else {
            return 0;
        };
        for rev in shards.iter().flatten() {
            for slot in rev.slots_of(&key) {
                if let Some(n) = rev.by_slot.named(&slot) {
                    // An unordered view of a depth texture names its twin's
                    // image, which a swap does not change.
                    if n.unordered && twinned {
                        continue;
                    }
                    let unordered = n.unordered;
                    wanted.push((n.view, unordered));
                }
            }
        }
    }
    let mut descs: Vec<ViewDesc> = wanted
        .iter()
        .filter_map(|(v, unordered)| {
            look(view_words(v).as_ref(), *unordered, desc)
                .and_then(|l| resident(l, first_level))
                .ok()
                .map(|l| l.view_desc(image))
        })
        .collect();
    descs.sort_unstable_by_key(|d| {
        use std::hash::{Hash, Hasher};
        let mut h = victory_mem::fxhash::FxHasher::default();
        d.hash(&mut h);
        h.finish()
    });
    descs.dedup();
    let mut made = 0;
    // vk-w20a: views another writer made a moment ago are as new as ours:
    // the caller's gate must come after them too.
    let mut young = 0;
    let w20a = w20a_on();
    for d in &descs {
        match b.views.get_born(&b.dev, d, 0) {
            Ok(born) if born.made => made += 1,
            Ok(born) if w20a && b.views.is_young(born.serial) => young += 1,
            _ => {}
        }
    }
    if made > 0 {
        PREPARED_VIEWS.fetch_add(made as u64, Relaxed);
    }
    made + young
}

/// Views [`prepare_views`] made ahead of a re-point.
pub(crate) static PREPARED_VIEWS: AtomicU64 = AtomicU64::new(0);

/// vk-w16b (diagnostic): title view writes (the sync) into a slot that
/// already showed the same key's texture, with a view the write made just
/// now: the title's own in-place rewrites (e.g. a streamed texture's mip
/// range, `vk_tex::mips::front::rewrite_view`). Not gated (the title's
/// order stands); what is left of the hazard [`prepare_views`] closes for
/// our re-points.
pub(crate) static SYNC_FRESH_LIVE: AtomicU64 = AtomicU64::new(0);

/// vk-w16b: title view writes of a view made just now into a slot that shows
/// a view of the same image, left for the key's gated re-point (the slot
/// keeps its view until the lists in flight are done).
pub(crate) static SYNC_FRESH_DEFERRED: AtomicU64 = AtomicU64::new(0);

// ---- vk-w20a: young views ----------------------------------------------
//
// Run 2081 (on Wave 16B) still lost the device the same way: a 4 MiB arena
// block read 9 s after it was freed, through a texture header that a slot's
// new view had inherited. The rule the earlier waves enforce for the paths
// they named ("a view made after a list was submitted is not written into a
// slot that list reads", `prepare_views`) is enforced here for every writer
// of a live slot, by what a view *is*, not by who made it:
//
// - A view is young from its birth (`ViewCache::serial_now` / `Born::serial`)
//   until a gate read after it (`TexCard::submitted`, which notes the serial
//   first: [`w20a_gate_read`]) is reached ([`w20a_reached`]). Wave 16B keyed
//   its title deferral on "this call made the view": a view another thread
//   (or `prepare_views` of an adopt, or the mips worker) had made a moment
//   before came back as a hit and went straight into a live slot.
// - The title's own writes ([`texture_view_fast`], XLAT-2's
//   [`tex_xlat_apply`], the swap-raced `fill`) of a young view into a slot
//   that shows a live view of the same key keep the shown view and leave the
//   new one to the key's gated adopt (as Wave 16B did for made views of the
//   same image).
// - Slot copies ([`copy_views`]) of a young view's descriptor over a slot
//   that shows the same image leave that destination for the adopt.
// - Re-points (`repoint` -> `fill`) never write a young view: they write the
//   image's newest safe view of the same shape (`ViewCache::safe_alternative`:
//   another level range for a frame), or keep what the slot shows, and queue
//   the key's adopt.
// `VICTORY_VK_W20A_TIC_SAFE=0` restores 55c2d2507 (Wave 16B's rule).

/// `[title_young_deferred, title_young_other_image, title_young_written,
/// xlat_young_not_kept, copy_young_deferred, fill_young_alt, fill_young_kept,
/// fill_young_title_deferred, repoint_requeued, gate_pairs_reached]`.
pub(crate) static W20A_COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
pub(super) const W20A_TITLE_DEFERRED: usize = 0;
pub(super) const W20A_TITLE_OTHER_IMAGE: usize = 1;
pub(super) const W20A_TITLE_WRITTEN: usize = 2;
pub(super) const W20A_XLAT_REFUSED: usize = 3;
pub(super) const W20A_COPY_DEFERRED: usize = 4;
pub(super) const W20A_FILL_ALT: usize = 5;
pub(super) const W20A_FILL_KEPT: usize = 6;
pub(super) const W20A_FILL_TITLE_DEFERRED: usize = 7;
pub(super) const W20A_REPOINT_REQUEUED: usize = 8;
const W20A_PAIRS_REACHED: usize = 9;

#[inline]
pub(super) fn w20a_count(i: usize) {
    W20A_COUNTS[i].fetch_add(1, Relaxed);
}

/// Whether vk-w20a's rule is on (and views first, which its deferrals use).
#[inline]
pub(crate) fn w20a_on() -> bool {
    victory_vk::desc::cache::w20a_on() && crate::vk_tex::swap_views_first_on()
}

/// Gates read and not reached yet: (the latest birth serial before the read,
/// the epoch read).
struct W20aGates {
    pairs: Vec<(u64, victory_mem::GpuEpoch)>,
    last_push: Option<std::time::Instant>,
}

static W20A_GATES: Mutex<W20aGates> = Mutex::new(W20aGates {
    pairs: Vec::new(),
    last_push: None,
});

/// At most this many gates kept (a full list takes no more until one is
/// reached: later views stay young a little longer).
const W20A_MAX_PAIRS: usize = 64;

fn w20a_gates() -> MutexGuard<'static, W20aGates> {
    W20A_GATES.lock().unwrap_or_else(|e| e.into_inner())
}

/// vk-w20a: a gate read. `read` is the submitter's `submitted()`; the view
/// cache's birth serial is read first, so once the epoch is reached every
/// view up to that serial is safe.
pub(crate) fn w20a_gate_read(
    read: impl FnOnce() -> victory_mem::GpuEpoch,
) -> victory_mem::GpuEpoch {
    let Some(b) = active().filter(|_| w20a_on()) else {
        return read();
    };
    let cut = b.views.serial_now();
    let e = read();
    if cut > b.views.safe_serial() {
        let mut g = w20a_gates();
        let full = g.pairs.len() >= W20A_MAX_PAIRS;
        match g.pairs.iter_mut().find(|(_, pe)| *pe == e) {
            Some(p) => p.0 = p.0.max(cut),
            None if !full => g.pairs.push((cut, e)),
            None => {}
        }
        g.last_push = Some(std::time::Instant::now());
    }
    e
}

/// vk-w20a: every queue has reached `e`: the gates it covers make their
/// views safe.
pub(crate) fn w20a_reached(e: victory_mem::GpuEpoch) {
    let Some(b) = active().filter(|_| w20a_on()) else {
        return;
    };
    let best = {
        let mut g = w20a_gates();
        if g.pairs.is_empty() {
            return;
        }
        let mut best = 0u64;
        g.pairs.retain(|(s, pe)| {
            if pe.passed(&e) {
                best = best.max(*s);
                false
            } else {
                true
            }
        });
        best
    };
    if best > 0 {
        W20A_COUNTS[W20A_PAIRS_REACHED].fetch_add(1, Relaxed);
        b.views.mark_safe(best);
    }
}

/// vk-w20a: the adopt step's tick: the oldest gate checked, and a new one
/// read when views are young and none was read in the last millisecond.
pub(crate) fn w20a_tick(
    read: impl FnOnce() -> victory_mem::GpuEpoch,
    reached: impl Fn(victory_mem::GpuEpoch) -> bool,
) {
    let Some(b) = active().filter(|_| w20a_on()) else {
        return;
    };
    if !b.views.any_young() {
        return;
    }
    let (oldest, stale) = {
        let g = w20a_gates();
        (
            g.pairs.first().map(|p| p.1),
            g.last_push
                .is_none_or(|t| t.elapsed() >= std::time::Duration::from_millis(1)),
        )
    };
    if let Some(e) = oldest
        && reached(e)
    {
        w20a_reached(e);
    }
    if stale {
        w20a_gate_read(read);
    }
}

/// vk-w20a: the periodic line (with the views-first one).
pub(crate) fn w20a_log(reason: &str) {
    let c = |i: usize| W20A_COUNTS[i].load(Relaxed);
    let (serial, safe, pairs) = match active() {
        Some(b) => (
            b.views.serial_now(),
            b.views.safe_serial(),
            w20a_gates().pairs.len(),
        ),
        None => (0, 0, 0),
    };
    tracing::info!(
        reason,
        on = w20a_on(),
        title_young_deferred = c(W20A_TITLE_DEFERRED),
        title_young_other_image = c(W20A_TITLE_OTHER_IMAGE),
        title_young_written = c(W20A_TITLE_WRITTEN),
        xlat_young_not_kept = c(W20A_XLAT_REFUSED),
        copy_young_deferred = c(W20A_COPY_DEFERRED),
        fill_young_alt = c(W20A_FILL_ALT),
        fill_young_kept = c(W20A_FILL_KEPT),
        fill_young_title_deferred = c(W20A_FILL_TITLE_DEFERRED),
        repoint_requeued = c(W20A_REPOINT_REQUEUED),
        gates_reached = c(W20A_PAIRS_REACHED),
        gates_waiting = pairs,
        views_born = serial,
        views_young = serial.saturating_sub(safe),
        w23a_on = victory_vk::desc::cache::w23a_on(),
        w23a_dying_refused = victory_vk::desc::cache::W23A_REFUSED.load(Relaxed),
        w23a_orphans = victory_vk::desc::cache::W23A_ORPHANS.load(Relaxed),
        retire_met_writers = victory_vk::desc::cache::RETIRE_MET.load(Relaxed),
        w24a_on = victory_vk::desc::tic_flush::carrier_on(),
        w24a_prelude_dispatches = victory_vk::desc::tic_flush::CARRIER_FLUSHES.load(Relaxed),
        w24a_prelude_skipped = victory_vk::desc::tic_flush::CARRIER_SKIPPED.load(Relaxed),
        w24a_prelude_no_pipeline = victory_vk::desc::tic_flush::CARRIER_NO_PIPE.load(Relaxed),
        w24a_grave_on = victory_vk::desc::grave::on(),
        "vk w20a young views (VICTORY_VK_W20A_TIC_SAFE): never written over a live slot lists in flight read"
    );

    use victory_vk::desc::tic_hold as h;
    tracing::info!(
        reason,
        on = h::on(),
        held_now = h::HELD_NOW.load(Relaxed),
        held_mb = h::HELD_MB_NOW.load(Relaxed),
        held_mb_high = h::HELD_MB_HIGH.load(Relaxed),
        freed_reused = h::RELEASED_REUSED.load(Relaxed),
        freed_aged = h::RELEASED_AGED.load(Relaxed),
        freed_forced = h::RELEASED_FORCED.load(Relaxed),
        tic_reuses = h::REUSES.load(Relaxed),
        tics_tracked = h::TICS_NOW.load(Relaxed),
        w35 = %h::w35_report(),
        w35_idle_ticks = victory_vk::mem::image_arena::IDLE_TICKS.load(Relaxed),
        w35_idle_busy = victory_vk::mem::image_arena::IDLE_BUSY.load(Relaxed),
        "vk w24a texture-header hold (VICTORY_VK_W24A_TIC_HOLD): image memory kept until its views' headers are reused"
    );
}

/// vk-w20a: what `fill` does with a young view.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Young {
    /// Writes it (the old rule).
    Write,
    /// A title write: keeps the view the slot shows when it shows a live
    /// view (the caller checked the slot names the same key).
    TitleLive,
    /// A re-point: never writes it.
    Repoint,
}
