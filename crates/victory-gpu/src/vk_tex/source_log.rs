//! The texture-source totals line and the trace of sources.

use super::*;

/// Once a period (`VICTORY_VK_HOSTMEM_SECS`, default 15 s: the same knob as
/// the host-memory line, so a short run still shows it), from
/// [`title_entry`]: the texture-source guards' counters (WP-M20b), totals so
/// far. Nothing until a source has been guarded or refused.
pub(super) fn source_tick(t: &Textures) {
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
