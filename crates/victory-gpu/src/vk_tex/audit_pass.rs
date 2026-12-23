//! The card-budget audit: its thread, its period and its line.

use super::*;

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
impl Textures {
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
}

/// WP-M23: the card-budget audit line (`audit.rs`), now.
pub(super) fn log_audit(t: &Textures, reason: &str) {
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
pub(super) const LIVE_CHUNK: usize = 256;

/// The last audit pass's parts, µs: `[snapshot, items, analyse, read_old,
/// marks, retire, drop]` (the audit line's `parts`).
pub(super) static AUDIT_PHASE_US: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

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
pub(super) fn audit_tick() {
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
    /// The audit thread between passes: the retire's limbo check.
    fn retire_tick(&self) {
        if !retire::on() {
            return;
        }
        let Some(card) = self.card.get() else {
            return;
        };
        let _normal = audit_prio::Normal::raise();
        self.retire_limbo_tick(&**card);
    }
}
