//! The steps a title entry point runs with no backend lock held, and the
//! flush of a decoration bake's textures.

use super::*;

/// The dead textures one [`Textures::drain_dead`] call retires at least
/// (`VICTORY_VK_DEAD_BATCH`, 64; 0: all of them, the old drain).
/// `VICTORY_VK_RETIRE_BATCH` (default on; `0`: each dead texture's image
/// retires on its own, a pass of the view cache's 64 index shards each, as
/// before vk-desc-sync-fast). Flippable in an in-run A/B.
pub(super) fn retire_batch_on() -> bool {
    crate::toggled!("VICTORY_VK_RETIRE_BATCH", on)
}

pub(super) fn dead_batch() -> usize {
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
pub(super) static RESID_SUB_NS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// vk-audit-spike-killer: 10 s ns totals of [`Textures::finish_swaps`]'
/// parts: `[claim (resid + table reads), swap + repoint, submitted(),
/// tail (entries, policy, ledger)]`.
pub(super) static FIN_SUB_NS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// vk-audit-spike-killer: 10 s figures of the pressure picks
/// (`pick_evictions`): `[picks, ns in all, the longest ns, evictions named]`.
pub(super) static EV_PICKS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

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
