//! The sync's 10 s lines and the sums behind them.

use super::*;

#[cfg(windows)]
pub(super) static BG_WAIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// vk-sync-contention-opt: `bg_wait`'s parts on the submit thread (10 s
/// line, ns): `[waiting for the bg take, helping drain the bg batch,
/// waiting for its last pages, syncs whose own take overlapped the batch]`.
#[cfg(windows)]
pub(super) static BG_SPLIT: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// vk-sync-page-fast: thread time inside the sync's pages (10 s line, ns
/// summed over threads): `[own take's pages, bg workers' ns, their pages,
/// the submit thread's helpers' ns, their pages]`. Against `pages_ms` and
/// `bg_split`'s drain (wall), how well the threads share the pages.
#[cfg(windows)]
pub(super) static PAR_SPLIT: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];
/// `PAR_SPLIT[PS_CYC + k]`: the executed cycles (`QueryThreadCycleTime`)
/// of own / bg / help (k = 0, 1, 2) in the same spans.
#[cfg(windows)]
pub(super) const PS_CYC: usize = 5;
#[cfg(windows)]
pub(super) const PS_OWN: usize = 0;
#[cfg(windows)]
pub(super) const PS_BG: usize = 1;
#[cfg(windows)]
pub(super) const PS_HELP: usize = 3;

/// vk-sync-page-fast: the own take's parts (10 s line, ns): `[waiting for
/// SYNCING and the heap list, the CPU watch's take, the ring's write-watch
/// query, the kernel write watch of other heaps, takes]`.
#[cfg(windows)]
pub(super) static TAKE_SPLIT: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// vk-sync-page-fast: the own take's pages by source (10 s line): `[from
/// the CPU watch (or a kernel watch), from the ring's write watch, synced
/// early beside a bg batch]`.
#[cfg(windows)]
pub(super) static OWN_SRC: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The sync's 10 s lines: a sync's take and pages (wall ns) and its page
/// count go into them.
#[cfg(windows)]
pub(super) fn sync_split_line(take_ns: u64, pages_ns: u64, npages: usize) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static TAKE: AtomicU64 = AtomicU64::new(0);
    static PAGES: AtomicU64 = AtomicU64::new(0);
    static NPAGES: AtomicU64 = AtomicU64::new(0);
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    static SEEN: AtomicU64 = AtomicU64::new(0);
    TAKE.fetch_add(take_ns, Relaxed);
    PAGES.fetch_add(pages_ns, Relaxed);
    NPAGES.fetch_add(npages as u64, Relaxed);
    if let Ok(mut g) = LAST.try_lock() {
        let now = std::time::Instant::now();
        if g.is_none_or(|t| now.duration_since(t).as_secs() >= 10) || victory_vk::stats_due(&SEEN) {
            *g = Some(now);
            let tk = TAKE.swap(0, Relaxed) as f64 / 1e6;
            let pg = PAGES.swap(0, Relaxed) as f64 / 1e6;
            let bgw = BG_WAIT_NS.swap(0, Relaxed) as f64 / 1e6;
            let np = NPAGES.swap(0, Relaxed);
            let bgp = BG_SYNC.bg_pages.swap(0, Relaxed);
            let rd = SYNC_PAGE_SPLIT[0].swap(0, Relaxed) as f64 / 1e6;
            let uc = SYNC_PAGE_SPLIT[1].swap(0, Relaxed) as f64 / 1e6;
            let ch = SYNC_PAGE_SPLIT[2].swap(0, Relaxed) as f64 / 1e6;
            let ucc = SYNC_PAGE_SPLIT[3].swap(0, Relaxed);
            let chc = SYNC_PAGE_SPLIT[4].swap(0, Relaxed);
            // M5 and M6 (counts only).
            let xo = crate::vkdesc::xlat::OWNER_CHANGES.swap(0, Relaxed);
            let paths = crate::vkdesc::chg_paths_line();
            let vs: [u64; 9] =
                std::array::from_fn(|i| crate::vkdesc::VIEW_SPLIT[i].swap(0, Relaxed));
            let r_rst = crate::vklist::REC_CPU_NS[0].swap(0, Relaxed) as f64 / 1e6;
            let r_cls = crate::vklist::REC_CPU_NS[1].swap(0, Relaxed) as f64 / 1e6;
            let r_drw = crate::vklist::REC_CPU_NS[2].swap(0, Relaxed) as f64 / 1e6;
            let fs = victory_mem::Engine::take_fault_split();
            let flt_w = fs[0] as f64 / 1e6;
            let flt_f = fs[1] as f64 / 1e6;
            let bs: [u64; 4] = std::array::from_fn(|i| BG_SPLIT[i].swap(0, Relaxed));
            // vk-desc-fast-wave8: the pages' write-combined batches.
            let wc = victory_vk::desc::heap::wc_batch_counts();
            // AMD Blocker 1 (`VICTORY_VK_FORCE_WIDE_DESC`): the wide
            // heap's sealed-tail checks; `bad` must stay 0.
            let wide = victory_vk::desc::wide_check_counts();
            if wide[0] != 0 {
                tracing::info!(
                    checked = wide[0],
                    bad = wide[1],
                    "vk wide heap slots (VICTORY_VK_FORCE_WIDE_DESC): heap stores checked (10 s)"
                );
                if wide[1] != 0 {
                    eprintln!(
                        "victory-gpu: VICTORY_VK_FORCE_WIDE_DESC: {} of {} wide heap stores had a tail that was not their head's seal (10 s)",
                        wide[1], wide[0]
                    );
                }
            }
            // vk-take-pin-batch: the ring's drains and key sets made `Big`.
            let ring_ww = crate::vram_home::ring_ww_line();
            let kb = crate::vkdesc::KEY_SETS_BIG.swap(0, Relaxed);
            // vk-sync-page-fast: the take's parts, the pages' thread
            // time, and the join pool's jobs.
            let ts: [u64; 5] = std::array::from_fn(|i| TAKE_SPLIT[i].swap(0, Relaxed));
            let ps: [u64; 8] = std::array::from_fn(|i| PAR_SPLIT[i].swap(0, Relaxed));
            let jn = crate::sync_join::counts();
            let pp = sync_pipe::counts();
            let cw = victory_mem::Engine::take_cpu_split();
            // vk-eliminate-11mb-cpu-watch: own stores past the watch.
            let ow = victory_mem::guard::take_own_counts();
            let same = crate::vkdesc::copy_same::take_counts();
            tracing::info!(
                take_split = %format_args!(
                    "locks={:.0}ms cpu_watch={:.0}ms ring={:.0}ms written={:.0}ms takes={}",
                    ts[0] as f64 / 1e6,
                    ts[1] as f64 / 1e6,
                    ts[2] as f64 / 1e6,
                    ts[3] as f64 / 1e6,
                    ts[4]
                ),
                own_writes = %format_args!(
                    "on={} alias={}/{}KB title={} looks={}/{} resets={}/{} copy_chg={} copy_same={}/{} (bytes={} state={} card={}) overtaken={}",
                    u8::from(crate::vkdesc::own_writes_on()),
                    ow[0],
                    ow[1] >> 10,
                    ow[2],
                    ow[3],
                    ow[4],
                    ow[5],
                    ow[6],
                    crate::vkdesc::OWN_COPY_CHANGED.swap(0, Relaxed),
                    same[1],
                    same[0],
                    same[2],
                    same[3],
                    same[4],
                    OVERTAKEN.swap(0, Relaxed)
                ),
                cpu_watch_split = %format_args!(
                    "hash={:.0}ms begin={:.0}ms rearm={:.0}ms (lock={:.0}ms vp={:.0}ms all_shards={}) finish={:.0}ms protects={} hot_units={}",
                    cw[0] as f64 / 1e6,
                    cw[1] as f64 / 1e6,
                    cw[2] as f64 / 1e6,
                    cw[6] as f64 / 1e6,
                    cw[7] as f64 / 1e6,
                    cw[8],
                    cw[3] as f64 / 1e6,
                    cw[4],
                    cw[5]
                ),
                par_split = %format_args!(
                    "own={:.0}ms/{:.0}Mcyc bg={:.0}ms/{}/{:.0}Mcyc help={:.0}ms/{}/{:.0}Mcyc join={}/{}/{:.0}ms own_pages=cpu:{}/ring:{}/early:{} pipe={}/{:.0}ms/cpu_take={:.0}ms/idle={:.0}ms",
                    ps[PS_OWN] as f64 / 1e6,
                    ps[PS_CYC] as f64 / 1e6,
                    ps[PS_BG] as f64 / 1e6,
                    ps[PS_BG + 1],
                    ps[PS_CYC + 1] as f64 / 1e6,
                    ps[PS_HELP] as f64 / 1e6,
                    ps[PS_HELP + 1],
                    ps[PS_CYC + 2] as f64 / 1e6,
                    jn[0],
                    jn[1],
                    jn[2] as f64 / 1e6,
                    OWN_SRC[0].swap(0, Relaxed),
                    OWN_SRC[1].swap(0, Relaxed),
                    OWN_SRC[2].swap(0, Relaxed),
                    pp[0],
                    pp[1] as f64 / 1e6,
                    pp[2] as f64 / 1e6,
                    pp[3] as f64 / 1e6
                ),
                "vk sync_heaps_vk take/threads (10 s totals)"
            );
            // Wave 27A: pin counter RMWs (nodes with the tiling, pages
            // without) and the reverse map's entry traffic.
            let pin = victory_mem::pin_tree::take_pin_stats();
            let (rs, held) = crate::vkdesc::take_w27a_rev_stats();
            tracing::info!(
                pin_tree = u8::from(victory_mem::pin_tree::pin_tree_switch()),
                hot_rev = u8::from(crate::vkdesc::hot_rev_enabled()),
                pins = %format_args!(
                    "pins={} unpins={} pin_pages={} unpin_pages={} rmws={} rmws_per_call={:.1} pages_per_call={:.1}",
                    pin[0],
                    pin[1],
                    pin[2],
                    pin[3],
                    pin[4],
                    pin[4] as f64 / (pin[0] + pin[1]).max(1) as f64,
                    (pin[2] + pin[3]) as f64 / (pin[0] + pin[1]).max(1) as f64
                ),
                rev = %format_args!(
                    "{}={} {}={} {}={} {}={} held={}",
                    crate::vkdesc::W27A_REV_STAT_NAMES[0],
                    rs[0],
                    crate::vkdesc::W27A_REV_STAT_NAMES[1],
                    rs[1],
                    crate::vkdesc::W27A_REV_STAT_NAMES[2],
                    rs[2],
                    crate::vkdesc::W27A_REV_STAT_NAMES[3],
                    rs[3],
                    held
                ),
                sync_mcyc = %format_args!(
                    "{:.0}",
                    (ps[PS_CYC] + ps[PS_CYC + 1] + ps[PS_CYC + 2]) as f64 / 1e6
                ),
                "vk w27a sync (10 s)"
            );
            // vk-record-wave3: `copy_views`' reverse-map shard takes
            // (`VICTORY_VK_REV_RW`: source-only shards read).
            {
                let cl = crate::vkdesc::take_copy_locks();
                tracing::info!(
                    rev_rw = u8::from(crate::vkdesc::rev_rw_on()),
                    copies = cl[0],
                    shards_w = cl[1],
                    shards_r = cl[2],
                    waited_w = cl[3],
                    waited_r = cl[4],
                    waited_src = cl[6],
                    waited_dst = cl[7],
                    wait_ms = %format_args!("{:.2}", cl[5] as f64 / 1e6),
                    "vk copy_views rev locks (10 s)"
                );
            }
            // Wave 31: the page sync's scan, its cost a page by the
            // switch's state, and the heap's untag filter.
            if let Some(line) = crate::vkdesc::w31::line() {
                tracing::info!("vk w31 desc (10 s) {line}");
            }
            // Wave 35: constant views and lasting nulls off the full
            // path, and the recorders' push blocks left out.
            if let Some(line) = crate::vkdesc::w35::line() {
                tracing::info!("vk w35 (10 s) {line}");
            }
            // Fix 2's survey: the title's root CBV binds by alignment
            // and size (`binds=0`: none bound).
            tracing::info!(
                "vk root_cbv alignment (10 s): {}",
                crate::vk_root_cbv_stats::take_line()
            );
            // Wave 36: the structure builds' barriers, TLAS sizes and drops.
            {
                let c = victory_vk::w36::take_counts();
                tracing::info!("vk w36 (10 s) {}", victory_vk::w36::line(&c));
            }
            // Wave 28A: the recorders' set-2 records (summed at each
            // recording's end) and the stage binds that took the plan.
            {
                use victory_vk::list as vl;
                let w = vl::take_w28a_counts();
                let plan = crate::vklist::W28A_PLAN_BINDS.swap(0, Relaxed);
                tracing::info!(
                    on = u8::from(crate::vklist::w28a_rec_opt()),
                    rv_fast_verified = u8::from(victory_vk::desc::root_view_fast_verified()),
                    rv_fast_broken = u8::from(vl::RV_FAST_BROKEN.load(Relaxed)),
                    counts = %format_args!(
                        "{}={} {}={} {}={} {}={} {}={} {}={} {}={} stage_binds_fast={plan}",
                        vl::W28A_NAMES[0], w[0],
                        vl::W28A_NAMES[1], w[1],
                        vl::W28A_NAMES[2], w[2],
                        vl::W28A_NAMES[3], w[3],
                        vl::W28A_NAMES[4], w[4],
                        vl::W28A_NAMES[5], w[5],
                        vl::W28A_NAMES[6], w[6],
                    ),
                    "vk w28a rec (10 s)"
                );
            }
            // Wave 30: room-checked root views (`VICTORY_VK_W30_BDA_ROOTS`)
            // and the recorders' Vulkan calls (summed at each recording's
            // end); stages so translated / kept bounded since the start.
            {
                use victory_vk::list as vl;
                let w = vl::take_w30_counts();
                tracing::info!(
                    mode = victory_vk::shader::layout::w30_bda_roots(),
                    stages = crate::vkpipe::W30_STAGES.load(Relaxed),
                    fallbacks = crate::vkpipe::W30_FALLBACKS.load(Relaxed),
                    counts = %format_args!(
                        "{}={} {}={} {}={} {}={} {}={} {}={} {}={}",
                        vl::W30_NAMES[0], w[0],
                        vl::W30_NAMES[1], w[1],
                        vl::W30_NAMES[2], w[2],
                        vl::W30_NAMES[3], w[3],
                        vl::W30_NAMES[4], w[4],
                        vl::W30_NAMES[5], w[5],
                        vl::W30_NAMES[6], w[6],
                    ),
                    "vk w30 rec (10 s)"
                );
            }
            tracing::info!(
                bg_wait_ms = %format_args!("{bgw:.0}"),
                take_ms = %format_args!("{tk:.0}"),
                pages_ms = %format_args!("{pg:.0}"),
                pages = np,
                bg_pages = bgp,
                read_cpu_ms = %format_args!("{rd:.0}"),
                unch_cpu_ms = %format_args!("{uc:.0}"),
                chg_cpu_ms = %format_args!("{ch:.0}"),
                unch_slots = ucc,
                chg_slots = chc,
                // The per-thread cache XLAT-2 took over from (its field stays
                // for what reads the line).
                xlat = "0/0",
                xlat_owner_changes = xo,
                chg_paths = %paths,
                view_split = %format_args!(
                    "look={:.0}ms cbv={:.0}ms/{} buf={:.0}ms/{} tex={:.0}ms/{} null={:.0}ms/{}",
                    vs[0] as f64 / 1e6,
                    vs[1] as f64 / 1e6, vs[5],
                    vs[2] as f64 / 1e6, vs[6],
                    vs[3] as f64 / 1e6, vs[7],
                    vs[4] as f64 / 1e6, vs[8],
                ),
                outside_ecl_cpu = %format_args!(
                    "rec_reset={r_rst:.0}ms rec_close={r_cls:.0}ms rec_draw={r_drw:.0}ms flt_w={flt_w:.0}ms/{} flt_f={flt_f:.0}ms/{}",
                    fs[2], fs[3]
                ),
                // vk-sync-contention-opt: bg_wait's parts and the syncs
                // whose own take overlapped a bg batch.
                bg_split = %format_args!(
                    "taking={:.0}ms drain={:.0}ms tail={:.0}ms overlapped={}",
                    bs[0] as f64 / 1e6,
                    bs[1] as f64 / 1e6,
                    bs[2] as f64 / 1e6,
                    bs[3]
                ),
                // Settles, slots stored at them, and stored again by a
                // recheck (another thread's write; 0 with the batch off).
                wc_batch = %format_args!("{}/{}/{}", wc[0], wc[1], wc[2]),
                ring_ww = %ring_ww,
                key_big = kb,
                "vk sync_heaps_vk split (10 s totals)"
            );
            // XLAT-2's line (nothing while it was never asked).
            if let Some(x2) = crate::vkdesc::xlat2_line() {
                tracing::info!("xlat2: {x2} (10 s totals)");
            }
            // vk-desc-micro-opt's path meter (`VICTORY_VK_SYNC_PATH_CYC=1`).
            if let Some(c) = crate::vkdesc::sync_cyc_line() {
                tracing::info!("vk sync_cyc (TSC cycles, 10 s): {c}");
            }
            if let Some(w) = crate::vkdesc::sync_why_line() {
                tracing::info!("vk sync_why (slow-path records, 10 s): {w}");
            }
            // B4's line (`VICTORY_VK_GPU_DESC=1`; nothing with it off).
            crate::vkdesc::gpu_log_10s();
            // A6's line (`VICTORY_VK_HW_RT=1`; nothing with it off).
            crate::vkrt::log_10s();
        }
    }
}
