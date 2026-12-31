//! The release hook's 10 s figures: visits by kind, bytes, times and the
//! textures that upload the most.

use super::*;

#[cfg(test)]
thread_local! {
    /// W42-2: a test's batch size, and its budget (over after this many
    /// batches; `None`: the env's).
    pub(super) static TEX_BATCH_TEST: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    pub(super) static TEX_BUDGET_TEST: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    /// H31: with `TEX_BUDGET_TEST`, a batch starts no more turns once this
    /// many started (`WalkBudget::over_mid`; `None`: never).
    pub(super) static TEX_BUDGET_MID_TEST: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    /// A test's choice of walk (`None`: the env's).
    pub(super) static TEX_PAR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// A test's choice of `VICTORY_VK_TEX_PARK_HOMELESS` (`None`: the env's).
    pub(super) static PARK_HOMELESS_TEST: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    pub(super) static TEX_PAR_THREADS_TEST: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    pub(super) static TEX_PAR_BEGIN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(super) static TEX_EMIT_OVERLAP_TEST: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// Wave 40-5: which of a batch's turns count as big uncached class A
    /// ones (`run_batch_par`): 1 every one, 2 every other one (`None`: the
    /// imports and [`WC_UNNEST_MIN`] say).
    pub(super) static WC_UNNEST_TEST: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    /// Turns this thread took before a batch's pool (Wave 40-5).
    pub(super) static WC_UNNEST_RAN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(super) struct TexHookStats {
    pub(super) calls: AtomicU64,
    pub(super) batches: AtomicU64,
    pub(super) items: AtomicU64,
    pub(super) collect_ns: AtomicU64,
    pub(super) prep_ns: AtomicU64,
    pub(super) emit_ns: AtomicU64,
    pub(super) post_ns: AtomicU64,
    /// The whole walk (either kind), on the submitting thread.
    pub(super) walk_ns: AtomicU64,
    /// vk-tex-hook-round2: textures a walk began (looked up and live), and
    /// the CPU time (summed over every thread) of their turns' parts:
    /// `begin_visit` (of it, the re-arm and the hash plan), the prepare,
    /// and `finish_visit` (the parallel walk only). Items never started
    /// (the ring refused room).
    pub(super) visits: AtomicU64,
    pub(super) begin_cpu_ns: AtomicU64,
    pub(super) rearm_cpu_ns: AtomicU64,
    pub(super) plan_cpu_ns: AtomicU64,
    pub(super) prep_cpu_ns: AtomicU64,
    pub(super) post_cpu_ns: AtomicU64,
    pub(super) unstarted: AtomicU64,
    pub(super) bytes: AtomicU64,
    pub(super) reup_bytes: AtomicU64,
    pub(super) super_bytes: AtomicU64,
    pub(super) hash_skip_bytes: AtomicU64,
    /// Subresource uploads the re-upload hash skipped.
    pub(super) hash_skip_subs: AtomicU64,
    /// Bytes hashed (skipped or uploaded after all).
    pub(super) hashed_bytes: AtomicU64,
    /// W39-1 ([`stream_write`]): re-upload visits not hashed because the
    /// texture's hashes kept finding new bytes, and the bytes they staged.
    pub(super) hash_bypass_n: AtomicU64,
    pub(super) hash_bypass_bytes: AtomicU64,
    /// vk-reup-narrow: bytes read for [`tex::Narrow`] subresources, their
    /// whole size, and the visits made `First` for it.
    pub(super) narrow_bytes: AtomicU64,
    pub(super) narrow_full_bytes: AtomicU64,
    pub(super) narrow_first: AtomicU64,
    /// vk-dirty-stripe-upload: subresources staged in part, the staged
    /// bytes that saved, and changed ones offered but staged whole (dense).
    pub(super) part_subs: AtomicU64,
    pub(super) part_saved: AtomicU64,
    pub(super) part_dense: AtomicU64,
    /// vk-reup-killer: hook uploads by hash mode (`First`, `Fused`,
    /// `CopyOnly`, none).
    pub(super) mode_n: [AtomicU64; 4],
    /// Skipped subresources the staging copy found (ring pieces given back).
    pub(super) after_copy_subs: AtomicU64,
    /// Uploads not hashed because the texture is not sampled-only, the
    /// card wrote it, or its image is on the alias pool.
    pub(super) gate_not_so: AtomicU64,
    pub(super) gate_card_wrote: AtomicU64,
    pub(super) gate_aliased: AtomicU64,
    /// Uploads not hashed because the source is class C (read on the card).
    pub(super) gate_class_c: AtomicU64,
    /// vk-tex-sup-reup-opt: marks of stale textures dropped by the walk
    /// before a turn; turns the frame coalescing put back; bytes staged
    /// for superseded textures whose newer one had the same range and
    /// shape; and for textures flagged superseded at a creation, not yet
    /// by an audit pass.
    pub(super) pre_stale: AtomicU64,
    pub(super) coal_back: AtomicU64,
    pub(super) sup_same_bytes: AtomicU64,
    pub(super) sup_eager_bytes: AtomicU64,
    /// Wave 40-5: turns of big uncached class A textures taken on the
    /// walk's thread before the batch's pool ([`Textures::run_batch_par`]).
    pub(super) wc_unnest: AtomicU64,
    /// W42-2 ([`tex_budget_us`]): walks the budget stopped, and the
    /// textures they left waiting.
    pub(super) budget_stops: AtomicU64,
    pub(super) budget_deferred: AtomicU64,
    /// `VICTORY_VK_TEX_PARK_HOMELESS`: textures parked into `Table::homeless`
    /// this split, and woken from it (by dirty mark or periodic recheck).
    pub(super) homeless_parked: AtomicU64,
    pub(super) homeless_woken: AtomicU64,
    last_ms: AtomicU64,
    pub(super) hot: OnceLock<Mutex<HashMap<u32, HotTex>>>,
}

/// One texture's hook uploads in a 10 s split (the `top=` list).
#[derive(Clone, Debug, Default)]
pub(super) struct HotTex {
    pub(super) bytes: u64,
    /// Uploads that staged something.
    cnt: u32,
    pub(super) w: u32,
    pub(super) h: u32,
    pub(super) m: u32,
    pub(super) dxgi: u32,
    so: bool,
    pub(super) sup: bool,
    unsl: bool,
    /// `SourceClass` index.
    pub(super) class: u8,
    /// Visits by hash mode (`First`, `Fused`, `CopyOnly`, none).
    pub(super) modes: [u32; 4],
    /// Subresources skipped by hash, and of them found by their copy.
    pub(super) skips: u32,
    pub(super) after_copy: u32,
    /// At the last visit: the miss streak, card-written, aliased.
    pub(super) misses: u32,
    cw: bool,
    pub(super) al: bool,
    /// Visits from a dirty mark / from `pending` only.
    pub(super) dirty: u32,
    pub(super) pend: u32,
    /// Stripes changed / compared over its hashed misses.
    pub(super) chg: u64,
    pub(super) tot: u64,
    /// vk-dirty-stripe-upload: subresources staged in part / offered but
    /// staged whole (dense).
    pub(super) part: u32,
    pdense: u32,
    /// W39-1: visits not hashed for [`stream_write`].
    pub(super) bypass: u32,
}

/// What one visit of the hook did, for [`TexHookStats::record_visit`].
pub(super) struct Visit {
    pub(super) bytes: u64,
    pub(super) mode: Option<tex::HashMode>,
    /// Not hashed for [`stream_write`].
    pub(super) bypass: bool,
    pub(super) skips: u32,
    pub(super) after_copy: u32,
    pub(super) dirty: bool,
    pub(super) chg: (u64, u64),
    /// Subresources staged in part, and offered but dense.
    pub(super) part: (u32, u32),
}

pub(super) fn mode_index(m: Option<tex::HashMode>) -> usize {
    match m {
        Some(tex::HashMode::First) => 0,
        Some(tex::HashMode::Fused) => 1,
        Some(tex::HashMode::CopyOnly) => 2,
        None => 3,
    }
}

pub(super) static TEX_HOOK_STATS: TexHookStats = TexHookStats {
    calls: AtomicU64::new(0),
    batches: AtomicU64::new(0),
    items: AtomicU64::new(0),
    collect_ns: AtomicU64::new(0),
    prep_ns: AtomicU64::new(0),
    emit_ns: AtomicU64::new(0),
    post_ns: AtomicU64::new(0),
    walk_ns: AtomicU64::new(0),
    visits: AtomicU64::new(0),
    begin_cpu_ns: AtomicU64::new(0),
    rearm_cpu_ns: AtomicU64::new(0),
    plan_cpu_ns: AtomicU64::new(0),
    prep_cpu_ns: AtomicU64::new(0),
    post_cpu_ns: AtomicU64::new(0),
    unstarted: AtomicU64::new(0),
    bytes: AtomicU64::new(0),
    reup_bytes: AtomicU64::new(0),
    super_bytes: AtomicU64::new(0),
    hash_skip_bytes: AtomicU64::new(0),
    hash_skip_subs: AtomicU64::new(0),
    hashed_bytes: AtomicU64::new(0),
    hash_bypass_n: AtomicU64::new(0),
    hash_bypass_bytes: AtomicU64::new(0),
    narrow_bytes: AtomicU64::new(0),
    narrow_full_bytes: AtomicU64::new(0),
    narrow_first: AtomicU64::new(0),
    part_subs: AtomicU64::new(0),
    part_saved: AtomicU64::new(0),
    part_dense: AtomicU64::new(0),
    mode_n: [const { AtomicU64::new(0) }; 4],
    after_copy_subs: AtomicU64::new(0),
    gate_not_so: AtomicU64::new(0),
    gate_card_wrote: AtomicU64::new(0),
    gate_aliased: AtomicU64::new(0),
    gate_class_c: AtomicU64::new(0),
    pre_stale: AtomicU64::new(0),
    coal_back: AtomicU64::new(0),
    sup_same_bytes: AtomicU64::new(0),
    sup_eager_bytes: AtomicU64::new(0),
    wc_unnest: AtomicU64::new(0),
    budget_stops: AtomicU64::new(0),
    budget_deferred: AtomicU64::new(0),
    homeless_parked: AtomicU64::new(0),
    homeless_woken: AtomicU64::new(0),
    last_ms: AtomicU64::new(0),
    hot: OnceLock::new(),
};

impl TexHookStats {
    /// One visit of `t` (bytes staged, hash mode, skips...).
    pub(super) fn record_visit(&self, t: &VkTexture, cur: &TexImage, v: &Visit) {
        let map = self.hot.get_or_init(|| Mutex::new(HashMap::new()));
        let mut g = lock(map);
        let e = g.entry(t.texture_id().0).or_insert_with(|| HotTex {
            w: cur.desc.extent.width,
            h: cur.desc.extent.height,
            m: cur.desc.mips,
            dxgi: cur.desc.dxgi,
            so: t.sampled_only,
            class: t.class.index() as u8,
            ..HotTex::default()
        });
        if v.bytes > 0 {
            e.bytes += v.bytes;
            e.cnt += 1;
        }
        e.sup = t.superseded();
        e.unsl = t.superseded_unslotted.load(Relaxed);
        e.modes[mode_index(v.mode)] += 1;
        e.skips += v.skips;
        e.after_copy += v.after_copy;
        e.misses = t.hash_misses.load(Relaxed);
        e.cw = card_wrote(t);
        e.al = cur.alias().is_some();
        if v.dirty {
            e.dirty += 1;
        } else {
            e.pend += 1;
        }
        e.chg += v.chg.0;
        e.tot += v.chg.1;
        e.part += v.part.0;
        e.pdense += v.part.1;
        e.bypass += u32::from(v.bypass);
    }

    pub(super) fn maybe_report(&self) {
        static START: OnceLock<std::time::Instant> = OnceLock::new();
        let now = START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_millis() as u64
            + 1;
        let prev = self.last_ms.load(Relaxed);
        if now.saturating_sub(prev) < 10_000 {
            return;
        }
        if self
            .last_ms
            .compare_exchange(prev, now, Relaxed, Relaxed)
            .is_err()
        {
            return;
        }
        let calls = self.calls.swap(0, Relaxed);
        let batches = self.batches.swap(0, Relaxed);
        let items = self.items.swap(0, Relaxed);
        let col = self.collect_ns.swap(0, Relaxed) / 1_000_000;
        let prep = self.prep_ns.swap(0, Relaxed) / 1_000_000;
        let emit = self.emit_ns.swap(0, Relaxed) / 1_000_000;
        let post = self.post_ns.swap(0, Relaxed) / 1_000_000;
        let walk = self.walk_ns.swap(0, Relaxed) / 1_000_000;
        let visits = self.visits.swap(0, Relaxed);
        let begin_cpu = self.begin_cpu_ns.swap(0, Relaxed) / 1_000_000;
        let rearm_cpu = self.rearm_cpu_ns.swap(0, Relaxed) / 1_000_000;
        let plan_cpu = self.plan_cpu_ns.swap(0, Relaxed) / 1_000_000;
        let prep_cpu = self.prep_cpu_ns.swap(0, Relaxed) / 1_000_000;
        let post_cpu = self.post_cpu_ns.swap(0, Relaxed) / 1_000_000;
        let unstarted = self.unstarted.swap(0, Relaxed);
        let rearm_fast = victory_mem::engine::take_rearm_fast_skips();
        let mb = self.bytes.swap(0, Relaxed) >> 20;
        let reup_mb = self.reup_bytes.swap(0, Relaxed) >> 20;
        let sup_mb = self.super_bytes.swap(0, Relaxed) >> 20;
        let hash_skip_mb = self.hash_skip_bytes.swap(0, Relaxed) >> 20;
        let hash_skip_n = self.hash_skip_subs.swap(0, Relaxed);
        let hashed_mb = self.hashed_bytes.swap(0, Relaxed) >> 20;
        let hash_bypass_n = self.hash_bypass_n.swap(0, Relaxed);
        let hash_bypass_mb = self.hash_bypass_bytes.swap(0, Relaxed) >> 20;
        let narrow_mb = self.narrow_bytes.swap(0, Relaxed) >> 20;
        let narrow_full_mb = self.narrow_full_bytes.swap(0, Relaxed) >> 20;
        let narrow_first = self.narrow_first.swap(0, Relaxed);
        let part_n = self.part_subs.swap(0, Relaxed);
        let part_saved_mb = self.part_saved.swap(0, Relaxed) >> 20;
        let part_dense_n = self.part_dense.swap(0, Relaxed);
        let hash_skip_total_n = HASH_SKIP_TOTAL[0].load(Relaxed);
        let hash_skip_total_mb = HASH_SKIP_TOTAL[1].load(Relaxed) >> 20;
        let modes: Vec<u64> = self.mode_n.iter().map(|n| n.swap(0, Relaxed)).collect();
        let after_copy_n = self.after_copy_subs.swap(0, Relaxed);
        let gate_not_so = self.gate_not_so.swap(0, Relaxed);
        let gate_cw = self.gate_card_wrote.swap(0, Relaxed);
        let gate_al = self.gate_aliased.swap(0, Relaxed);
        let gate_cc = self.gate_class_c.swap(0, Relaxed);
        let pre_stale = self.pre_stale.swap(0, Relaxed);
        let coal_back = self.coal_back.swap(0, Relaxed);
        let sup_same_mb = self.sup_same_bytes.swap(0, Relaxed) >> 20;
        let sup_eager_mb = self.sup_eager_bytes.swap(0, Relaxed) >> 20;
        let (wc_scratch_n, wc_scratch_bytes) = victory_vk::tex::take_wc_scratch();
        let wc_unnest_n = self.wc_unnest.swap(0, Relaxed);
        let budget_stops = self.budget_stops.swap(0, Relaxed);
        let budget_deferred = self.budget_deferred.swap(0, Relaxed);
        let homeless_parked = self.homeless_parked.swap(0, Relaxed);
        let homeless_woken = self.homeless_woken.swap(0, Relaxed);
        let (imp_cached, imp_uncached, imp_live) = victory_vk::mem::host_import::uncached_counts();
        let eager = &global().eager;
        let eager_now = [
            eager.staled_retry.load(Relaxed),
            eager.marked.load(Relaxed),
            eager.same_shape.load(Relaxed),
            eager.asked.load(Relaxed),
            eager.staled.load(Relaxed),
            eager.named.load(Relaxed),
            eager.skipped.load(Relaxed),
            eager.reasked.load(Relaxed),
        ];
        static EAGER_LAST: Mutex<[u64; 8]> = Mutex::new([0; 8]);
        let eager_d: [u64; 8] = {
            let mut g = lock(&EAGER_LAST);
            let d = std::array::from_fn(|i| eager_now[i].saturating_sub(g[i]));
            *g = eager_now;
            d
        };
        let mut top: Vec<(u32, HotTex)> = self
            .hot
            .get()
            .map(|m| lock(m).drain().collect())
            .unwrap_or_default();
        top.sort_by_key(|b| std::cmp::Reverse(b.1.bytes));
        // The bytes' prefix as before; then (vk-reup-killer) the source
        // class, visits by hash mode First/Fused/CopyOnly/none, skips (and
        // of them found by the copy), the miss streak, card-written,
        // aliased, dirty/pending visits, stripes changed/compared; (W39-1)
        // visits not hashed for `stream_write`.
        let top_str: Vec<String> = top
            .into_iter()
            .take(8)
            .map(|(id, e)| {
                format!(
                    "#{id}:{}MB({}x,{}x{}m{}f{},so={},sup={},unsl={},c={},hm={}/{}/{}/{},sk={}/{},mi={},cw={},al={},dp={}/{},chg={}/{},pt={}/{},bp={})",
                    e.bytes >> 20,
                    e.cnt,
                    e.w,
                    e.h,
                    e.m,
                    e.dxgi,
                    u8::from(e.so),
                    u8::from(e.sup),
                    u8::from(e.unsl),
                    e.class,
                    e.modes[0],
                    e.modes[1],
                    e.modes[2],
                    e.modes[3],
                    e.skips,
                    e.after_copy,
                    e.misses,
                    u8::from(e.cw),
                    u8::from(e.al),
                    e.dirty,
                    e.pend,
                    e.chg,
                    e.tot,
                    e.part,
                    e.pdense,
                    e.bypass,
                )
            })
            .collect();
        tracing::info!(
            calls,
            batches,
            items,
            collect_ms = col,
            prep_ms = prep,
            emit_ms = emit,
            post_ms = post,
            walk_ms = walk,
            par_begin = tex_par_begin_on(),
            emit_overlap = tex_emit_overlap_on(),
            visits,
            begin_cpu_ms = begin_cpu,
            rearm_cpu_ms = rearm_cpu,
            rearm_fast,
            plan_cpu_ms = plan_cpu,
            prep_cpu_ms = prep_cpu,
            post_cpu_ms = post_cpu,
            unstarted,
            mb,
            reup_mb,
            sup_mb,
            hash_skip_mb,
            hash_skip_n,
            hashed_mb,
            hash_adaptive = stream_write::on(),
            hash_high_chg = stream_write::high_chg_on(),
            hash_bypass_n,
            hash_bypass_mb,
            narrow_mb,
            narrow_full_mb,
            narrow_first,
            part_n,
            part_saved_mb,
            part_dense_n,
            hashed_read_mb = (hashed_mb + narrow_mb).saturating_sub(narrow_full_mb),
            hash_skip_total_n,
            hash_skip_total_mb,
            hm_first = modes[0],
            hm_fused = modes[1],
            hm_copyonly = modes[2],
            hm_none = modes[3],
            after_copy_n,
            gate_not_so,
            gate_cw,
            gate_al,
            gate_cc,
            pre_stale,
            coal_back,
            sup_same_mb,
            sup_eager_mb,
            wc_scratch = class_a_wc_scratch_on(),
            wc_scratch_n,
            wc_scratch_mb = wc_scratch_bytes >> 20,
            wc_unnest_n,
            wc_imports = %format_args!("{imp_uncached}/{}/{imp_live}", imp_cached + imp_uncached),
            eager = %format_args!(
                "on={} marked={} same={} asked={} staled={} staled_retry={} named={} skipped={} reask={} reasked={} queued={} index={} worker={}",
                eager_super::on(),
                eager_d[1],
                eager_d[2],
                eager_d[3],
                eager_d[4],
                eager_d[0],
                eager_d[5],
                eager_d[6],
                eager_super::reask_on(),
                eager_d[7],
                eager.queued(),
                eager.entries.load(Relaxed),
                eager.worker.load(Relaxed)
            ),
            hold = coalesce_hold_on(),
            budget_us = tex_budget_us(),
            budget_defer = %format_args!("{budget_stops}/{budget_deferred}"),
            homeless = %format_args!("park={}/parked={homeless_parked}/woken={homeless_woken}", park_homeless_on()),
            prep_split = %victory_vk::tex::take_prep_split_report(),
            top = %top_str.join(" "),
            "vk tex_hook 10s split"
        );
        clobber::report();
    }
}
