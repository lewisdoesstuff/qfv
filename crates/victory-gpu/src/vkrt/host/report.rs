//! The builder's memory line and its 10 s line.

use super::*;

impl VkRtManager {
    /// Periodic VRAM accounting for RT acceleration structures and scratch.
    pub(super) fn maybe_log_memory(&self) {
        const INTERVAL_FRAMES: u64 = 250;
        let now = crate::frame::current();
        let last = self.last_log_frame.load(Ordering::Relaxed);
        if now.saturating_sub(last) < INTERVAL_FRAMES {
            return;
        }
        if self
            .last_log_frame
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        let (blas_n, blas_mb, blas_uniq_mb, tlas_n, tlas_mb) = {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            let (mut bn, mut bb, mut ub, mut tn, mut tb) = (0usize, 0u64, 0u64, 0usize, 0u64);
            let mut seen = std::collections::HashSet::with_capacity(map.len());
            for e in map.values() {
                match e.kind {
                    AsKind::Blas => {
                        bn += 1;
                        let sz = e.accel.size();
                        bb += sz;
                        if seen.insert(Arc::as_ptr(&e.accel) as usize) {
                            ub += sz;
                        }
                    }
                    AsKind::Tlas => {
                        tn += 1;
                        tb += e.accel.size();
                    }
                }
            }
            (
                bn,
                bb / (1024 * 1024),
                ub / (1024 * 1024),
                tn,
                tb / (1024 * 1024),
            )
        };
        let (grace_n, grace_b) = {
            let g = self.grace.lock().unwrap_or_else(|e| e.into_inner());
            (g.len(), g.iter().map(|(_, a)| a.size()).sum::<u64>())
        };
        let (pool_n, pool_dev_b, pool_host_b) = {
            let p = self.scratch_pool.lock().unwrap_or_else(|e| e.into_inner());
            let (mut db, mut hb) = (0u64, 0u64);
            for s in p.iter() {
                let (d, h) = s.bytes();
                db += d;
                hb += h;
            }
            (p.len(), db, hb)
        };
        let (stock_dev_b, stock_host_b, stock_n) = self.stock.held();
        tracing::info!(
            frame = now,
            blas_n,
            blas_mb,
            blas_uniq_mb,
            tlas_n,
            tlas_mb,
            grace_n,
            grace_mb = grace_b / (1024 * 1024),
            pool_n,
            pool_dev_mb = pool_dev_b / (1024 * 1024),
            pool_host_mb = pool_host_b / (1024 * 1024),
            stock_n,
            stock_dev_mb = stock_dev_b / (1024 * 1024),
            stock_host_mb = stock_host_b / (1024 * 1024),
            title_freed = STATS[S_EVICT].load(Ordering::Relaxed),
            lru_evicted = self.lru_evicted.load(Ordering::Relaxed),
            lru_cap_mb = Self::lru_cap_now_mb(),
            bvh_hook = crate::bvh_mem::free_hooked(),
            bvh_hook_freed = H16B[H_FREED_N].load(Ordering::Relaxed),
            bvh_hook_freed_mb = H16B[H_FREED_B].load(Ordering::Relaxed) / (1024 * 1024),
            bvh_frees = %format_args!("{:?}", crate::bvh_mem::counters()),
            range_evicted = H16B[H_RANGE_N].load(Ordering::Relaxed),
            range_evicted_mb = H16B[H_RANGE_B].load(Ordering::Relaxed) / (1024 * 1024),
            remap_misses = REMAP_STATS[rt::remap::STAT_REMAP_MISS].load(Ordering::Relaxed),
            remap_active_misses =
                REMAP_STATS[rt::remap::STAT_ACTIVE_MISS].load(Ordering::Relaxed),
            blas_builds = STATS[S_BLAS].load(Ordering::Relaxed),
            tlas_builds = STATS[S_TLAS].load(Ordering::Relaxed),
            "vk RT: memory"
        );
    }

    /// The 10 s line: [`RT10`]'s counters (swapped to 0) and the scratch
    /// chunks allocated, freed and taken from the stock since the last.
    pub(in crate::vkrt) fn log_10s(&self) {
        let c: [u64; R_N] = std::array::from_fn(|i| RT10[i].swap(0, Ordering::Relaxed));
        let tags = victory_vk::desc::heap::accel_tag_counts();
        let ch: [u64; 8] = {
            let now: [u64; 8] = std::array::from_fn(|i| rt::CHUNK_STATS[i].load(Ordering::Relaxed));
            let mut last = self.chunk_last.lock().unwrap_or_else(|e| e.into_inner());
            let d = std::array::from_fn(|i| now[i].saturating_sub(last[i]));
            *last = now;
            d
        };
        let ms = |ns: u64| ns as f64 / 1e6;
        let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
        let (stock_dev, stock_host, stock_n) = self.stock.held();
        let (dkept, dbytes, dused) = self.decode_cache.held();
        let sizes: [u64; 2] = {
            let now: [u64; 2] = std::array::from_fn(|i| rt::SIZES_STATS[i].load(Ordering::Relaxed));
            let mut last = self.sizes_last.lock().unwrap_or_else(|e| e.into_inner());
            let d = std::array::from_fn(|i| now[i].saturating_sub(last[i]));
            *last = now;
            d
        };
        let skipped = STATS[S_SKIPPED].load(Ordering::Relaxed);
        let skip_why: [u64; 12] = std::array::from_fn(|i| SKIP_WHY[i].load(Ordering::Relaxed));
        let skip_why_sum: u64 = skip_why.iter().sum();
        tracing::info!(
            cbs = c[R_CBS],
            ops = c[R_OPS],
            ops_ms = %format_args!("{:.1}", ms(c[R_OPS_NS])),
            blas = %format_args!(
                "new={} inplace={} refit={}",
                c[R_BLAS_NEW], c[R_BLAS_INPLACE], c[R_BLAS_REFIT]
            ),
            title = %format_args!(
                "update={} allow_update={} same_desc={} same_shape={}",
                c[R_T_UPDATE], c[R_T_ALLOW], c[R_SAME_DESC], c[R_SAME_SHAPE]
            ),
            tlas = c[R_TLAS],
            tlas_calls = c[R_TLAS_BATCHES],
            tlas_inplace = c[R_TLAS_INPLACE],
            tlas_refresh = %format_args!(
                "calls={} slots={} err={} tags=set:{}/zero:{}/cleared:{}",
                c[R_REFRESH], c[R_REFRESH_SLOTS], c[R_REFRESH_ERR], tags[0], tags[1], tags[2]
            ),
            remap = %format_args!(
                "made={} reused={} {:.1}ms",
                c[R_REMAP_MADE], c[R_REMAP_REUSED], ms(c[R_REMAP_NS])
            ),
            decode = %format_args!("{} {:.1}ms", c[R_DECODE], ms(c[R_DECODE_NS])),
            as_made = c[R_AS_MADE],
            as_freed = c[R_AS_FREED],
            keep_drop = %format_args!("{} {:.1}ms", c[R_KEEP_DROP], ms(c[R_KEEP_DROP_NS])),
            chunks = %format_args!(
                "alloc={}/{:.0}MB free={}/{:.0}MB reuse={}/{:.0}MB miss=fit:{}/empty:{}",
                ch[0], mb(ch[1]), ch[2], mb(ch[3]), ch[4], mb(ch[5]), ch[6], ch[7]
            ),
            stock = %format_args!(
                "{stock_n}/{:.0}MB+{:.0}MB{}",
                mb(stock_dev),
                mb(stock_host),
                if stock_on() { "" } else { " off" }
            ),
            switches = %format_args!(
                "inplace=1 refit={} remap_cache={} tlas_batch=1 tlas_inplace={} \
                 decode_cache={} skip_same={} sizes_cache={}",
                u8::from(refit_on()),
                u8::from(remap_cache_on()),
                u8::from(tlas_inplace_on()),
                u8::from(super::super::decode::cache_on()),
                u8::from(skip_same_on()),
                u8::from(sizes_cache_on())
            ),
            dcache = %format_args!(
                "hit={} final_hit={} miss={} fallback={} vq={} vq_hybrid={} rehydrate={} kept={}/{:.0}MB/{:.0}MB",
                c[R_DECODE_HIT],
                c[R_DECODE_FINAL_HIT],
                c[R_DECODE_MISS],
                c[R_DECODE_FALLBACK],
                c[R_VQ],
                c[R_VQ_HYBRID],
                c[R_HYBRID_REHYDRATE],
                dkept,
                mb(dbytes),
                mb(dused)
            ),
            skip_same = %format_args!(
                "skipped={} unknown={}",
                c[R_BLAS_SKIP], c[R_SAME_UNKNOWN]
            ),
            sizes = %format_args!("hit={} miss={}", sizes[0], sizes[1]),
            w16a = %format_args!(
                "on={} vq_memo={} decode_bar={} table_bar={} inputs_total=dev:{}/bar:{}/host_fallback:{} ops_adjacent={}",
                u8::from(w16a_opt()),
                c[R_VQ_MEMO],
                c[R_DECODE_BAR],
                c[R_TABLE_BAR],
                rt::INPUT_STATS[0].load(Ordering::Relaxed),
                rt::INPUT_STATS[1].load(Ordering::Relaxed),
                rt::INPUT_STATS[2].load(Ordering::Relaxed),
                c[R_OPS_ADJ]
            ),
            w17a = %format_args!(
                "on={} rt_ops_in={} rt_batches={} rt_ops_merged={}",
                u8::from(w17a_opt()),
                c[R_W17_OPS_IN],
                c[R_W17_BATCHES],
                c[R_W17_MERGED]
            ),
            direct_vb = %format_args!(
                "A_pc={}/{:.0}MB B_section={}/{:.0}MB C_card={}/{:.0}MB unresolved={}",
                c[R_VB_CLASS],
                mb(c[R_VB_CLASS_B]),
                c[R_VB_CLASS + 1],
                mb(c[R_VB_CLASS_B + 1]),
                c[R_VB_CLASS + 2],
                mb(c[R_VB_CLASS_B + 2]),
                c[R_VB_CLASS + 3]
            ),
            tx = %format_args!(
                "seen={} direct={} staged={} missing={}",
                c[R_TX_SEEN],
                c[R_TX_DIRECT],
                c[R_TX_STAGED],
                c[R_TX_MISSING]
            ),
            tx_opt = u8::from(transform_on()),
            flip_non_meshlet = c[R_FLIP_NON_MESHLET],
            skipped = %format_args!(
                "total={} why_sum={} blas={}/{}/{} tlas={}/{}/{} geom={}/{}/{}/{}/{}/{}",
                skipped,
                skip_why_sum,
                skip_why[W_BLAS_EMPTY],
                skip_why[W_BLAS_INACTIVE],
                skip_why[W_BLAS_ERR],
                skip_why[W_TLAS_EMPTY],
                skip_why[W_TLAS_RESOLVE],
                skip_why[W_TLAS_ERR],
                skip_why[W_GEOM_AABB],
                skip_why[W_GEOM_VFMT16],
                skip_why[W_GEOM_VFMT_OTHER],
                skip_why[W_GEOM_IFMT53],
                skip_why[W_GEOM_IFMT_OTHER],
                skip_why[W_GEOM_RESOLVE],
            ),
            remap_misses = %format_args!(
                "10s=miss:{}/mask_cleared:{}/active_miss:{}/null:{} total=miss:{}/mask_cleared:{}/active_miss:{}/null:{}",
                c[R_REMAP_MISS],
                c[R_MASK_CLEARED],
                c[R_ACTIVE_MISS],
                c[R_REMAP_NULL],
                REMAP_STATS[rt::remap::STAT_REMAP_MISS].load(Ordering::Relaxed),
                REMAP_STATS[rt::remap::STAT_MASK_CLEARED].load(Ordering::Relaxed),
                REMAP_STATS[rt::remap::STAT_ACTIVE_MISS].load(Ordering::Relaxed),
                REMAP_STATS[rt::remap::STAT_REMAP_NULL].load(Ordering::Relaxed),
            ),
            compact = %format_args!(
                "on={} q={} done={} saved={:.0}MB(tot={:.0}MB) pend={}",
                u8::from(rt::compact_on()),
                c[R_COMPACT_QUERIED],
                c[R_COMPACT_DONE],
                mb(c[R_COMPACT_SAVED_B]),
                mb(COMPACT_SAVED_TOTAL.load(Ordering::Relaxed)),
                self.compact_queue.lock().unwrap_or_else(|e| e.into_inner()).len(),
            ),
            defrag = %{
                let fills = rt::slab_fills(&self.b.dev);
                let cap: u64 = fills.iter().map(|s| s.cap).sum();
                let used: u64 = fills.iter().map(|s| s.used).sum();
                format!(
                    "on={} slabs={} held={:.0}MB live={:.0}MB moved={} moved_mb={:.0} no_room={} swapped={} dropped={}",
                    u8::from(rt::defrag_on()),
                    fills.len(),
                    mb(cap),
                    mb(used),
                    rt::DEFRAG_STATS[0].load(Ordering::Relaxed),
                    mb(rt::DEFRAG_STATS[1].load(Ordering::Relaxed)),
                    rt::DEFRAG_STATS[2].load(Ordering::Relaxed),
                    DEFRAG_SWAPPED.load(Ordering::Relaxed),
                    MOVES_DROPPED.load(Ordering::Relaxed),
                )
            },
            upkeep = %format_args!(
                "on={} busiest_frame={}blas/{}ktri busy_frames={} put_off=compact:{}/defrag:{}",
                u8::from(upkeep::on()),
                upkeep::BUSIEST[0].swap(0, Ordering::Relaxed),
                upkeep::BUSIEST[1].swap(0, Ordering::Relaxed),
                upkeep::BUSY_FRAMES.swap(0, Ordering::Relaxed),
                upkeep::PUT_OFF[0].swap(0, Ordering::Relaxed),
                upkeep::PUT_OFF[1].swap(0, Ordering::Relaxed),
            ),
            named_after_evict = c[R_NAMED_AFTER_EVICT],
            rebuilt_after_evict = c[R_REBUILT_AFTER_EVICT],
            evict = %format_args!(
                "on={} held={} total=evicted:{}/named:{}/rebuilt:{}/forgotten:{}/no_recipe:{}",
                u8::from(super::super::recipes::rebuild_on()),
                self.evicted.lock().unwrap_or_else(|e| e.into_inner()).len(),
                super::super::recipes::EVICT_STATS[super::super::recipes::E_EVICTED].load(Ordering::Relaxed),
                super::super::recipes::EVICT_STATS[super::super::recipes::E_NAMED].load(Ordering::Relaxed),
                super::super::recipes::EVICT_STATS[super::super::recipes::E_REBUILT].load(Ordering::Relaxed),
                super::super::recipes::EVICT_STATS[super::super::recipes::E_FORGOTTEN].load(Ordering::Relaxed),
                super::super::recipes::EVICT_STATS[super::super::recipes::E_NO_RECIPE].load(Ordering::Relaxed),
            ),
            "vk RT: 10 s"
        );
    }
}
