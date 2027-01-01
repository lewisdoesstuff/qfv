//! Cross-list thread-local cache for resolved graphics and compute pipelines
//! plus their precomputed [`DrawKept`] / [`DispatchFacts`].
//!
//! `VICTORY_VK_PIPE_TLS_CACHE` (default on; `=0` off): a recording's own
//! [`FactsCache`] is cleared at every `Side::begin()`, so every command list
//! previously re-walked `pipeline::draw_facts`, `pipeline::vk_of`,
//! `vkpipe::graphics` (`RecentTicket` 13-atomic seqlock), and
//! `CompilePool::get` for every pipeline it used (~245k graphics asks + ~100k
//! compute asks per 10 s in 4K `city-dense-drive`).
//!
//! Soundness invariants:
//! - Keyed by `(pool_id, pipeline_ptr, targets, ia_rects)` (graphics) or
//!   `(pool_id, pipeline_ptr)` (compute), plus `plan_mode` (whether stage plans
//!   are active).
//! - Validated against `PipeTlsEpoch` captured at `Side::begin()`:
//!   - `pso_gen == crate::pipeline::destroy_gen()`: invalidated immediately if
//!     ANY title PSO object is destroyed (preventing ABA pointer reuse).
//!   - `compile_gen == b.compile.live_gen()`: invalidated immediately if ANY
//!     `VkPipeline` is evicted or superseded by an optimised pipeline.
//!   - `frame.wrapping_sub(entry.frame) < MAX_AGE_FRAMES` (8 frames, matching
//!     `CompilePool`'s `Made::FRAMES = 8`): guarantees `CompilePool::get` is
//!     re-asked at least every 8 frames so `Made::last_used` stays fresh and
//!     no live pipeline can ever be wrongly evicted by age sweeps.

use std::cell::RefCell;

use super::*;

/// Maximum age in frames before a TLS pipeline entry expires and re-asks
/// `CompilePool::get` to refresh `Made::last_used` (matches `Made::FRAMES`).
pub(super) const PIPE_TLS_MAX_AGE: u64 = 8;

/// `VICTORY_VK_PIPE_TLS_CACHE` (default on; `=0` off).
#[inline]
pub(super) fn pipe_tls_on() -> bool {
    #[cfg(test)]
    match TEST_OVERRIDE.load(Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    crate::toggled!("VICTORY_VK_PIPE_TLS_CACHE", on)
}

#[cfg(test)]
pub(super) static TEST_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Epoch snapshot captured once at `Side::begin()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PipeTlsEpoch {
    /// Identity of the `CompilePool` (distinguishes distinct backends in tests).
    pub(super) pool_id: usize,
    /// `crate::pipeline::destroy_gen()` at recording begin.
    pub(super) pso_gen: u64,
    /// `b.compile.live_gen()` at recording begin.
    pub(super) compile_gen: u64,
    /// `b.compile.current_frame()` at recording begin.
    pub(super) frame: u64,
    /// Bit 0 = `stage_plan_on() && !late_tables_on()`.
    pub(super) plan_mode: u8,
}

impl PipeTlsEpoch {
    #[inline]
    pub(super) fn capture(b: &Backend) -> Self {
        let plans = stage_plan_on() && !late_tables_on();
        Self {
            pool_id: std::ptr::from_ref(&b.compile) as usize,
            pso_gen: crate::pipeline::destroy_gen(),
            compile_gen: b.compile.live_gen(),
            frame: b.compile.current_frame(),
            plan_mode: u8::from(plans),
        }
    }

    #[inline]
    fn matches(&self, cached: &Self) -> bool {
        self.pool_id == cached.pool_id
            && self.pso_gen == cached.pso_gen
            && self.compile_gen == cached.compile_gen
            && self.plan_mode == cached.plan_mode
            && self.frame.wrapping_sub(cached.frame) < PIPE_TLS_MAX_AGE
    }
}

const GFX_BUCKETS: usize = 256;
const CMP_BUCKETS: usize = 128;

#[derive(Clone, Copy)]
struct GfxEntry {
    epoch: PipeTlsEpoch,
    pipeline: usize,
    targets: TargetsKey,
    ia_rects: bool,
    facts: DrawKept,
    vk_pipe: Pipeline,
}

#[derive(Clone, Copy)]
struct CmpEntry {
    epoch: PipeTlsEpoch,
    pipeline: usize,
    facts: DispatchFacts,
    vk_pipe: Pipeline,
}

struct TlsCache {
    gfx: Box<[[Option<GfxEntry>; 2]; GFX_BUCKETS]>,
    gfx_next: [u8; GFX_BUCKETS],
    cmp: Box<[[Option<CmpEntry>; 2]; CMP_BUCKETS]>,
    cmp_next: [u8; CMP_BUCKETS],
}

impl TlsCache {
    fn new() -> Self {
        Self {
            gfx: vec![[None; 2]; GFX_BUCKETS]
                .into_boxed_slice()
                .try_into()
                .ok()
                .unwrap_or_else(|| unreachable!()),
            gfx_next: [0; GFX_BUCKETS],
            cmp: vec![[None; 2]; CMP_BUCKETS]
                .into_boxed_slice()
                .try_into()
                .ok()
                .unwrap_or_else(|| unreachable!()),
            cmp_next: [0; CMP_BUCKETS],
        }
    }

    fn get_gfx(
        &self,
        epoch: &PipeTlsEpoch,
        pipeline: usize,
        targets: &TargetsKey,
        ia_rects: bool,
    ) -> Option<(DrawKept, Pipeline)> {
        let bucket = &self.gfx[gfx_bucket(pipeline, targets, ia_rects)];
        for entry in bucket.iter().flatten() {
            if entry.pipeline == pipeline
                && entry.ia_rects == ia_rects
                && entry.targets == *targets
                && epoch.matches(&entry.epoch)
            {
                return Some((entry.facts, entry.vk_pipe));
            }
        }
        None
    }

    fn put_gfx(
        &mut self,
        epoch: PipeTlsEpoch,
        pipeline: usize,
        targets: TargetsKey,
        ia_rects: bool,
        facts: DrawKept,
        vk_pipe: Pipeline,
    ) {
        let idx = gfx_bucket(pipeline, &targets, ia_rects);
        let bucket = &mut self.gfx[idx];
        let entry = GfxEntry {
            epoch,
            pipeline,
            targets,
            ia_rects,
            facts,
            vk_pipe,
        };
        // Update in place if this key already occupies a way, or take an empty/stale way.
        for slot in bucket.iter_mut() {
            let replace = match slot {
                None => true,
                Some(e) => {
                    (e.pipeline == pipeline && e.ia_rects == ia_rects && e.targets == targets)
                        || !epoch.matches(&e.epoch)
                }
            };
            if replace {
                *slot = Some(entry);
                return;
            }
        }
        let way = usize::from(self.gfx_next[idx] & 1);
        self.gfx_next[idx] = self.gfx_next[idx].wrapping_add(1);
        bucket[way] = Some(entry);
    }

    fn get_cmp(&self, epoch: &PipeTlsEpoch, pipeline: usize) -> Option<(DispatchFacts, Pipeline)> {
        let bucket = &self.cmp[cmp_bucket(pipeline)];
        for entry in bucket.iter().flatten() {
            if entry.pipeline == pipeline && epoch.matches(&entry.epoch) {
                return Some((entry.facts, entry.vk_pipe));
            }
        }
        None
    }

    fn put_cmp(
        &mut self,
        epoch: PipeTlsEpoch,
        pipeline: usize,
        facts: DispatchFacts,
        vk_pipe: Pipeline,
    ) {
        let idx = cmp_bucket(pipeline);
        let bucket = &mut self.cmp[idx];
        let entry = CmpEntry {
            epoch,
            pipeline,
            facts,
            vk_pipe,
        };
        for slot in bucket.iter_mut() {
            let replace = match slot {
                None => true,
                Some(e) => e.pipeline == pipeline || !epoch.matches(&e.epoch),
            };
            if replace {
                *slot = Some(entry);
                return;
            }
        }
        let way = usize::from(self.cmp_next[idx] & 1);
        self.cmp_next[idx] = self.cmp_next[idx].wrapping_add(1);
        bucket[way] = Some(entry);
    }

    #[cfg(test)]
    fn clear(&mut self) {
        for b in self.gfx.iter_mut() {
            *b = [None; 2];
        }
        for b in self.cmp.iter_mut() {
            *b = [None; 2];
        }
    }
}

#[inline]
fn gfx_bucket(pipeline: usize, targets: &TargetsKey, ia_rects: bool) -> usize {
    let mut h = (pipeline as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= u64::from(targets.1)
        | (u64::from(targets.2) << 8)
        | (u64::from(targets.3) << 24)
        | (u64::from(ia_rects) << 40);
    for &f in &targets.0[..usize::from(targets.1).min(MAX_COLORS)] {
        h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ u64::from(f);
    }
    h = (h ^ (h >> 29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((h >> 48) as usize) & (GFX_BUCKETS - 1)
}

#[inline]
fn cmp_bucket(pipeline: usize) -> usize {
    let h = (pipeline as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((h >> 49) as usize) & (CMP_BUCKETS - 1)
}

std::thread_local! {
    static TLS: RefCell<Option<TlsCache>> = const { RefCell::new(None) };
}

/// Looks up a graphics pipeline + facts in this thread's cross-list cache.
#[inline]
pub(super) fn get_gfx(
    epoch: &PipeTlsEpoch,
    pipeline: usize,
    targets: &TargetsKey,
    ia_rects: bool,
) -> Option<(DrawKept, Pipeline)> {
    TLS.try_with(|c| {
        let borrow = c.try_borrow().ok()?;
        borrow.as_ref()?.get_gfx(epoch, pipeline, targets, ia_rects)
    })
    .ok()
    .flatten()
}

/// Stores a resolved graphics pipeline + facts in this thread's cross-list cache.
#[inline]
pub(super) fn put_gfx(
    epoch: PipeTlsEpoch,
    pipeline: usize,
    targets: TargetsKey,
    ia_rects: bool,
    facts: DrawKept,
    vk_pipe: Pipeline,
) {
    let _ = TLS.try_with(|c| {
        if let Ok(mut borrow) = c.try_borrow_mut() {
            borrow
                .get_or_insert_with(TlsCache::new)
                .put_gfx(epoch, pipeline, targets, ia_rects, facts, vk_pipe);
        }
    });
}

/// Looks up a compute pipeline + facts in this thread's cross-list cache.
#[inline]
pub(super) fn get_cmp(epoch: &PipeTlsEpoch, pipeline: usize) -> Option<(DispatchFacts, Pipeline)> {
    TLS.try_with(|c| {
        let borrow = c.try_borrow().ok()?;
        borrow.as_ref()?.get_cmp(epoch, pipeline)
    })
    .ok()
    .flatten()
}

/// Stores a resolved compute pipeline + facts in this thread's cross-list cache.
#[inline]
pub(super) fn put_cmp(
    epoch: PipeTlsEpoch,
    pipeline: usize,
    facts: DispatchFacts,
    vk_pipe: Pipeline,
) {
    let _ = TLS.try_with(|c| {
        if let Ok(mut borrow) = c.try_borrow_mut() {
            borrow
                .get_or_insert_with(TlsCache::new)
                .put_cmp(epoch, pipeline, facts, vk_pipe);
        }
    });
}

#[cfg(test)]
pub(super) fn clear_tls() {
    let _ = TLS.try_with(|c| {
        if let Ok(mut borrow) = c.try_borrow_mut()
            && let Some(cache) = borrow.as_mut()
        {
            cache.clear();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn fake_pipe(raw: u64, compute: bool) -> Pipeline {
        Pipeline {
            pipeline: vk::Pipeline::from_raw(raw),
            layout: vk::PipelineLayout::from_raw(raw + 100),
            bind_point: if compute {
                vk::PipelineBindPoint::COMPUTE
            } else {
                vk::PipelineBindPoint::GRAPHICS
            },
            optimised: true,
            push: Default::default(),
            push_bytes: 64,
            robust: false,
            strip_cut: false,
            uav_writes: false,
            has_dynamic_stride: false,
            uses_ray_query: false,
        }
    }

    fn fake_draw_kept(used: u32) -> DrawKept {
        DrawKept::test_stub(used)
    }

    fn fake_dispatch_facts(ticket: u64) -> DispatchFacts {
        DispatchFacts::test_stub(ticket)
    }

    fn base_epoch(frame: u64) -> PipeTlsEpoch {
        PipeTlsEpoch {
            pool_id: 0x1000,
            pso_gen: 1,
            compile_gen: 1,
            frame,
            plan_mode: 1,
        }
    }

    #[test]
    fn vk_cpu_pipe_tls_gfx_hits_and_invalidates_on_every_state_transition() {
        clear_tls();
        let e = base_epoch(100);
        let t1: TargetsKey = ([28, 0, 0, 0, 0, 0, 0, 0], 1, 45, 1);
        let t2: TargetsKey = ([10, 0, 0, 0, 0, 0, 0, 0], 1, 45, 1);
        let pso = 0x7ff0_1000usize;
        let dk1 = fake_draw_kept(0b11);
        let dk2 = fake_draw_kept(0b101);
        let vp1 = fake_pipe(11, false);
        let vp2 = fake_pipe(22, false);

        assert!(get_gfx(&e, pso, &t1, false).is_none());
        put_gfx(e, pso, t1, false, dk1, vp1);
        put_gfx(e, pso, t2, false, dk2, vp2);

        // Both target sets hit cleanly.
        assert_eq!(get_gfx(&e, pso, &t1, false).map(|x| x.1), Some(vp1));
        assert_eq!(get_gfx(&e, pso, &t2, false).map(|x| x.1), Some(vp2));
        // Different ia_rects misses.
        assert!(get_gfx(&e, pso, &t1, true).is_none());
        // Different PSO pointer misses.
        assert!(get_gfx(&e, pso + 0x100, &t1, false).is_none());
        // Within MAX_AGE_FRAMES - 1 still hits.
        let e_near = base_epoch(100 + PIPE_TLS_MAX_AGE - 1);
        assert_eq!(get_gfx(&e_near, pso, &t1, false).map(|x| x.1), Some(vp1));
        // At MAX_AGE_FRAMES expires so CompilePool::get refreshes Made::last_used.
        let e_old = base_epoch(100 + PIPE_TLS_MAX_AGE);
        assert!(get_gfx(&e_old, pso, &t1, false).is_none());
        // Any PSO destruction invalidates immediately.
        let mut e_pso = e;
        e_pso.pso_gen += 1;
        assert!(get_gfx(&e_pso, pso, &t1, false).is_none());
        // Any CompilePool eviction/replacement invalidates immediately.
        let mut e_cmp = e;
        e_cmp.compile_gen += 1;
        assert!(get_gfx(&e_cmp, pso, &t1, false).is_none());
        // Different pool_id invalidates immediately.
        let mut e_pool = e;
        e_pool.pool_id += 8;
        assert!(get_gfx(&e_pool, pso, &t1, false).is_none());
        // Plan mode flip invalidates immediately.
        let mut e_plan = e;
        e_plan.plan_mode = 0;
        assert!(get_gfx(&e_plan, pso, &t1, false).is_none());
    }

    #[test]
    fn vk_cpu_pipe_tls_cmp_hits_and_invalidates_on_every_state_transition() {
        clear_tls();
        let e = base_epoch(50);
        let pso = 0x7ff0_9000usize;
        let df = fake_dispatch_facts(7);
        let vp = fake_pipe(77, true);

        assert!(get_cmp(&e, pso).is_none());
        put_cmp(e, pso, df, vp);
        assert_eq!(get_cmp(&e, pso), Some((df, vp)));

        // Still valid up to MAX_AGE_FRAMES - 1.
        assert_eq!(
            get_cmp(&base_epoch(50 + PIPE_TLS_MAX_AGE - 1), pso),
            Some((df, vp))
        );
        // Expired at MAX_AGE_FRAMES.
        assert!(get_cmp(&base_epoch(50 + PIPE_TLS_MAX_AGE), pso).is_none());
        // Invalidated on pso_gen, compile_gen, pool_id, plan_mode changes.
        let mut bad = e;
        bad.pso_gen += 1;
        assert!(get_cmp(&bad, pso).is_none());
        let mut bad = e;
        bad.compile_gen += 1;
        assert!(get_cmp(&bad, pso).is_none());
        let mut bad = e;
        bad.pool_id += 1;
        assert!(get_cmp(&bad, pso).is_none());
        let mut bad = e;
        bad.plan_mode ^= 1;
        assert!(get_cmp(&bad, pso).is_none());
    }
}
