//! Texture residency **mechanism** (S8, accepted 12-02): the policy (which
//! levels a texture should hold, what to evict, use stamps) is
//! `victory_mem::resid::ResidencyPolicy`, CPU-tested in victory-mem. This
//! module carries it out on the card. Package: WP-20b (vk-mem's Sonnet,
//! victory-vk half; L6, L29, L31; review B2b). Design and calls:
//! `victory-notes/vk/wp20b-design-2026-12-02.md` (vk-lead 12-02 and vk-mem's
//! review additions).
//!
//! # One swap, two phases
//!
//! A title's shaders index the descriptor heap by the title's own slot
//! numbers, so **slots never move and an old image is never nulled under a
//! reader.** A grow or a shrink makes a *new image* and re-points the
//! texture's existing slots at it once it is ready:
//!
//! - **Phase 1** ([`Residency::grow`], [`Residency::shrink`]), here:
//!   1. allocate the new image ([`crate::tex::create_levels`]; the arena's
//!      lock, taken outside the submitter's `st`);
//!   2. one [`ItemRunner::run_item`] whose callback records, in order,
//!      `UNDEFINED → GENERAL` of the new image, the old→new copies of every
//!      level both images hold (one barrier, one `vkCmdCopyImage2` per
//!      level), and the uploads of the levels only the new image has, from
//!      title memory (CPU detile into the staging ring, as
//!      [`crate::tex::record_upload`]; a grow only);
//!   3. the ring tickets of those uploads are committed at the epoch
//!      `run_item` returned, `E_copy` (after the call, outside `st`).
//!
//!   The callback runs under `st` and takes no lock the release hook may
//!   not take: the page table and sparse (through `record_upload`) and the
//!   ring are fine; the backend's addr lock, the arena glue's state, the
//!   drain and the table are not. The item is ordered after everything
//!   submitted so far (`after = submitted()`), so the old image's earlier
//!   uploads are in what is copied.
//! - **Phase 2**, a later pass, once `E_copy` has been reached (the caller
//!   checks it; lock-free): the caller swaps the texture's image, calls
//!   `vkdesc::repoint` (which re-decodes every slot that names the texture
//!   against the new image, with fresh views from the [`ViewCache`]), reads
//!   `last = submitted()`, and hands the old image to
//!   [`Residency::retire_replaced`] with it. Lists submitted before the
//!   re-point read the old image, which stays correct for the levels it
//!   holds until `last`.
//!
//! **Batches** (vk-residency-batch, 12-09): phase 1 is split in two so a
//! step can start many swaps with one item. [`Residency::prepare_grow`] (and
//! `prepare_shrink`, `prepare_relocate`) does step 1 only; then
//! [`Residency::begin`] runs step 2 for all the prepared jobs at once (one
//! `st`, one `vkQueueSubmit2`, one barrier for every new image, each job's
//! copies, one emit of every grow's uploads, one closing barrier) and step 3
//! at the one epoch they share. `grow`, `shrink` and `relocate` are a
//! prepare and a one-job `begin`.
//!
//! Shrink is the same scheme with fewer levels in the new image; it
//! replaces this module's first design ("null the dropped levels' slots
//! first"), which would show a wrong picture to a list in flight.
//!
//! Who does what: this module is phase 1 and the old image's retirement. The
//! swap of `VkTexture`'s image, the re-point, the dirty-set rule and the
//! pending list are victory-gpu's `vk_tex` (`Textures::residency_step`).
//! `policy.set_resident` is called by that step at the re-point, not here
//! (the policy must go on saying the old levels until the slots do).
//!
//! # Not done here (and why)
//!
//! - No engine watch or policy entry is made or dropped: the texture keeps
//!   both across swaps, so [`Residency::retire_replaced`] is not
//!   [`crate::tex::retire`].
//! - The creation prelude is not used for the *new* image: it flushes at the
//!   next title release, after the copy; the item transitions it itself. The
//!   *old* image must already have had its creation transition recorded by a
//!   batch: the caller (vk_tex's step) does not start a swap while
//!   `Prelude::queued(old.image)` (it retries next step; any batch flushes the
//!   prelude). A flushed prelude was handed to the card before `queued` said
//!   so, so the item's `after` (read later) covers it. The item never records
//!   the old image's transition itself: taking it out of the prelude raced a
//!   batch's own flush (a list naming the image could run before the item).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use ash::vk;
use victory_mem::GpuEpoch;

use crate::device::Device;
use crate::error::{Error, Result};
use crate::mem::image_arena::ImageArena;
use crate::mem::staging::{StagingRing, Ticket};
use crate::submit::{QueueKind, SubmitHandle};
use crate::tex::{PreparedUpload, Texture};

/// Wave H7a: persistent pool (3 workers on a 12-thread CPU) for `Residency::begin` texture upload
/// staging (replaces `std::thread::scope` which spawned ~2,000 OS threads per
/// 10 s on city-drive, hitting Windows PEB loader lock + `DllMain` every batch).
struct StageBatch {
    ring: usize,
    engine: usize,
    jobs: usize,
    wanted: usize,
    /// The places in `wanted`, in the order they are taken.
    order: usize,
    results: usize,
    len: usize,
    use_gpu_detile: bool,
    next: AtomicUsize,
}

impl StageBatch {
    /// Safety: caller ensures all pointers stay valid until every worker that
    /// observed `st.batch != 0` has exited `drain` (`st.in_flight == 0`).
    unsafe fn run_one(&self, idx: usize) {
        let ring = unsafe { &*(self.ring as *const StagingRing) };
        let engine = unsafe { &*(self.engine as *const victory_mem::Engine) };
        let wanted = unsafe { *(self.wanted as *const usize).add(idx) };
        let (_, p) = unsafe { &*(self.jobs as *const (&Texture, Prepared)).add(wanted) };
        let res = crate::tex::prepare_upload_ring_planned(
            ring,
            engine,
            self.use_gpu_detile,
            &p.new,
            &p.wanted,
            None,
        );
        unsafe {
            *(self.results as *mut Option<Result<PreparedUpload>>).add(idx) = Some(res);
        }
    }

    unsafe fn drain(&self) {
        loop {
            let idx = self.next.fetch_add(1, Ordering::Relaxed);
            if idx >= self.len {
                break;
            }
            unsafe { self.run_one(*(self.order as *const usize).add(idx)) };
        }
    }
}

struct StagePoolState {
    epoch: u64,
    batch: usize,
    in_flight: usize,
}

struct StagePool {
    call_lock: Mutex<()>,
    state: Mutex<StagePoolState>,
    wake: Condvar,
    done_cv: Condvar,
}

/// More jobs than this wake every worker (more than the pool ever has).
const STAGE_WAKES: usize = 64;

/// The title's bytes that a prepared job uploads.
fn title_bytes(p: &Prepared) -> u64 {
    let Some(src) = &p.new.desc.source else {
        return 0;
    };
    (p.wanted.iter())
        .filter_map(|&i| src.subresources.get(i as usize))
        .map(|s| s.1)
        .sum()
}

/// The places of `bytes`, the largest first: the caller sleeps until the last
/// job is done ([`StagePool`]), and a large one begun last is a wait for all of
/// it with the other threads idle. Equal ones stay in order.
fn largest_first(bytes: &[u64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..bytes.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(bytes[i]));
    order
}

fn stage_pool() -> &'static StagePool {
    static POOL: OnceLock<StagePool> = OnceLock::new();
    POOL.get_or_init(|| StagePool {
        call_lock: Mutex::new(()),
        state: Mutex::new(StagePoolState {
            epoch: 0,
            batch: 0,
            in_flight: 0,
        }),
        wake: Condvar::new(),
        done_cv: Condvar::new(),
    })
}

fn ensure_stage_workers() -> &'static StagePool {
    let pool = stage_pool();
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        // `VICTORY_VK_MIP_STAGE_THREADS`; 3 on a 12-thread CPU
        // (`victory_mem::cpu`).
        for wid in 0..victory_mem::cpu::threads(victory_mem::cpu::Pool::MipStage) {
            let _ = std::thread::Builder::new()
                .name(format!("vk-mip-stage-{wid}"))
                .spawn(move || {
                    let pool = stage_pool();
                    let mut seen_epoch = 0u64;
                    loop {
                        let batch_ptr = {
                            let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                            while st.epoch == seen_epoch || st.batch == 0 {
                                st = pool.wake.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                            seen_epoch = st.epoch;
                            st.in_flight += 1;
                            st.batch
                        };
                        struct InFlightGuard(&'static StagePool);
                        impl Drop for InFlightGuard {
                            fn drop(&mut self) {
                                let mut st = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
                                st.in_flight -= 1;
                                if st.in_flight == 0 {
                                    self.0.done_cv.notify_all();
                                }
                            }
                        }
                        let _guard = InFlightGuard(pool);
                        let batch = unsafe { &*(batch_ptr as *const StageBatch) };
                        unsafe { batch.drain() };
                    }
                });
        }
    });
    pool
}

/// Where phase 1's one card item goes: [`SubmitHandle`] in the backend, a
/// one-shot command buffer in the card tests (no `Submitter` there).
pub trait ItemRunner {
    /// `SubmitHandle::submitted()`: the epoch everything handed to the
    /// card so far is in. Takes the submitter's lock.
    fn submitted(&self) -> GpuEpoch;

    /// `SubmitHandle::run_item`: `record` fills a command buffer that runs
    /// once every queue reached `after`; returns the epoch it signals
    /// (`E_copy`). `record` runs under the submitter's lock.
    fn run_item(
        &self,
        after: GpuEpoch,
        record: &mut dyn FnMut(&ash::Device, vk::CommandBuffer),
    ) -> Result<GpuEpoch>;

    /// Like [`Self::run_item`] with `after = GpuEpoch::default()`, returning
    /// an epoch carrying only the lane this item actually ran on (so waiting
    /// for the copy never stalls behind unrelated graphics/compute frames).
    /// Used by immutable mip-streaming uploads (`mips` worker).
    fn run_item_own_lane(
        &self,
        record: &mut dyn FnMut(&ash::Device, vk::CommandBuffer),
    ) -> Result<GpuEpoch> {
        self.run_item(GpuEpoch::default(), record)
    }
}

impl ItemRunner for SubmitHandle {
    fn submitted(&self) -> GpuEpoch {
        SubmitHandle::submitted(self)
    }

    fn run_item(
        &self,
        after: GpuEpoch,
        record: &mut dyn FnMut(&ash::Device, vk::CommandBuffer),
    ) -> Result<GpuEpoch> {
        // The transfer queue: the copies need nothing of the others, and
        // `run_item` moves an item there anyway when its queue holds title work.
        SubmitHandle::run_item(self, QueueKind::Transfer, after, record)
    }

    fn run_item_own_lane(
        &self,
        record: &mut dyn FnMut(&ash::Device, vk::CommandBuffer),
    ) -> Result<GpuEpoch> {
        let queue = self.image_item_queue();
        let (ran_q, value, _full) =
            SubmitHandle::run_item_ex(self, queue, GpuEpoch::default(), record)?;
        let mut own = GpuEpoch::default();
        own.0[ran_q as usize] = value;
        Ok(own)
    }
}

/// Everything grow and shrink touch, borrowed for one call (re-review 2:
/// "Residency lacks handles").
pub struct ResidencyCtx<'a> {
    pub dev: &'a Device,
    pub arena: &'a Arc<Mutex<ImageArena>>,
    pub views: &'a crate::desc::ViewCache,
    /// For the slots a replaced image still names after the re-point (none
    /// if `repoint` took them all; each gets a same-kind null).
    pub heap: &'a crate::desc::Heap,
    pub retire: &'a crate::submit::Retire,
    pub ring: &'a crate::mem::staging::StagingRing,
    pub engine: &'a victory_mem::Engine,
    pub policy: &'a victory_mem::resid::ResidencyPolicy,
    pub run: &'a dyn ItemRunner,
}

/// A swap whose phase 1 has run: the new image exists and its copy and
/// uploads are on the card, signalling `e_copy`. The new image is not
/// visible to any list until the caller's phase 2.
pub struct Swap {
    pub new: Texture,
    /// The epoch the copy item signals: phase 2 waits until every queue has
    /// reached it.
    pub e_copy: GpuEpoch,
    /// Subresources (title numbering) that the new image got from the
    /// *title* (levels only it holds); those it got from the old image are
    /// everything else it holds. For the caller's counters and tests.
    pub uploaded: Vec<u32>,
    /// Subresources `record_upload` returned as not done (card-owned or
    /// unmapped pages, ring full): the new image does not hold their bytes
    /// yet. The caller keeps them as outstanding dirty subresources of the
    /// new image (design call 4), so the release hook uploads them next.
    pub not_done: Vec<u32>,
}

/// Stateless today; kept as the backend's handle (`Backend::residency`) so
/// counters have a home.
pub struct Residency {
    _private: (),
}

impl Residency {
    pub fn new(dev: &Device) -> Result<Residency> {
        let _ = dev;
        Ok(Residency { _private: () })
    }

    /// Phase 1 of a grow: `old` holds levels `old.first_level..`; the new
    /// image holds `first..` (`first < old.first_level`; the policy's
    /// `wanted`). Levels `old.first_level..` are copied on the card, levels
    /// `first..old.first_level` are uploaded from title memory. `old` is not
    /// touched (lists in flight read it).
    pub fn grow(&self, cx: &ResidencyCtx<'_>, old: &Texture, first: u32) -> Result<Swap> {
        let job = self.prepare_grow(cx, old, first)?;
        one(self.begin(cx, vec![(old, job)]))
    }

    /// Phase 1 of a shrink: the new image holds `first..` (`first >
    /// old.first_level`, below the mip tail, as the policy's eviction picks
    /// it): those levels are copied from `old`. Nothing is uploaded. The
    /// bytes freed are `old`'s minus the new image's, once `old` retires.
    pub fn shrink(&self, cx: &ResidencyCtx<'_>, old: &Texture, first: u32) -> Result<Swap> {
        let job = self.prepare_shrink(cx, old, first)?;
        one(self.begin(cx, vec![(old, job)]))
    }

    /// Phase 1 of a move (main 12-04, the arena's drain): a new image with
    /// the same levels in another place; every level is copied from `old`.
    pub fn relocate(&self, cx: &ResidencyCtx<'_>, old: &Texture) -> Result<Swap> {
        let job = self.prepare_relocate(cx, old)?;
        one(self.begin(cx, vec![(old, job)]))
    }

    /// The first half of [`Residency::grow`] (vk-residency-batch): checks
    /// and allocates the new image (the arena's lock; no `st`, no card
    /// item). [`Residency::begin`] runs the item, for any number of jobs.
    pub fn prepare_grow(
        &self,
        cx: &ResidencyCtx<'_>,
        old: &Texture,
        first: u32,
    ) -> Result<Prepared> {
        refuse_usage(old)?;
        if first >= old.first_level {
            return Err(Error::Other(format!(
                "grow of texture {:?} to level {first}: it holds {}.. already",
                old.id, old.first_level
            )));
        }
        let Some(src) = &old.desc.source else {
            return Err(Error::Other(format!(
                "texture {:?} has no title source to grow from",
                old.id
            )));
        };
        // The subresources only the new image holds: levels first..old.first.
        let wanted: Vec<u32> = (0..src.subresources.len() as u32)
            .filter(|i| (first..old.first_level).contains(&(i % old.desc.mips)))
            .collect();
        prepare(cx, old, first, wanted)
    }

    /// The first half of [`Residency::shrink`]: see [`Residency::prepare_grow`].
    pub fn prepare_shrink(
        &self,
        cx: &ResidencyCtx<'_>,
        old: &Texture,
        first: u32,
    ) -> Result<Prepared> {
        refuse_usage(old)?;
        if first <= old.first_level || first >= old.desc.mips {
            return Err(Error::Other(format!(
                "shrink of texture {:?} to level {first}: it holds {}.. of {} levels",
                old.id, old.first_level, old.desc.mips
            )));
        }
        prepare(cx, old, first, Vec::new())
    }

    /// The first half of [`Residency::relocate`]: see [`Residency::prepare_grow`].
    pub fn prepare_relocate(&self, cx: &ResidencyCtx<'_>, old: &Texture) -> Result<Prepared> {
        refuse_usage(old)?;
        prepare(cx, old, old.first_level, Vec::new())
    }

    /// The second half of phase 1 for any number of prepared swaps
    /// (vk-residency-batch): **one** item, so one `st` and one
    /// `vkQueueSubmit2` for all of them (run 1767 / WPR 1763: ~700 items a
    /// second, one per swap, mostly superseded shrinks). The item records one
    /// barrier for every new image (`UNDEFINED → GENERAL`, the old images'
    /// earlier writes made visible), each job's old→new copies, each grow's
    /// uploads, then one barrier for all of it. Every swap shares the item's
    /// epoch as its `E_copy`.
    ///
    /// One result per job, in order. If the item could not go out, every new
    /// image is destroyed at once (none reached the card) and every job gets
    /// the error. A job whose recording failed (an upload's error) gets its
    /// error and its new image is retired at `E_copy`; the others are not
    /// affected. Each `old` must be a different image, with its creation
    /// transition handed to the card (module doc).
    pub fn begin(
        &self,
        cx: &ResidencyCtx<'_>,
        jobs: Vec<(&Texture, Prepared)>,
    ) -> Vec<Result<Swap>> {
        self.begin_with_after(cx, jobs, true)
    }

    /// Like [`Self::begin`], with `wait_submitted = false` for immutable
    /// mip-streaming batches whose source/old images are already complete and
    /// never written by graphics/compute queues.
    pub fn begin_with_after(
        &self,
        cx: &ResidencyCtx<'_>,
        jobs: Vec<(&Texture, Prepared)>,
        wait_submitted: bool,
    ) -> Vec<Result<Swap>> {
        if jobs.is_empty() {
            return Vec::new();
        }
        // Stage uploads OUTSIDE `run_item` (and therefore outside the global
        // submitter lock `sh.st`). `prepare_upload_ring` touches no command
        // buffer, so distinct textures can also be staged in parallel.
        let mut rest: Vec<Vec<u32>> = vec![Vec::new(); jobs.len()];
        let mut failed: Vec<Option<Error>> = vec![None; jobs.len()];
        let wanted_indices: Vec<usize> = jobs
            .iter()
            .enumerate()
            .filter(|(_, (_, p))| !p.wanted.is_empty())
            .map(|(i, _)| i)
            .collect();
        let any_source_bda = wanted_indices.iter().any(|&ji| {
            jobs[ji]
                .1
                .new
                .desc
                .source
                .as_ref()
                .is_some_and(|s| s.source_bda.is_some())
        });
        let use_gpu_detile =
            (!wait_submitted || any_source_bda) && crate::tex::gpu_detile_ready(&cx.dev.device);
        // Zero-copy GPU-detile jobs do no CPU copy/detile (~1-2 us/job), so
        // only wake `StagePool` workers when at least 2 jobs are expected to
        // detile on the CPU.
        let cpu_heavy_jobs = if use_gpu_detile {
            wanted_indices
                .iter()
                .filter(|&&ji| {
                    let d = &jobs[ji].1.new.desc;
                    !(d.image_type != vk::ImageType::TYPE_3D
                        && d.samples == vk::SampleCountFlags::TYPE_1
                        && d.source.as_ref().is_some_and(|s| {
                            s.source_bda.is_some() && matches!(s.tiling, 1 | 2 | 5 | 6 | 9 | 10)
                        }))
                })
                .count()
        } else {
            wanted_indices.len()
        };
        let mut staged: Vec<crate::tex::PreparedUpload> = Vec::with_capacity(wanted_indices.len());
        if wanted_indices.len() >= 2 && cpu_heavy_jobs >= 2 {
            let mut results: Vec<Option<Result<PreparedUpload>>> =
                (0..wanted_indices.len()).map(|_| None).collect();
            let bytes: Vec<u64> = (wanted_indices.iter())
                .map(|&ji| title_bytes(&jobs[ji].1))
                .collect();
            let order = largest_first(&bytes);
            let pool = ensure_stage_workers();
            let _call_guard = pool.call_lock.lock().unwrap_or_else(|e| e.into_inner());
            let batch = StageBatch {
                ring: cx.ring as *const StagingRing as usize,
                engine: cx.engine as *const victory_mem::Engine as usize,
                jobs: jobs.as_ptr() as usize,
                wanted: wanted_indices.as_ptr() as usize,
                order: order.as_ptr() as usize,
                results: results.as_mut_ptr() as usize,
                len: wanted_indices.len(),
                use_gpu_detile,
                next: AtomicUsize::new(0),
            };
            {
                let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                st.batch = &batch as *const StageBatch as usize;
                st.epoch = st.epoch.wrapping_add(1);
                // The caller does one itself: no worker is woken for nothing.
                for _ in 1..wanted_indices.len().min(STAGE_WAKES) {
                    pool.wake.notify_one();
                }
            }
            struct CallerCleanup(&'static StagePool);
            impl Drop for CallerCleanup {
                fn drop(&mut self) {
                    let mut st = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.batch = 0;
                    while st.in_flight > 0 {
                        st = self.0.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                }
            }
            {
                let _cleanup = CallerCleanup(pool);
                // Caller participates as worker #4 so small batches finish immediately
                // even before pool threads wake up.
                unsafe { batch.drain() };
            }
            for (ji, res) in wanted_indices.into_iter().zip(results) {
                match res.expect("every slot filled") {
                    Ok(up) => {
                        rest[ji] = up.uploaded().not_done;
                        staged.push(up);
                    }
                    Err(e) => failed[ji] = Some(e),
                }
            }
        } else {
            for ji in wanted_indices {
                let (_, p) = &jobs[ji];
                match crate::tex::prepare_upload_ring_planned(
                    cx.ring,
                    cx.engine,
                    use_gpu_detile,
                    &p.new,
                    &p.wanted,
                    None,
                ) {
                    Ok(up) => {
                        rest[ji] = up.uploaded().not_done;
                        staged.push(up);
                    }
                    Err(e) => failed[ji] = Some(e),
                }
            }
        }
        let mut tickets: Vec<Ticket> = Vec::new();
        let ran = if wait_submitted {
            // Read before `run_item`: everything handed so far is in what the
            // copies wait for (the item clamps it to what was handed).
            let after = cx.run.submitted();
            cx.run.run_item(after, &mut |d, cb| {
                record_batch(d, cb, &jobs, &staged, &mut tickets)
            })
        } else {
            cx.run
                .run_item_own_lane(&mut |d, cb| record_batch(d, cb, &jobs, &staged, &mut tickets))
        };
        let e_copy = match ran {
            Ok(e) => e,
            Err(e) => {
                // The item did not go out (or the device is lost for good):
                // no new image was used by the card.
                if tickets.is_empty() {
                    for up in staged {
                        up.cancel(cx.ring);
                    }
                } else {
                    cx.ring.cancel(&tickets);
                }
                return jobs
                    .into_iter()
                    .map(|(_, p)| {
                        free_now(cx, p.new);
                        Err(e.clone())
                    })
                    .collect();
            }
        };
        if !tickets.is_empty() {
            cx.ring.commit(&tickets, e_copy);
        }
        jobs.into_iter()
            .zip(rest)
            .zip(failed)
            .map(|(((_, p), rest), failed)| {
                if let Some(e) = failed {
                    // The item went out with whatever was recorded before the
                    // error: the image waits for it.
                    crate::tex::retire_image(
                        p.new, cx.dev, cx.views, cx.heap, cx.arena, cx.retire, e_copy,
                    );
                    return Err(e);
                }
                let uploaded = p.wanted.into_iter().filter(|i| !rest.contains(i)).collect();
                Ok(Swap {
                    new: p.new,
                    e_copy,
                    uploaded,
                    not_done: rest,
                })
            })
            .collect()
    }

    /// A prepared job that will not be begun: its image never reached the
    /// card and is destroyed now.
    pub fn cancel(&self, cx: &ResidencyCtx<'_>, job: Prepared) {
        free_now(cx, job.new);
    }

    /// Phase 2's end: `old` was replaced and re-pointed away from; `last` was
    /// read from `submitted()` after the re-point. Its views go to the retire
    /// queue at `last` (`ViewCache::forget_image`; any slot that still names it
    /// gets a same-kind null first), then the image and its arena place, at
    /// `last`. The engine watch and the policy entry stay (the texture lives).
    pub fn retire_replaced(&self, cx: &ResidencyCtx<'_>, old: Texture, last: GpuEpoch) {
        crate::tex::retire_image(old, cx.dev, cx.views, cx.heap, cx.arena, cx.retire, last);
    }

    pub fn destroy(self, dev: &Device) {
        // Nothing of ours is on the card: no pool, no objects.
        let _ = dev;
    }
}

/// Residency only touches sampled-only textures (WP-M16; `tex::create` does
/// not track the others, and the step refuses them first): a defence in
/// depth, before an image is made or an item run.
fn refuse_usage(old: &Texture) -> Result<()> {
    if crate::tex::residency_eligible(old.desc.usage) {
        return Ok(());
    }
    Err(Error::Other(format!(
        "texture {:?} has a render, depth or storage usage ({:?}): residency never changes its levels",
        old.id, old.desc.usage
    )))
}

/// A swap's first half ([`Residency::prepare_grow`] and the others): the new
/// image for `first..` exists (no card item names it yet) and `wanted` are
/// the subresources it gets from the title. Hand it to [`Residency::begin`]
/// or [`Residency::cancel`]; dropping it leaks the image.
pub struct Prepared {
    pub new: Texture,
    pub wanted: Vec<u32>,
}

/// The one result of a one-job [`Residency::begin`].
fn one(mut r: Vec<Result<Swap>>) -> Result<Swap> {
    debug_assert_eq!(r.len(), 1);
    r.pop()
        .unwrap_or_else(|| Err(Error::Other("no result for the swap".into())))
}

/// Every phase-1's first half: the new image for `first..`.
fn prepare(cx: &ResidencyCtx<'_>, old: &Texture, first: u32, wanted: Vec<u32>) -> Result<Prepared> {
    let new = crate::tex::create_levels(cx.dev, cx.arena, old.id, &old.desc, first)?;
    Ok(Prepared { new, wanted })
}

/// Destroys an image and frees its place now: it never reached the card.
fn free_now(cx: &ResidencyCtx<'_>, t: Texture) {
    // SAFETY: `t` was made by `create_levels` and no submission names it.
    unsafe { cx.dev.device.destroy_image(t.image, None) };
    cx.arena
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .free(&cx.dev.device, t.place);
}

/// What the batch's item records (under the submitter's lock): see the
/// module doc and [`Residency::begin`]. `staged` was already prepared outside
/// the submitter lock.
fn record_batch(
    d: &ash::Device,
    cb: vk::CommandBuffer,
    jobs: &[(&Texture, Prepared)],
    staged: &[crate::tex::PreparedUpload],
    tickets: &mut Vec<Ticket>,
) {
    // Every new image: UNDEFINED -> GENERAL, and everything the old images'
    // earlier writes did, visible to the copies' reads. One barrier.
    let image_barriers: Vec<vk::ImageMemoryBarrier2<'static>> = jobs
        .iter()
        .map(|(_, p)| {
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(crate::tex::image_aspect(p.new.format))
                .base_mip_level(0)
                .level_count(vk::REMAINING_MIP_LEVELS)
                .base_array_layer(0)
                .layer_count(vk::REMAINING_ARRAY_LAYERS);
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::empty())
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(p.new.image)
                .subresource_range(range)
        })
        .collect();
    let memory_barriers = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
    // SAFETY: `cb` is recording, outside a render pass (run_item's contract).
    unsafe {
        d.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default()
                .memory_barriers(&memory_barriers)
                .image_memory_barriers(&image_barriers),
        )
    };

    // Each job's levels both images hold, one region each, all layers.
    let mut regions: Vec<vk::ImageCopy2<'static>> = Vec::new();
    for (old, p) in jobs {
        let new = &p.new;
        let aspect = crate::tex::image_aspect(new.format);
        let three_d = old.desc.image_type == vk::ImageType::TYPE_3D;
        let layers = if three_d { 1 } else { old.desc.layers };
        let from = old.first_level.max(new.first_level);
        regions.clear();
        regions.extend((from..old.desc.mips).map(|level| {
            let at = |v: u32| (v >> level.min(31)).max(1);
            let layers_at = |mip: u32| {
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect)
                    .mip_level(mip)
                    .base_array_layer(0)
                    .layer_count(layers)
            };
            vk::ImageCopy2::default()
                .src_subresource(layers_at(level - old.first_level))
                .dst_subresource(layers_at(level - new.first_level))
                .extent(vk::Extent3D {
                    width: at(old.desc.extent.width),
                    height: at(old.desc.extent.height),
                    depth: at(old.desc.extent.depth),
                })
        }));
        if !regions.is_empty() {
            let info = vk::CopyImageInfo2::default()
                .src_image(old.image)
                .src_image_layout(vk::ImageLayout::GENERAL)
                .dst_image(new.image)
                .dst_image_layout(vk::ImageLayout::GENERAL)
                .regions(&regions);
            // SAFETY: both images are ours and alive until the epoch this
            // item signals (each old one until its `last`); `cb` is recording.
            unsafe { d.cmd_copy_image2(cb, &info) };
        }
    }

    // Emit uploads staged before `run_item`. The uploads' own barriers order
    // them after the copies.
    if !staged.is_empty() {
        crate::tex::emit_uploads(d, cb, staged, tickets);
    }
    // Everything this item wrote, visible to all later commands (the
    // timeline signal orders the other queues).
    let after = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    // SAFETY: `cb` is recording.
    unsafe { d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&after)) };
}

#[cfg(test)]
mod order_tests {
    use super::largest_first;

    /// When the last of `bytes` is done, four threads taking them in `order`.
    fn end(bytes: &[u64], order: &[usize]) -> u64 {
        let mut busy = [0u64; 4];
        for &i in order {
            *busy.iter_mut().min().unwrap() += bytes[i];
        }
        busy.into_iter().max().unwrap()
    }

    #[test]
    fn vk_cpu_stage_order_takes_the_largest_first_each_once() {
        assert_eq!(largest_first(&[]), []);
        assert_eq!(largest_first(&[1, 7, 3, 7]), [1, 3, 2, 0]);
        // A 2048 texture's level behind small ones: it was begun last.
        let mut bytes = vec![0x1_0000u64; 12];
        bytes.push(0x40_0000);
        let asked: Vec<usize> = (0..bytes.len()).collect();
        let order = largest_first(&bytes);
        let mut all = order.clone();
        all.sort_unstable();
        assert_eq!(all, asked);
        assert_eq!(end(&bytes, &asked), 0x43_0000);
        assert_eq!(end(&bytes, &order), 0x40_0000);
    }
}
