//! The worker: complete changes taken in rounds, their images made on one
//! item, shown once the card has reached it.

use super::*;

// ---- the worker -------------------------------------------------------------

/// Starts the worker once.
pub(super) fn worker() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("vk-mips".into())
            .spawn(run_worker);
    });
}

/// A job of a round: one handle's front `Done`, and what its item needs.
pub(super) struct Job {
    pub(super) handle: u64,
    pub(super) done: Done,
    pub(super) shape: Arc<Shape>,
    pub(super) old: Option<Arc<TexImage>>,
    pub(super) id: TextureId,
    pub(super) cpu_read: bool,
    pub(super) shifted: bool,
    range_first: u32,
    view_from: u32,
}

fn run_worker() {
    mark_mips_worker();
    let mut last_line = Instant::now();
    loop {
        if scoped_ceiling_on() {
            victory_mem::ceiling::set_base(1);
        } else {
            victory_mem::ceiling::helper(0);
        }
        // Until work was queued (the flag: set after the queue, under the
        // records' lock, so none is missed), or the line is due.
        {
            let mut flag = WORK_FLAG.lock().unwrap_or_else(|e| e.into_inner());
            while !*flag && last_line.elapsed() < Duration::from_secs(10) {
                flag = WORK
                    .wait_timeout(flag, Duration::from_secs(2))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            }
            *flag = false;
        }
        // W40-1: the pool's evicted blocks freed and its misses' classes
        // made ahead, here rather than on the title's threads.
        pool_service();
        let prio_on = prio::on();
        // H34: a round worth making while the finisher is busy.
        if prio_on {
            coalesce();
        }
        // H34: which handles go first when more wait than a round takes.
        let ranked = if prio_on { rank_queue() } else { None };
        // The round: every handle's front complete change, at most
        // ROUND_CAP (by [`prio::order`] when ranked, else first come).
        let jobs: Vec<Job> = with_mips(|m| take_round(m, prio_on, ranked.as_ref()));
        if last_line.elapsed() >= Duration::from_secs(10) {
            last_line = Instant::now();
            tracing::info!("{}", line());
            tracing::info!("{}", times_line());
            if latency::on() {
                tracing::info!("{}", latency::line());
            }
        }
        if jobs.is_empty() {
            continue;
        }
        round(jobs);
    }
}

/// The most jobs a round takes.
pub(super) const ROUND_CAP: usize = 128;

/// H34 ([`prio`]): the queued handles' tiers, when more wait than a round
/// takes and the card (its residency policy's use stamps) is there: each
/// ready handle's [`prio::Cand`] by handle, and the frame now. Read under
/// the records' shared lock, the stamps after it (the policy's lock is
/// never taken under the records').
fn rank_queue() -> Option<(HashMap<u64, prio::Cand>, u32)> {
    /// A queued handle: its texture (if made), and its [`prio::Cand`]
    /// without the use stamp.
    type Snap = (u64, Option<TextureId>, prio::Cand);
    let snap: Vec<Snap> = with_mips_ref(|m| {
        if m.work.len() <= ROUND_CAP {
            return Vec::new();
        }
        m.work
            .iter()
            .filter_map(|&h| {
                let r = record_ref(m, h).ok()?;
                if r.busy {
                    return None;
                }
                let d = r.ready.front()?;
                let id = r.vk.as_ref().map(|v| v.texture_id());
                Some((
                    h,
                    id,
                    prio::Cand {
                        unshown: id.is_none(),
                        last_use: None,
                        completed: d.completed,
                        cur_first: r.shown.as_ref().map(|s| s.first),
                        target_first: d.first,
                    },
                ))
            })
            .collect()
    });
    if snap.len() <= ROUND_CAP {
        return None;
    }
    let card = super::super::global().card.get()?.clone();
    let ids: Vec<TextureId> = snap.iter().filter_map(|s| s.1).collect();
    let _up = raise_if_mips_worker();
    let mut uses = card.policy().last_uses(&ids).into_iter();
    let now = card.frame();
    drop(_up);
    let (mut hot, mut stale, mut none) = (0, 0, 0);
    let ranks = snap
        .into_iter()
        .map(|(h, id, mut c)| {
            c.last_use = id.and_then(|_| uses.next().flatten());
            if id.is_some() {
                match c.last_use {
                    Some(f) if now.wrapping_sub(f) <= prio::HOT_FRAMES => hot += 1,
                    Some(_) => stale += 1,
                    None => none += 1,
                }
            }
            (h, c)
        })
        .collect();
    prio::note_uses(hot, stale, none);
    Some((ranks, now))
}

/// H34 ([`prio::wait_for`]): waits for more complete changes while the
/// finisher is busy and few wait, or for the finisher's room while its
/// channel is full. Woken by [`wake`] (work queued) and by the finisher at
/// each round's end.
fn coalesce() {
    let Some(pipe) = fast::finisher() else {
        return;
    };
    let start = Instant::now();
    let mut waited = false;
    let mut full = false;
    loop {
        let queued = with_mips_ref(|m| m.work.len());
        let flight = pipe.in_flight();
        let depth = fast::pipe_depth();
        let Some(left) = prio::wait_for(queued, flight, depth, start.elapsed()) else {
            break;
        };
        waited = true;
        full |= flight > depth;
        // The flag is left as it is: set, the next look takes the round.
        let flag = WORK_FLAG.lock().unwrap_or_else(|e| e.into_inner());
        let _ = WORK
            .wait_timeout(flag, left.min(Duration::from_millis(2)))
            .unwrap_or_else(|e| e.into_inner());
    }
    if waited {
        prio::note_coalesced(start.elapsed(), full);
    }
}

/// H34 ([`prio::superseded`]): drops every queued change of `handle` (not
/// busy) when its live successor asks for at least each one's levels, its
/// store holds given back; how many were dropped (0: none, all kept).
pub(super) fn prune_superseded(m: &mut Mips, handle: u64) -> usize {
    let Ok(r) = record_ref(m, handle) else {
        return 0;
    };
    if r.busy || r.successor == 0 {
        return 0;
    }
    let succ = mip_record_ref(m, r.successor).ok().map(|s| s.target);
    if !prio::superseded(succ, r.ready.iter().map(|d| d.first)) {
        return 0;
    }
    let Ok(r) = record(m, handle) else {
        return 0;
    };
    let dropped: Vec<Done> = r.ready.drain(..).collect();
    for d in &dropped {
        if let (Some(name), Some(image)) = (d.name, &d.found) {
            m.store.release(name, image);
        }
    }
    dropped.len()
}

/// The round's jobs, taken from `m.work` (the rest stay queued, in order):
/// with `ranked`, those [`prio::order`] puts first; else first come. With
/// `prio_on`, a superseded handle's changes are dropped ([`prio::superseded`]).
pub(super) fn take_round(
    m: &mut Mips,
    prio_on: bool,
    ranked: Option<&(HashMap<u64, prio::Cand>, u32)>,
) -> Vec<Job> {
    // The queue's live handles with a change to take, in order.
    let mut queue: Vec<u64> = Vec::with_capacity(m.work.len());
    let mut seen = std::collections::HashSet::with_capacity(m.work.len());
    while let Some(handle) = m.work.pop_front() {
        let Ok(r) = record_ref(m, handle) else {
            if prio_on {
                prio::note_gone_queued();
            }
            continue;
        };
        if r.ready.is_empty() {
            continue;
        }
        if r.busy {
            // Its `finish` queues it again.
            continue;
        }
        if prio_on && !seen.insert(handle) {
            continue;
        }
        if prio_on && r.successor != 0 {
            let n = prune_superseded(m, handle);
            prio::note_successor(n == 0);
            if n > 0 {
                prio::note_pruned(n);
                continue;
            }
        }
        queue.push(handle);
    }
    let take: Vec<usize> = match ranked {
        Some((ranks, now)) if queue.len() > ROUND_CAP => {
            let at = Instant::now();
            let cands: Vec<prio::Cand> = queue
                .iter()
                .map(|h| {
                    ranks.get(h).copied().unwrap_or_else(|| {
                        // Queued since the ranks were read: as new.
                        let r = record_ref(m, *h).ok();
                        prio::Cand {
                            unshown: r.is_some_and(|r| r.vk.is_none()),
                            last_use: None,
                            completed: at,
                            cur_first: r.and_then(|r| r.shown.as_ref().map(|s| s.first)),
                            target_first: r
                                .and_then(|r| r.ready.front().map(|d| d.first))
                                .unwrap_or(u32::MAX),
                        }
                    })
                })
                .collect();
            let o = prio::order(&cands, ROUND_CAP, *now, at);
            prio::note_order(&o);
            o.take
        }
        _ => (0..queue.len().min(ROUND_CAP)).collect(),
    };
    let mut jobs = Vec::with_capacity(take.len());
    let mut taken = take.iter().copied().peekable();
    for (i, &handle) in queue.iter().enumerate() {
        if taken.peek() != Some(&i) {
            m.work.push_back(handle);
            continue;
        }
        taken.next();
        let Ok(r) = record(m, handle) else { continue };
        if r.busy {
            // Queued twice and taken already this round.
            continue;
        }
        let Some(shape) = r.shape.clone() else {
            r.ready.clear();
            continue;
        };
        let Some(done) = r.ready.pop_front() else {
            continue;
        };
        r.busy = true;
        r.begun = false;
        let id =
            r.vk.as_ref()
                .map(|v| v.texture_id())
                .unwrap_or_else(|| TextureId(next_id()));
        jobs.push(Job {
            handle,
            done,
            old: r.shown.as_ref().map(|s| s.image.clone()),
            shape,
            id,
            cpu_read: r.range.cpu_read,
            shifted: r.range.shifted,
            range_first: r.range.first,
            view_from: r.range.view_from,
        });
    }
    latency::round(jobs.len(), ROUND_CAP, m.work.len());
    if !m.work.is_empty() {
        // More than a round's worth: the next round at once.
        *WORK_FLAG.lock().unwrap_or_else(|e| e.into_inner()) = true;
    }
    jobs
}

/// A fresh texture id (vk_tex's counter, never reused).
pub(super) fn next_id() -> u32 {
    (super::super::global().next_id.fetch_add(1, Relaxed) + 1) as u32
}

/// One round: the images made, one item for all, its epoch waited for, then
/// each shown.
pub(super) fn round(jobs: Vec<Job>) {
    // No card yet (the backend attaches it at its start): the jobs wait.
    let Some(card) = super::super::global().card.get().cloned() else {
        for j in jobs {
            requeue(j, false);
        }
        std::thread::sleep(Duration::from_millis(20));
        return;
    };
    let mut direct: Vec<(Job, Option<Arc<TexImage>>)> = Vec::new();
    let mut begun: Vec<Job> = Vec::new();
    let mut fakes: Vec<tex::Texture> = Vec::new();
    let mut preps: Vec<Prepared> = Vec::new();
    // vk-w16b: views this round made ahead of its re-points.
    let mut made = 0usize;
    let images_t = timed(Spot::worker_images);
    for mut j in jobs {
        if let Some(found) = j.done.found.clone() {
            direct.push((j, Some(found)));
            continue;
        }
        // A growth none of whose new levels landed whole: the handle keeps
        // showing what it shows (its view clamps to the levels held).
        if j.old.is_some() && j.done.new.0 < j.done.new.1 && j.done.upload.is_empty() {
            direct.push((j, None));
            continue;
        }
        // The source: the region, or for a shifted range its levels put
        // where the full layout has them.
        let source = match (&j.done.region, j.shifted && j.range_first > 0) {
            (Some(mem), true) => retile(&j, mem),
            (Some(mem), false) => Some(mem.clone()),
            (None, _) => None,
        };
        let mut td = j.shape.td.clone();
        if let (Some(src), Some(mem)) = (td.source.as_mut(), &source) {
            src.address = mem.at as u64;
            src.source_bda = (mem.bda != 0 && tex::mips_gpu_detile_on()).then_some(mem.bda);
        }
        if source.is_none() {
            j.done.upload.clear();
        }
        let first = {
            let req = j.done.first.min(td.mips.saturating_sub(1));
            if !j.cpu_read && !j.shifted {
                clamped_first(&td, req, mips_max_dim())
            } else {
                req
            }
        };
        if j.old.as_ref().is_some_and(|o| o.first_level == first) && j.done.upload.is_empty() {
            direct.push((j, None));
            continue;
        }
        let new = match card.handle_image(j.id, &td, first, false) {
            Ok(t) => t,
            Err(e) => {
                let handle = j.handle;
                premise(Premise::Card, || {
                    format!("no image for handle {handle:#x}: {e}")
                });
                direct.push((j, None));
                continue;
            }
        };
        // vk-w16b: the views the show's re-point writes, made now (no
        // texel is read through them before the item has run).
        made += views_first(&*card, j.handle, &new);
        warm_views(j.handle, &j.shape, (j.view_from, j.done.first), &new);
        // What the job's item reads from its old image: the levels the new
        // one keeps. With no old image, this one, which holds none (its
        // first level is past the last: no copy names it).
        let mut fake = placeholder();
        fake.id = j.id;
        fake.format = new.format;
        fake.desc = td.clone();
        fake.first_level = td.mips;
        let wanted = j.done.upload.clone();
        j.done.region = source;
        fakes.push(fake);
        preps.push(Prepared { new, wanted });
        begun.push(j);
    }
    drop(images_t);
    // The images found in the store: shown at once (they are whole and
    // their items ran before they were stored), once the lists in flight
    // when their views were made are done (vk-w16b: [`views_first`]).
    let mut found_made = 0usize;
    for (j, image) in &direct {
        if let Some(i) = image {
            found_made += views_first(&*card, j.handle, i);
        }
    }
    // H36 ([`fast::early_gate_on`]): the round's gate read here, right
    // after its views were made (sound: every list submitted before them is
    // before it), not when the finisher comes to the round; and the found
    // images whose views were made wait for it on the finisher, not here.
    let early = fast::early_gate_on() && fast::finisher().is_some();
    let gate = (early && made + found_made > 0).then(|| {
        let _up = raise_if_mips_worker();
        card.submitted()
    });
    let mut gated: Vec<(Job, Arc<TexImage>)> = Vec::new();
    if found_made > 0 {
        if early {
            MIPS_GATE_WAITS.fetch_add(1, Relaxed);
            MIPS_LATE_VIEWS.fetch_add(found_made as u64, Relaxed);
            let mut rest = Vec::with_capacity(direct.len());
            for (j, image) in direct {
                match image {
                    Some(i) => gated.push((j, i)),
                    None => rest.push((j, None)),
                }
            }
            direct = rest;
        } else {
            let wait_t = timed(Spot::worker_wait);
            gate_wait(&*card, &direct_keys(&direct), found_made);
            drop(wait_t);
        }
    }
    let finish_t = timed(Spot::worker_finish);
    for (j, image) in direct {
        let image = image.map(|i| (i, true));
        finish(j.handle, image, j.done, None);
    }
    drop(finish_t);
    if begun.is_empty() && gated.is_empty() {
        return;
    }
    with_mips(|m| {
        for j in &begun {
            if let Ok(r) = record(m, j.handle) {
                r.begun = true;
            }
        }
    });
    let results = if begun.is_empty() {
        // Only found images to show once the gate is reached: no item.
        Vec::new()
    } else {
        let olds: Vec<Option<Arc<TexImage>>> = begun.iter().map(|j| j.old.clone()).collect();
        let items: Vec<(&tex::Texture, Prepared)> = olds
            .iter()
            .zip(fakes.iter())
            .zip(preps)
            .map(|((old, fake), p)| {
                let old: &tex::Texture = match old {
                    Some(o) => o,
                    None => fake,
                };
                (old, p)
            })
            .collect();
        ITEMS.fetch_add(1, Relaxed);
        let _t = timed(Spot::worker_begin);
        card.swaps_begin_mips(items)
    };
    drop(fakes);
    // The round's second half (the card's epoch, the views' gate, the shows)
    // runs on the finisher while this thread takes the next round
    // ([`fast`]); with `VICTORY_VK_MIPS_FAST_PROMOTE=0`, right here.
    let flight = InFlight {
        begun,
        results,
        made,
        gate,
        gated,
    };
    match fast::finisher() {
        Some(pipe) => {
            if let Some(back) = pipe.send(flight) {
                finish_round(back);
            }
        }
        None => finish_round(flight),
    }
}

/// A round whose item went out: its jobs, the item's results (one a job) and
/// the views made ahead of the re-points.
pub(super) struct InFlight {
    pub(super) begun: Vec<Job>,
    results: Vec<Result<Swap, String>>,
    pub(super) made: usize,
    /// H36 ([`fast::early_gate_on`]): the gate read on the worker right
    /// after the round's views were made; `None`: read here (or no views).
    pub(super) gate: Option<GpuEpoch>,
    /// H36: found images whose views the round made, shown once `gate` is
    /// reached (before the item's epoch).
    gated: Vec<(Job, Arc<TexImage>)>,
}

/// The round's second half: waits for the item's epoch (and the views' gate),
/// then shows each job's image. Jobs of a round are shown together, in the
/// order the rounds went out.
pub(super) fn finish_round(flight: InFlight) {
    let InFlight {
        begun,
        results,
        made,
        gate: early,
        gated,
    } = flight;
    let Some(card) = super::super::global().card.get().cloned() else {
        // Not reachable (the first half ran with the card): shown as nothing.
        for j in begun.into_iter().chain(gated.into_iter().map(|g| g.0)) {
            finish(j.handle, None, j.done, None);
        }
        return;
    };
    if !gated.is_empty() {
        // H36: the found images first, at the gate read after their views.
        let wait_t = timed(Spot::worker_wait);
        if let Some(g) = early {
            wait_gate(&*card, g, gated.len());
        }
        // A slot that named one of them meanwhile may want a view made now
        // (as for the item's jobs below).
        let late: usize = gated
            .iter()
            .map(|(j, i)| views_first(&*card, j.handle, i))
            .sum();
        if late > 0 {
            let keys: Vec<u64> = gated.iter().map(|(j, _)| j.handle).collect();
            gate_wait(&*card, &keys, late);
        }
        drop(wait_t);
        let _finish_t = timed(Spot::worker_finish);
        for (j, image) in gated {
            finish(j.handle, Some((image, true)), j.done, None);
        }
    }
    if begun.is_empty() {
        return;
    }
    let wait_t = timed(Spot::worker_wait);
    // The latest epoch of the round: every image of it is written once the
    // card has reached it. vk-w16b: and, when the round made views for its
    // re-points, every list submitted before they were made is done
    // ([`views_first`]: read after them; no wait of its own). H36: read on
    // the worker right after the views (`early`), else here.
    let gate = (made > 0).then(|| {
        MIPS_VIEWS_GATED.fetch_add(begun.len() as u64, Relaxed);
        MIPS_VIEWS_MADE.fetch_add(made as u64, Relaxed);
        early.unwrap_or_else(|| card.submitted())
    });
    let until: Option<GpuEpoch> = results
        .iter()
        .flatten()
        .map(|s| s.e_copy)
        .chain(gate)
        .reduce(|a, b| a.max(&b));
    let mut wait_timed_out = false;
    if let Some(e) = until {
        let start = Instant::now();
        while !card.wait_reached(e, 100_000_000) {
            if start.elapsed() > Duration::from_secs(10) {
                premise(Premise::Card, || {
                    "the card did not reach a mip item's epoch in 10 s: its images are shown anyway"
                        .into()
                });
                wait_timed_out = true;
                break;
            }
        }
    }
    drop(wait_t);
    // vk-w16b: a slot that named a handle while the round waited may want a
    // view made now; if so, one more gate before any of the shows.
    let late: usize = begun
        .iter()
        .zip(&results)
        .filter_map(|(j, r)| {
            r.as_ref()
                .ok()
                .map(|s| views_first(&*card, j.handle, &s.new))
        })
        .sum();
    if late > 0 {
        let wait_t = timed(Spot::worker_wait);
        let keys: Vec<u64> = begun.iter().map(|j| j.handle).collect();
        gate_wait(&*card, &keys, late);
        drop(wait_t);
    }
    let _finish_t = timed(Spot::worker_finish);
    for (mut j, result) in begun.into_iter().zip(results) {
        // Safety net: if `wait_reached` timed out after 10 s, never return a
        // Vulkan `MipsBlock` to its slab free list while the GPU could still be
        // reading its BDA — defer its drop to `Submitter::retire` at `until`.
        if wait_timed_out
            && let Some(e) = until
            && j.done.region.as_ref().is_some_and(|m| m.slab.is_some())
            && let Some(mem) = j.done.region.take()
        {
            card.retire_after(e, Box::new(mem));
        }
        match result {
            Ok(swap) => {
                UPLOADED_SUBS.fetch_add(swap.uploaded.len() as u64, Relaxed);
                if !swap.not_done.is_empty() && j.done.tries < 8 {
                    // The ring was full: the item again, later.
                    RETRIES.fetch_add(1, Relaxed);
                    retire_now(swap.new);
                    requeue(j, true);
                    std::thread::sleep(Duration::from_millis(2));
                    continue;
                }
                let whole = swap.not_done.is_empty() && j.done.missing == 0;
                let cpu = (j.cpu_read && j.done.new.0 == 0)
                    .then(|| {
                        j.done
                            .region
                            .as_ref()
                            .and_then(|mem| level0_image(&j.shape, mem))
                    })
                    .flatten();
                let mut image = swap.new;
                image.desc.source = None;
                let image = TexImage::new(image, super::super::global().dead.clone());
                image.replace_later();
                finish(j.handle, Some((image, whole)), j.done, cpu);
            }
            Err(e) => {
                let (handle, change) = (j.handle, j.done.id);
                premise(Premise::Card, || {
                    format!("the item of handle {handle:#x}'s change {change} failed: {e}")
                });
                finish(j.handle, None, j.done, None);
            }
        }
    }
}

/// A texture to stand in a moved-out job (never used).
pub(super) fn placeholder() -> tex::Texture {
    tex::Texture {
        id: TextureId(0),
        image: vk::Image::null(),
        format: vk::Format::UNDEFINED,
        desc: tex::TextureDesc {
            dxgi: 0,
            image_type: vk::ImageType::TYPE_2D,
            extent: vk::Extent3D::default(),
            mips: 1,
            layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage: vk::ImageUsageFlags::empty(),
            source: None,
        },
        place: victory_vk::mem::image_arena::ImagePlace {
            memory: vk::DeviceMemory::null(),
            offset: 0,
            size: 0,
            block: 0,
        },
        first_level: 0,
    }
}

/// An image of ours no item names: to the dead queue as a replaced one.
fn retire_now(t: tex::Texture) {
    let image = TexImage::new(t, super::super::global().dead.clone());
    image.replace_later();
    drop(image);
}

/// The job's change goes back to the front of its handle's queue (`tried`:
/// its item ran and is to run again). Released meanwhile: a found image's
/// hold goes.
fn requeue(mut j: Job, tried: bool) {
    if tried {
        j.done.tries += 1;
    }
    with_mips(|m| {
        let Mips {
            entries,
            store,
            work,
            ..
        } = m;
        match record_in(entries, j.handle) {
            Ok(r) => {
                r.busy = false;
                r.begun = false;
                r.ready.push_front(j.done);
                work.push_back(j.handle);
            }
            Err(_) => {
                if let (Some(name), Some(found)) = (j.done.name, &j.done.found) {
                    store.release(name, found);
                }
            }
        }
    });
    wake();
}

/// A shifted range's levels detiled by the shifted layout and put back by
/// the full one into a region of their own.
fn retile(j: &Job, mem: &Arc<Memory>) -> Option<Arc<Memory>> {
    let (Some((shifted, _)), Some(full)) = (&j.shape.shifted, &j.shape.layout) else {
        return None;
    };
    let out = Memory::new(full.size as usize)?;
    let (mips, _) = levels_slices(&j.shape);
    let first = j.range_first;
    let eb = full.desc.element_bytes as usize;
    // SAFETY: every read into `mem` has landed (the change is complete) and
    // `out` is ours alone.
    let (src, dst) = unsafe { (mem.bytes(), out.bytes_mut()) };
    if src.len() < shifted.size as usize {
        return None;
    }
    for &sub in &j.done.upload {
        let (slice, level) = (sub / mips, sub % mips);
        let Some(m) = full.mips.get(level as usize) else {
            continue;
        };
        let row = m.width as usize * eb;
        let depth_pitch = row * m.height as usize;
        let mut linear = vec![0u8; depth_pitch * m.depth.max(1) as usize];
        let from = shifted.detile(src, level - first, slice, &mut linear, row, depth_pitch);
        let to = from.and_then(|()| full.tile(dst, level, slice, &linear, row, depth_pitch));
        if let Err(e) = to {
            let handle = j.handle;
            premise(Premise::Place, || {
                format!(
                    "handle {handle:#x}: level {level} of slice {slice} not put back from its shifted range: {e:?}"
                )
            });
        }
    }
    Some(out)
}

/// Level 0 of the range's image as a plain image, slices in order.
fn level0_image(shape: &Shape, mem: &Memory) -> Option<CpuImage> {
    let layout = shape.layout.as_ref()?;
    // SAFETY: every read into `mem` has landed.
    let bytes = unsafe { mem.bytes() };
    image_of(layout, bytes, 0)
}

/// Level `level` of a console image `bytes` (laid out by `layout`) as a
/// plain image: tight rows of elements, slices (or a volume's depth) in
/// order.
pub(super) fn image_of(
    layout: &victory_formats::texture::Layout,
    bytes: &[u8],
    level: u32,
) -> Option<CpuImage> {
    let m = layout.mips.get(level as usize)?;
    let eb = layout.desc.element_bytes as usize;
    let row = m.width as usize * eb;
    let three_d = layout.desc.dimension == victory_formats::texture::Dimension::Tex3d;
    let depth = if three_d {
        m.depth.max(1)
    } else {
        layout.slices.max(1)
    };
    let slice_bytes = row * m.height as usize;
    let mut out = vec![0u8; slice_bytes * depth as usize];
    if three_d {
        layout
            .detile(bytes, level, 0, &mut out, row, slice_bytes)
            .ok()?;
    } else {
        for slice in 0..depth {
            let at = slice as usize * slice_bytes;
            layout
                .detile(
                    bytes,
                    level,
                    slice,
                    &mut out[at..at + slice_bytes],
                    row,
                    slice_bytes,
                )
                .ok()?;
        }
    }
    Some(CpuImage {
        bytes: out.into(),
        width: (layout.desc.width >> level).max(1),
        height: (layout.desc.height >> level).max(1),
        depth,
        row_bytes: row as u32,
        rows: m.height,
    })
}

/// The worker's end of a job: `image` (and whether it is whole) is the
/// handle's from now on, its `VkTexture` made or swapped under the handles'
/// lock, its slots re-pointed after. With no image the change is dropped
/// (the handle shows what it showed).
pub(super) fn finish(
    handle: u64,
    image: Option<(Arc<TexImage>, bool)>,
    done: Done,
    cpu: Option<CpuImage>,
) {
    let mut repoint: Option<Arc<VkTexture>> = None;
    let mut old: Option<Arc<TexImage>> = None;
    // With [`split`] on, the swap of an existing texture's image is made
    // after the records' lock (its `cur` lock waits for the lists that read
    // it). The worker alone shows images, one job a handle at a time, and
    // a released handle's texture is let go as the re-point after it.
    let mut swap: Option<(Arc<VkTexture>, Arc<TexImage>)> = None;
    let mut more = false;
    let split = split();
    with_mips(|m| {
        let Mips {
            entries,
            store,
            work,
            ..
        } = m;
        let Ok(r) = record_in(entries, handle) else {
            // Released meanwhile: a found image's hold goes.
            if let (Some(name), Some(found)) = (done.name, &done.found) {
                store.release(name, found);
            }
            return;
        };
        r.busy = false;
        r.begun = false;
        if !r.ready.is_empty() {
            work.push_back(handle);
            more = true;
        }
        if let Some(cpu) = cpu {
            r.cpu_image = Some(cpu);
        }
        let Some((image, whole)) = image else {
            if let (Some(name), Some(found)) = (done.name, &done.found) {
                store.release(name, found);
            }
            return;
        };
        let found = done.found.is_some();
        // A found image the handle shows already: the change's hold goes,
        // unless the handle shows it under no name (lent by [`succeed`]):
        // then the hold is the handle's from now on.
        if found
            && let Some(s) = r.shown.as_mut()
            && Arc::ptr_eq(&s.image, &image)
        {
            match (s.name, done.name) {
                (None, Some(name)) => {
                    s.name = Some(name);
                    s.whole = true;
                }
                (_, Some(name)) => store.release(name, &image),
                (_, None) => {}
            }
            return;
        }
        let whole = whole
            && (found
                || done.new.0 <= done.first
                    && (done.new.1 >= r.shape.as_ref().map_or(0, |s| s.td.mips)
                        || r.shown.as_ref().is_some_and(|s| s.whole)));
        let name = if found {
            done.name
        } else {
            match done.name {
                Some(n) if whole => {
                    let bytes = image.place.size;
                    store.enter(n, r.key, &image, bytes).then_some(n)
                }
                _ => None,
            }
        };
        let before = r.shown.replace(Shown {
            first: done.first,
            image: image.clone(),
            name,
            whole,
        });
        if let Some(b) = before {
            if let Some(n) = b.name {
                store.release(n, &b.image);
            }
            old = Some(b.image);
        }
        SHOWS.fetch_add(1, Relaxed);
        match &r.vk {
            Some(vk) if split => {
                swap = Some((vk.clone(), image));
                repoint = Some(vk.clone());
            }
            Some(vk) => {
                old = Some(vk.show(image));
                repoint = Some(vk.clone());
            }
            None => {
                // The first image: the texture enters the table under the
                // lock, so a release ([`unlist`]) after it takes it out.
                let vk = handle_texture(TexKey::Handle(handle), image);
                super::super::global().handle_insert(TexKey::Handle(handle), &vk);
                r.vk = Some(vk.clone());
                repoint = Some(vk);
            }
        }
    });
    if more {
        wake();
    }
    let replaced = swap.map(|(vk, image)| vk.show(image));
    if let Some(vk) = repoint
        && let Some(card) = super::super::global().card.get()
    {
        let _t = timed(Spot::worker_repoint);
        card.repoint(TexKey::Handle(handle), &vk);
        if let Some(ref old_img) = replaced {
            super::super::adopt_keep_if_queued(TexKey::Handle(handle), old_img);
        }
    }
    drop(replaced);
    drop(old);
    latency::note(done.asked, done.completed);
    drop(done);
}
