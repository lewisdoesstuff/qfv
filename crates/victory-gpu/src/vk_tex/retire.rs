//! Retirement of dead superseded textures (`VICTORY_VK_TEX_RETIRE_SUPERSEDED=1`,
//! off by default).
//!
//! Run 1624: 226,844 textures made, 247 released by the title, 226,586 live,
//! of them 185k with their whole source covered by newer textures and 145k
//! sampled-only, named by no heap slot and never named at all. The title
//! keeps the resource objects but reuses their memory, so the textures stay
//! in every table walk (residency, the audit) forever.
//!
//! A candidate (the audit's figures, re-checked under the table lock):
//! superseded and covered whole by newer textures, sampled-only, a resource
//! key, not released, not a copy source, no swap in flight, named by no heap
//! slot, and last named at least `VICTORY_VK_TEX_RETIRE_FRAMES` (12; was 600)
//! frames back, or never.
//!
//! **Two phases**, `VICTORY_VK_TEX_RETIRE_LIMBO_MS` apart (below; was one
//! audit period, 5 s):
//!
//! 1. *Unlink* (audit worker): out of the key table, its fast mirror and the
//!    id lookup, so nothing finds it any more. A later lookup of the key
//!    (the title names the resource again) makes a fresh texture from the
//!    title's memory, as for any first use. The Arc is kept (`limbo`), with
//!    its upload backlog.
//! 2. *Check* (the limbo tick or the next audit pass, once it has sat in
//!    limbo for the limbo time): the heap slots that name it are read
//!    again. A descriptor write that found the texture before step 1 (its
//!    Arc held across the write) may have named it meanwhile:
//!    - a fresh texture of the key exists: every slot of the key is
//!      re-pointed at it, the old one goes;
//!    - no fresh one and a slot names it: it goes back into the tables
//!      (`relinked`), and the naming it missed there is made up for
//!      ([`Textures::named`]: a stale one is live again, queued whole; one
//!      held small may grow). `on_named` looks a texture up by id, so it
//!      found nothing in limbo, and a slot that stays names it only once. A
//!      texture the title wrote to in limbo is a stale one by then
//!      ([`Textures::missed`]);
//!    - no slot: it goes.
//!
//! **vk-vram-fast-retire-and-reback** (run 1957, house-pan: ~19.6k dead
//! textures, ~1.5 GB, waited 15-20 s between going unslotted and the image
//! going back: 60 frames of age, up to one audit period for the pass that
//! finds them, a whole period in `limbo` and then the drop). Phase 2 only has
//! to outlast a descriptor write that looked the texture up before phase 1
//! (microseconds, a descheduled writer milliseconds), not a 5 s period: the
//! audit thread now checks `limbo` between passes
//! ([`Textures::retire_limbo_tick`]), each texture once it has sat there
//! `VICTORY_VK_TEX_RETIRE_LIMBO_MS` (default 500; `=0`: at the next pass, as
//! before). The least age is 12 frames, and the audit runs every
//! `VICTORY_VK_AUDIT_MS` (default 2000).
//!
//! "Goes" = into `ready`; each title entry drops a few
//! (`VICTORY_VK_TEX_RETIRE_DROPS`, 64), and the dead-queue drain right after
//! retires them as any texture dropped without a Release: the engine and
//! policy forget it, its source guard and harvest range go, and the image
//! retires after everything submitted so far (a list that still holds the Arc
//! delays it further). The image retire nulls any heap slot that still names
//! the image (the view cache's index) before anything is destroyed, so a
//! descriptor never names a destroyed image.

use super::*;

/// The retire state and counters (a field of [`Textures`]).
#[derive(Default)]
pub(super) struct Retire {
    state: Mutex<State>,
    unlinked: AtomicU64,
    relinked: AtomicU64,
    repointed: AtomicU64,
    dropped: AtomicU64,
    deferred: AtomicU64,
    /// vk-w16b: re-points to a fresh texture held back until the lists in
    /// flight when its views were made are done (of `deferred`).
    gated: AtomicU64,
}

/// One unlinked texture: its upload backlog and when it went into limbo.
type Limbo = (Arc<VkTexture>, Option<BTreeSet<u32>>, std::time::Instant);

#[derive(Default)]
struct State {
    /// Unlinked, not checked yet: the texture, its upload backlog, when.
    limbo: Vec<Limbo>,
    /// Checked: to drop at the title entries.
    ready: Vec<Arc<VkTexture>>,
    /// vk-fix-slot-audit: limbo textures whose slots go to a fresh texture
    /// of their key, by id: `submitted()` read after the fresh texture's
    /// views for those slots were made (`TexCard::prepare_views`); the
    /// re-point waits for it.
    gates: HashMap<TextureId, GpuEpoch>,
}

/// `VICTORY_VK_TEX_RETIRE_PARTIAL` (vk-tex-super-and-res-opt; on, `=0`
/// off, flippable in an in-run A/B; run 1985's A/B by lap with
/// `VICTORY_VK_RES_SKIP_RETIRABLE`: house-fast-l -2.9 ms mean, -12.7 p99,
/// house-fast-r even; run 1982: residency_ms ~1.2 s / 10 s from ~2.4,
/// swaps begun ~1.6k / 10 s from ~5.2k, picture clean): a superseded texture newer ones
/// cover only in part is a candidate too (every other condition the same).
/// Run 1978 (house-pan): the ~4,300 superseded shrinks a 10 s that the
/// residency step began on the title entries (an image made, the kept levels
/// copied, the old one retired) were nearly all of such textures (no slot,
/// covered in part: not this retire's). Retired, a later naming makes a fresh
/// texture from title memory as for any retired key: the part no newer
/// texture covers still holds the old bytes, the rest is the newer ones'
/// (D3D12's rule for an overlapped placed resource).
pub(super) fn partial_on() -> bool {
    crate::toggled!("VICTORY_VK_TEX_RETIRE_PARTIAL", on)
}

/// `VICTORY_VK_TEX_RETIRE_FRAMES` (default 12, was 600): the least age of
/// the last naming of a candidate. A candidate has no heap slot, so nothing
/// samples it until a new descriptor write names its key, which then makes a
/// fresh texture from the title's memory; the age only spares the re-create
/// of a key the title names again at once. The image retires after every
/// list submitted so far (the GPU timeline), whatever the age.
fn min_frames() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_TEX_RETIRE_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(12)
    })
}

/// `VICTORY_VK_TEX_RETIRE_LIMBO_MS` (default 500; 0: the old rule, checked
/// at the next audit pass whatever its time there): how long an unlinked
/// texture sits in limbo before phase 2 checks it.
pub(super) fn limbo_ms() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_TEX_RETIRE_LIMBO_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(500)
    })
}

/// [`limbo_ms`] as a wait (`None`: the old rule).
fn limbo_wait() -> Option<std::time::Duration> {
    let ms = limbo_ms();
    (ms > 0).then(|| std::time::Duration::from_millis(ms))
}

/// `VICTORY_VK_TEX_RETIRE_MAX` (default 32768): textures unlinked per pass.
fn max_per_pass() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_TEX_RETIRE_MAX")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(32768)
    })
}

/// `VICTORY_VK_TEX_RETIRE_DROPS` (default 128, was 64, was 8): textures
/// dropped per title entry (run 1957 retired ~1.8k a second with 128; the
/// production profile of runs 2072..2089 sets 128).
pub(super) fn drops_per_entry() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_TEX_RETIRE_DROPS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(128)
    })
}

/// The candidates among `live` by the audit's `items` (`items[k]` is
/// `live[k]`'s) at clock `now`, at most [`max_per_pass`].
pub(super) fn candidates(
    live: &[Arc<VkTexture>],
    items: &[audit::Item],
    now: u32,
) -> Vec<Arc<VkTexture>> {
    candidates_partial(live, items, now, min_frames(), max_per_pass(), partial_on())
}

pub(super) fn candidates_with(
    live: &[Arc<VkTexture>],
    items: &[audit::Item],
    now: u32,
    min_age: u32,
    max: usize,
) -> Vec<Arc<VkTexture>> {
    candidates_partial(live, items, now, min_age, max, false)
}

/// [`candidates_with`], with `partial`: covered in part is enough
/// ([`partial_on`]).
pub(super) fn candidates_partial(
    live: &[Arc<VkTexture>],
    items: &[audit::Item],
    now: u32,
    min_age: u32,
    max: usize,
    partial: bool,
) -> Vec<Arc<VkTexture>> {
    live.iter()
        .zip(items)
        .filter(|(a, it)| {
            it.superseded
                && (it.covered || partial)
                && it.eligible
                && it.slots == Some(0)
                && a.sampled_only
                && matches!(a.key(), TexKey::Resource(_))
                && a.last().is_none()
                && !a.copy_src.load(Relaxed)
                && it.last_use.is_none_or(|l| {
                    let age = now.wrapping_sub(l);
                    age >= min_age && age <= i32::MAX as u32
                })
        })
        .map(|(a, _)| a.clone())
        .take(max)
        .collect()
}

impl Textures {
    /// One pass (the audit worker, after the audit's reads): checks what the
    /// last pass unlinked, then unlinks `cands`.
    ///
    /// The pass checks all of `limbo`: what is there went in at the last pass
    /// (a period back) or was put back by a check (a fresh texture of its key
    /// being made); the newer unlinks come after the check.
    pub(super) fn retire_pass(&self, card: &dyn TexCard, cands: Vec<Arc<VkTexture>>) {
        self.retire_check(card, None);
        self.retire_unlink(cands);
    }

    /// Between audit passes (the audit thread, every few hundred ms): phase 2
    /// for what has sat in limbo for [`limbo_ms`]. Off with
    /// `VICTORY_VK_TEX_RETIRE_LIMBO_MS=0`. True when something was checked.
    pub(super) fn retire_limbo_tick(&self, card: &dyn TexCard) -> bool {
        match limbo_wait() {
            Some(wait) => self.retire_check(card, Some(wait)),
            None => false,
        }
    }

    /// Phase 2 for what is in `limbo`: all of it (`wait` `None`), or what has
    /// sat there at least `wait`. True when something was checked.
    pub(super) fn retire_check(
        &self,
        card: &dyn TexCard,
        wait: Option<std::time::Duration>,
    ) -> bool {
        let limbo: Vec<Limbo> = {
            let mut s = lock(&self.retire.state);
            if s.limbo.is_empty() {
                return false;
            }
            let all = std::mem::take(&mut s.limbo);
            match wait {
                None => all,
                Some(wait) => {
                    let now = std::time::Instant::now();
                    let (due, keep): (Vec<Limbo>, Vec<Limbo>) = all
                        .into_iter()
                        .partition(|e| now.saturating_duration_since(e.2) >= wait);
                    s.limbo = keep;
                    due
                }
            }
        };
        if limbo.is_empty() {
            return false;
        }
        let keys: Vec<(TexKey, u64)> = limbo.iter().map(|(a, ..)| (a.key(), a.id())).collect();
        let slots = card.slots_naming(&keys);
        let mut ready = Vec::with_capacity(limbo.len());
        let mut back: Vec<Limbo> = Vec::new();
        let again = std::time::Instant::now();
        let mut gates = std::mem::take(&mut lock(&self.retire.state).gates);
        // Limbo textures whose re-point waits for views made now.
        let mut gate_now: Vec<TextureId> = Vec::new();
        for (n, (a, backlog, _)) in limbo.into_iter().enumerate() {
            // Not known (a card that cannot say): as named.
            let named = slots.get(n).is_none_or(|&s| s > 0);
            let key = a.key();
            // The key's texture now, if any (a fresh one, made since).
            let now = {
                let table = lock(&self.table);
                match table.slots.get(&key) {
                    Some(Slot::Ready(f)) => Some(Some(f.clone())),
                    Some(Slot::Creating(_)) => Some(None),
                    None => None,
                }
            };
            match now {
                Some(Some(f)) if Arc::ptr_eq(&f, &a) => {
                    // Back in the table already (not by us).
                    lock(&self.table).limbo.remove(&a.texture_id());
                }
                Some(Some(f)) => {
                    if named {
                        // vk-fix-slot-audit: the fresh texture's views may
                        // be newer than lists in flight that read these
                        // slots: made (if missing) now, and the re-point
                        // waits until what was submitted before is done.
                        let id = a.texture_id();
                        let gated = super::swap_views_first_on()
                            && match gates.get(&id) {
                                Some(&g) if !card.reached(g) => true,
                                Some(_) => {
                                    let cur = f.texture();
                                    card.prepare_views(
                                        key,
                                        cur.image,
                                        &cur.desc,
                                        cur.first_level,
                                        f.twin().is_some(),
                                    ) > 0
                                        && {
                                            gate_now.push(id);
                                            true
                                        }
                                }
                                None => {
                                    let cur = f.texture();
                                    card.prepare_views(
                                        key,
                                        cur.image,
                                        &cur.desc,
                                        cur.first_level,
                                        f.twin().is_some(),
                                    );
                                    gate_now.push(id);
                                    true
                                }
                            };
                        if gated {
                            self.retire.deferred.fetch_add(1, Relaxed);
                            self.retire.gated.fetch_add(1, Relaxed);
                            back.push((a, backlog, again));
                            continue;
                        }
                        gates.remove(&id);
                        card.repoint(key, &f);
                        self.retire.repointed.fetch_add(1, Relaxed);
                    }
                    ready.push(a);
                }
                // A fresh texture is being made: look again a limbo time on.
                Some(None) => {
                    self.retire.deferred.fetch_add(1, Relaxed);
                    back.push((a, backlog, again));
                }
                None if named => {
                    if self.retire_relink(&a, backlog) {
                        self.retire.relinked.fetch_add(1, Relaxed);
                    } else {
                        self.retire.deferred.fetch_add(1, Relaxed);
                        back.push((a, None, again));
                    }
                }
                None => ready.push(a),
            }
        }
        if !ready.is_empty() {
            let mut table = lock(&self.table);
            for a in &ready {
                table.limbo.remove(&a.texture_id());
            }
        }
        if !gate_now.is_empty() {
            let g = card.submitted();
            for id in gate_now {
                gates.insert(id, g);
            }
        }
        let mut s = lock(&self.retire.state);
        s.ready.extend(ready);
        s.limbo.extend(back);
        // Only textures still waiting keep a gate: those put back now and
        // those this check did not reach (a limbo tick takes only the ones
        // due; the rest stay in `limbo` with their gates).
        if !gates.is_empty() {
            let waiting: HashSet<TextureId> =
                s.limbo.iter().map(|(a, ..)| a.texture_id()).collect();
            gates.retain(|id, _| waiting.contains(id));
        }
        s.gates.extend(gates);
        true
    }

    /// Puts `a`, which a slot names, back into the tables if its key is free.
    /// False: the key is taken (the caller keeps it for the next pass).
    fn retire_relink(&self, a: &Arc<VkTexture>, backlog: Option<BTreeSet<u32>>) -> bool {
        let key = a.key();
        let id = a.texture_id();
        {
            let mut table = lock(&self.table);
            if table.slots.contains_key(&key) {
                return false;
            }
            table.slots.insert(key, Slot::Ready(a.clone()));
            self.ids.insert(id, Arc::downgrade(a));
            table.limbo.remove(&id);
            if let Some(b) = backlog {
                table.pending.entry(id).or_default().extend(b);
            }
            self.fast_shard(&key)
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(key, a.clone());
        }
        if self.presence_on.load(Relaxed) {
            lock(&self.resid).recompute.insert(id);
        }
        // `on_named` found nothing while it was in limbo. After `table` is
        // let go: the stale lock comes before it.
        self.named(a);
        true
    }

    /// Phase 1 for `cands`: out of every lookup, into `limbo`.
    fn retire_unlink(&self, cands: Vec<Arc<VkTexture>>) {
        // vk-audit-spike-killer: the table's lock per chunk is held for a
        // few tens of µs (was 1024 textures, each with a fast-mirror write).
        const CHUNK: usize = 256;
        // A swap in flight keeps its texture (looked at outside the table
        // lock; one that starts after this finds no texture at phase 2 and
        // retires its own image). The swaps in flight are read once (was
        // one `resid` lock and walk per candidate: tens of thousands a pass).
        let in_flight: HashSet<TextureId> =
            lock(&self.resid).pending.iter().map(|p| p.id).collect();
        let cands: Vec<Arc<VkTexture>> = cands
            .into_iter()
            .filter(|a| !in_flight.contains(&a.texture_id()))
            .collect();
        let mut out: Vec<Limbo> = Vec::with_capacity(cands.len());
        let at = std::time::Instant::now();
        for chunk in cands.chunks(CHUNK) {
            let mut table = lock(&self.table);
            for a in chunk {
                let key = a.key();
                let ours =
                    matches!(table.slots.get(&key), Some(Slot::Ready(t)) if Arc::ptr_eq(t, a));
                if !ours || a.last().is_some() || a.copy_src.load(Relaxed) || !a.superseded() {
                    continue;
                }
                let id = a.texture_id();
                table.slots.remove(&key);
                self.ids.remove(&id);
                table.limbo.insert(id, Arc::downgrade(a));
                let mut backlog = table.pending.remove(&id);
                // vk-tex-sup-reup-opt: what the frame coalescing holds is
                // backlog too (a relink puts it back into `pending`).
                if let Some(h) = table.held.remove(&id) {
                    backlog.get_or_insert_with(BTreeSet::new).extend(h);
                }
                if let Some(h) = table.homeless.remove(&id) {
                    backlog.get_or_insert_with(BTreeSet::new).extend(h);
                }
                self.fast_shard(&key)
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&key);
                out.push((a.clone(), backlog, at));
            }
        }
        // Their presence work goes (`Resid::forget_presence` for each, under one
        // `resid` lock and one pass over the presence grows).
        if !out.is_empty() {
            let gone: HashSet<TextureId> = out.iter().map(|(a, ..)| a.texture_id()).collect();
            let mut r = lock(&self.resid);
            let mut grows = false;
            for id in &gone {
                r.recompute.remove(id);
                grows |= r.presence_set.remove(id);
                r.shrink_wait.remove(id);
            }
            if grows {
                r.presence_grow.retain(|id| !gone.contains(id));
            }
        }
        self.retire.unlinked.fetch_add(out.len() as u64, Relaxed);
        lock(&self.retire.state).limbo.extend(out);
    }

    /// Drops up to `n` checked textures (a title entry; the drain after it
    /// retires those whose last Arc this was).
    pub(super) fn retire_drops(&self, n: usize) {
        let gone: Vec<Arc<VkTexture>> = {
            let Ok(mut s) = self.retire.state.try_lock() else {
                return;
            };
            if s.ready.is_empty() {
                return;
            }
            let at = s.ready.len().saturating_sub(n);
            s.ready.split_off(at)
        };
        self.retire.dropped.fetch_add(gone.len() as u64, Relaxed);
        // Their gauge entries go with them (as at a Release). Not before: one
        // that waits here may still go stale (`eager_decide_step`).
        for a in &gone {
            if std::mem::take(&mut *lock(&a.stale)) {
                self.counts.stale_now.fetch_sub(1, Relaxed);
            }
        }
        super::res_skip::RETIRED_HELD_SMALL.fetch_add(
            gone.iter().filter(|t| t.held_small.load(Relaxed)).count() as u64,
            Relaxed,
        );
        // vk-wave4: with `vk-dead-drain` running, the drops (and the drain
        // of what they queue) run there, off the title entry.
        if self.drainer.running() {
            self.drainer.drop_later(gone);
        } else {
            drop(gone);
        }
    }

    /// vk-w16b: re-points to a fresh texture held back for their views' gate.
    pub(super) fn retire_gated(&self) -> u64 {
        self.retire.gated.load(Relaxed)
    }

    /// (unlinked, relinked, repointed, dropped, deferred, in limbo, ready).
    pub(super) fn retire_counts(&self) -> [u64; 7] {
        let r = &self.retire;
        let (limbo, ready) = {
            let s = lock(&r.state);
            (s.limbo.len() as u64, s.ready.len() as u64)
        };
        [
            r.unlinked.load(Relaxed),
            r.relinked.load(Relaxed),
            r.repointed.load(Relaxed),
            r.dropped.load(Relaxed),
            r.deferred.load(Relaxed),
            limbo,
            ready,
        ]
    }

    /// The retire line (with the audit line).
    pub(super) fn log_retire(&self, reason: &str) {
        let [
            unlinked,
            relinked,
            repointed,
            dropped,
            deferred,
            limbo,
            ready,
        ] = self.retire_counts();
        tracing::info!(
            reason,
            unlinked,
            relinked,
            repointed,
            dropped,
            deferred,
            limbo,
            ready,
            min_frames = min_frames(),
            "vk texture retire (superseded, VICTORY_VK_TEX_RETIRE_SUPERSEDED=1; totals)"
        );
    }
}
