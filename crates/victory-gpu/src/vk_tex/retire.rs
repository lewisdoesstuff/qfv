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
//! slot, and last named at least `VICTORY_VK_TEX_RETIRE_FRAMES` (600) frames
//! back, or never.
//!
//! **Two phases, one audit period apart** (5 s by default):
//!
//! 1. *Unlink* (audit worker): out of the key table, its fast mirror and the
//!    id lookup, so nothing finds it any more. A later lookup of the key
//!    (the title names the resource again) makes a fresh texture from the
//!    title's memory, as for any first use. The Arc is kept (`limbo`), with
//!    its upload backlog.
//! 2. *Check* (the next audit pass): the heap slots that name it are read
//!    again. A descriptor write that found the texture before step 1 (its
//!    Arc held across the write) may have named it meanwhile:
//!    - a fresh texture of the key exists: every slot of the key is
//!      re-pointed at it, the old one goes;
//!    - no fresh one and a slot names it: it goes back into the tables
//!      (`relinked`), unchanged;
//!    - no slot: it goes.
//!
//! "Goes" = into `ready`; each title entry drops a few
//! (`VICTORY_VK_TEX_RETIRE_DROPS`, 8), and the dead-queue drain right after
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
}

#[derive(Default)]
struct State {
    /// Unlinked at the last pass: the texture and its upload backlog.
    limbo: Vec<(Arc<VkTexture>, Option<BTreeSet<u32>>)>,
    /// Checked: to drop at the title entries.
    ready: Vec<Arc<VkTexture>>,
}

/// `VICTORY_VK_TEX_RETIRE_SUPERSEDED=1` (read once; off by default).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_TEX_RETIRE_SUPERSEDED").is_ok_and(|v| v == "1"))
}

/// `VICTORY_VK_TEX_RETIRE_FRAMES` (default 600): the least age of the last
/// naming of a candidate.
fn min_frames() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_TEX_RETIRE_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(600)
    })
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

/// `VICTORY_VK_TEX_RETIRE_DROPS` (default 8): textures dropped per title entry.
pub(super) fn drops_per_entry() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_TEX_RETIRE_DROPS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(8)
    })
}

/// The candidates among `live` by the audit's `items` (`items[k]` is
/// `live[k]`'s) at clock `now`, at most [`max_per_pass`].
pub(super) fn candidates(
    live: &[Arc<VkTexture>],
    items: &[audit::Item],
    now: u32,
) -> Vec<Arc<VkTexture>> {
    candidates_with(live, items, now, min_frames(), max_per_pass())
}

pub(super) fn candidates_with(
    live: &[Arc<VkTexture>],
    items: &[audit::Item],
    now: u32,
    min_age: u32,
    max: usize,
) -> Vec<Arc<VkTexture>> {
    live.iter()
        .zip(items)
        .filter(|(a, it)| {
            it.superseded
                && it.covered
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
    pub(super) fn retire_pass(&self, card: &dyn TexCard, cands: Vec<Arc<VkTexture>>) {
        self.retire_check(card);
        self.retire_unlink(cands);
    }

    /// Phase 2 for everything in `limbo`.
    fn retire_check(&self, card: &dyn TexCard) {
        let limbo = std::mem::take(&mut lock(&self.retire.state).limbo);
        if limbo.is_empty() {
            return;
        }
        let keys: Vec<(TexKey, u64)> = limbo.iter().map(|(a, _)| (a.key(), a.id())).collect();
        let slots = card.slots_naming(&keys);
        let mut ready = Vec::with_capacity(limbo.len());
        let mut back = Vec::new();
        for (n, (a, backlog)) in limbo.into_iter().enumerate() {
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
                    // Back in the table already (not by us): nothing to do.
                }
                Some(Some(f)) => {
                    if named {
                        card.repoint(key, &f);
                        self.retire.repointed.fetch_add(1, Relaxed);
                    }
                    ready.push(a);
                }
                // A fresh texture is being made: look again next pass.
                Some(None) => {
                    self.retire.deferred.fetch_add(1, Relaxed);
                    back.push((a, backlog));
                }
                None if named => {
                    if self.retire_relink(&a, backlog) {
                        self.retire.relinked.fetch_add(1, Relaxed);
                    } else {
                        self.retire.deferred.fetch_add(1, Relaxed);
                        back.push((a, None));
                    }
                }
                None => ready.push(a),
            }
        }
        // Their gauge entries go with them (as at a Release).
        if self.stale_on.load(Relaxed) {
            for a in &ready {
                if std::mem::take(&mut *lock(&a.stale)) {
                    self.counts.stale_now.fetch_sub(1, Relaxed);
                }
            }
        }
        let mut s = lock(&self.retire.state);
        s.ready.extend(ready);
        s.limbo.extend(back);
    }

    /// Puts `a` back into the tables if its key is free. False: the key is
    /// taken (the caller keeps it for the next pass).
    fn retire_relink(&self, a: &Arc<VkTexture>, backlog: Option<BTreeSet<u32>>) -> bool {
        let key = a.key();
        let id = a.texture_id();
        {
            let mut table = lock(&self.table);
            if table.slots.contains_key(&key) {
                return false;
            }
            table.slots.insert(key, Slot::Ready(a.clone()));
            table.by_id.insert(id, Arc::downgrade(a));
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
        let mut out = Vec::with_capacity(cands.len());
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
                table.by_id.remove(&id);
                let mut backlog = table.pending.remove(&id);
                // vk-tex-sup-reup-opt: what the frame coalescing holds is
                // backlog too (a relink puts it back into `pending`).
                if let Some(h) = table.held.remove(&id) {
                    backlog.get_or_insert_with(BTreeSet::new).extend(h);
                }
                self.fast_shard(&key)
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&key);
                out.push((a.clone(), backlog));
            }
        }
        // Their presence work goes (`forget_presence` for each, under one
        // `resid` lock and one pass over the presence grows).
        if !out.is_empty() {
            let gone: HashSet<TextureId> = out.iter().map(|(a, _)| a.texture_id()).collect();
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
        // vk-wave4: with `vk-dead-drain` running, the drops (and the drain
        // of what they queue) run there, off the title entry.
        if self.drainer.running() {
            self.drainer.drop_later(gone);
        } else {
            drop(gone);
        }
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
