//! Release, and the drain of images whose last holder is gone.

use super::*;

impl Textures {
    /// Retires dead textures, oldest first, a bounded batch a call
    /// ([`dead_batch`]: `VICTORY_VK_DEAD_BATCH`, 64, or an eighth of the
    /// queue if that is more; 0: all). Title-thread entry points (Release,
    /// `ExecuteCommandLists`, `Create*`, the residency step) call it, 20-40
    /// times a frame, so a burst of thousands of drops is spread over a few
    /// calls instead of one multi-ms stall (run 1749: `drain_dead_ms` up to
    /// 2.1 s / 10 s in bursts).
    ///
    /// vk-wave4: with `vk-dead-drain` running ([`Self::start_dead_drain`],
    /// `VICTORY_VK_DEAD_ASYNC`, default on) this only wakes it when the
    /// queue holds something, and returns 0: no lock, no card call on the
    /// caller's thread (`dead_drain.rs`).
    pub(crate) fn drain_dead(&self) -> usize {
        if self.drainer.running() {
            if self.dead_depth_now() > 0 {
                self.drainer.kick();
            }
            return 0;
        }
        self.drain_dead_up_to(dead_batch())
    }

    /// Retires every dead texture.
    #[cfg(test)]
    pub(crate) fn drain_dead_all(&self) -> usize {
        self.drain_dead_up_to(usize::MAX)
    }

    /// Retires up to `batch` dead textures (or an eighth of the queue if
    /// more; `usize::MAX`: all): `card.retire(texture, last)` with the `last`
    /// stored at Release, or `card.submitted()` read now for one never
    /// released. Takes them out of the queue under its leaf lock and calls
    /// the card with nothing held. Returns how many textures (not replaced
    /// images) retired. Never from a `Retire` closure, the watcher or the hook.
    fn drain_dead_up_to(&self, batch: usize) -> usize {
        self.drain_dead_batch(batch).0
    }

    /// [`Self::drain_dead_up_to`]'s body: returns (textures retired, images
    /// taken out of the queue, replaced ones included). `vk-dead-drain`
    /// calls it until nothing is taken.
    pub(super) fn drain_dead_batch(&self, batch: usize) -> (usize, usize) {
        if self.dead_depth_now() == 0 {
            return (0, 0);
        }
        let Some(card) = self.card.get() else {
            return (0, 0);
        };
        let items: std::collections::VecDeque<Dead> = {
            let mut q = lock(&self.dead.q);
            let n = q.len();
            // A backlog larger than 8 batches drains by an eighth a call, so
            // it can never grow without bound.
            let take = batch.max(n / 8);
            if take >= n {
                std::mem::take(&mut *q)
            } else {
                q.drain(..take).collect()
            }
        };
        let taken = items.len();
        let mut gone = Vec::with_capacity(items.len());
        let mut retiring = Vec::with_capacity(items.len());
        // vk-wave4: `submitted()` (the submitter's `st`) once a batch, not
        // once a never-released image: every image here was dead when it
        // was taken out of the queue above, so one read after that covers
        // the uses of all of them, as a read per image did.
        let mut now: Option<GpuEpoch> = None;
        for Dead {
            tex,
            last,
            until,
            replaced,
        } in items
        {
            let last = last.unwrap_or_else(|| {
                // Never released: nothing named it any more, so everything
                // submitted so far covers its uses.
                if !replaced {
                    self.counts.retired_unreleased.fetch_add(1, Relaxed);
                }
                *now.get_or_insert_with(|| card.submitted())
            });
            // A list that recorded against the image may be submitted after
            // `last` was read: the later of the two.
            let last = last.max(&until);
            if replaced {
                card.retire_replaced(tex, last);
                self.counts.retired_replaced.fetch_add(1, Relaxed);
                self.dead.depth_replaced.fetch_sub(1, Relaxed);
                continue;
            }
            gone.push(tex.id);
            // A texture dropped without a Release still has its range.
            card.forget_source(u64::from(tex.id.0));
            // WP-M20b: a texture dropped without a Release still has its
            // guard (idempotent for one that was released).
            card.unguard_source(tex.id);
            retiring.push((tex, last));
        }
        // vk-desc-sync-fast: the batch's textures retire together (one pass
        // of the view cache's index for all their slots).
        let n = retiring.len();
        if n != 0 {
            card.retire_batch(retiring);
            self.counts.retired.fetch_add(n as u64, Relaxed);
            self.dead.depth.fetch_sub(n as u64, Relaxed);
        }
        // A texture that dropped without a Release left its id lookup behind.
        // (Only replaced images: the table is not taken.)
        if !gone.is_empty() {
            let mut table = lock(&self.table);
            for id in &gone {
                if self.ids.get(id).is_some_and(|w| w.strong_count() == 0) {
                    self.ids.remove(id);
                    table.pending.remove(id);
                    table.held.remove(id);
                    table.homeless.remove(id);
                }
            }
        }
        (gone.len(), taken)
    }

    /// Release (R09) of the texture of `key`, in D4's order (module doc).
    /// The three closures are the frontend's own steps: `remove_lookups` is
    /// step 1's part that is not ours (`PLACED_TEXTURES`, `TARGETS_AT`, the
    /// table of textures: it runs first, then this table and the id lookup
    /// are emptied of the key; all before `submitted()`),
    /// `forget_descriptors` step 3 and `free_title_memory` step 5. All three
    /// run, in that order, even when `key` has no texture (a resource no draw
    /// ever used). Returns whether there was one.
    pub(crate) fn release(
        &self,
        key: &TexKey,
        remove_lookups: impl FnOnce(),
        forget_descriptors: impl FnOnce(),
        free_title_memory: impl FnOnce(),
    ) -> bool {
        // 1. Out of every lookup.
        remove_lookups();
        let taken = {
            let mut table = lock(&self.table);
            let slot = table.slots.remove(key);
            self.fast_shard(key)
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove(key);
            if let Some(Slot::Ready(a)) = &slot {
                let id = a.texture_id();
                self.ids.remove(&id);
                table.pending.remove(&id);
                table.held.remove(&id);
                table.homeless.remove(&id);
            }
            slot
        };
        let held = match taken {
            Some(Slot::Ready(a)) => Some(a),
            _ => None,
        };
        // WP-20b: a swap in flight is dropped here; its new image (if phase 1
        // has returned it) retires at `last` below. A phase 1 still running
        // finds its entry gone and retires the image itself.
        let pending_swap = held.as_ref().and_then(|a| {
            let mut r = lock(&self.resid);
            r.forget_presence(a.texture_id());
            r.take_pending(a.texture_id())
        });
        // 1b, 2. The engine and the policy stop watching it now (the title
        // memory may be reused before the deferred retire); then `last`.
        // `submitted()` takes the submitter's lock: nothing of ours is held.
        let last = held.as_ref().and_then(|a| {
            let card = self.card.get()?;
            card.forget_watch(a.texture_id());
            // WP-M20a: the title memory may be reused before the deferred
            // retire: its source range leaves the CPU-write harvest now.
            card.forget_source(a.id());
            // WP-M20b: the source's pages are let go now, not at the deferred
            // retire (the title may free and reuse them first).
            card.unguard_source(a.texture_id());
            self.counts.src_unguarded.fetch_add(1, Relaxed);
            Some(card.submitted())
        });
        // 3.
        forget_descriptors();
        // 4. Store `last`, drop the table's Arc (a list's Arc, if any, queues
        // the texture later; `last` is stored by then).
        let had = held.is_some();
        if let Some(a) = held {
            if let Some(last) = last {
                let _ = a.last.set(last);
                // WP-M28: a stale texture leaves the gauge (`last` is set
                // first: the decision looks at it under the same lock).
                if self.stale_on.load(Relaxed) {
                    let mut stale = lock(&a.stale);
                    if std::mem::take(&mut *stale) {
                        self.counts.stale_now.fetch_sub(1, Relaxed);
                    }
                }
                // The image current now retires at `last` whoever drops it
                // last (a list's snapshot included).
                let _ = a.texture().last.set(last);
            }
            drop(a);
        }
        // 4b. The swap's new image: no list ever named it.
        if let (Some(p), Some(last), Some(card)) = (pending_swap, last, self.card.get())
            && let Some(new) = p.new
        {
            card.retire_replaced(new, last);
            self.counts.retired_replaced.fetch_add(1, Relaxed);
        }
        // 5. The retire is queued (or waits for a list), then the memory.
        self.drain_dead();
        free_title_memory();
        had
    }
}
