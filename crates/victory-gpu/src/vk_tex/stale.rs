//! Superseded textures that no heap slot names: their marks are dropped until
//! a slot names them again (WP-M28).

use super::*;

/// `VICTORY_VK_STALE_NAMED=1` (vk-fix-mottled-tex; default off): the 12-06
/// "hot" and "cold" superseded staling (w93-w100, 675c5475e) again: a
/// superseded texture went stale after two re-uploads, or once its
/// last-named stamp was [`COLD_SUPER_FRAMES`] old, even while live heap
/// slots named it. A stale texture's title writes are dropped until a slot
/// names it 0 -> 1, which a slot that stays never does: the texture kept
/// whatever its image held (runs 1813/1816/1817: a billboard showing other
/// textures, a generator in mottled BC blocks, until exit). Off, only a
/// texture no slot names goes stale. Kept for a perf A/B only: it is wrong.
pub(crate) fn stale_while_named_allowed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_STALE_NAMED").is_ok_and(|v| v.trim() == "1"))
}

/// WP-M28: `VICTORY_VK_STALE_SUPERSEDED` (on; `=0`: the stale decision asks
/// the card's reverse map at each decision instead of the audit's flag).
fn stale_all_super() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_STALE_SUPERSEDED").as_deref() != Ok("0"))
}

/// vk-tex-sup-reup-opt: `VICTORY_VK_TEX_COALESCE_HOLD` (on; `=0`: what the
/// frame coalescing puts back goes into `pending`, and every later hook call
/// of the frame visits it to put it back again). Flippable in an in-run A/B.
pub(super) fn coalesce_hold_on() -> bool {
    crate::toggled!("VICTORY_VK_TEX_COALESCE_HOLD", on)
}

/// vk-tex-sup-reup-opt: `VICTORY_VK_TEX_STALE_PREFILTER` (on; `=0`: a mark
/// of a stale texture takes a turn on the pool to be dropped there).
/// Flippable in an in-run A/B.
pub(super) fn stale_prefilter_on() -> bool {
    crate::toggled!("VICTORY_VK_TEX_STALE_PREFILTER", on)
}

/// [`stale_while_named_allowed`]'s "cold": frames since last named.
pub(crate) const COLD_SUPER_FRAMES: u32 = 15;

/// WP-M28: whether the audit marks a texture "superseded and unslotted"
/// (the stale decision's gate): superseded, and no heap slot names it
/// (`slots == Some(0)`; `None`, the card could not say, never). `cold`
/// (only with [`stale_while_named_allowed`]): also when its last-named
/// stamp is that many frames old, slots or not.
pub(crate) fn unslotted(
    superseded: bool,
    slots: Option<u32>,
    last_use: Option<u32>,
    now: u32,
    cold: Option<u32>,
) -> bool {
    if !superseded {
        return false;
    }
    if slots == Some(0) {
        return true;
    }
    cold.is_some_and(|frames| {
        last_use.is_none_or(|l| {
            let age = now.wrapping_sub(l);
            age >= frames && age <= i32::MAX as u32
        })
    })
}

/// vk-residency-batch: dirty subresources the hook dropped because the
/// image it took does not hold their level ([`drop_unheld`]), all time.
pub(crate) static UNHELD_DROPS: AtomicU64 = AtomicU64::new(0);

/// The release hook's rule for levels the image does not hold
/// (`level < first_level`; vk-residency-batch, run 1767: a 512x512 BC
/// texture holding from level 4 had its level 0 "uploaded" 185 times in
/// 10 s. `record_upload` records nothing for such a level and calls it
/// done, so every visit counted an upload of bytes never sent, bumped
/// `reup_count` and `last_upload_frame`, and the frame coalescing sent the
/// texture round `pending` on every release of the frame).
///
/// Drops them from `subs` (the image `cur` the hook took); false when none
/// is left (the visit ends: no upload, no counters). Exact, because:
/// - **no swap pending**: a later grow reads every level it adds from title
///   memory when its item is recorded, after this hook call (its `seq0` is
///   read after this call's number, and the title's store came before the
///   fault that marked it);
/// - **a swap pending**: the caller noted *all* of `subs` (held or not) in
///   the swap's window first, so phase 2 queues them for the new image;
/// - **a swap finished between the window note and `cur`**: `cur` is the
///   new image and holds what it holds; nothing is dropped wrongly.
///
/// The frame coalescing path, which puts `subs` back into `pending` without
/// a window note, keeps them all; the visit that takes them later drops them.
pub(super) fn drop_unheld(cur: &tex::Texture, subs: &mut Vec<u32>) -> bool {
    if cur.first_level > 0 {
        let before = subs.len();
        subs.retain(|&s| cur.holds(s));
        let dropped = before - subs.len();
        if dropped > 0 {
            UNHELD_DROPS.fetch_add(dropped as u64, Relaxed);
        }
    }
    !subs.is_empty()
}

/// Dirty re-uploads skipped over card-written bytes (see `visit`), all time.
pub(crate) static CARD_WRITTEN_SKIPS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

pub(super) fn keep_card_written() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_KEEP_CARD_WRITTEN").is_ok_and(|v| v == "1"))
}

/// The card wrote `t`: a copy, draw or clear went into it. Off by default
/// (`VICTORY_VK_KEEP_CARD_WRITTEN=1`): run 1258 skipped two re-uploads and
/// changed nothing seen (orange sky, black skin stay).
pub(super) fn card_wrote(t: &VkTexture) -> bool {
    // Draws, clears or copies recorded into it. Not `!sampled_only`: run
    // 1256 skipped uploads into storage-capable textures the card never
    // wrote (writes [0, 0, 0]) and lost the device.
    crate::vklist::flip::writes_of(t.id).iter().any(|n| *n > 0)
}
impl Textures {
    /// WP-M28: the stale decision, made where the walk would guard a dirty
    /// texture's source again (`visit`, `defer`). True when the texture is
    /// stale: its source is **not** armed again (the caller skips the
    /// re-arm), the dirty subresources and what was pending for it are
    /// dropped, and the walk does nothing more with it. The title's later
    /// stores to it go unseen on purpose, until a heap slot names it again
    /// ([`Textures::on_named_with`] queues all of it).
    ///
    /// The texture goes stale when the gate is on and it is superseded (the
    /// audit's flag), sampled only, never a copy, resolve or present source,
    /// and no heap slot names it. The last is asked of the card
    /// (`vkdesc::slots_naming`) **with the stale lock held**: a slot written
    /// before the answer is in it; one written after calls `on_named`, which
    /// waits for the lock and finds the texture stale. A card that answers
    /// nothing never makes a texture stale. Already stale (a store the guard
    /// faulted on before, or a mark from a map): dropped again, no second
    /// decision; if a slot names it by now, `on_named` is on its way.
    ///
    /// `pending` (the stop's path): the texture's entry in `table.pending` is
    /// still in the table and goes too, under the stale lock, so a naming
    /// that follows queues into an empty entry. `subs` and `ranges` are what
    /// the walk popped and this release's dirty ranges.
    ///
    /// Locks: the order is stale → card (the map) and stale → `table`; the
    /// caller holds the submitter's `st` (the hook), nothing of ours.
    /// `on_named` runs under vkdesc's outer locks (`descriptor::SYNCING`,
    /// `SHADER_HEAPS`, a heap's state) and takes stale → `table` there. So
    /// **never call into `descriptor::` (or wait on anything that holds those
    /// locks) while holding the stale lock or `table`**.
    pub(super) fn go_stale(
        &self,
        card: &dyn TexCard,
        t: &VkTexture,
        subs: &BTreeSet<u32>,
        ranges: &[Range],
        pending: bool,
    ) -> bool {
        if !t.superseded() || !t.sampled_only || t.copy_src.load(Relaxed) {
            return false;
        }
        let stale_all_super = stale_all_super();
        let mut stale = lock(&t.stale);
        if t.last.get().is_some() {
            return false; // released: nothing to keep
        }
        let was_stale = *stale;
        if !was_stale {
            // Only stale (and `pause_source`) textures that have ZERO live
            // descriptor heap slots (`superseded_unslotted` from `audit()`,
            // zero `Rev` shard locks on the hot path). Staling a texture that
            // a live heap slot still names skips `on_named_with` (which only
            // fires on 0 -> 1 slot transitions) and causes stale/magenta texels!
            if stale_all_super {
                // vk-fix-mottled-tex: the 12-06 "hot superseded" rule (two
                // re-uploads) staled textures whatever slots named them; only
                // with `VICTORY_VK_STALE_NAMED=1` now.
                let hot_super = stale_while_named_allowed() && t.reup_count.load(Relaxed) >= 2;
                if !t.superseded_unslotted.load(Relaxed) && !hot_super {
                    return false;
                }
            } else if !matches!(card.slots_naming(&[(t.key, t.id)]).as_slice(), [0]) {
                return false;
            }
            *stale = true;
            self.counts.went_stale.fetch_add(1, Relaxed);
            self.counts.stale_now.fetch_add(1, Relaxed);
            card.pause_source(t.texture_id());
        } else if !pending && stale_all_super {
            // Wave 31 fast-path: already stale — skip cloning `subs`, locking
            // `t.texture()` twice, and walking `dirty_subresources` on 10M+
            // repeat marks of superseded textures.
            return true;
        }
        let mut dropped = subs.clone();
        {
            let shape = t.texture();
            for &r in ranges {
                dropped.extend(tex::dirty_subresources(&shape, r));
            }
        }
        if pending {
            let mut table = lock(&self.table);
            if let Some(p) = table.pending.remove(&t.texture_id()) {
                dropped.extend(p);
            }
            if let Some(h) = table.held.remove(&t.texture_id()) {
                dropped.extend(h);
            }
            if let Some(h) = table.homeless.remove(&t.texture_id()) {
                dropped.extend(h);
            }
        }
        let bytes: u64 = {
            let cur = t.texture();
            let src = cur.desc.source.as_ref();
            dropped
                .iter()
                .map(|&s| {
                    src.and_then(|src| src.subresources.get(s as usize))
                        .map_or(0, |sub| sub.1)
                })
                .sum()
        };
        self.counts.stale_bytes_skipped.fetch_add(bytes, Relaxed);
        true
    }

    /// The release hook has work for `id` (a mark, or what an upload left
    /// undone) and `by_id` does not. Released: there is nothing to do. In
    /// limbo (`retire.rs`) it goes stale, as a superseded texture no slot
    /// names does at a mark ([`Self::go_stale`]; the unlink asked the same of
    /// it): the work is dropped and its source is left unguarded, and a relink
    /// makes it live again with all of it queued ([`Self::named`]). Dropped
    /// with nothing kept, a texture put back would show its old bytes with
    /// its pages open, so for good.
    ///
    /// Locks: none of ours held; as [`Self::go_stale`], stale → card.
    pub(super) fn missed(&self, card: &dyn TexCard, id: TextureId) {
        if !self.stale_on.load(Relaxed) {
            return;
        }
        let found = lock(&self.table).limbo.get(&id).cloned();
        let Some(t) = found.and_then(|w| w.upgrade()) else {
            return;
        };
        {
            let mut stale = lock(&t.stale);
            if *stale || t.last.get().is_some() {
                return;
            }
            *stale = true;
            self.counts.went_stale.fetch_add(1, Relaxed);
            self.counts.stale_now.fetch_add(1, Relaxed);
            card.pause_source(id);
        }
        // Put back since it was looked up: that naming may have come before
        // the line above, and found nothing to make live.
        if self.by_id(id).is_some() {
            self.named(&t);
        }
    }

    /// vk-tex-sup-reup-opt: a dirty mark of `t` that [`Self::go_stale`]
    /// would drop on its fast path (stale already: no re-arm, nothing
    /// uploaded, what the turn popped dropped with it), so the walk need not
    /// give it a turn. The same tests, in the same order.
    pub(super) fn stale_fast(&self, t: &VkTexture) -> bool {
        if !stale_all_super() || !t.superseded() || !t.sampled_only || t.copy_src.load(Relaxed) {
            return false;
        }
        let stale = lock(&t.stale);
        *stale && t.last.get().is_none()
    }

    /// A heap slot names texture `id` of `key` for the first time (vkdesc,
    /// after it let go of its reverse map; callable with no vkdesc lock
    /// held): [`Self::named`], if the id is a texture of that key in the
    /// tables. One that is not may be unlinked (`vk_tex/retire.rs`): its
    /// relink makes up for this call.
    pub(crate) fn on_named_with(&self, key: TexKey, id: u64) {
        let t = u32::try_from(id)
            .ok()
            .and_then(|i| self.by_id(TextureId(i)));
        if let Some(t) = t.filter(|t| t.key == key) {
            self.named(&t);
        }
    }

    /// A heap slot names `t`. One held small may grow back (presence
    /// decides, at the next step).
    ///
    /// WP-M28: a stale one is live again: its source is guarded again,
    /// **then** every subresource is queued, so the next release's walk
    /// uploads them all before the list that reads them is handed (vkdesc's
    /// sync of the title's slot writes comes before that release).
    ///
    /// The stale lock is held across the re-arm and the queueing, and `table`
    /// is taken under it (stale → `table`, as the decision's); nothing that
    /// holds `table` takes the stale lock. The card's re-arm is called with
    /// `table` not held.
    pub(super) fn named(&self, t: &VkTexture) {
        let tid = t.texture_id();
        if t.held_small.swap(false, Relaxed) {
            self.counts.super_named.fetch_add(1, Relaxed);
            lock(&self.resid).recompute.insert(tid);
        }
        if !self.stale_on.load(Relaxed) {
            return;
        }
        let Some(card) = self.card.get() else {
            return;
        };
        t.superseded_unslotted.store(false, Relaxed);
        let mut stale = lock(&t.stale);
        if !*stale {
            return;
        }
        let cur = t.texture();
        let n = if let Some(src) = cur.desc.source.as_ref() {
            card.resume_source(tid, src);
            src.subresources.len() as u32
        } else {
            card.rearm_source(tid);
            0
        };
        {
            let mut table = lock(&self.table);
            // Out of the tables since the caller looked it up: it stays
            // stale. Released, `release` takes it out of the gauge (an entry
            // in `pending` would outlive it); unlinked, the relink comes
            // here again. Live with nothing queued, it would keep its old
            // image.
            if !self.ids.contains_key(&tid) {
                return;
            }
            if n > 0 {
                table.pending.entry(tid).or_default().extend(0..n);
            }
        }
        *stale = false;
        self.counts.stale_now.fetch_sub(1, Relaxed);
        self.counts.named_stale.fetch_add(1, Relaxed);
    }

    /// WP-M25: a dirty texture in a release's plan, and whether a newer live
    /// texture had overlapped its source at the last audit pass.
    pub(super) fn count_mark(&self, t: &VkTexture) {
        self.counts.marks.fetch_add(1, Relaxed);
        if t.superseded() {
            self.counts.marks_superseded.fetch_add(1, Relaxed);
        }
    }
}

/// WP-M28 (always on since the Stage 0 cleanup, runs 2072..2089): a superseded
/// texture no heap slot names goes stale when the release hook finds it dirty
/// (its source is not guarded again, its dirty subresources are dropped), and
/// uploads in full when a slot names it again ([`on_named`]). Each table copies
/// the answer when it is made (`Textures::stale_on`), so a test can set its own.
pub(crate) fn stale_on() -> bool {
    true
}

/// WP-M28: heap slot writes (vkdesc, after its reverse-map lock is let go)
/// tell the table that a slot now names texture `texture_id` of `key` for the
/// first time (a first slot, another texture of the key, a copy's new entry).
/// A stale texture is made live again.
pub(crate) fn on_named(key: TexKey, texture_id: u64) {
    global().on_named_with(key, texture_id);
}
