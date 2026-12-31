//! vk-tex-sup-reup-opt: textures superseded at creation, and the stale
//! decision for them at the next mutating title entry
//! (`VICTORY_VK_TEX_EAGER_SUPER`, on; `=0`: only the audit flags them).
//!
//! Run 1929 (house-pan, `dec32779e`): the title makes ~1,600 textures a
//! second, nearly all of them placed over memory older live textures still
//! cover; 56% of the release hook's marks land on textures a newer one has
//! superseded. The audit (`Textures::audit`, every 5 s) is the only thing that
//! said "superseded", so a texture superseded just after a pass stayed
//! guarded, marked and re-uploaded (the newer texture's bytes) for up to five
//! seconds before WP-M28's stale rule could see it, and every one of the
//! ~1,340 textures a second that went stale did so only after that wait.
//!
//! Here, as each texture with a source is made, the older live textures whose
//! source ranges overlap its own are found through a page index ([`Index`];
//! 64 KiB pages, a leaf lock per shard) and flagged superseded at once, as
//! the audit's [`super::audit`] `mark_superseded` would at its next pass (a
//! newer texture's source overlaps theirs). Each is queued for the stale
//! decision, which [`Textures::eager_decide_step`] makes at the next mutating
//! title entry (no lock of ours or of the backend held there; the same context
//! as `alias_private_step`'s `repoint`) with the exact rule of
//! [`Textures::go_stale`]'s exact path: the texture's stale lock held, the
//! card asked which heap slots name it (`slots_naming`), stale only at zero.
//! A slot written after the answer calls `on_named`, which waits for the
//! stale lock and revives it (guard re-armed, every subresource queued), so
//! nothing a live slot names is ever left stale (the 21e31b532 rule). A
//! texture some slot still names is asked again once, a few frames later (the
//! title often rewrites the slot to the newer texture just after making it),
//! and is otherwise the audit's, as before.
//!
//! The audit keeps an eager flag made after its snapshot (the newer texture
//! is not in it), and lets go of the eager state of the textures its own
//! pass has seen ([`Textures::audit`]).

use super::*;

/// Index pages: 64 KiB (the title's page size).
const PAGE_SHIFT: u32 = 16;
const SHARDS: usize = 64;
/// Textures decided per title entry (the entries come ~20 times a frame).
const DECIDE_PER_ENTRY: usize = 256;
/// A texture a slot still named at its first ask is asked once more after
/// this many frames.
const RETRY_FRAMES: u32 = 8;
/// A texture asked already is asked again at a later overlap no sooner than
/// this many frames after its last ask.
const REASK_GAP: u32 = 6;
/// One texture in a page of the index. A page is pruned of retired textures
/// whenever a new texture touches it, and every page at each audit pass.
#[derive(Clone)]
struct Entry {
    id: u32,
    start: u64,
    end: u64,
    shape: u64,
    t: Weak<VkTexture>,
}

/// `VICTORY_VK_TEX_EAGER_SUPER` (on; `=0` off; flippable in an in-run A/B:
/// it acts on textures made from then on).
pub(super) fn on() -> bool {
    crate::toggled!("VICTORY_VK_TEX_EAGER_SUPER", on)
}

/// `VICTORY_VK_TEX_EAGER_REASK` (off; `=1` on): a texture superseded already
/// is queued again at each later overlap (at most once each
/// [`REASK_GAP`] frames), not only at its first flag. Run 1956 (on) staled
/// 2.2x the textures of run 1953 (off: 291k against 133k a run; walk -5%,
/// reup_mb -13%) but asked 7x as often (2.1M asks, each locking every shard
/// of the descriptor reverse map): the fast segments were ~5 ms slower. The
/// unit tests run it on.
pub(super) fn reask_on() -> bool {
    cfg!(test) || crate::toggled!("VICTORY_VK_TEX_EAGER_REASK")
}

/// The page index of live textures' source ranges, and the decision queue.
pub(super) struct Index {
    shards: Box<[Mutex<victory_mem::fxhash::FxHashMap<u64, Vec<Entry>>>]>,
    /// Older textures found superseded at a creation, to decide (with the
    /// frame from which they may be asked: 0 at once).
    queue: Mutex<Vec<(Weak<VkTexture>, u32, bool)>>,
    /// Wakes `vk-eager-stale` ([`Textures::start_eager_worker`]) when the
    /// queue gets work; `worker`: that thread runs (the title entries then
    /// leave the decisions to it).
    wake: std::sync::Condvar,
    pub(super) worker: AtomicBool,
    /// Of `staled`, at the second ask.
    pub(super) staled_retry: AtomicU64,
    /// Textures newly flagged superseded at a creation (not by the audit).
    pub(super) marked: AtomicU64,
    /// Of `marked`, the newer texture had the same source range and shape.
    pub(super) same_shape: AtomicU64,
    /// Stale decisions asked, made stale, found named by a slot (asked
    /// again later or left to the audit), skipped (released, stale already,
    /// a copy source...).
    pub(super) asked: AtomicU64,
    pub(super) staled: AtomicU64,
    pub(super) named: AtomicU64,
    pub(super) skipped: AtomicU64,
    /// Queued again at a later overlap (`VICTORY_VK_TEX_EAGER_REASK`).
    pub(super) reasked: AtomicU64,
    /// Entries in the index now (approximate: pruning counts down).
    pub(super) entries: AtomicU64,
}

impl Default for Index {
    fn default() -> Index {
        Index {
            shards: (0..SHARDS)
                .map(|_| Mutex::new(Default::default()))
                .collect(),
            queue: Mutex::new(Vec::new()),
            wake: std::sync::Condvar::new(),
            worker: AtomicBool::new(false),
            staled_retry: AtomicU64::new(0),
            marked: AtomicU64::new(0),
            same_shape: AtomicU64::new(0),
            asked: AtomicU64::new(0),
            staled: AtomicU64::new(0),
            named: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
            reasked: AtomicU64::new(0),
            entries: AtomicU64::new(0),
        }
    }
}

/// The source range of `t`'s current image (`start..end`, the audit's:
/// subresources of zero length left out), and its shape key.
pub(super) fn range_of(t: &VkTexture) -> Option<(u64, u64, u64)> {
    use std::hash::{Hash, Hasher};
    let cur = t.texture();
    let d = &cur.desc;
    let src = d.source.as_ref()?;
    let live = || src.subresources.iter().filter(|s| s.1 > 0);
    let start = live().map(|s| s.0).min()?;
    let end = live().map(|s| s.0 + s.1).max()?;
    if end <= start {
        return None;
    }
    let mut h = victory_mem::fxhash::FxHasher::default();
    (
        d.dxgi,
        d.image_type.as_raw(),
        (d.extent.width, d.extent.height, d.extent.depth),
        d.mips,
        d.layers,
        src.tiling,
    )
        .hash(&mut h);
    Some((src.address + start, src.address + end, h.finish()))
}

impl Index {
    fn shard(&self, page: u64) -> &Mutex<victory_mem::fxhash::FxHashMap<u64, Vec<Entry>>> {
        &self.shards[(page as usize) % SHARDS]
    }

    /// Adds `t` (id `id`, source `start..end`, shape `shape`) and returns
    /// the older live textures whose ranges overlap it, each once, with
    /// whether it has the same range and shape. Each shard's lock is held for
    /// one page's entries (no other lock is taken under it, no Arc dropped).
    pub(super) fn add(
        &self,
        t: &Arc<VkTexture>,
        id: u32,
        start: u64,
        end: u64,
        shape: u64,
    ) -> Vec<(Weak<VkTexture>, bool)> {
        let mut found: Vec<(u32, Weak<VkTexture>, bool)> = Vec::new();
        let me = Entry {
            id,
            start,
            end,
            shape,
            t: Arc::downgrade(t),
        };
        let mut added = 0u64;
        let mut pruned = 0u64;
        for page in (start >> PAGE_SHIFT)..=((end - 1) >> PAGE_SHIFT) {
            let mut m = lock(self.shard(page));
            let v = m.entry(page).or_default();
            let before = v.len();
            v.retain(|e| e.t.strong_count() > 0);
            pruned += (before - v.len()) as u64;
            for e in v.iter() {
                if e.id < id && e.start < end && start < e.end {
                    found.push((
                        e.id,
                        e.t.clone(),
                        e.start == start && e.end == end && e.shape == shape,
                    ));
                }
            }
            v.push(me.clone());
            added += 1;
        }
        self.entries.fetch_add(added, Relaxed);
        self.entries
            .fetch_sub(pruned.min(self.entries.load(Relaxed)), Relaxed);
        found.sort_unstable_by_key(|f| f.0);
        found.dedup_by_key(|f| f.0);
        found.into_iter().map(|(_, w, same)| (w, same)).collect()
    }

    /// vk-tex-super-and-res-opt (`clobber`): the live textures newer than
    /// `older` (a larger id) whose source ranges overlap `start..end`, each
    /// once. One shard's lock at a time, for one page's entries; the Arcs
    /// are taken after (none is dropped under a lock).
    pub(super) fn newer_over(&self, older: u32, start: u64, end: u64) -> Vec<Arc<VkTexture>> {
        if end <= start {
            return Vec::new();
        }
        let mut found: Vec<(u32, Weak<VkTexture>)> = Vec::new();
        for page in (start >> PAGE_SHIFT)..=((end - 1) >> PAGE_SHIFT) {
            let m = lock(self.shard(page));
            let Some(v) = m.get(&page) else { continue };
            for e in v {
                if e.id > older
                    && e.start < end
                    && start < e.end
                    && !found.iter().any(|f| f.0 == e.id)
                {
                    found.push((e.id, e.t.clone()));
                }
            }
        }
        found.into_iter().filter_map(|(_, w)| w.upgrade()).collect()
    }

    /// Every page pruned of retired textures (the audit's thread, once a
    /// pass; one shard's lock at a time).
    pub(super) fn prune(&self) {
        let mut left = 0u64;
        for s in self.shards.iter() {
            let mut m = lock(s);
            m.retain(|_, v| {
                v.retain(|e| e.t.strong_count() > 0);
                !v.is_empty()
            });
            left += m.values().map(|v| v.len() as u64).sum::<u64>();
        }
        self.entries.store(left, Relaxed);
    }

    fn queue(&self, t: Weak<VkTexture>, from: u32, retry: bool) {
        lock(&self.queue).push((t, from, retry));
        if from == 0 && self.worker.load(Relaxed) {
            self.wake.notify_one();
        }
    }

    /// `vk-eager-stale`'s wait: until a decision is queued, or `max` (the
    /// retries, due some frames on, are looked at then).
    fn wait(&self, max: Duration) {
        let q = lock(&self.queue);
        if q.iter().any(|e| e.1 == 0) {
            return;
        }
        let _ = self.wake.wait_timeout(q, max);
    }

    fn take_due(&self, frame: u32, max: usize) -> Vec<(Weak<VkTexture>, bool)> {
        let mut q = lock(&self.queue);
        if q.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut i = 0;
        while i < q.len() && out.len() < max {
            let from = q[i].1;
            if from == 0 || frame.wrapping_sub(from) <= i32::MAX as u32 {
                let (w, _, retry) = q.swap_remove(i);
                out.push((w, retry));
            } else {
                i += 1;
            }
        }
        out
    }

    /// Waiting decisions (the log line).
    pub(super) fn queued(&self) -> usize {
        lock(&self.queue).len()
    }
}

impl Textures {
    /// A texture was made and put in the tables (`get_or_create`, no lock
    /// held): the older live textures its source overlaps are flagged
    /// superseded now and queued for the stale decision.
    pub(super) fn eager_supersede(&self, t: &Arc<VkTexture>) {
        if !self.stale_on.load(Relaxed) || !on() {
            return;
        }
        let Some((start, end, shape)) = range_of(t) else {
            return;
        };
        let older = self.eager.add(t, t.texture_id().0, start, end, shape);
        if older.is_empty() {
            return;
        }
        let mark_gen = AUDIT_GEN.load(Acquire).wrapping_add(1).max(1);
        for (w, same) in older {
            let Some(old) = w.upgrade() else { continue };
            if old.last().is_some() {
                continue;
            }
            let newly = !old.superseded.swap(true, Relaxed);
            if newly {
                self.eager.marked.fetch_add(1, Relaxed);
                if same {
                    self.eager.same_shape.fetch_add(1, Relaxed);
                }
            }
            if same {
                old.sup_same.store(true, Relaxed);
            }
            old.eager_gen.store(mark_gen, Relaxed);
            // Only what the stale rule could take: sampled-only, never a
            // copy source, not stale already, and not flagged unslotted by
            // the audit (the hook's own stale decision takes those at their
            // next mark).
            // Asked at its flag, and again at a later overlap (a texture
            // still named at one ask may have lost its slot by the next: run
            // 1941 staled ~21k a 10 s so, run 1953 asking at the flag only
            // ~9k), no sooner than REASK_GAP frames after its last ask (1941
            // asked the same textures ~8 times each). The asks are made on
            // `vk-eager-stale`, off the submit path.
            if (newly || reask_on())
                && old.sampled_only
                && !old.copy_src.load(Relaxed)
                && !old.superseded_unslotted.load(Relaxed)
                && !old.eager_queued.swap(true, Relaxed)
            {
                let last = old.eager_asked.load(Relaxed);
                let from = if last == 0 {
                    0
                } else {
                    let now = crate::frame::current() as u32;
                    let next = last.wrapping_add(REASK_GAP).max(1);
                    if next.wrapping_sub(now) as i32 > 0 {
                        next
                    } else {
                        0
                    }
                };
                if !newly {
                    self.eager.reasked.fetch_add(1, Relaxed);
                }
                self.eager.queue(Arc::downgrade(&old), from, false);
            }
            // `old` may be the last Arc (released meanwhile): dropped here,
            // with no lock held.
        }
    }

    /// The stale decisions queued by [`Self::eager_supersede`], at a
    /// mutating title entry (no lock of ours or the backend's held; no
    /// release hook runs meanwhile): at most [`DECIDE_PER_ENTRY`] a call.
    pub(crate) fn eager_decide_step(&self) -> bool {
        if !self.stale_on.load(Relaxed) {
            return false;
        }
        let Some(card) = self.card.get() else {
            return false;
        };
        let frame = crate::frame::current() as u32;
        let due = self.eager.take_due(frame, DECIDE_PER_ENTRY);
        if due.is_empty() {
            return false;
        }
        let mut live: Vec<(Arc<VkTexture>, bool)> = Vec::with_capacity(due.len());
        for (w, retry) in due {
            let Some(t) = w.upgrade() else {
                continue;
            };
            t.eager_queued.store(false, Relaxed);
            live.push((t, retry));
        }
        // The stale locks of every texture asked, held across the one ask of
        // the card (stale → reverse map, as `go_stale`'s exact path; only
        // this step holds more than one stale lock, and nothing that holds
        // the reverse map waits for a stale lock).
        // (The descriptor sync takes both, and this thread is at normal priority.)
        #[cfg(windows)]
        let _up = crate::descriptor::lock_ceiling();
        let mut guards: Vec<MutexGuard<'_, bool>> = Vec::with_capacity(live.len());
        let mut asked: Vec<usize> = Vec::with_capacity(live.len());
        for (k, (t, _)) in live.iter().enumerate() {
            let g = lock(&t.stale);
            let eligible = !*g
                && t.last().is_none()
                && t.superseded()
                && t.sampled_only
                && !t.copy_src.load(Relaxed);
            if eligible {
                asked.push(k);
                guards.push(g);
            } else {
                self.eager.skipped.fetch_add(1, Relaxed);
            }
        }
        if asked.is_empty() {
            return true;
        }
        let keys: Vec<(TexKey, u64)> = asked
            .iter()
            .map(|&k| (live[k].0.key(), live[k].0.id()))
            .collect();
        let slots = card.slots_naming(&keys);
        self.eager.asked.fetch_add(asked.len() as u64, Relaxed);
        let asked_frame = frame.max(1);
        for &k in &asked {
            live[k].0.eager_asked.store(asked_frame, Relaxed);
        }
        let mut stale_ids: Vec<TextureId> = Vec::new();
        for (n, (&k, g)) in asked.iter().zip(guards.iter_mut()).enumerate() {
            let (t, retry) = &live[k];
            // Not known (a card that cannot say): as named.
            if slots.get(n) == Some(&0) {
                **g = true;
                self.counts.went_stale.fetch_add(1, Relaxed);
                self.counts.stale_now.fetch_add(1, Relaxed);
                self.eager.staled.fetch_add(1, Relaxed);
                if *retry {
                    self.eager.staled_retry.fetch_add(1, Relaxed);
                }
                card.pause_source(t.texture_id());
                stale_ids.push(t.texture_id());
            } else {
                self.eager.named.fetch_add(1, Relaxed);
                if !*retry && !t.eager_queued.swap(true, Relaxed) {
                    self.eager.queue(
                        Arc::downgrade(t),
                        frame.wrapping_add(RETRY_FRAMES).max(1),
                        true,
                    );
                }
            }
        }
        // What a stale texture had waiting goes, under its stale lock (as
        // `go_stale`'s pending path): a naming that follows queues it all.
        if !stale_ids.is_empty() {
            let dropped: Vec<(TextureId, BTreeSet<u32>)> = {
                let mut table = lock(&self.table);
                stale_ids
                    .iter()
                    .filter_map(|id| {
                        let mut s = table.pending.remove(id).unwrap_or_default();
                        if let Some(h) = table.held.remove(id) {
                            s.extend(h);
                        }
                        if let Some(h) = table.homeless.remove(id) {
                            s.extend(h);
                        }
                        (!s.is_empty()).then_some((*id, s))
                    })
                    .collect()
            };
            for (id, subs) in dropped {
                if let Some((t, _)) = live.iter().find(|(t, _)| t.texture_id() == id) {
                    let cur = t.texture();
                    let src = cur.desc.source.as_ref();
                    let bytes: u64 = subs
                        .iter()
                        .map(|&s| {
                            src.and_then(|src| src.subresources.get(s as usize))
                                .map_or(0, |sub| sub.1)
                        })
                        .sum();
                    self.counts.stale_bytes_skipped.fetch_add(bytes, Relaxed);
                }
            }
        }
        drop(guards);
        // The Arcs go last, with nothing held (one may be the last).
        drop(live);
        true
    }
}

impl Textures {
    /// Starts `vk-eager-stale`, which makes the queued stale decisions off
    /// the title's threads and the submit pipe (run 1941: made at the title
    /// entries, they cost ~100 ms a second there). The decision needs no
    /// lock held and no particular thread: the stale lock is the protocol.
    pub(crate) fn start_eager_worker(self: &Arc<Self>) -> bool {
        if self.eager.worker.swap(true, Relaxed) {
            return false;
        }
        let weak = Arc::downgrade(self);
        let ok = std::thread::Builder::new()
            .name("vk-eager-stale".into())
            .spawn(move || {
                loop {
                    let Some(t) = weak.upgrade() else { return };
                    t.eager.wait(Duration::from_millis(50));
                    // Drain what is due, a batch at a time.
                    while t.eager_decide_step() {}
                    drop(t);
                }
            })
            .is_ok();
        if !ok {
            self.eager.worker.store(false, Relaxed);
        }
        ok
    }
}

/// The audit pass counter: bumped as a pass takes its snapshot. An eager
/// flag made with a value above a pass's is newer than that pass's
/// snapshot, which the pass then keeps.
pub(super) static AUDIT_GEN: AtomicU32 = AtomicU32::new(0);
