//! Adopts: slots re-pointed at a texture they were not written for, once the
//! views they need exist.

use super::*;

/// vk-fix-slot-audit (run 1851: the swaps gated, still a loss at 225 s): an
/// adopt (`vkdesc::finish_texture_slot`: a slot showed the texture of a key
/// other slots waited for, as nulls) re-points every slot of the key at
/// once, writing the texture's views (made just now by the sync, a view
/// cache hit or not) into slots lists in flight read. Queued here instead
/// and re-pointed by [`Textures::adopt_step`] once everything submitted
/// after its views were made is done; the waiting slots stay null until.
static ADOPT_QUEUE: Mutex<Vec<(TexKey, Weak<VkTexture>, Vec<Arc<TexImage>>)>> =
    Mutex::new(Vec::new());
/// Adopts queued, gated (a gate read for them), re-pointed.
pub(crate) static ADOPTS_QUEUED: AtomicU64 = AtomicU64::new(0);
pub(crate) static ADOPTS_GATED: AtomicU64 = AtomicU64::new(0);
pub(crate) static ADOPTS_REPOINTED: AtomicU64 = AtomicU64::new(0);
/// Something is queued or waiting: [`Textures::adopt_step`] has work.
static ADOPT_ANY: AtomicBool = AtomicBool::new(false);

/// `vkdesc`'s adopt: queues the re-point of `key` onto `t` (see
/// [`ADOPT_QUEUE`]). False when off (`VICTORY_VK_SWAP_VIEWS_FIRST=0`): the
/// caller re-points at once, as before.
pub(crate) fn queue_adopt(key: TexKey, t: &Arc<VkTexture>) -> bool {
    queue_adopt_keep(key, t, None)
}

/// Like [`queue_adopt`], holding an optional `keep` (`TexImage` currently still
/// shown in a deferred slot) alive until `adopt_step` completes `repoint`, so
/// `retire_image` cannot null the slot before `adopt` writes the new view.
pub(crate) fn queue_adopt_keep(
    key: TexKey,
    t: &Arc<VkTexture>,
    keep: Option<Arc<TexImage>>,
) -> bool {
    if !swap_views_first_on() {
        return false;
    }
    let mut q = ADOPT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, _, kept)) = q.iter_mut().find(|(k, ..)| *k == key) {
        if let Some(img) = keep
            && !kept.iter().any(|x| Arc::ptr_eq(x, &img))
        {
            kept.push(img);
        }
    } else {
        let mut kept = Vec::new();
        if let Some(img) = keep {
            kept.push(img);
        }
        q.push((key, Arc::downgrade(t), kept));
        ADOPTS_QUEUED.fetch_add(1, Relaxed);
    }
    ADOPT_ANY.store(true, Release);
    true
}

/// If `key` is currently queued in `ADOPT_QUEUE` (e.g. a `repoint` just
/// requeued it under `W20A_FILL_KEPT`), attaches `keep` so the old image
/// cannot retire and null deferred slots before `adopt_step` completes.
pub(crate) fn adopt_keep_if_queued(key: TexKey, keep: &Arc<TexImage>) {
    if !ADOPT_ANY.load(Acquire) {
        return;
    }
    let mut q = ADOPT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, _, kept)) = q.iter_mut().find(|(k, ..)| *k == key)
        && !kept.iter().any(|x| Arc::ptr_eq(x, keep))
    {
        kept.push(keep.clone());
    }
}
impl Textures {
    /// vk-fix-slot-audit: the adopts [`queue_adopt`] queued get their views
    /// made (or found) and a gate read after; a waiting one whose gate the
    /// card has reached is re-pointed, or gated again when its texture's
    /// image changed meanwhile, or dropped when the texture went (its slots
    /// stay waiting for the next). A key queued again while waiting starts over (its new
    /// slot's view may be newer than the gate). A title entry point, no
    /// backend lock held.
    pub(crate) fn adopt_step(&self) {
        // vk-w20a: the safe serial moves on even with no adopt waiting.
        if let Some(card) = self.card.get() {
            card.w20a_tick();
        }
        if !ADOPT_ANY.load(Acquire) {
            return;
        }
        let Some(card) = self.card.get() else {
            return;
        };
        let card: &dyn TexCard = &**card;
        let mut queued =
            std::mem::take(&mut *ADOPT_QUEUE.lock().unwrap_or_else(|e| e.into_inner()));
        let due: Vec<_> = {
            let mut w = lock(&self.adopt_wait);
            let mut remaining = Vec::with_capacity(w.len());
            for item in w.drain(..) {
                if let Some((_, _, qkept)) = queued.iter_mut().find(|(q, ..)| *q == item.0) {
                    for img in item.4 {
                        if !qkept.iter().any(|x| Arc::ptr_eq(x, &img)) {
                            qkept.push(img);
                        }
                    }
                } else {
                    remaining.push(item);
                }
            }
            let (due, keep): (Vec<_>, Vec<_>) = remaining
                .into_iter()
                .partition(|(.., g, _)| card.reached(*g));
            *w = keep;
            due
        };
        // The texture's image and how many views were made now.
        let prepare = |key: TexKey, t: &Arc<VkTexture>| -> (vk::Image, usize) {
            let cur = t.texture();
            let made = card.prepare_views(
                key,
                cur.image,
                &cur.desc,
                cur.first_level,
                t.twin().is_some(),
            );
            (cur.image, made)
        };
        let mut gate_now: Vec<(TexKey, Weak<VkTexture>, vk::Image, Vec<Arc<TexImage>>)> =
            Vec::new();
        for (key, weak, kept) in queued {
            let Some(t) = weak.upgrade() else {
                continue;
            };
            let (image, _) = prepare(key, &t);
            gate_now.push((key, weak, image, kept));
        }
        for (key, weak, image, _, kept) in due {
            let Some(t) = weak.upgrade() else {
                continue;
            };
            // vk-w16b: a slot that named the key since the gate was read may
            // need a view made now: gated again, as an image change is.
            let (now, made) = prepare(key, &t);
            if now != image || made > 0 {
                gate_now.push((key, weak, now, kept));
                continue;
            }
            card.repoint(key, &t);
            ADOPTS_REPOINTED.fetch_add(1, Relaxed);
            drop(kept);
        }
        if !gate_now.is_empty() {
            let g = card.submitted();
            ADOPTS_GATED.fetch_add(gate_now.len() as u64, Relaxed);
            lock(&self.adopt_wait).extend(
                gate_now
                    .into_iter()
                    .map(|(k, w, i, kept)| (k, w, i, g, kept)),
            );
        }
        let q = ADOPT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let any = !q.is_empty() || !lock(&self.adopt_wait).is_empty();
        ADOPT_ANY.store(any, Release);
        drop(q);
    }
}
