//! Textures moved off the alias pool onto an image of their own.

use super::*;

impl Textures {
    /// Magenta fix (12-08, `vk_alias_own::readers_on`): the textures queued
    /// at submission as readers after a takeover get an image of their own
    /// off the alias pool, as a residency swap's phase 2 does (swap, re-point,
    /// `last`, the old image retires when its last holder lets go), with no
    /// copy: the old image held another target's bytes. Lists recorded from
    /// here name the new image; one recorded before reads the old once more.
    /// Up to `VICTORY_VK_ALIAS_PRIVATE_MB` in all; past it, counted. A title
    /// entry point, no backend lock held.
    ///
    /// vk-fix-slot-audit: the new image's views are made before the
    /// re-point and the re-point waits for the gate read after them (as a
    /// residency swap's, [`Self::swap_views`]): the move is parked in
    /// `private_wait` and finished by a later call.
    pub(crate) fn alias_private_step(&self) {
        use crate::vk_alias_own as own;
        let ids = own::take_private();
        let parked = !lock(&self.private_wait).is_empty();
        if ids.is_empty() && !parked {
            return;
        }
        let Some(card) = self.card.get() else {
            return;
        };
        let card: &dyn TexCard = &**card;
        if parked {
            self.private_finish_parked(card);
        }
        for id in ids {
            if lock(&self.private_wait)
                .iter()
                .any(|(w, _, _, _)| w.0 == id)
            {
                continue;
            }
            let Some(vk) = self.by_id(TextureId(id)) else {
                continue;
            };
            let cur = vk.texture();
            if cur.alias().is_none() {
                continue;
            }
            let bytes = cur.place.size;
            let moved = own::PRIVATE_NOW[own::PRIV_BYTES].load(Relaxed);
            if moved.saturating_add(bytes) > own::private_cap_bytes() {
                let n = own::PRIVATE_NOW[own::PRIV_CAPPED].fetch_add(1, Relaxed);
                if n == 0 {
                    tracing::warn!(
                        texture = id,
                        mb = bytes >> 20,
                        moved_mb = moved >> 20,
                        "vk alias readers: the private cap is reached (VICTORY_VK_ALIAS_PRIVATE_MB); readers stay on the pool"
                    );
                }
                continue;
            }
            let new = match card.create_private(&cur) {
                Ok(n) => n,
                Err(e) => {
                    tracing::warn!(texture = id, error = %e, "vk alias readers: no private image");
                    continue;
                }
            };
            let was = cur.image;
            drop(cur);
            // The bytes count from here: a parked move holds its image.
            own::PRIVATE_NOW[own::PRIV_BYTES].fetch_add(bytes, Relaxed);
            if swap_views_first_on()
                && card.prepare_views(
                    vk.key(),
                    new.image,
                    &new.desc,
                    new.first_level,
                    vk.twin().is_some(),
                ) > 0
            {
                let gate = card.submitted();
                SWAP_VIEWS_GATED.fetch_add(1, Relaxed);
                lock(&self.private_wait).push((TextureId(id), new, gate, was));
                continue;
            }
            Self::private_finish(card, id, &vk, new);
        }
    }

    /// The parked alias-private moves whose gate is reached: each is
    /// finished, or parked again when its views needed making once more
    /// (a slot gained one meanwhile), or its new image retired when the
    /// texture went or no longer holds the image the move was made for.
    fn private_finish_parked(&self, card: &dyn TexCard) {
        use crate::vk_alias_own as own;
        let due: Vec<_> = {
            let mut w = lock(&self.private_wait);
            let (due, keep): (Vec<_>, Vec<_>) =
                w.drain(..).partition(|(_, _, g, _)| card.reached(*g));
            *w = keep;
            due
        };
        let mut again = Vec::new();
        for (id, new, _, was) in due {
            let vk = self.by_id(id).filter(|vk| vk.texture().image == was);
            let Some(vk) = vk else {
                own::PRIVATE_NOW[own::PRIV_BYTES].fetch_sub(new.place.size, Relaxed);
                card.retire_replaced(new, card.submitted());
                continue;
            };
            if card.prepare_views(
                vk.key(),
                new.image,
                &new.desc,
                new.first_level,
                vk.twin().is_some(),
            ) > 0
            {
                again.push((id, new, was));
                continue;
            }
            Self::private_finish(card, id.0, &vk, new);
        }
        if !again.is_empty() {
            let gate = card.submitted();
            lock(&self.private_wait).extend(again.into_iter().map(|(i, n, w)| (i, n, gate, w)));
        }
    }

    /// An alias-private move's swap, re-point and `last` (its new image's
    /// views made before a gate the card has passed, or the switch off).
    fn private_finish(card: &dyn TexCard, id: u32, vk: &Arc<VkTexture>, new: tex::Texture) {
        use crate::vk_alias_own as own;
        let bytes = new.place.size;

        let old = vk.swap_image(new);
        card.repoint(vk.key(), vk);
        // After the re-point: a list submitted before it read the old image.
        let last = card.submitted();
        old.replace_at(last);
        let n = own::PRIVATE_NOW[own::PRIV_MOVED].fetch_add(1, Relaxed) + 1;
        if n <= 64 {
            tracing::info!(
                texture = id,
                format = old.desc.dxgi,
                width = old.desc.extent.width,
                height = old.desc.extent.height,
                mb = format_args!("{:.1}", bytes as f64 / f64::from(1u32 << 20)),
                "vk alias readers: a target read after another took its tiles goes off the pool"
            );
        }
        drop(old);
    }
}
