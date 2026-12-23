//! One image of a texture, shared by its texture and the lists that recorded
//! against it, and the queue its last holder's drop puts it on.
//!
//! Invariant: an image's `Drop` never calls the card. It pushes onto
//! [`DeadQueue`], a leaf lock, whatever locks its thread holds.

use super::*;

// ---- the texture and its dead queue ---------------------------------------------

/// An image whose last Arc dropped, waiting for the card's retire.
pub(super) struct Dead {
    pub(super) tex: tex::Texture,
    /// The epoch stored at Release (a current image) or at the re-point (a
    /// replaced one); `None` if it never was (the drain then reads
    /// `submitted()`).
    pub(super) last: Option<GpuEpoch>,
    /// The latest epoch any holder said it would use the image until
    /// ([`TexImage::used_until`]): the retire is at the later of the two.
    pub(super) until: GpuEpoch,
    /// A swap replaced it (`TexCard::retire_replaced`: the texture lives on,
    /// so no engine or policy forget) rather than the texture dying.
    pub(super) replaced: bool,
}

/// Images to retire. `q` is a leaf lock (see the module doc).
#[derive(Default)]
pub(crate) struct DeadQueue {
    /// Oldest first: a bounded drain ([`Textures::drain_dead`]) takes from
    /// the front.
    pub(super) q: Mutex<std::collections::VecDeque<Dead>>,
    /// Textures' images in `q` (the counter; `created == live + dead_depth +
    /// retired`).
    pub(super) depth: AtomicU64,
    /// Replaced images in `q`.
    pub(super) depth_replaced: AtomicU64,
    /// Textures made whose current image has not dropped yet.
    pub(super) live: AtomicU64,
}

impl DeadQueue {
    /// vk-repoint-res-cut: a replaced image no list ever named (a swap's new
    /// image whose texture was released meanwhile) queued with no `last`:
    /// the drain reads `submitted()` after taking it, which is after
    /// everything that came before this push.
    pub(super) fn push_replaced(&self, tex: tex::Texture) {
        lock(&self.q).push_back(Dead {
            tex,
            last: None,
            until: GpuEpoch::default(),
            replaced: true,
        });
        self.depth_replaced.fetch_add(1, Relaxed);
    }
}

/// One image of a texture, shared: `VkTexture` holds the current one, and a
/// list (P5) holds the snapshot it recorded against, so the image outlives a
/// swap until the last list that names it is done (WP-20b). The final drop
/// pushes the image on the dead queue (a leaf lock: it may run under the
/// submitter's lock) and nothing else; [`Textures::drain_dead`] retires it.
///
/// Derefs to the `tex::Texture`.
pub(crate) struct TexImage {
    /// `Some` until `drop`.
    pub(super) tex: Option<tex::Texture>,
    /// Set once: at Release for the image current then, at the re-point for a
    /// replaced one.
    pub(super) last: OnceLock<GpuEpoch>,
    /// What holders asked for: raised, never lowered ([`TexImage::used_until`]).
    pub(super) until: [AtomicU64; 3],
    /// Set at the re-point; also tells `drop` which counters to move.
    pub(super) replaced: AtomicBool,
    pub(super) dead: Arc<DeadQueue>,
    /// On the alias pool: its id and tiles there, for the per-tile
    /// ownership of `vk_alias_own` (main 12-07).
    pub(super) alias: Option<crate::vk_alias_own::Alias>,
    /// Re-upload content hashes (main 12-07, [`reup_hash_on`]): per
    /// subresource, the digest of the title bytes this image was last given
    /// by the hook, kept only while nothing else could have changed them.
    /// Per image, not per texture: a residency swap's new image starts with
    /// none (its levels came from a copy, or are still to be uploaded), and
    /// an upload into an image a swap has just replaced never lands here for
    /// the new one. A leaf lock.
    pub(super) hashes: Mutex<Vec<(u32, u64)>>,
    /// vk-reup-narrow: per subresource of more than one stripe, the stripe
    /// hashes behind its digest in `hashes` ([`tex::Narrow`]); kept and let
    /// go with it ([`settle_stripes`]), and also let go when an upload asked
    /// for the subresource and did not do it (its marks went with that ask).
    /// A leaf lock, never held with `hashes`.
    pub(super) stripes: Mutex<Vec<(u32, Vec<u64>)>>,
    /// vk-tex-super-and-res-opt (`clobber`'s rule 3): the subresources the
    /// hook has given this image (uploaded, or found already held by hash).
    /// Per image, as `hashes`: a swap's new image starts with none. A leaf
    /// lock.
    pub(super) filled: Mutex<BTreeSet<u32>>,
}

impl TexImage {
    pub(super) fn new(tex: tex::Texture, dead: Arc<DeadQueue>) -> Arc<TexImage> {
        let alias = (tex.place.block == victory_vk::mem::image_arena::ALIAS_BLOCK)
            .then(|| victory_vk::mem::image_arena::alias_tiles(tex.place.offset))
            .flatten()
            .map(|tiles| {
                crate::vk_alias_own::Alias::new(
                    tex.place.offset,
                    tiles,
                    alias_aspect(tex.desc.dxgi),
                )
            });
        Arc::new(TexImage {
            tex: Some(tex),
            last: OnceLock::new(),
            until: Default::default(),
            replaced: AtomicBool::new(false),
            dead,
            alias,
            hashes: Mutex::new(Vec::new()),
            stripes: Mutex::new(Vec::new()),
            filled: Mutex::new(BTreeSet::new()),
        })
    }

    /// Its id and tiles on the alias pool, if it is on it.
    pub(crate) fn alias(&self) -> Option<&crate::vk_alias_own::Alias> {
        self.alias.as_ref()
    }

    /// A holder (a list that recorded against this image) will use it until
    /// `e` (the epoch it is submitted at, or any later one it knows): the
    /// final drop retires at the later of this and the stored `last`. Lock
    /// free; callable under the submitter's lock.
    pub(crate) fn used_until(&self, e: GpuEpoch) {
        for (slot, v) in self.until.iter().zip(e.0) {
            slot.fetch_max(v, Relaxed);
        }
    }

    /// The re-point is done and `last` was read after it: from here on this
    /// image is a replaced one (the texture names another).
    pub(super) fn replace_at(&self, last: GpuEpoch) {
        let _ = self.last.set(last);
        self.replaced.store(true, Relaxed);
    }

    /// vk-repoint-res-cut: [`Self::replace_at`] without reading `last` here:
    /// the re-point is done, and the image's final drop (this caller's, or a
    /// later list's) queues it with no `last` (unless a Release stored one),
    /// so the drain reads `submitted()` once it has taken it out of the
    /// queue: after the re-point, so at or after the epoch the caller would
    /// have read.
    pub(super) fn replace_later(&self) {
        self.replaced.store(true, Relaxed);
    }

    /// The epoch stored at Release or at the re-point, if any.
    pub(crate) fn last(&self) -> Option<GpuEpoch> {
        self.last.get().copied()
    }
}

/// The aspects a discard of an alias-pool image of host format `dxgi` names.
pub(super) fn alias_aspect(dxgi: u32) -> vk::ImageAspectFlags {
    match dxgi {
        40 | 55 => vk::ImageAspectFlags::DEPTH,
        20 | 45 => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

impl std::ops::Deref for TexImage {
    type Target = tex::Texture;
    fn deref(&self) -> &tex::Texture {
        self.tex.as_ref().expect("a live image holds its texture")
    }
}

impl Drop for TexImage {
    /// Pushes `(image, last, until)` on the dead queue and does nothing else:
    /// no other lock, no card call. May run under the submitter's lock.
    fn drop(&mut self) {
        let Some(tex) = self.tex.take() else {
            return;
        };
        let replaced = self.replaced.load(Relaxed);
        let until = GpuEpoch(std::array::from_fn(|i| self.until[i].load(Relaxed)));
        lock(&self.dead.q).push_back(Dead {
            tex,
            last: self.last.get().copied(),
            until,
            replaced,
        });
        if replaced {
            self.dead.depth_replaced.fetch_add(1, Relaxed);
        } else {
            self.dead.depth.fetch_add(1, Relaxed);
            self.dead.live.fetch_sub(1, Relaxed);
        }
    }
}
