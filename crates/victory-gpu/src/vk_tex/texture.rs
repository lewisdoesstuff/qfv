//! One vk texture: its never-reused id, its current image, and what its
//! uploads and copies have marked on it.

use super::*;

/// One vk texture. Shared by `Arc`: the table's (the frontend's), and one
/// per list that names it (P5).
pub(crate) struct VkTexture {
    /// From a never-reused counter.
    pub(super) id: u64,
    /// What the table knows it by: `repoint` names the texture by it.
    pub(super) key: TexKey,
    /// The image lists name now; replaced only by [`VkTexture::swap_image`]
    /// (WP-20b phase 2). Its final drop (here or in a list's snapshot) is
    /// what puts it on the dead queue. The lock is a leaf: held for a clone
    /// or a swap, nothing else.
    pub(super) cur: RwLock<Arc<TexImage>>,
    /// Wave 23: raw handle of `cur.image`, readable lock-free by `texture_view_fast`.
    pub(super) cur_image: AtomicU64,
    /// Mirror of `cur.alias().is_some()` so `twin_uses_into` / `pooled_uavs_into`
    /// skip taking `cur.read()` on the vast majority of non-aliased UAVs.
    pub(super) cur_aliased: AtomicBool,
    /// T2.1b: [`VkTexture::swap_image`] calls so far (bumped before the
    /// image changes). XLAT-2's texture entries keep it with the image they
    /// wrote: a swap (even one back to a reused handle) drops them.
    pub(super) swaps: AtomicU32,
    /// `cur`'s `first_level`, readable without the lock (`note_use`'s test
    /// "not fully resident").
    pub(super) first: AtomicU32,
    /// In the grow set ([`Textures::note_use`]): the dedupe flag. Cleared
    /// when the step takes the texture out of the set.
    pub(super) queued: AtomicBool,
    /// Set once, at Release ([`Textures::release`]).
    pub(super) last: OnceLock<GpuEpoch>,
    pub(super) dead: Arc<DeadQueue>,
    /// WP-M20a: where the source bytes were when the texture was made.
    pub(super) class: SourceClass,
    /// WP-M20a: the subresources the hook has uploaded (to tell a first
    /// upload from a re-upload). A leaf lock, taken under the submitter's.
    pub(super) uploaded: Mutex<BTreeSet<u32>>,
    /// Number of times this texture has been re-uploaded after its first
    /// upload; once `>= 4`, hot `sampled_only` textures coalesce same-frame
    /// re-uploads (`VICTORY_VK_TEX_COALESCE_FRAME=1`) to avoid mid-frame
    /// write-guard fault storms and 3x/frame uploads (e.g. Bink video planes).
    pub(super) reup_count: AtomicU32,
    /// Frame index when this texture last uploaded bytes.
    pub(super) last_upload_frame: AtomicU32,
    /// Set when a same-frame re-upload was deferred without calling
    /// `rearm_source`, so the next frame's upload re-arms BEFORE reading bytes.
    pub(super) needs_rearm: AtomicBool,
    /// Re-upload hash gate ([`hash_gate`]): hashed re-uploads in a row that
    /// skipped nothing (the bytes really changed each time). Reset by a skip.
    pub(super) hash_misses: AtomicU32,
    /// W39-1 ([`stream_write`]): the wasted-hash streak, or the bypass run
    /// under way.
    pub(super) stream_write: AtomicU32,
    /// vk-dirty-stripe-upload ([`partial_offer`]): hashed changes in a row
    /// that were offered the image's stripes but changed too much to go in
    /// part (staged whole after a read of their own). Reset by a partial
    /// upload.
    pub(super) partial_dense: AtomicU32,
    /// WP-M25: a newer live texture's source overlapped this one's at the
    /// last audit pass (`Textures::audit` sets it; the hook counts the marks
    /// and uploads that land on such textures).
    pub(super) superseded: AtomicBool,
    /// Superseded AND named by zero descriptor heap slots at the last audit
    /// pass (cleared immediately on `on_named_with`). Required before
    /// `pause_source` can silence a texture's watch/guard, because `on_named`
    /// only fires when a slot transitions 0 -> 1.
    pub(super) superseded_unslotted: AtomicBool,
    /// vk-tex-super-and-res-opt (`res_skip`): newer textures covered its
    /// whole source at the last audit pass (`audit::Item::covered`).
    pub(super) covered_whole: AtomicBool,
    /// vk-tex-super-and-res-opt: the frame it was made in (`clobber`'s rule
    /// 4 compares an older texture's last naming with it).
    pub(super) born: u32,
    /// vk-tex-sup-reup-opt (`vk_tex/eager_super.rs`): flagged superseded
    /// when a newer texture over its source was made, with the audit pass
    /// counter then (+1; 0: not, or the audit has seen it since).
    pub(super) eager_gen: AtomicU32,
    /// In the eager stale-decision queue (its dedupe).
    pub(super) eager_queued: AtomicBool,
    /// Frame of its last eager ask (0: never): a re-ask at a later overlap
    /// waits [`eager_super`]'s gap from it.
    pub(super) eager_asked: AtomicU32,
    /// A newer texture with the same source range and shape superseded it
    /// (diagnostics: the 10 s split's `sup_same_mb`).
    pub(super) sup_same: AtomicBool,
    /// A residency swap of it may be in flight (set with its `resid.pending`
    /// entry, under `resid`; cleared under `resid` by the hook's window note
    /// when it finds none): the note takes `resid` only when set.
    pub(super) swap_maybe: AtomicBool,
    /// Main 12-03 (`VICTORY_VK_TEX_SHRINK_SUPERSEDED`): shrunk to its
    /// coarsest level as a superseded texture no slot names; no grow until a
    /// slot names it again ([`on_named`]).
    pub(super) held_small: AtomicBool,
    /// WP-M28: sampled only at creation (no render, depth or storage usage;
    /// `tex::residency_eligible`).
    pub(super) sampled_only: bool,
    /// WP-M28: sticky; a copy, resolve or present named the texture. Such a
    /// texture never goes stale (a list re-executed later reads it with no
    /// heap slot to say so).
    pub(super) copy_src: AtomicBool,
    /// WP-M28: stale (see [`Textures::go_stale`]). Its own lock: the order is
    /// this → vkdesc's reverse map (the decision asks it) and this → `table`,
    /// never `cur` for writing while the map is asked. Held by the decision,
    /// [`Textures::on_named_with`] and `release`.
    pub(super) stale: Mutex<bool>,
    /// Main 12-04: the colour twins of a depth texture the title writes as
    /// unordered access ([`twin`]).
    pub(super) twin: Option<Arc<twin::Twin>>,
    /// Of a kind whose GPU writes are copied back into its title memory
    /// (`crate::vk_texback`; `VICTORY_TEXTURE_BACK`), with a source to land
    /// in. Fixed at creation.
    pub(super) back_kind: bool,
    /// `crate::vk_texback`'s state bits: [`BACK_EXEMPT`], [`BACK_SEEN`].
    pub(super) back: std::sync::atomic::AtomicU8,
    /// `crate::vk_texback`: the sequence number of the latest execution
    /// carrying a readback of it whose epoch has passed (its landing is
    /// queued or done: a landing of an earlier one is skipped, as the later
    /// one brings newer bytes).
    pub(super) back_seq: AtomicU64,
    /// A streamed texture under a handle ([`mips`]): never superseded or
    /// stale, its uploads never hashed (no guard or watch to re-upload it).
    pub(super) handle: bool,
    /// Hybrid B3: set once the texture's host `TxdStore` Class-B backing pages
    /// were decommitted after all expected subresources finished uploading.
    pub(super) host_decommitted: AtomicBool,
}

/// [`VkTexture::back`]: a texback landing wrote the texture's source where
/// the write watch can't tell it from the title's own stores (class B: the
/// landing is logged like any producer's write, and the drain marks the
/// texture). From then on its dirty re-uploads are skipped
/// ([`Textures::visit`], [`Textures::defer`]): the card is the writer of
/// these textures, and a re-upload would put the landed (older) bytes back
/// over what it wrote since. Class A sources need no exemption: their
/// landing's own write-watch bits are dropped (`vk_heap::own_write`).
const BACK_EXEMPT: u8 = 1;

/// [`VkTexture::back`]: recorded by `crate::vk_texback` once (its first
/// recording logs it).
const BACK_SEEN: u8 = 2;

/// Dirty re-uploads skipped for [`BACK_EXEMPT`] textures, all time.
pub(crate) static BACK_EXEMPT_SKIPS: AtomicU64 = AtomicU64::new(0);

impl VkTexture {
    /// See [`VkTexture::back_kind`].
    #[inline]
    pub(crate) fn texback(&self) -> bool {
        self.back_kind
    }

    /// See [`BACK_EXEMPT`].
    pub(crate) fn set_back_exempt(&self) {
        if self.back.load(Relaxed) & BACK_EXEMPT == 0 {
            self.back.fetch_or(BACK_EXEMPT, Relaxed);
        }
    }

    /// See [`BACK_EXEMPT`].
    pub(crate) fn back_exempt(&self) -> bool {
        self.back.load(Relaxed) & BACK_EXEMPT != 0
    }

    /// See [`BACK_SEEN`]: `true` the first time only.
    pub(crate) fn back_first_seen(&self) -> bool {
        self.back.load(Relaxed) & BACK_SEEN == 0
            && self.back.fetch_or(BACK_SEEN, Relaxed) & BACK_SEEN == 0
    }

    /// See [`VkTexture::back_seq`].
    pub(crate) fn back_seq(&self) -> &AtomicU64 {
        &self.back_seq
    }

    /// Released by the title ([`Textures::release`] stored its `last`).
    pub(crate) fn released(&self) -> bool {
        self.last.get().is_some()
    }
    /// See the field.
    pub(crate) fn twin(&self) -> Option<&Arc<twin::Twin>> {
        self.twin.as_ref()
    }

    /// WP-M28: see the field. A relaxed load first: a texture copied from
    /// every frame pays one load.
    pub(crate) fn note_copy_src(&self) {
        if !self.copy_src.load(Relaxed) {
            self.copy_src.store(true, Relaxed);
        }
    }

    /// WP-M28: see the field.
    pub(crate) fn is_stale(&self) -> bool {
        *lock(&self.stale)
    }

    /// Diagnostic (`VICTORY_VK_SLOT_AUDIT`): (stale, superseded, superseded
    /// and unslotted at the last audit, re-uploads, held small).
    pub(crate) fn stale_state(&self) -> (bool, bool, bool, u32, bool) {
        (
            self.is_stale(),
            self.superseded.load(Relaxed),
            self.superseded_unslotted.load(Relaxed),
            self.reup_count.load(Relaxed),
            self.held_small.load(Relaxed),
        )
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// WP-M25: see the field.
    pub(crate) fn superseded(&self) -> bool {
        !self.handle && self.superseded.load(Relaxed)
    }

    /// WP-M20a: the kind of memory the source bytes lay in at creation.
    pub(crate) fn source_class(&self) -> SourceClass {
        self.class
    }

    pub(crate) fn key(&self) -> TexKey {
        self.key
    }

    /// The engine's id of it (the counter's value; it fits `u32`, or the
    /// create is refused: [`CreateError::IdsExhausted`]).
    pub(crate) fn texture_id(&self) -> TextureId {
        TextureId(u32::try_from(self.id).expect("ids are checked at creation"))
    }

    /// The image now (a snapshot: after a swap the next call returns the new
    /// one). A list takes it once, at record time and keeps the Arc until its
    /// epoch passes (calling [`TexImage::used_until`]): the image then
    /// retires after the list is done with it, whatever swapped meanwhile.
    pub(crate) fn texture(&self) -> Arc<TexImage> {
        self.cur.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// [`Self::texture`] if the image is as `ask` wants it (else no reference
    /// is taken).
    pub(crate) fn texture_if(&self, ask: impl FnOnce(&TexImage) -> bool) -> Option<Arc<TexImage>> {
        let cur = self.cur.read().unwrap_or_else(|e| e.into_inner());
        ask(&cur).then(|| cur.clone())
    }

    /// Lock-free mirror of `self.texture().alias().is_some()`.
    #[inline]
    pub(crate) fn is_aliased(&self) -> bool {
        self.cur_aliased.load(Acquire)
    }

    /// Wave 23: current `vk::Image` handle readable lock-free.
    /// vk-repoint-res-cut: `SeqCst` (a plain load on x86), paired with
    /// [`Self::swap_image`]'s store and `vkdesc`'s shard mask: a writer that
    /// reads an old image here has its shard seen by the swap's re-point
    /// (`vkdesc::KEY_SHARDS`); one that reads the new one also sees the new
    /// `cur` (the store comes after its write lock).
    #[inline]
    pub(crate) fn current_image(&self) -> vk::Image {
        vk::Handle::from_raw(self.cur_image.load(std::sync::atomic::Ordering::SeqCst))
    }

    /// T2.1b: see the field (read before the image a translation is made
    /// from: a swap between the two leaves an old count with a new image).
    #[inline]
    pub(crate) fn swap_gen(&self) -> u32 {
        self.swaps.load(Acquire)
    }

    /// The finest level the current image holds (0: every level).
    pub(crate) fn first_level(&self) -> u32 {
        self.first.load(Relaxed)
    }

    /// Phase 2's swap: `new` becomes the image lists name; returns the one it
    /// replaces. The caller re-points, reads `last = submitted()`, calls
    /// `old.replace_at(last)` and drops its Arc: the image retires when the
    /// last list snapshot of it drops too.
    pub(super) fn swap_image(&self, new: tex::Texture) -> Arc<TexImage> {
        let first = new.first_level;
        let raw_img = vk::Handle::as_raw(new.image);
        let new = TexImage::new(new, self.dead.clone());
        let aliased = new.alias().is_some();
        self.swaps.fetch_add(1, AcqRel);
        let old = std::mem::replace(
            &mut *self.cur.write().unwrap_or_else(|e| e.into_inner()),
            new,
        );
        // vk-repoint-res-cut: `SeqCst` ([`Self::current_image`]).
        self.cur_image
            .store(raw_img, std::sync::atomic::Ordering::SeqCst);
        self.cur_aliased.store(aliased, Release);
        self.first.store(first, Relaxed);
        if first > 0 {
            mark_shrunk(self.texture_id());
        } else {
            // Every level again: `note_use_id`'s `first_level() > 0` test
            // would refuse it, so the filter need not send it there.
            clear_shrunk(self.texture_id());
        }
        old
    }

    /// The epoch stored at Release, if released.
    pub(crate) fn last(&self) -> Option<GpuEpoch> {
        self.last.get().copied()
    }
}
