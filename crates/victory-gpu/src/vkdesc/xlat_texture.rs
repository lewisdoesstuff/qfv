//! Translated texture views: what [`texture_view_fast`] wrote, kept in XLAT-2
//! and checked against the live image before it is written again.

use super::*;

/// T2.1b: what [`texture_view_fast`] wrote for a texture view record, when
/// that is the whole of it: the image descriptor of the texture made for
/// resource `resource` (`vk_tex`'s `TexKey::Resource`), the texture's id
/// and swap count, and the image the descriptor names. Its view (in the
/// view cache) lives while the image is the texture's (`forget_image` runs
/// only after a swap or the texture's end), so a hit checks, under the
/// slot's reverse-map shard as the full path does, that the texture of the
/// key is still this one, on this image, with no swap since; and then does
/// the full path's bookkeeping (view index, reverse map, kind, `note_use`,
/// `on_named`). Run 1660: 8.92M of 10.34M XLAT-2 misses per 10 s were
/// texture views.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TexXlat {
    pub(super) resource: usize,
    pub(super) texture_id: u64,
    pub(super) swaps: u32,
    pub(super) image: vk::Image,
    pub(super) bytes: victory_vk::desc::DescBytes,
    pub(super) unordered: bool,
    pub(super) is_handle: bool,
    pub(super) is_placed: bool,
}

/// The swap count's bits a [`TexXlat`] keeps (a hit also needs the image).
const TEX_SWAP_MASK: u32 = (1 << 24) - 1;
/// The descriptor bytes a [`TexXlat`] keeps (the heap's stride, 16 B: the
/// heap refuses a wider one).
const TEX_DESC_MAX: usize = 16;

impl TexXlat {
    #[inline]
    fn tex_key(&self) -> TexKey {
        if self.is_handle {
            TexKey::Handle(self.resource as u64)
        } else {
            TexKey::Resource(self.resource)
        }
    }

    /// What a write of `t`'s current image would keep (tests: the sync
    /// keeps what [`texture_view_fast`] wrote).
    #[cfg(test)]
    pub(crate) fn of(
        resource: usize,
        t: &VkTexture,
        unordered: bool,
        bytes: victory_vk::desc::DescBytes,
    ) -> TexXlat {
        let swaps = t.swap_gen();
        TexXlat {
            resource,
            texture_id: t.id(),
            swaps,
            image: t.texture().image,
            bytes,
            unordered,
            is_handle: false,
            is_placed: false,
        }
    }

    /// This, naming `image` (tests: a swap back to a reused handle).
    #[cfg(test)]
    pub(crate) fn with_image(self, image: vk::Image) -> TexXlat {
        TexXlat { image, ..self }
    }

    /// Whether what was kept still holds for `t`, the texture its key has
    /// now: the same texture (ids are never reused; a released key's next
    /// texture is another), no swap since (WP-20b's grow and shrink, the
    /// alias-private move: each is a [`VkTexture::swap_image`]), still on the
    /// kept image, and no twin an unordered view would name instead. Asked
    /// under the slot's reverse-map shard: a swap after it re-points the
    /// slot, which waits for the shard.
    pub(crate) fn holds_for(&self, t: &VkTexture) -> bool {
        t.id() == self.texture_id
            && t.swap_gen() & TEX_SWAP_MASK == self.swaps & TEX_SWAP_MASK
            && t.current_image() == self.image
            && !(self.unordered && t.twin().is_some())
    }
}

impl PartialEq for TexXlat {
    fn eq(&self, o: &Self) -> bool {
        self.resource == o.resource
            && self.texture_id == o.texture_id
            && self.swaps & TEX_SWAP_MASK == o.swaps & TEX_SWAP_MASK
            && self.image == o.image
            && self.bytes.as_slice() == o.bytes.as_slice()
            && self.unordered == o.unordered
            && self.is_handle == o.is_handle
            && self.is_placed == o.is_placed
    }
}

/// XLAT-2's packing of a texture view: the span words carry the image and
/// the resource/handle, then `[texture id | swaps << 32 | len << 56 | unordered <<
/// 61 | is_handle << 62 | is_placed << 63, descriptor bytes 0..8, 8..16]` (the
/// swap count's low 24 bits).
impl xlat2::Pack for TexXlat {
    fn pack(&self) -> Option<(u64, u64, [u64; xlat2::WORDS])> {
        let len = usize::from(self.bytes.len);
        let id = u32::try_from(self.texture_id).ok()?;
        if len > TEX_DESC_MAX || id == 0 {
            return None;
        }
        // Only the descriptor's own bytes (what follows them is not kept).
        let mut d = [0u8; TEX_DESC_MAX];
        d[..len].copy_from_slice(self.bytes.as_slice());
        let (a, b) = (
            u64::from_le_bytes(d[..8].try_into().unwrap_or([0; 8])),
            u64::from_le_bytes(d[8..].try_into().unwrap_or([0; 8])),
        );
        Some((
            vk::Handle::as_raw(self.image),
            self.resource as u64,
            [
                u64::from(id)
                    | u64::from(self.swaps & TEX_SWAP_MASK) << 32
                    | (len as u64) << 56
                    | u64::from(self.unordered) << 61
                    | u64::from(self.is_handle) << 62
                    | u64::from(self.is_placed) << 63,
                a,
                b,
            ],
        ))
    }

    fn unpack(start: u64, len: u64, w: [u64; xlat2::WORDS]) -> Option<Self> {
        let n = ((w[0] >> 56) & 0x1F) as usize;
        let id = w[0] as u32;
        if n > TEX_DESC_MAX || id == 0 || start == 0 {
            return None;
        }
        let mut bytes = victory_vk::desc::DescBytes {
            bytes: [0; victory_vk::desc::DESC_BYTES_MAX],
            len: n as u8,
        };
        bytes.bytes[..8].copy_from_slice(&w[1].to_le_bytes());
        bytes.bytes[8..16].copy_from_slice(&w[2].to_le_bytes());
        bytes.bytes[n..].fill(0);
        Some(TexXlat {
            resource: usize::try_from(len).ok()?,
            texture_id: u64::from(id),
            swaps: ((w[0] >> 32) as u32) & TEX_SWAP_MASK,
            image: vk::Handle::from_raw(start),
            bytes,
            unordered: (w[0] >> 61) & 1 != 0,
            is_handle: (w[0] >> 62) & 1 != 0,
            is_placed: (w[0] >> 63) & 1 != 0,
        })
    }
}

/// The process's XLAT-2 texture cache (view table entries only).
pub(super) static XLAT2_TEX: xlat2::DenseXlat = xlat2::DenseXlat::new();

/// Texture views are in XLAT-2 (always: what was kept is checked against the
/// texture at each hit).
pub(super) fn xlat2_tex_on() -> bool {
    true
}

/// Wave 11B: `VICTORY_VK_XLAT2_TEXEL` (default on; `0`: off, as before):
/// typed buffer views written with the texel array (a storage descriptor
/// and a texel one over the same range, r1v) are kept by the sync's caches
/// too ([`Xlat::texel`]), pinned ones with the wide apply. Run 2034 (house
/// pan, 10 s): 2.6M of the slow path's buffer records were these
/// (`sync_why` `unkept_texel` + `unkept_pinned`), at ~2.7k TSC cycles each
/// against ~0.9-1.6k for a kept one. Lap-flippable: off, a kept typed view
/// is a miss (the slow path writes it as before).
pub(super) fn xlat2_texel_on() -> bool {
    crate::toggled!("VICTORY_VK_XLAT2_TEXEL", on)
}

/// Whether a slot whose kind byte is `before_raw` can take a [`TexXlat`]
/// without the slow path: it pins no title range and has no texel
/// descriptor, BDA record or acceleration structure (an image or a buffer
/// before is fine: the hit moves the view index and the reverse map as the
/// full path does; a strides entry is cleared by the caller).
#[inline]
pub(super) fn tex_xlat_plain_before(before_raw: u8) -> bool {
    before_raw & (HAS_TITLE | HAS_TEXEL | HAS_REC | HAS_ACCEL) == 0
}

/// Why a kept texture translation was not written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TexMiss {
    /// The record no longer names the view it was kept for.
    Gone,
    /// The key's texture is another, gone, swapped, or on another image.
    Stale,
    /// The heap refused the descriptor.
    Refused,
}

/// Writes the kept `x` into view slot `slot` for record `words` (kind byte
/// `before_raw`, [`tex_xlat_plain_before`]), as [`texture_view_fast`] would:
/// the texture's use stamp, then under the slot's reverse-map shard the
/// check that the key's texture is `x`'s on `x`'s image with no swap since,
/// the view index, the descriptor, the reverse map and the slot's kind; the
/// rest after the lock. Nothing written on an error.
pub(super) fn tex_xlat_apply(
    b: &Backend,
    slot: u32,
    words: [u32; 3],
    x: &TexXlat,
) -> Result<(), TexMiss> {
    let mut ts = st_now();
    let view = crate::descriptor::view_of_words(words).ok_or(TexMiss::Gone)?;
    let key = x.tex_key();
    let names = if x.is_placed {
        match &view {
            View::Placed(u, resource, desc) if *u == x.unordered && resource[0] != 1 => {
                let addr = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                if x.is_handle {
                    addr == x.resource as u64 && crate::vk_tex::mips::is_handle(addr)
                } else {
                    texture_source(&view).is_some_and(|s| s.key == key)
                }
            }
            _ => false,
        }
    } else {
        match &view {
            View::Shader(r, _) if !x.unordered => {
                if !x.is_handle {
                    *r == x.resource
                } else {
                    texture_source(&view).is_some_and(|s| s.key == key)
                }
            }
            View::Unordered(r, _, _) if x.unordered => {
                if !x.is_handle {
                    *r == x.resource
                } else {
                    texture_source(&view).is_some_and(|s| s.key == key)
                }
            }
            _ => false,
        }
    };
    if !names {
        return Err(TexMiss::Gone);
    }
    ts = st(S_TX_VIEW, ts);
    let t = crate::vk_tex::global().lookup(&key).ok_or(TexMiss::Stale)?;
    if t.id() != x.texture_id {
        return Err(TexMiss::Stale);
    }
    ts = st(S_TX_LOOKUP, ts);
    crate::vk_tex::note_use(t.texture_id(), crate::frame::current() as u32);
    ts = st(S_TX_USE, ts);
    let kind = image_kind(x.unordered);
    let (slot_named, old) = {
        let mut rev = rev_slot(slot);
        // vk-repoint-res-cut: the key's bucket is held in this shard before
        // `holds_for` reads the texture's image ([`KEY_SHARDS`]).
        let held = rev.hold(&key);
        if !x.holds_for(&t) {
            rev.unhold(held);
            return Err(TexMiss::Stale);
        }
        ts = st(S_TX_LOCK, ts);
        // Wave H6c: when this slot already holds `(x.image, kind)` for the same
        // live texture (guaranteed not retired since `holds_for` passed under
        // `rev.hold`), skip the `ViewCache` shard mutex lock completely.
        let already_noted = rev.by_slot.get(&slot).is_some_and(|n| {
            n.key == key
                && n.image == Some(x.image)
                && n.unordered == x.unordered
                && n.texture_id == t.id()
        }) && b.views.is_occupied(slot);
        if !already_noted {
            b.views.note_slot(x.image, slot, kind);
        } else {
            debug_assert_eq!(b.views.slot_image(slot), Some((x.image, kind)));
        }
        ts = st(S_TX_NOTE, ts);
        // The index moved on a refusal: the full path that follows writes
        // the slot.
        let written = {
            let _defer = image_defer();
            b.heap.write_image_fast(slot, &x.bytes, false)
        };
        let old = match written {
            Ok(old) => old,
            Err(_) => {
                rev.unhold(held);
                return Err(TexMiss::Refused);
            }
        };
        ts = st(S_TX_WRITE, ts);
        let named = name_texture_slot(
            &mut rev,
            slot,
            Some(key),
            &view,
            x.unordered,
            t.id(),
            Fill::Image(x.image),
        );
        rev.unhold(held);
        (named, old)
    };
    ts = st(S_TX_NAME, ts);
    finish_texture_slot(
        b,
        slot,
        Some(key),
        Some(&t),
        Fill::Image(x.image),
        slot_named,
        old,
    );
    st(S_TX_FINISH, ts);
    Ok(())
}

/// The checker's verdict on a texture hit `kept` whose full path gave
/// `full` and left the slot's kind byte `raw` and texture id `tex_id`.
pub(super) fn xlat2_tex_check(
    words: [u32; 3],
    kept: &TexXlat,
    full: Option<&TexXlat>,
    raw: u8,
    tex_id: u32,
    m: &mut SyncMeters,
) {
    let same = full == Some(kept)
        && raw == code(image_kind(kept.unordered))
        && u64::from(tex_id) == kept.texture_id;
    if same {
        m.x2[xlat2::TEX_CHECK_OK] += 1;
        return;
    }
    m.x2[xlat2::CHECK_BAD] += 1;
    m.x2[xlat2::TEX_CHECK_BAD] += 1;
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Relaxed) < 16 {
        tracing::warn!(
            ?words,
            ?kept,
            ?full,
            raw,
            tex_id,
            "vk: XLAT-2 check: the kept texture translation differs from the full path's"
        );
    }
}
