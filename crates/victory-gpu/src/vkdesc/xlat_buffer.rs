//! Translated buffer views: what [`write_view`] made of a record, kept per
//! thread ([`xlat`]) and for the process ([`xlat2`]), and written again without
//! decoding.
//!
//! Invariant: a kept translation is used only while the address table it was
//! made against is the current one, and only over a slot whose kind byte says
//! that nothing else has to be let go of.

use super::*;

// ---- translated records (vk-desc-fast) -----------------------------------

/// What [`write_view`] made of a record in a slot, when that is the whole of
/// it: the buffer descriptor written (no title range pinned), the slot's kind
/// byte afterwards (its kind code, and [`HAS_STRIDE`] at most) and its
/// strides entry. Run 1531 (`VICTORY_VK_VIEW_SPLIT`): a changed buffer slot
/// cost ~340 ns, mostly the view's lookup (`QUICK`, `LIVE`), its plan and
/// the address table's resolve, all random reads; the title's per-draw
/// tables write the same few thousand records into new slots every frame.
/// A record seen before is written again from this (one direct-mapped read).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Xlat {
    pub(super) desc: BufferDesc,
    pub(super) raw: u8,
    pub(super) stride: u32,
    pub(super) address: u64,
    /// The view's title address (its span is `desc`'s length from it):
    /// what XLAT-2 checks the address epochs of.
    pub(super) title: u64,
    /// Wave 11B (`VICTORY_VK_XLAT2_TEXEL`): a typed buffer view written with
    /// the texel array (r1v) is a storage descriptor in binding 0 (`desc`)
    /// and a texel one of this format in binding 1, over the same range and
    /// with the same access. `None`: no texel descriptor (the slot's texel
    /// one, if any, is nulled).
    pub(super) texel: Option<vk::Format>,
}

impl Xlat {
    /// The binding 1 descriptor of a typed view ([`Xlat::texel`]).
    pub(super) fn texel_desc(&self) -> Option<BufferDesc> {
        let format = self.texel?;
        match self.desc {
            BufferDesc::Storage {
                address,
                len,
                writable,
            } => Some(BufferDesc::Texel {
                address,
                len,
                format,
                writable,
            }),
            _ => None,
        }
    }

    /// The descriptor's card address and length.
    pub(super) fn card(&self) -> (u64, u64) {
        match self.desc {
            BufferDesc::Cbv { address, len }
            | BufferDesc::Storage { address, len, .. }
            | BufferDesc::Texel { address, len, .. } => (address, len),
        }
    }

    /// The descriptor's kind for XLAT-2's checker (0 constant, 1 storage,
    /// 2 texel).
    fn kind_index(&self) -> usize {
        match self.desc {
            BufferDesc::Cbv { .. } => 0,
            BufferDesc::Storage { .. } => 1,
            BufferDesc::Texel { .. } => 2,
        }
    }
}

/// XLAT-2's packing: `[card address, tag | writable << 2 | texel << 3 |
/// raw << 8 | format << 32, stride]`, the span being `(title, len)`. The
/// strides entry's address is the title address whenever there is one. A
/// storage descriptor with a texel one ([`Xlat::texel`], bit 3) keeps the
/// texel format where a texel descriptor keeps its own.
impl xlat2::Pack for Xlat {
    fn pack(&self) -> Option<(u64, u64, [u64; xlat2::WORDS])> {
        let (address, len) = self.card();
        let (tag, writable, format) = match (self.desc, self.texel) {
            (BufferDesc::Cbv { .. }, None) => (0u64, false, 0i32),
            (BufferDesc::Storage { writable, .. }, None) => (1, writable, 0),
            (BufferDesc::Storage { writable, .. }, Some(f)) => (1 | 8, writable, f.as_raw()),
            (
                BufferDesc::Texel {
                    writable, format, ..
                },
                None,
            ) => (2, writable, format.as_raw()),
            _ => return None,
        };
        let stride_ok = if self.raw & HAS_STRIDE != 0 {
            self.address == self.title
        } else {
            self.address == 0 && self.stride == 0
        };
        stride_ok.then_some((
            self.title,
            len,
            [
                address,
                tag | u64::from(writable) << 2
                    | u64::from(self.raw) << 8
                    | u64::from(format as u32) << 32,
                u64::from(self.stride),
            ],
        ))
    }

    fn unpack(start: u64, len: u64, w: [u64; xlat2::WORDS]) -> Option<Self> {
        let writable = w[1] & 4 != 0;
        let desc = match w[1] & 3 {
            0 => BufferDesc::Cbv { address: w[0], len },
            1 => BufferDesc::Storage {
                address: w[0],
                len,
                writable,
            },
            2 => BufferDesc::Texel {
                address: w[0],
                len,
                format: vk::Format::from_raw((w[1] >> 32) as u32 as i32),
                writable,
            },
            _ => return None,
        };
        let texel = if w[1] & 8 != 0 {
            if w[1] & 3 != 1 {
                return None;
            }
            Some(vk::Format::from_raw((w[1] >> 32) as u32 as i32))
        } else {
            None
        };
        let raw = (w[1] >> 8) as u8;
        Some(Xlat {
            desc,
            raw,
            stride: w[2] as u32,
            address: if raw & HAS_STRIDE != 0 { start } else { 0 },
            title: start,
            texel,
        })
    }
}

/// The process's XLAT-2 cache.
pub(super) static XLAT2: xlat2::DenseXlat = xlat2::DenseXlat::new();

/// XLAT-2 is always on (Stage 0 cleanup, runs 2072..2089).
pub(super) fn xlat2_on() -> bool {
    true
}

/// `VICTORY_VK_XLAT2_CHECK=n`: every n-th XLAT-2 hit of a thread also takes
/// the full path and compares (0, the default: never).
pub(super) fn xlat2_check_every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_XLAT2_CHECK")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

std::thread_local! {
    static XLAT2_TICK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Whether this XLAT-2 hit is one the checker takes.
#[inline]
pub(super) fn xlat2_check_due() -> bool {
    let n = xlat2_check_every();
    n != 0
        && XLAT2_TICK
            .try_with(|c| {
                let t = c.get() + 1;
                c.set(if t >= n { 0 } else { t });
                t >= n
            })
            .unwrap_or(false)
}

/// H18b-A: the upload ring's `(start, end)` while its placed buffer views
/// stay out of XLAT-2 ([`xlat2::xlat2_opt_on`]); `None` otherwise.
#[inline]
pub(super) fn xlat2_ring_now() -> Option<(usize, usize)> {
    if xlat2::xlat2_opt_on() {
        crate::vram_home::vk_ring_bounds()
    } else {
        None
    }
}

/// H18b-A: whether `words` is a placed buffer view whose resource lies in
/// `ring` (decoded from the words alone: no shape read).
#[inline(always)]
pub(super) fn ring_placed_in(words: [u32; 3], ring: Option<(usize, usize)>) -> bool {
    match (ring, crate::descriptor::placed_buffer_address(words)) {
        (Some((start, end)), Some(a)) => (start as u64) <= a && a < end as u64,
        _ => false,
    }
}

/// Where XLAT-2 keeps the record `words` (a view record): a table entry by
/// its index, a constant or placed view (whole in its words) hashed;
/// another kind is not kept.
#[inline]
pub(super) fn xlat2_at(words: [u32; 3]) -> Option<xlat2::At> {
    use crate::descriptor::RecordKind;
    match crate::descriptor::record_kind(words) {
        RecordKind::Entry => Some(xlat2::At::Dense(words[1])),
        RecordKind::Constant | RecordKind::Placed => Some(xlat2::At::Hashed),
        RecordKind::Other => None,
    }
}

/// The checker's verdict on a hit `kept` whose full path gave `full`.
pub(super) fn xlat2_check(words: [u32; 3], kept: &Xlat, full: Option<&Xlat>, m: &mut SyncMeters) {
    if full == Some(kept) {
        m.x2[xlat2::CHECK_OK] += 1;
        return;
    }
    m.x2[xlat2::CHECK_BAD] += 1;
    let kind = full.map_or(3, |_| kept.kind_index());
    m.x2[xlat2::BAD_BY_KIND + kind] += 1;
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Relaxed) < 16 {
        tracing::warn!(
            ?words,
            ?kept,
            ?full,
            "vk: XLAT-2 check: the kept translation differs from the full path's"
        );
    }
}

pub(super) type XlatCache = xlat::Cache<Xlat, std::sync::Arc<victory_vk::addr::AddrTable>>;

std::thread_local! {
    pub(super) static XLAT: std::cell::RefCell<XlatCache> = std::cell::RefCell::new(XlatCache::default());
}

/// Since the last split line: `[hits, fills]` of the translated-record cache.
pub(crate) static XLAT_COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether a slot whose kind byte is `before_raw` can take an [`Xlat`]
/// without the slow path: it names no image (no reverse map or image array
/// to leave), pins no title range, has no texel descriptor, BDA record or
/// acceleration structure. Its strides entry is set or cleared by the apply.
#[inline]
pub(super) fn xlat_plain_before(before_raw: u8) -> bool {
    before_raw & (HAS_TITLE | HAS_TEXEL | HAS_REC | HAS_ACCEL) == 0
        && !matches!(before_raw & 0x07, 1 | 2)
}

/// vk-desc-micro-opt: `VICTORY_VK_XLAT2_WIDE` (default on; `0`: off, as
/// before). Run 1932 (`sync_why`): of the slow path's buffer records, ~3M
/// / 10 s were not kept because they pin their title range (class B), and
/// ~2.1M + ~1.5M never asked the cache because the slot pinned one or held
/// an image. With this the cache keeps pinned translations and its apply
/// takes a slot that pins a range, holds an image or a texel descriptor:
/// it does what the full path does for those ([`xlat_apply`]).
fn xlat2_wide_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_XLAT2_WIDE").map_or(true, |v| v.trim() != "0"))
}

/// [`xlat2_wide_on`] for this sync run (off in the A/B's off runs).
#[inline]
pub(super) fn xlat_wide_now() -> bool {
    xlat2_wide_on() && ab_off() & AB_WIDE == 0
}

/// [`xlat_plain_before`] for the sync's own caches (XLAT, XLAT-2): with
/// `wide`, a slot that pins a title range, names an image or holds a texel
/// descriptor qualifies too ([`xlat_apply`] lets go of them). A BDA record
/// or an acceleration structure never does. (B4's card path keeps
/// [`xlat_plain_before`]: it writes binding 0 only.)
#[inline]
pub(super) fn xlat_ok_before(before_raw: u8, wide: bool) -> bool {
    if wide {
        before_raw & (HAS_REC | HAS_ACCEL) == 0
    } else {
        xlat_plain_before(before_raw)
    }
}

/// Writes `x` into view slot `slot` (kind byte `before_raw`, which
/// [`xlat_ok_before`] took), as [`write_view_out`] would for its record:
/// a slot that named an image lets go of it first ([`leave_image`], before
/// the store), a pinned translation pins its title range and a slot that
/// pinned one lets go of it ([`put_buffer_fast`]), a texel descriptor is
/// nulled, the strides entry set or cleared. False: the heap refused it (the
/// slot is left to the slow path).
#[inline]
pub(super) fn xlat_apply(
    b: &Backend,
    slot: u32,
    kind_cell: &AtomicU8,
    before_raw: u8,
    x: &Xlat,
) -> bool {
    // Wave 11B: a typed view's texel descriptor (binding 1); without the
    // texel array (never kept so) the slow path writes it.
    let texel = x.texel_desc();
    if x.texel.is_some() && (texel.is_none() || !b.heap.has_texel_array()) {
        return false;
    }
    let before = kind_from(before_raw);
    let was_image = before.is_some_and(is_image_kind);
    let had_title = before_raw & HAS_TITLE != 0;
    let pin = (x.raw & HAS_TITLE != 0).then(|| Range::new(x.title, x.card().1));
    let mut t = st_now();
    if was_image || had_title || pin.is_some() {
        if was_image {
            leave_image(b, slot, before);
            t = st(S_AP_LEAVE, t);
        }
        // The image null (`was_image`) through the batch.
        let _defer = was_image.then(image_defer).flatten();
        if !put_buffer_metered(b, slot, &x.desc, pin, was_image, had_title, &mut t) {
            return false;
        }
        t = st_now();
    } else {
        let fast = match x.desc {
            BufferDesc::Storage { address, len, .. } if len > 0 && address % 16 == 0 => {
                b.heap.write_storage_inline(slot, address, len)
            }
            BufferDesc::Cbv { address, len } if len > 0 => {
                b.heap.write_cbv_ssbo_inline(slot, address, len)
            }
            _ => false,
        };
        if fast {
            count(WRITTEN, 1);
        } else {
            match b
                .heap
                .write_buffer_fast(&b.dev, slot, &x.desc, None, false, false)
            {
                Ok(_) => count(WRITTEN, 1),
                Err(_) => return false,
            }
        }
        t = st(S_AP_WRITE, t);
    }
    let _side = StEnd(S_AP_SIDE, t);
    let mut raw = x.raw;
    if let Some(td) = texel.as_ref() {
        // As `write_view_out`: a texel descriptor that did not go in leaves
        // the slot without one.
        if b.heap.write_texel(&b.dev, slot, Some(td)).is_ok() {
            count(TEXELS, 1);
        } else {
            raw &= !HAS_TEXEL;
        }
    } else if before_raw & HAS_TEXEL != 0 && b.heap.has_texel_array() {
        let _ = b.heap.write_texel(&b.dev, slot, None);
    }
    if x.raw & HAS_STRIDE != 0 {
        b.strides.set(slot, x.stride, x.address);
    } else if before_raw & HAS_STRIDE != 0 {
        b.strides.clear(slot);
    }
    if before_raw != raw {
        kind_cell.store(raw, std::sync::atomic::Ordering::Release);
    }
    true
}
