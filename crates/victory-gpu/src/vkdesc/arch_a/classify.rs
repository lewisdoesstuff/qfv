//! Whether a record is the card's to write or the CPU's: by its kind, by the
//! plan of its dictionary entry, and by what its slot holds.

use super::*;

// ---- the pre-filter ------------------------------------------------------------------

/// Why a dictionary record stays on the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DictWhy {
    /// A texture view (an image descriptor).
    Img,
    /// Any other view the card does not make (V3: the `W_*` reason; was
    /// mostly typed buffers before V3).
    Texel(u8),
    /// Its generation's way is still read by a batch in flight.
    Busy,
    /// Past the card's dictionary, or the record names no live entry.
    Cap,
    /// V4: a texture view the card makes, over a slot outside the ring.
    ImgStatic,
}

impl DictWhy {
    /// Its tally index (`Tally::dict`).
    pub(super) fn idx(self) -> usize {
        match self {
            DictWhy::Img => 0,
            DictWhy::Texel(_) => 1,
            DictWhy::Busy => 2,
            DictWhy::Cap => 3,
            DictWhy::ImgStatic => 4,
        }
    }
}

/// What a record over a slot needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Class {
    /// The card's; `texel`: a typed buffer view (the card writes binding 1);
    /// `img`: V4, a texture view (the card writes binding 2, the slot's
    /// image dropped in queue order when the CPU takes it back).
    Card {
        texel: bool,
        img: bool,
    },
    /// The card's, V5: a texture view of placed memory, staged as the record
    /// of image table entry `i` (`img::placed`).
    Placed {
        i: u32,
        generation: u32,
    },
    Tex,
    Dict(DictWhy),
    Other,
}

impl Class {
    pub(super) const PLAIN: Class = Class::Card {
        texel: false,
        img: false,
    };

    #[inline]
    pub(super) fn card(self) -> bool {
        self.taken().is_some()
    }

    /// The card's: whether it writes binding 1, binding 2, and the record
    /// (after its tag) the slot is staged with if not the title's (V5).
    #[inline]
    pub(super) fn taken(self) -> Option<(bool, bool, Option<[u32; 2]>)> {
        match self {
            Class::Card { texel, img } => Some((texel, img, None)),
            Class::Placed { i, generation } => Some((false, true, Some([i, generation]))),
            _ => None,
        }
    }
}

/// `dict_state`'s states (`generation << 8 | why << 2 | state`): on the
/// card in way `generation & 1`; the CPU's, a texture view; the CPU's,
/// anything else (`why` a `W_*` reason, or for the card's a `WC_*` kind).
pub(super) const D_CARD: u64 = 1;
pub(super) const D_IMG: u64 = 2;
pub(super) const D_OTHER: u64 = 3;
/// The card's entries: a plain buffer view, a typed one (binding 1 too:
/// its card address checked against the address table's sequence), a null.
pub(super) const WC_PLAIN: u8 = 0;
pub(super) const WC_TEXEL: u8 = 1;
pub(super) const WC_NULL: u8 = 2;
// V4: `img::WC_IMG` (3), a texture view; an image null (part 1).
pub(super) const WC_NULL_IMG: u8 = 4;
/// The CPU's (counted apart in `exc_dict_texel`).
pub(super) const W_SAMPLER: u8 = 1;
pub(super) const W_ACCEL: u8 = 2;
pub(super) const W_NULL_IMG: u8 = 3;
pub(super) const W_TEXEL_CPU: u8 = 4;
pub(super) const W_OTHER: u8 = 5;
pub(super) const W_MOVED: u8 = 6;

#[inline]
pub(super) fn dict_word(generation: u32, why: u8, state: u64) -> u64 {
    u64::from(generation) << 8 | u64::from(why) << 2 | state
}

/// What the pre-filter's classify reads besides the record: the backend
/// (the heap's nulls and texel descriptors) and the sync's address table
/// (a typed view's card address).
#[derive(Clone, Copy)]
pub(super) struct Cx<'a> {
    pub(super) b: &'a Backend,
    pub(super) snap: &'a victory_vk::addr::AddrTable,
    /// V5 is on for this staging (`img::v5_on`), and its frame.
    pub(super) v5: bool,
    pub(super) frame: u32,
}

/// A dictionary record's plan as the card makes it ([`dict_plan`]).
enum DictPlan {
    /// The way's entry and its `WC_*` kind.
    Entry(xl::DictEntry, u8),
    /// A texture view (`unordered`: an unordered one): V4's, else the CPU's.
    Img(bool),
    /// The CPU's for this generation (`W_*`).
    Cpu(u8),
    /// The CPU's now, not kept (a typed view whose range does not resolve
    /// yet: an arena the CPU path binds lazily).
    CpuNow(u8),
}

/// The null entry of a plan of `kind` (binding 0 gets the heap's null of
/// it; `strides`: a zero-length buffer view's `(stride, va)`).
fn null_entry(b: &Backend, kind: NullKind, strides: Option<(u32, u64)>) -> xl::DictEntry {
    let (stride, va) = strides.unwrap_or((0, 0));
    xl::DictEntry {
        va,
        len: 0,
        stride,
        flags: xl::DF_NULL | if strides.is_some() { xl::DF_STRIDES } else { 0 },
        card: 0,
        bytes: b.heap.null_slot_bytes(kind),
    }
}

/// The card's entry of a dictionary record whose view is not a plain
/// buffer view with a length (`gx_of` is `None`), as the CPU path
/// (`write_view`) writes it: a typed buffer view (texel array on) is a
/// storage descriptor in binding 0, its texel descriptor (packed here for
/// the card address the view resolves to under `snap`) in binding 1; a null
/// plan, a zero-length buffer or constant buffer view is binding 0's null of
/// its kind. Everything else stays the CPU's.
fn dict_plan(cx: Cx<'_>, xg: &XlatGpu, words: [u32; 3]) -> DictPlan {
    let b = cx.b;
    let Some(view) = crate::descriptor::view_of_words(words) else {
        return DictPlan::Cpu(W_OTHER);
    };
    let buffer_base =
        |r: usize| crate::resource::buffer_bytes(r as This).map(|(base, _)| base as u64);
    match plan(&view, buffer_base) {
        Plan::Texture { unordered } => DictPlan::Img(unordered),
        Plan::Sampler => DictPlan::Cpu(W_SAMPLER),
        Plan::Accel(_) => DictPlan::Cpu(W_ACCEL),
        Plan::Null(kind) => match kind {
            NullKind::Storage | NullKind::UniformTexel | NullKind::StorageTexel => {
                DictPlan::Entry(null_entry(b, kind, None), WC_NULL)
            }
            // V4 part 1: an image null (`write_null_fast`): binding 0's null
            // of the kind, binding 2's too where it held an image (the card's
            // only: a CPU slot handed over holds none), no strides entry.
            NullKind::SampledImage | NullKind::StorageImage if null_img_on() => {
                let mut e = null_entry(b, kind, None);
                e.flags |= xl::DF_IMG;
                DictPlan::Entry(e, WC_NULL_IMG)
            }
            _ => DictPlan::Cpu(W_NULL_IMG),
        },
        Plan::Cbv { address, size } => {
            if size == 0 {
                DictPlan::Entry(null_entry(b, NullKind::Uniform, None), WC_NULL)
            } else {
                DictPlan::Entry(xl::DictEntry::plain(address, size, 0, true), WC_PLAIN)
            }
        }
        Plan::Buffer {
            address,
            len,
            shape,
            writable,
            stride,
        } => {
            let both = b.heap.has_texel_array() && matches!(shape, Shape::Texel(_));
            let kind = if both {
                NullKind::Storage
            } else {
                buffer_kind(shape, writable)
            };
            if len == 0 {
                // `write_view`: nothing resolved, the null of the kind, the
                // strides entry as planned.
                return DictPlan::Entry(null_entry(b, kind, Some((stride, address))), WC_NULL);
            }
            let Ok(len32) = u32::try_from(len) else {
                return DictPlan::Cpu(W_OTHER);
            };
            match shape {
                Shape::Storage => DictPlan::Entry(
                    xl::DictEntry::plain(address, len32, stride, false),
                    WC_PLAIN,
                ),
                Shape::Texel(format) if both && xg.has_texel() => {
                    let Ok(r) = cx.snap.resolve(address, len) else {
                        return DictPlan::CpuNow(W_TEXEL_CPU);
                    };
                    match b
                        .heap
                        .texel_desc_bytes(&b.dev, r.address, len, format, writable)
                    {
                        Some(bytes) => DictPlan::Entry(
                            xl::DictEntry {
                                va: address,
                                len: len32,
                                stride,
                                flags: xl::DF_TEXEL,
                                card: r.address,
                                bytes,
                            },
                            WC_TEXEL,
                        ),
                        None => DictPlan::Cpu(W_TEXEL_CPU),
                    }
                }
                Shape::Texel(_) => DictPlan::Cpu(W_TEXEL_CPU),
            }
        }
    }
}

/// Per dictionary entry: the address table sequence its typed view's texel
/// descriptor was last checked under (0: none).
fn dict_seq() -> &'static [AtomicU64] {
    static S: OnceLock<Box<[AtomicU64]>> = OnceLock::new();
    S.get_or_init(|| (0..xl::DICT_CAP).map(|_| AtomicU64::new(0)).collect())
}

/// A typed view's entry `i` on the card: still packed for the card address
/// it resolves to under `snap` (checked once per address table)? `false`:
/// it moved (or no longer resolves): the CPU's from now on.
fn texel_entry_holds(cx: Cx<'_>, xg: &XlatGpu, i: u32, generation: u32) -> bool {
    let seq = cx.snap.seq();
    let cell = &dict_seq()[i as usize];
    if cell.load(Relaxed) == seq {
        return true;
    }
    let ok = xg.dict_entry(i, generation).is_some_and(|e| {
        cx.snap
            .resolve(e.va, u64::from(e.len))
            .is_ok_and(|r| r.address == e.card)
    });
    if ok {
        cell.store(seq, Relaxed);
    }
    ok
}

/// The record's class (one or two loads; shapes and dictionary entries are
/// put on the card the first time a record names them). `ring`: the slot is
/// in the sweep's range (V4: a texture view is the card's only there).
#[inline]
pub(super) fn classify(
    cx: Cx<'_>,
    w: &Writer<'_>,
    xg: &XlatGpu,
    x: &XCore,
    words: [u32; 3],
    ring: bool,
) -> Class {
    if words[0] != crate::descriptor::VIEW_TAG {
        return Class::PLAIN;
    }
    match words[2] >> 30 {
        1 => Class::PLAIN,
        2 => {
            let (base, n) = crate::descriptor::placed_parts(words);
            if base == 0 || n as usize >= xl::SHAPE_CAP {
                return Class::Other;
            }
            let cell = &x.shape_state[n as usize];
            match cell.load(std::sync::atomic::Ordering::Acquire) {
                1 => Class::PLAIN,
                2 => Class::Other,
                _ => match crate::descriptor::placed_shape_fast(n as usize) {
                    Some(Some((offset, len, stride)))
                        if len > 0
                            && len <= u64::from(u32::MAX)
                            && offset < 1 << 62
                            && xg.put_shape(n as usize, offset, len as u32, stride) =>
                    {
                        cell.store(1, std::sync::atomic::Ordering::Release);
                        Class::PLAIN
                    }
                    Some(_) => {
                        cell.store(2, std::sync::atomic::Ordering::Release);
                        Class::Other
                    }
                    None => Class::Other,
                },
            }
        }
        3 if cx.v5 && ring => img::placed::classify(cx, w, xg, x, words),
        3 => Class::Tex,
        _ => {
            let (i, generation) = (words[1], words[2]);
            if i as usize >= img::placed::OWN_BASE || !crate::descriptor::record_still_names(words)
            {
                return Class::Dict(DictWhy::Cap);
            }
            let way = i as usize * 2 + (generation & 1) as usize;
            let cell = &x.dict_state[i as usize];
            let st = cell.load(std::sync::atomic::Ordering::Acquire);
            // V5: a view the CPU has for a while only is asked for again.
            let again = st & 3 == D_IMG && cx.v5 && img::asked_again(st, i, cx.frame);
            if st >> 8 == u64::from(generation) && st & 3 != 0 && !again {
                let why = (st >> 2 & 0x3f) as u8;
                match st & 3 {
                    D_CARD => {}
                    D_IMG => return Class::Dict(DictWhy::Img),
                    _ => return Class::Dict(DictWhy::Texel(why)),
                }
                if why == WC_TEXEL && !texel_entry_holds(cx, xg, i, generation) {
                    // Its card address moved: the CPU's for this generation
                    // (the card defers a slot it meets in a batch already).
                    cell.store(
                        dict_word(generation, W_MOVED, D_OTHER),
                        std::sync::atomic::Ordering::Release,
                    );
                    return Class::Dict(DictWhy::Texel(W_MOVED));
                }
                let image = matches!(why, img::WC_IMG | img::WC_IMG_U);
                if image {
                    if !ring {
                        return Class::Dict(DictWhy::ImgStatic);
                    }
                    if why == img::WC_IMG_U && !cx.v5 {
                        return Class::Dict(DictWhy::Img);
                    }
                    img::met(i, cx.frame);
                }
                let use_ = &x.dict_use[way];
                let ser = w.serial();
                if use_.load(Relaxed) != ser {
                    use_.store(ser, Relaxed);
                }
                return Class::Card {
                    texel: why == WC_TEXEL,
                    img: image,
                };
            }
            let (entry, wc) = match gpu::gx_of(words) {
                Some(gx) => {
                    let cbv = gx.raw & 0x07 == code(NullKind::Uniform);
                    (
                        xl::DictEntry::plain(gx.address, gx.len, gx.stride, cbv),
                        WC_PLAIN,
                    )
                }
                None => match dict_plan(cx, xg, words) {
                    DictPlan::Entry(e, wc) => (e, wc),
                    DictPlan::Img(unordered) if img::on(xg) && (!unordered || cx.v5) => {
                        // V4: the way first (no table entry put for a way
                        // that cannot be written now).
                        let last = x.dict_use[way].load(Relaxed);
                        if last != 0 && !w.done(last) {
                            return Class::Dict(DictWhy::Busy);
                        }
                        match img::pack(cx, w, x, i, generation, words, unordered) {
                            img::Pack::Card(e) if unordered => (e, img::WC_IMG_U),
                            img::Pack::Card(e) => (e, img::WC_IMG),
                            img::Pack::Sticky => {
                                cell.store(
                                    dict_word(generation, 0, D_IMG),
                                    std::sync::atomic::Ordering::Release,
                                );
                                return Class::Dict(DictWhy::Img);
                            }
                            img::Pack::Retry => {
                                if cx.v5 {
                                    cell.store(
                                        dict_word(generation, img::W_AGAIN, D_IMG),
                                        std::sync::atomic::Ordering::Release,
                                    );
                                }
                                return Class::Dict(DictWhy::Img);
                            }
                        }
                    }
                    DictPlan::Img(unordered) => {
                        // An unordered one: V5's, if it is on later.
                        let why = if unordered { img::W_AGAIN } else { 0 };
                        cell.store(
                            dict_word(generation, why, D_IMG),
                            std::sync::atomic::Ordering::Release,
                        );
                        return Class::Dict(DictWhy::Img);
                    }
                    DictPlan::Cpu(why) => {
                        cell.store(
                            dict_word(generation, why, D_OTHER),
                            std::sync::atomic::Ordering::Release,
                        );
                        return Class::Dict(DictWhy::Texel(why));
                    }
                    DictPlan::CpuNow(why) => return Class::Dict(DictWhy::Texel(why)),
                },
            };
            // The way the generation takes is rewritten only once the last
            // batch that named it is done.
            let use_ = &x.dict_use[way];
            let last = use_.load(Relaxed);
            if last != 0 && !w.done(last) {
                return Class::Dict(DictWhy::Busy);
            }
            xg.put_dict(i, generation, &entry);
            if wc == WC_TEXEL {
                dict_seq()[i as usize].store(cx.snap.seq(), Relaxed);
            }
            cell.store(
                dict_word(generation, wc, D_CARD),
                std::sync::atomic::Ordering::Release,
            );
            let image = matches!(wc, img::WC_IMG | img::WC_IMG_U);
            if image {
                if !ring {
                    // On the card for the ring's slots; this one the CPU's.
                    return Class::Dict(DictWhy::ImgStatic);
                }
                img::met(i, cx.frame);
            }
            use_.store(w.serial(), Relaxed);
            Class::Card {
                texel: wc == WC_TEXEL,
                img: image,
            }
        }
    }
}

/// Whether a CPU slot of kind byte `k` (and texture id `tex`) holds nothing
/// the CPU must undo before the card writes it. `texel`: the card writes
/// binding 1 (V3: a slot holding a texel descriptor is handed over too,
/// seeded so, and the card nulls binding 1 under any other record).
#[inline]
pub(super) fn handable(k: u8, tex: u32, texel: bool) -> bool {
    let undo = if texel {
        HAS_REC | HAS_ACCEL
    } else {
        HAS_TEXEL | HAS_REC | HAS_ACCEL
    };
    tex == 0
        && k & undo == 0
        && matches!(
            k & !(HAS_TITLE | HAS_STRIDE | HAS_TEXEL | HAS_REC | HAS_ACCEL),
            0 | 5 | 6
        )
}
