//! True Architecture A (`VICTORY_VK_GPU_DESC_XLAT`, on unless `=0` / `off`):
//! the descriptor sync's plain slots are **decoded on the card**. See
//! `victory_vk::desc::xlat` for the card's program, the runs, the ownership
//! bits and the ordering rules.
//!
//! Per dirty page of the claimed view heap ([`page`]), per 128-slot group:
//! the page's records are copied (4 KiB, from the sync's own frozen copy of
//! the page) into a staging run of the open batch, and a one-load pre-filter
//! sorts each record:
//!
//! - **Done here** (a CPU slot, nothing to write; as the CPU path's top does
//!   it): an unchanged record (its fingerprint seen; the texture use stamp),
//!   a record not ours over an empty slot or (`VICTORY_VK_DESC_LAZY_NOT_OURS`)
//!   a nonzero one over any slot (its fingerprint noted).
//! - **The card's** (nothing else on the CPU): a record that is not ours
//!   (zeros, garbage), a constant buffer view, a placed raw or structured
//!   buffer view whose shape is on the card, a table entry whose plan is a
//!   plain buffer view (the view dictionary), V3: a table entry whose plan is
//!   a typed buffer view (its texel descriptor packed here for the card
//!   address it resolves to, checked again at each new address table; the
//!   card writes binding 1 too), a null plan or a zero-length view. Class B
//!   sections too: the sparse pool maps them linearly, and their pages are
//!   pinned at the view's creation (`VICTORY_VK_CREATE_TIME_PIN`, required).
//!   Over a slot the card owns: nothing at all. Over a CPU slot whose state is
//!   plain (no image, BDA record, structure, texture id; V3: a texel
//!   descriptor in binding 1 is fine, seeded so) the slot is handed over
//!   (seeded with whether it holds a buffer descriptor). A buffer view over a
//!   CPU slot holding a plain image (no texel, BDA record or structure) is
//!   handed over too, its image let go of here first (the reverse map and the
//!   view index, binding 2's null, its title range; V3: one reverse-map hold
//!   a page), as the CPU path does before it writes a buffer over an image.
//! - **The CPU's** (masked in the run): textures, TLAS, samplers, image
//!   nulls, an unknown shape or a dead table entry, and any record over a CPU
//!   slot that holds state the CPU must undo. A card slot taken back gets the
//!   CPU's conservative state (no fingerprint, a storage buffer with a strides
//!   entry, V3: a texel descriptor when the card may have written binding 1),
//!   so the CPU path rewrites all of binding 0 and the strides entry, in the
//!   group's open run's lane (`XCore::take_slot_lit`: the card makes them, in
//!   single-writer order behind its earlier writes), and binding 1 behind the
//!   card's writes (`Core::cpu_write_texel`).
//!
//! The CPU slots of a page then run the CPU path once ([`sync_page_body`],
//! inner) over the pre-filter's list, their words and fingerprints decoded.
//!
//! Copies (`copy_views`) into or out of card slots stage their destination
//! records the same way; a single record (`mirror`) over a card slot is staged
//! alone. Slots the card deferred (unbound arenas) are synced by the CPU at
//! the next page ([`take_deferred`]).
//!
//! `VICTORY_VK_GPU_DESC_XLAT_VERIFY=<n>`: one card slot in `n` a batch (`1`:
//! every one, seconds a frame): its expected binding 0
//! and strides entry is made by the CPU path's own resolve and packing (the
//! sync's address table snapshot) and compared with what the card wrote once
//! its batch is done (`verify_mismatches`, the first ones in full). A slot
//! staged again by a later batch since (whose prelude may have run already),
//! or deferred by the card (the CPU syncs it again), is skipped.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_vk::desc::gpu::{GpuDesc, Writer};
use victory_vk::desc::xlat::{self as xl, GROUP_SLOTS, XCore, XlatGpu};

use super::*;

/// V4: texture views on the card (the image table's book and its hooks).
#[path = "vkdesc_arch_a_img.rs"]
pub(super) mod img;
pub(crate) use img::met_lately as entry_met_lately;

// ---- switches ------------------------------------------------------------------

/// V4 part 1 (`VICTORY_VK_GPU_DESC_XLAT_NULL_IMG`, on unless `=0` / `off`):
/// image null plans of the view dictionary made on the card (binding 0's
/// null of the kind; binding 2's where the card's image was).
fn null_img_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_VK_GPU_DESC_XLAT_NULL_IMG")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "off")
        )
    })
}

std::thread_local! {
    /// Set while this thread runs the CPU path for slots the pre-filter
    /// left to it (no staging inside).
    static INNER: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` with the CPU path's own handling (no staging).
fn inner<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            let _ = INNER.try_with(|c| c.set(self.0));
        }
    }
    let was = INNER.try_with(|c| c.replace(true)).unwrap_or(true);
    let _r = Reset(was);
    f()
}

#[inline(always)]
fn in_inner() -> bool {
    INNER.try_with(Cell::get).unwrap_or(true)
}

/// The card's writer, when true Architecture A runs this sync: the writer
/// is on, create-time pins are on (class B on the card), and nothing the
/// pre-filter does not mirror is on (the bindless view table, the sync's
/// A/B, the view split's timers).
#[inline]
pub(super) fn on(b: &Backend) -> Option<(&GpuDesc, &XlatGpu, &XCore)> {
    let g = b.heap.gpu_desc()?;
    let xg = g.xlat.as_ref()?;
    let x = g.core.x.as_ref()?;
    if !crate::create_pin::on() || bindless::on() || sync_ab_mask() != 0 || view_split_on() {
        once_off();
        return None;
    }
    Some((g, xg, x))
}

fn once_off() {
    static SAID: AtomicBool = AtomicBool::new(false);
    once(&SAID, || {
        let why = if !crate::create_pin::on() {
            "VICTORY_VK_CREATE_TIME_PIN is off (class B slots pin per slot)"
        } else if bindless::on() {
            "the bindless view table is on"
        } else if sync_ab_mask() != 0 {
            "VICTORY_VK_SYNC_AB is set"
        } else {
            "VICTORY_VK_VIEW_SPLIT is on"
        };
        tracing::info!(why, "vk true-arch-a: the sync stays on the CPU");
        eprintln!("victory-vk: true-arch-a: the sync stays on the CPU: {why}");
    });
}

/// Whether the card owns `slot` (its sync state is stale).
#[inline]
pub(super) fn gpu_owned(b: &Backend, slot: u32) -> bool {
    b.heap
        .gpu_desc()
        .and_then(|g| g.core.x.as_ref())
        .is_some_and(|x| x.gpu.get(slot))
}

// ---- counters ----------------------------------------------------------------------

const C_FLUSHES: usize = 0;
const C_PAGES: usize = 1;
const C_SLOTS: usize = 2;
const C_STAGE_BYTES: usize = 3;
const C_COPY_NS: usize = 4;
const C_PREFILTER_NS: usize = 5;
const C_GPU: usize = 6;
const C_EXC_TEX: usize = 7;
const C_EXC_CLASS_B: usize = 8;
const C_EXC_STATE: usize = 9;
const C_EXC_OTHER: usize = 10;
const C_CLAIMS: usize = 11;
const C_RELEASES: usize = 12;
const C_REPOINTS: usize = 13;
const C_FALLBACK: usize = 14;
const C_COPIES: usize = 15;
const C_SINGLES: usize = 16;
const C_DEFERRED: usize = 17;
const C_VERIFY_OK: usize = 18;
const C_VERIFY_BAD: usize = 19;
const C_VERIFY_SKIP: usize = 20;
const C_CPU_NS: usize = 21;
const C_EXC_DICT_IMG: usize = 22;
const C_EXC_DICT_TEXEL: usize = 23;
const C_EXC_DICT_BUSY: usize = 24;
const C_EXC_DICT_CAP: usize = 25;
/// Done by the pre-filter on CPU slots: unchanged records, and records not
/// ours over an empty slot or (lazy) nonzero ones.
const C_CPU_UNCH: usize = 26;
const C_CPU_LAZY: usize = 27;
/// Buffer views handed over from a CPU slot holding an image (its image
/// let go of here).
const C_IMG_CLAIMS: usize = 28;
/// The CPU path's calls (one a page with CPU slots).
const C_CPU_CALLS: usize = 29;
/// VERIFY: skipped as staged again by a later batch, or deferred.
const C_VERIFY_LATER: usize = 30;
const C_VERIFY_DEFER: usize = 31;
/// V3: records the card takes as typed buffer views (binding 1 too); CPU
/// slots handed over holding a texel descriptor (binding 1 the card's).
const C_GPU_TEXEL: usize = 32;
const C_TX_SEEDS: usize = 33;
/// V3: what `exc_dict_texel` still holds, by the plan: a sampler, an
/// acceleration structure, an image null, a typed view the card cannot make
/// (no texel array, an unbound or homeless range now), anything else, a typed
/// view whose card address moved since its entry was packed.
const C_DX_SAMPLER: usize = 34;
const C_DX_ACCEL: usize = 35;
const C_DX_NULL_IMG: usize = 36;
const C_DX_TEXEL_CPU: usize = 37;
const C_DX_OTHER: usize = 38;
const C_DX_MOVED: usize = 39;
/// V3: images let go of in batches (one reverse-map hold per page).
const C_LEAVE_BATCHES: usize = 40;
/// VERIFY: binding 1 checked (typed views and texel nulls).
const C_VERIFY_B1: usize = 41;
/// V4: texture views the card made (slots); dictionary texture views over
/// slots outside the ring (the CPU's); card texture views not handed over
/// (a pending binding 2 write or drop of the slot); VERIFY's binding 2.
const C_GPU_IMG: usize = 42;
const C_IMG_SKIP_STATIC: usize = 43;
const C_IMG_BUSY: usize = 44;
const C_VERIFY_B2: usize = 45;
/// V4 part 3: the pre-filter's split (`pf=[...]`): images let go of, the
/// batch's lock and arena table, the runs taken, and the rest (the loop).
const C_PF_IMG_NS: usize = 46;
const C_PF_LOCK_NS: usize = 47;
const C_PF_STAGE_NS: usize = 48;
const N: usize = 49;
static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

#[inline]
fn add(i: usize, n: u64) {
    if n != 0 {
        COUNTS[i].fetch_add(n, Relaxed);
    }
}

/// A sync of the heaps began (the 10 s line's `flushes`).
pub(crate) fn count_flush() {
    add(C_FLUSHES, 1);
}

/// A repoint's slots (the CPU path's, behind any pending card write).
pub(crate) fn count_repoints(slots: u64) {
    add(C_REPOINTS, slots);
}

// ---- the pre-filter ------------------------------------------------------------------

/// Why a dictionary record stays on the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DictWhy {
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
    fn idx(self) -> usize {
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
enum Class {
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
    const PLAIN: Class = Class::Card {
        texel: false,
        img: false,
    };

    #[inline]
    fn card(self) -> bool {
        self.taken().is_some()
    }

    /// The card's: whether it writes binding 1, binding 2, and the record
    /// (after its tag) the slot is staged with if not the title's (V5).
    #[inline]
    fn taken(self) -> Option<(bool, bool, Option<[u32; 2]>)> {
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
const D_CARD: u64 = 1;
const D_IMG: u64 = 2;
const D_OTHER: u64 = 3;
/// The card's entries: a plain buffer view, a typed one (binding 1 too:
/// its card address checked against the address table's sequence), a null.
const WC_PLAIN: u8 = 0;
const WC_TEXEL: u8 = 1;
const WC_NULL: u8 = 2;
// V4: `img::WC_IMG` (3), a texture view; an image null (part 1).
const WC_NULL_IMG: u8 = 4;
/// The CPU's (counted apart in `exc_dict_texel`).
const W_SAMPLER: u8 = 1;
const W_ACCEL: u8 = 2;
const W_NULL_IMG: u8 = 3;
const W_TEXEL_CPU: u8 = 4;
const W_OTHER: u8 = 5;
const W_MOVED: u8 = 6;

#[inline]
fn dict_word(generation: u32, why: u8, state: u64) -> u64 {
    u64::from(generation) << 8 | u64::from(why) << 2 | state
}

/// What the pre-filter's classify reads besides the record: the backend
/// (the heap's nulls and texel descriptors) and the sync's address table
/// (a typed view's card address).
#[derive(Clone, Copy)]
struct Cx<'a> {
    b: &'a Backend,
    snap: &'a victory_vk::addr::AddrTable,
    /// V5 is on for this staging (`img::v5_on`), and its frame.
    v5: bool,
    frame: u32,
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
fn classify(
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
fn handable(k: u8, tex: u32, texel: bool) -> bool {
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

/// Whether a CPU slot of kind byte `k` holds a plain image (sampled or
/// storage; no texel, BDA record or structure): a buffer view over it is
/// handed to the card once the image is let go of ([`let_image_go`]).
#[inline]
fn image_plain(k: u8) -> bool {
    k & (HAS_TEXEL | HAS_REC | HAS_ACCEL) == 0 && matches!(k & 0x07, 1 | 2)
}

/// [`stage`]'s pre-pass (`hand`): of slots `first..first + n` (`rec(k)`:
/// slot `first + k`'s record), the CPU slots holding a plain image whose
/// record is a buffer view the card takes (changed, with `top`) are let go
/// of as the CPU path does before it writes a buffer over an image, but the
/// write: the reverse map and the view index let go of the slot (its texture
/// id with them), binding 2 gets the image null, a pinned title range is
/// forgotten (create-time pins: the view's, not the slot's). Outside the
/// batch's and the groups' locks; V3: the reverse map's shard lock (and the
/// view index's) taken once for the page's slots ([`leave_images`]), not once
/// a slot. Listed in slot order with the words they had, for `stage` to hand
/// to the card.
#[allow(clippy::too_many_arguments)]
fn let_images_go(
    cx: Cx<'_>,
    g: &GpuDesc,
    xg: &XlatGpu,
    x: &XCore,
    first: u32,
    n: u32,
    rec: &dyn Fn(u32) -> Option<[u8; 32]>,
    top: Option<Top>,
) -> Vec<(u32, [u32; 3])> {
    let b = cx.b;
    let t = table(false);
    let mut cand: Vec<(u32, [u32; 3])> = Vec::new();
    let end = (n as usize).min(t.slots.len().saturating_sub(first as usize));
    // One pass over the kind bytes (consecutive), the records read only for
    // the rare plain image slots. V4 part 3: the card's slots skipped a
    // 64-slot word of the ownership bits at a time (a page of card slots
    // reads no kind byte).
    let mut k = 0usize;
    while k < end {
        let s = first + k as u32;
        let word = x.gpu.word(s);
        let in_word = (64 - (s & 63) as usize).min(end - k);
        let mask = if in_word == 64 {
            u64::MAX
        } else {
            ((1u64 << in_word) - 1) << (s & 63)
        };
        if word & mask == mask {
            k += in_word;
            continue;
        }
        for j in 0..in_word {
            let (kk, s) = ((k + j) as u32, s + j as u32);
            if word >> (s & 63) & 1 != 0 {
                continue;
            }
            let meta = &t.slots[s as usize];
            if !image_plain(meta.kind.load(Relaxed)) {
                continue;
            }
            let Some(r) = rec(kk) else { continue };
            let wd = words32(&r);
            if wd[0] != crate::descriptor::VIEW_TAG
                || x.gpu.get(s)
                || (top.is_some() && meta.seen.load(Relaxed) == fingerprint(wd))
            {
                continue;
            }
            cand.push((s, wd));
        }
        k += in_word;
    }
    if cand.is_empty() {
        return cand;
    }
    {
        // Classified under the batch's read lock (dictionary ways are
        // stamped again by `stage` for the batch its runs go into).
        let w = g.core.writer();
        let (rlo, rhi) = xg.sweep_range();
        cand.retain(|&(s, wd)| classify(cx, &w, xg, x, wd, s >= rlo && s < rhi).card());
    }
    // Read again: another writer of the slot may have been first.
    let mut kinds: Vec<u8> = Vec::with_capacity(cand.len());
    cand.retain(|&(s, _)| {
        let k8 = t.slots[s as usize]
            .kind
            .load(std::sync::atomic::Ordering::Acquire);
        let keep = image_plain(k8);
        if keep {
            kinds.push(k8);
        }
        keep
    });
    if cand.is_empty() {
        return cand;
    }
    let slots: Vec<u32> = cand.iter().map(|&(s, _)| s).collect();
    leave_images(b, &slots);
    add(C_LEAVE_BATCHES, 1);
    for (&s, &k8) in slots.iter().zip(&kinds) {
        b.heap.clear_image_slot(s);
        if k8 & HAS_TITLE != 0 {
            b.heap.clear_title(s);
        }
    }
    cand
}

/// The CPU's state of a card slot taken back: no record seen, a storage
/// buffer with a strides entry (so the CPU path rewrites binding 0 and the
/// entry, and lets nothing it never held go), and (V3) a texel descriptor
/// when the card may have written binding 1 (so the CPU path writes binding
/// 1 too, behind the card's write).
#[inline]
fn take_back(t: &Table, x: &XCore, slot: u32) {
    if let Some(m) = t.slots.get(slot as usize) {
        m.seen.store(0, Relaxed);
        let texel = if x.tx.get(slot) { HAS_TEXEL } else { 0 };
        m.kind.store(
            code(NullKind::Storage) | HAS_STRIDE | texel,
            std::sync::atomic::Ordering::Release,
        );
    }
}

/// A record's first three words.
#[inline(always)]
fn words32(r: &[u8; 32]) -> [u32; 3] {
    [
        u32::from_le_bytes([r[0], r[1], r[2], r[3]]),
        u32::from_le_bytes([r[4], r[5], r[6], r[7]]),
        u32::from_le_bytes([r[8], r[9], r[10], r[11]]),
    ]
}

/// The CPU's slots of a staging, in slot order: each with its words and
/// fingerprint when the pre-filter decoded them (else zeros: read again;
/// only past the card's slots, outside [`Listed`]'s decoded range).
#[derive(Default)]
struct Cpu {
    items: Vec<w31::W31Item>,
}

impl Cpu {
    #[inline]
    fn push(&mut self, slot: u32, decoded: Option<([u32; 3], u64)>) {
        let (words, fp) = decoded.unwrap_or(([0; 3], 0));
        self.items.push(w31::W31Item { slot, words, fp });
    }
}

/// Per-staging tallies.
#[derive(Default)]
struct Tally {
    gpu: u64,
    tex: u64,
    dict: [u64; 5],
    /// V4: the card's texture views; ones not handed over (busy).
    img: u64,
    img_busy: u64,
    state: u64,
    other: u64,
    claims: u64,
    img_claims: u64,
    releases: u64,
    unch: u64,
    lazy: u64,
    /// V3: the card's typed views; slots handed over with a texel
    /// descriptor; `exc_dict_texel` by `W_*` reason.
    texel: u64,
    tx_seeds: u64,
    dx: [u64; 8],
}

impl Tally {
    #[inline]
    fn dict(&mut self, why: DictWhy) {
        self.dict[why.idx()] += 1;
        if let DictWhy::Texel(r) = why {
            self.dx[(r as usize).min(7)] += 1;
        }
    }
}

/// The CPU path's top, as the pre-filter does it for a page's CPU slots.
#[derive(Clone, Copy)]
struct Top {
    lazy: bool,
    resid: bool,
    frame: u32,
}

impl Top {
    fn now() -> Top {
        let resid = crate::vk_tex::residency_on();
        Top {
            lazy: desc_lazy_not_ours_on() && ab_off() & AB_LAZY == 0,
            resid,
            frame: if resid {
                crate::frame::current() as u32
            } else {
                0
            },
        }
    }
}

/// One staging in this many is timed (the 10 s line's split, scaled up): the
/// ten clock reads a page took as long as its copy.
const TIMED_EVERY: u32 = 16;

/// Whether a staging is timed ([`TIMED_EVERY`]).
#[derive(Clone, Copy)]
struct Timed(bool);

impl Timed {
    fn next() -> Timed {
        std::thread_local! {
            static N: Cell<u32> = const { Cell::new(0) };
        }
        let n = N.try_with(|n| n.replace(n.get().wrapping_add(1)));
        Timed(n.is_ok_and(|n| n % TIMED_EVERY == 0))
    }

    #[inline]
    fn now(self) -> Option<std::time::Instant> {
        self.0.then(std::time::Instant::now)
    }

    /// The time since `t`, for the stagings this one stands for (ns).
    #[inline]
    fn since(self, t: Option<std::time::Instant>) -> u64 {
        t.map_or(0, |t| t.elapsed().as_nanos() as u64) * u64::from(TIMED_EVERY)
    }
}

/// Lanes `lane0..lane0 + take` of a group, a bit each.
#[inline]
fn lane_mask(lane0: u32, take: u32) -> [u64; 2] {
    let below = |n: u32| match n {
        0 => 0u64,
        1..64 => (1 << n) - 1,
        _ => u64::MAX,
    };
    let (a, b) = (lane0, lane0 + take);
    [
        below(b) & !below(a),
        below(b.saturating_sub(64)) & !below(a.saturating_sub(64)),
    ]
}

/// The lanes whose record the card takes whatever its slot held before and
/// with nothing to note here ([`classify`]'s [`Class::PLAIN`] without the
/// dictionary): one that is not ours, a constant buffer view, a placed buffer
/// view of a shape the card has.
#[inline]
fn plain_lanes(
    x: &XCore,
    words: &[[u32; 3]; GROUP_SLOTS as usize],
    lane0: u32,
    take: u32,
) -> [u64; 2] {
    let mut out = [0u64; 2];
    for lane in lane0..lane0 + take {
        let w = words[lane as usize];
        let ours = w[0] == crate::descriptor::VIEW_TAG;
        let kind = w[2] >> 30;
        let (base, n) = crate::descriptor::placed_parts(w);
        // (The table is read for a placed buffer view only: no branch to
        // guess, the records of a page are of every kind.)
        let placed = ours & (kind == 2) & (base != 0) & ((n as usize) < xl::SHAPE_CAP);
        let at = if placed { n as usize } else { 0 };
        let known = x.shape_state[at].load(std::sync::atomic::Ordering::Acquire) == 1;
        // (All ones: a record past the page's end.)
        let plain = (!ours & (w != [u32::MAX; 3])) | (ours & (kind == 1)) | (placed & known);
        out[lane as usize >> 6] |= u64::from(plain) << (lane & 63);
    }
    out
}

/// Stages slots `first..first + n` (`rec(i)`: slot `first + i`'s 32 record
/// bytes), group by group; `hand`: CPU slots may be handed to the card;
/// `top`: the CPU path's top is done here for CPU slots (a page's sync: the
/// unchanged, empty and lazy records). The CPU's slots go into `cpu`. The
/// batch serial the runs went into; `None`: the arena table could not be
/// made current (nothing staged).
#[allow(clippy::too_many_arguments)]
fn stage(
    b: &Backend,
    g: &GpuDesc,
    xg: &XlatGpu,
    x: &XCore,
    snap: &victory_vk::addr::AddrTable,
    first: u32,
    n: u32,
    rec: &dyn Fn(u32) -> Option<[u8; 32]>,
    bulk: Option<&[u8]>,
    hand: bool,
    top: Option<Top>,
    cpu: &mut Cpu,
    tally: &mut Tally,
) -> Option<u64> {
    let t = table(false);
    let slots = x.slots.min(t.slots.len() as u32);
    let tag = crate::descriptor::VIEW_TAG;
    let cx = Cx {
        b,
        snap,
        v5: img::v5_on(xg),
        frame: crate::frame::current() as u32,
    };
    let texel_ok = xg.has_texel();
    let mut i = 0u32;
    let timed = Timed::next();
    let t_copy = timed.now();
    let mut copy_ns = 0u64;
    let mut last_use = 0u32;
    // Buffer views over CPU slots holding plain images: the images let go of
    // first, outside the batch's and the groups' locks (an image writer
    // takes the reverse map's lock, then those: `leave_image` here would
    // invert the order).
    let torn = if hand {
        let_images_go(
            cx,
            g,
            xg,
            x,
            first,
            n.min(slots.saturating_sub(first)),
            rec,
            top,
        )
    } else {
        Vec::new()
    };
    let t_lock = timed.now();
    add(C_PF_IMG_NS, timed.since(t_copy));
    let mut stage_ns = 0u64;
    // V4: the ring's slots (a texture view is the card's only there).
    let (rlo, rhi) = xg.sweep_range();
    let mut torn_at = 0usize;
    let serial;
    {
        let w = g.core.writer();
        serial = w.serial();
        let ok = xg.set_arenas(snap.seq(), snap, &|s| w.done(s));
        add(C_PF_LOCK_NS, timed.since(t_lock));
        if !ok {
            // The CPU path takes the page whole (those let go of too).
            for &(ts, _) in &torn {
                t.slots[ts as usize].seen.store(0, Relaxed);
            }
            return None;
        }
        while i < n {
            let slot = first + i;
            let grp = slot / GROUP_SLOTS;
            let lane0 = slot % GROUP_SLOTS;
            let take = (GROUP_SLOTS - lane0).min(n - i);
            if slot >= slots {
                for k in 0..take {
                    cpu.push(slot + k, None);
                }
                i += take;
                continue;
            }
            let take = take.min(slots - slot);
            let t_st = timed.now();
            let staged = w.stage(grp, lane0, lane0 + take);
            stage_ns += timed.since(t_st);
            let Some(mut run) = staged else {
                // No room: the CPU path, the card's slots taken back.
                for k in 0..take {
                    let s = slot + k;
                    if w.release(s) {
                        x.take_slot(s, w.serial(), |ser| w.done(ser));
                        take_back(t, x, s);
                        tally.releases += 1;
                    }
                    // One let go of already: the CPU path writes it whole.
                    while let Some(&(ts, _)) = torn.get(torn_at)
                        && ts <= s
                    {
                        torn_at += 1;
                        t.slots[ts as usize].seen.store(0, Relaxed);
                    }
                    // Decoded here (the list's slots below `slots` are); a
                    // record past the page the CPU path skips too.
                    if let Some(r) = rec(i + k) {
                        let wd = words32(&r);
                        cpu.push(s, Some((wd, fingerprint(wd))));
                    }
                }
                add(C_FALLBACK, u64::from(take));
                i += take;
                continue;
            };
            let tc = timed.now();
            let mut words = [[0u32; 3]; GROUP_SLOTS as usize];
            // Lanes carrying the CPU's writes from an earlier run of the
            // batch: their bytes stay unless the slot is handed over.
            let lit: [u32; 4] = std::array::from_fn(|w| run.lit_word(w));
            let is_lit = |lane: u32| lit[(lane >> 5) as usize] >> (lane & 31) & 1 != 0;
            // V4 part 3: no lane carries the CPU's writes and the records are
            // one run of bytes: one copy (a page: 4 KiB).
            let src = bulk
                .filter(|_| lit == [0; 4])
                .and_then(|b| b.get(i as usize * 32..(i + take) as usize * 32));
            if let Some(src) = src {
                let r = run.records();
                r[lane0 as usize * 32..(lane0 + take) as usize * 32].copy_from_slice(src);
                for k in 0..take as usize {
                    let at = k * 32;
                    words[lane0 as usize + k] = [
                        u32::from_le_bytes(src[at..at + 4].try_into().unwrap()),
                        u32::from_le_bytes(src[at + 4..at + 8].try_into().unwrap()),
                        u32::from_le_bytes(src[at + 8..at + 12].try_into().unwrap()),
                    ];
                }
            } else {
                let r = run.records();
                for k in 0..take {
                    let lane = lane0 + k;
                    let at = lane as usize * 32;
                    match rec(i + k) {
                        Some(bytes) => {
                            if !is_lit(lane) {
                                r[at..at + 32].copy_from_slice(&bytes);
                            }
                            words[lane as usize] = [
                                u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
                                u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
                                u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
                            ];
                        }
                        None => {
                            if !is_lit(lane) {
                                r[at..at + 32].fill(0);
                            }
                            words[lane as usize] = [u32::MAX; 3];
                        }
                    }
                }
            }
            copy_ns += timed.since(tc);
            let mut gpu_word = 0u64;
            let mut gpu_word_at = u32::MAX;
            // Hands `lane`'s slot to the card (its CPU state plain now):
            // `kind` whether binding 0 holds a buffer descriptor, `texel`
            // whether binding 1 may hold a texel descriptor (V3: and the
            // record's a typed view: the card writes binding 1 from here).
            let give = |run: &mut xl::Run<'_>,
                        lane: u32,
                        s: u32,
                        kind: bool,
                        texel: bool,
                        texel_rec: bool,
                        k: u32| {
                if is_lit(lane) {
                    // The CPU's writes the lane carried are older than this
                    // record: the card translates it instead.
                    run.unlit(lane);
                    if let Some(bytes) = rec(i + k) {
                        let at = lane as usize * 32;
                        run.records()[at..at + 32].copy_from_slice(&bytes);
                    }
                }
                // A CPU write of binding 1 this batch cancelled: binding 1
                // may hold anything the card must null.
                let texel = w.claim(s) || texel;
                run.seed(lane, kind, texel);
                if texel || texel_rec {
                    x.tx.set(s);
                }
                // Forgotten while the card has the slot: whatever takes it
                // back syncs its record again.
                t.slots[s as usize].seen.store(0, Relaxed);
            };
            // The card's slots whose record it takes as it is: nothing to do
            // (about five in six of a page).
            let group = grp * GROUP_SLOTS;
            let plain = plain_lanes(x, &words, lane0, take);
            let mut todo = lane_mask(lane0, take);
            for (half, todo) in todo.iter_mut().enumerate() {
                let done = *todo & plain[half] & x.gpu.word(group + half as u32 * 64);
                tally.gpu += u64::from(done.count_ones());
                *todo &= !done;
            }
            while todo != [0, 0] {
                let half = usize::from(todo[0] == 0);
                let lane = half as u32 * 64 + todo[half].trailing_zeros();
                todo[half] &= todo[half] - 1;
                let k = lane - lane0;
                let s = slot + k;
                let wd = words[lane as usize];
                // The pre-pass's slot here, if any (one it listed but that is
                // not met here is the CPU path's, written whole).
                let mut torn_words = None;
                while let Some(&(ts, tw)) = torn.get(torn_at)
                    && ts <= s
                {
                    torn_at += 1;
                    if ts == s {
                        torn_words = Some(tw);
                    } else {
                        t.slots[ts as usize].seen.store(0, Relaxed);
                    }
                }
                if wd == [u32::MAX; 3] {
                    // A record past the page: the CPU path skips it too.
                    if torn_words.is_some() {
                        t.slots[s as usize].seen.store(0, Relaxed);
                    }
                    run.mask(lane);
                    if w.release(s) {
                        take_back(t, x, s);
                        tally.releases += 1;
                    }
                    continue;
                }
                if s >> 6 != gpu_word_at {
                    gpu_word_at = s >> 6;
                    gpu_word = x.gpu.word(s);
                }
                let owned = gpu_word >> (s & 63) & 1 != 0;
                let fp = fingerprint(wd);
                if let Some(tw) = torn_words {
                    // Classified again for this batch (a dictionary way is
                    // stamped with the serial its run goes into).
                    if tw == wd
                        && let Some((texel, ci, under)) =
                            classify(cx, &w, xg, x, wd, s >= rlo && s < rhi).taken()
                        && !(ci && x.img_busy(s, |ser| w.done(ser)))
                    {
                        // A buffer view (V4: or a texture view) over the
                        // image let go of: the card's (binding 0 holds the
                        // image's descriptor until then: seeded as holding
                        // one).
                        give(&mut run, lane, s, true, false, texel, k);
                        stage_under(&mut run, lane, under);
                        if ci {
                            w.give_img(s);
                            tally.img += 1;
                        }
                        gpu_word |= 1 << (s & 63);
                        tally.img_claims += 1;
                        tally.gpu += 1;
                        tally.texel += u64::from(texel);
                        continue;
                    }
                    // The record changed since (a copy's live bytes): the CPU
                    // path writes it whole.
                    t.slots[s as usize].seen.store(0, Relaxed);
                    run.mask(lane);
                    cpu.push(s, Some((wd, fp)));
                    tally.state += 1;
                    continue;
                }
                if !owned && let Some(top) = top {
                    // The CPU path's top: nothing to write for these.
                    let meta = &t.slots[s as usize];
                    if meta.seen.load(Relaxed) == fp {
                        // A slot left lazily under words not of ours stamps
                        // nothing.
                        if top.resid && wd[0] == tag {
                            let id = meta.tex.load(Relaxed);
                            if id != 0 && id != last_use {
                                crate::vk_tex::note_use(victory_mem::TextureId(id), top.frame);
                                last_use = id;
                            }
                        }
                        run.mask(lane);
                        tally.unch += 1;
                        continue;
                    }
                    if wd[0] != tag && (meta.kind.load(Relaxed) == 0 || (top.lazy && wd != [0; 3]))
                    {
                        meta.seen.store(fp, Relaxed);
                        run.mask(lane);
                        tally.lazy += 1;
                        continue;
                    }
                }
                let class = classify(cx, &w, xg, x, wd, s >= rlo && s < rhi);
                if let Some((texel, ci, under)) = class.taken() {
                    if owned {
                        stage_under(&mut run, lane, under);
                        // The card writes binding 1 from here (a typed view).
                        if texel && !x.tx.get(s) {
                            x.tx.set(s);
                        }
                        // V4: and binding 2 (a texture view).
                        if ci && !x.img.get(s) {
                            w.give_img(s);
                        }
                        tally.gpu += 1;
                        tally.texel += u64::from(texel);
                        tally.img += u64::from(ci);
                        continue;
                    }
                    let meta = &t.slots[s as usize];
                    let k8 = meta.kind.load(std::sync::atomic::Ordering::Acquire);
                    // V4: a texture view is not handed over while a write of
                    // the slot's binding 2 (an IMG op, run after the batch's
                    // translate) or its drop is pending.
                    let busy = ci && x.img_busy(s, |ser| w.done(ser));
                    tally.img_busy += u64::from(busy);
                    if hand && !busy && handable(k8, meta.tex.load(Relaxed), texel_ok) {
                        if k8 & HAS_TITLE != 0 {
                            b.heap.clear_title(s);
                        }
                        let had_texel = k8 & HAS_TEXEL != 0;
                        give(
                            &mut run,
                            lane,
                            s,
                            kind_from(k8).is_some(),
                            had_texel,
                            texel,
                            k,
                        );
                        stage_under(&mut run, lane, under);
                        if ci {
                            w.give_img(s);
                            tally.img += 1;
                        }
                        gpu_word |= 1 << (s & 63);
                        tally.claims += 1;
                        tally.gpu += 1;
                        tally.texel += u64::from(texel);
                        tally.tx_seeds += u64::from(had_texel);
                        continue;
                    }
                    tally.state += 1;
                } else {
                    match class {
                        Class::Tex => tally.tex += 1,
                        Class::Dict(why) => tally.dict(why),
                        _ => tally.other += 1,
                    }
                    if owned && w.release(s) {
                        take_back(t, x, s);
                        gpu_word &= !(1 << (s & 63));
                        tally.releases += 1;
                    }
                }
                run.mask(lane);
                cpu.push(s, Some((wd, fp)));
            }
            drop(run);
            add(C_STAGE_BYTES, u64::from(take) * 32 + xl::RUN_HDR as u64);
            i += take;
        }
    }
    // V4: the `on_named` calls the batch's lock held back.
    img::flush_named();
    // Any the pre-pass let go of but no lane met: the CPU path's, whole.
    for &(ts, _) in torn.get(torn_at..).unwrap_or_default() {
        t.slots[ts as usize].seen.store(0, Relaxed);
    }
    add(C_PF_STAGE_NS, stage_ns);
    add(C_COPY_NS, copy_ns);
    add(C_PREFILTER_NS, timed.since(t_copy).saturating_sub(copy_ns));
    Some(serial)
}

/// V5: `lane`'s staged record becomes that of the image table entry the slot
/// is staged `under` (none: the title's own stays).
#[inline]
fn stage_under(run: &mut xl::Run<'_>, lane: u32, under: Option<[u32; 2]>) {
    if let Some([i, generation]) = under {
        let at = lane as usize * 32;
        let r = &mut run.records()[at + 4..at + 12];
        r[..4].copy_from_slice(&i.to_le_bytes());
        r[4..].copy_from_slice(&generation.to_le_bytes());
    }
}

/// Counts a staging's tallies.
fn count_tally(t: &Tally) {
    add(C_GPU, t.gpu);
    add(C_EXC_TEX, t.tex);
    add(C_EXC_DICT_IMG, t.dict[DictWhy::Img.idx()]);
    add(C_EXC_DICT_TEXEL, t.dict[DictWhy::Texel(0).idx()]);
    add(C_EXC_DICT_BUSY, t.dict[DictWhy::Busy.idx()]);
    add(C_EXC_DICT_CAP, t.dict[DictWhy::Cap.idx()]);
    add(C_GPU_TEXEL, t.texel);
    add(C_TX_SEEDS, t.tx_seeds);
    add(C_DX_SAMPLER, t.dx[W_SAMPLER as usize]);
    add(C_DX_ACCEL, t.dx[W_ACCEL as usize]);
    add(C_DX_NULL_IMG, t.dx[W_NULL_IMG as usize]);
    add(C_DX_TEXEL_CPU, t.dx[W_TEXEL_CPU as usize]);
    add(C_DX_OTHER, t.dx[W_OTHER as usize] + t.dx[0]);
    add(C_DX_MOVED, t.dx[W_MOVED as usize]);
    add(C_EXC_STATE, t.state);
    add(C_EXC_OTHER, t.other);
    add(C_CLAIMS, t.claims + t.img_claims);
    add(C_IMG_CLAIMS, t.img_claims);
    add(C_RELEASES, t.releases);
    add(C_CPU_UNCH, t.unch);
    add(C_CPU_LAZY, t.lazy);
    add(C_GPU_IMG, t.img);
    add(C_IMG_BUSY, t.img_busy);
    add(C_IMG_SKIP_STATIC, t.dict[DictWhy::ImgStatic.idx()]);
}

/// Card slots in `slots` go back to the CPU (a page the card cannot take).
fn release_all(g: &GpuDesc, x: &XCore, slots: impl Iterator<Item = u32>) {
    let t = table(false);
    let w = g.core.writer();
    for s in slots {
        if w.release(s) {
            x.take_slot(s, w.serial(), |ser| w.done(ser));
            take_back(t, x, s);
            add(C_RELEASES, 1);
        }
    }
}

/// `sync_page_fast`'s true Architecture A: the page's records staged for the
/// card, its CPU slots through the CPU path. `None`: not on (or the page is
/// not the claimed view heap's); the caller runs the CPU path as before.
#[allow(clippy::too_many_arguments)]
pub(super) fn page(
    b: &'static Backend,
    heap: &Heap,
    page_bytes: &[u8],
    from: usize,
    start: u64,
    step: u64,
    indices: std::ops::Range<u64>,
    mut snap: Option<&mut std::sync::Arc<victory_vk::addr::AddrTable>>,
) -> Option<(u64, u64)> {
    if in_inner() || step != 32 || heap.samplers() || indices.is_empty() {
        return None;
    }
    let (g, xg, x) = on(b)?;
    if !claimed(heap as *const Heap as usize, false) {
        return None;
    }
    take_deferred(b, heap, x, snap.as_deref_mut());
    let first = u32::try_from(indices.start).ok()?;
    let n = u32::try_from(indices.end - indices.start).ok()?;
    let own_snap;
    let s: &victory_vk::addr::AddrTable = match snap.as_deref() {
        Some(s) => s,
        None => {
            own_snap = b.addr();
            &own_snap
        }
    };
    let rec = |k: u32| -> Option<[u8; 32]> {
        let handle = start + (u64::from(first) + u64::from(k)) * step;
        let off = (handle as usize).checked_sub(from)?;
        page_bytes.get(off..off + 32).map(|r| r.try_into().unwrap())
    };
    let mut cpu = Cpu::default();
    let mut tally = Tally::default();
    let verify = xl::verify_requested();
    // V4: the ring's slots (once: the ring does not move).
    img::set_ring(xg, heap, x.slots);
    // V4 part 3: the page's records as one run of bytes (the bulk copy).
    let bulk = (start + u64::from(first) * step)
        .checked_sub(from as u64)
        .and_then(|off| page_bytes.get(off as usize..off as usize + n as usize * 32));
    let Some(serial) = stage(
        b,
        g,
        xg,
        x,
        s,
        first,
        n,
        &rec,
        bulk,
        true,
        Some(Top::now()),
        &mut cpu,
        &mut tally,
    ) else {
        // The arena table could not be made current: the whole page on the
        // CPU path, the card's slots taken back first.
        release_all(g, x, first..first + n);
        add(C_FALLBACK, u64::from(n));
        return None;
    };
    count_tally(&tally);
    add(C_PAGES, 1);
    add(C_SLOTS, u64::from(n));
    if verify {
        verify_note(b, xg, x, s, serial, first, n, &rec);
    }
    // The CPU's slots, through the CPU path: one call (a list's worth) for
    // the page, their words decoded already.
    let (mut unch, mut chg) = (tally.gpu + tally.unch + tally.lazy, 0u64);
    if !cpu.items.is_empty() {
        let tc = std::time::Instant::now();
        let hi = x.slots.min(table(false).slots.len() as u32);
        inner(|| {
            for items in cpu.items.chunks(w31::LIST) {
                let (u, c) = sync_page_body(
                    b,
                    heap,
                    page_bytes,
                    from,
                    start,
                    step,
                    indices.clone(),
                    snap.as_deref_mut(),
                    Some(Listed { items, lo: 0, hi }),
                );
                add(C_CPU_CALLS, 1);
                unch += u;
                chg += c;
            }
        });
        add(C_CPU_NS, tc.elapsed().as_nanos() as u64);
    }
    Some((unch, chg))
}

/// `copy_views` of `count` records into slots `to..` (the title's bytes at
/// `dst` copied already) when a source or destination slot is the card's:
/// the destinations' records are staged like a page's. True: done.
pub(super) fn copy(b: &'static Backend, heap: &Heap, to: u32, dst: u64, count_: u32) -> bool {
    if in_inner() {
        return false;
    }
    let Some((g, xg, x)) = on(b) else {
        return false;
    };
    let rec = |k: u32| -> Option<[u8; 32]> {
        let mut r = [0u8; 32];
        // SAFETY: the title's destination slots, which the copy just wrote.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (dst + u64::from(k) * 32) as *const u8,
                r.as_mut_ptr(),
                32,
            )
        };
        Some(r)
    };
    let mut snap = b.addr();
    let mut cpu = Cpu::default();
    let mut tally = Tally::default();
    let Some(serial) = stage(
        b, g, xg, x, &snap, to, count_, &rec, None, true, None, &mut cpu, &mut tally,
    ) else {
        release_all(g, x, to..to + count_);
        return false;
    };
    count_tally(&tally);
    add(C_COPIES, u64::from(count_));
    if xl::verify_requested() {
        verify_note(b, xg, x, &snap, serial, to, count_, &rec);
    }
    inner(|| {
        for it in &cpu.items {
            if let Some(bytes) = rec(it.slot - to) {
                sync_record_with_snap(heap, it.slot, &bytes, Some(&mut snap));
            }
        }
    });
    true
}

/// A single record over card slot `index` (`mirror`, `sync_record`): staged
/// alone if the card can take it, else the slot goes back to the CPU (and
/// `false`: the caller runs the CPU path, which now owns it).
pub(super) fn single(b: &'static Backend, heap: &Heap, index: u32, words: [u32; 3]) -> bool {
    if in_inner() || heap.samplers() || !gpu_owned(b, index) {
        return false;
    }
    let Some((g, xg, x)) = on(b) else {
        // The card owns it but the pre-filter is off now: the CPU's.
        if let Some(g) = b.heap.gpu_desc()
            && let Some(x) = g.core.x.as_ref()
        {
            release_all(g, x, std::iter::once(index));
        }
        return false;
    };
    let mut bytes = [0u8; 32];
    for (k, w) in words.iter().enumerate() {
        bytes[k * 4..k * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let rec = |_k: u32| Some(bytes);
    let snap = b.addr();
    let mut cpu = Cpu::default();
    let mut tally = Tally::default();
    let Some(serial) = stage(
        b, g, xg, x, &snap, index, 1, &rec, None, false, None, &mut cpu, &mut tally,
    ) else {
        release_all(g, x, std::iter::once(index));
        return false;
    };
    count_tally(&tally);
    add(C_SINGLES, 1);
    if xl::verify_requested() {
        verify_note(b, xg, x, &snap, serial, index, 1, &rec);
    }
    // The CPU's (taken back by the staging): the caller's CPU path.
    cpu.items.is_empty()
}

/// The slots the card deferred (an arena with no Vulkan object yet): synced
/// by the CPU path, which binds the arena.
fn take_deferred(
    b: &'static Backend,
    heap: &Heap,
    x: &XCore,
    mut snap: Option<&mut std::sync::Arc<victory_vk::addr::AddrTable>>,
) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let n = x.deferred_n.load(Relaxed);
    if SEEN.load(Relaxed) == n {
        return;
    }
    SEEN.store(n, Relaxed);
    let slots = x.take_deferred();
    if slots.is_empty() {
        return;
    }
    add(C_DEFERRED, slots.len() as u64);
    let Some(g) = b.heap.gpu_desc() else { return };
    release_all(g, x, slots.iter().copied());
    inner(|| {
        for s in slots {
            let handle = heap.start + u64::from(s) * 32;
            let words = crate::descriptor::record_words(handle);
            let mut r = [0u8; 12];
            for (k, w) in words.iter().enumerate() {
                r[k * 4..k * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            sync_record_with_snap(heap, s, &r, snap.as_deref_mut());
        }
    });
}

// ---- VERIFY: the shadow oracle ----------------------------------------------------

/// What a card slot should hold: binding 0, the strides entry and (V3, with
/// the texel array) binding 1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Want {
    b0: [u8; 16],
    st: (u32, u64),
    /// `None`: not checked (no texel array).
    b1: Option<[u8; 16]>,
    /// V4: binding 2 (its first stride bytes; `None`: not checked) and, for
    /// a texture view, its image table entry and version (an expectation of
    /// an older version is no longer the slot's: re-pointed since).
    b2: Option<[u8; 16]>,
    img: Option<(u32, u32, u32)>,
}

/// A card slot's expected outcome: (batch serial, slot, words, outcome).
type Expect = (u64, u32, [u32; 3], Want);

static EXPECT: Mutex<Vec<Expect>> = Mutex::new(Vec::new());
static BAD: Mutex<Vec<(u32, [u32; 3], Want, Want)>> = Mutex::new(Vec::new());

/// Per slot, the last batch serial a staging named it in (any lane: given
/// to the card, translated, masked, taken back). A later batch's prelude
/// may have run before an earlier expectation is checked (its batch is not
/// done, but the card wrote the slot): such an expectation is no longer the
/// slot's.
fn touched() -> &'static [AtomicU64] {
    static T: OnceLock<Box<[AtomicU64]>> = OnceLock::new();
    T.get_or_init(|| {
        (0..TITLE_SLOTS as usize)
            .map(|_| AtomicU64::new(0))
            .collect()
    })
}

/// The CPU path's outcome for a record the card makes (`write_view`'s
/// resolve and packing, H19's 16-byte rows for a constant buffer view when
/// `vec4`, V3's typed views and nulls): `None` when the card's outcome
/// depends on the slot's earlier state (a record that is not ours) or is
/// not the card's.
fn expected(
    b: &Backend,
    s: &victory_vk::addr::AddrTable,
    vec4: bool,
    words: [u32; 3],
) -> Option<Want> {
    if words[0] != crate::descriptor::VIEW_TAG {
        return None;
    }
    let null = b.heap.null_slot_bytes(NullKind::Storage);
    // Binding 1 after any record but a typed view: the texel null.
    let tnull = b.heap.has_texel_array().then(|| b.heap.texel_null_bytes());
    let (va, len, stride, cbv, texel) = match words[2] >> 30 {
        1 => {
            let (a, size) = crate::descriptor::constant_addr_size(words)?;
            (a, u64::from(size), 0, true, None)
        }
        2 => {
            let (a, len, stride, _) = crate::descriptor::placed_storage_inline(words)?;
            (a, len, stride, false, None)
        }
        0 => match gpu::gx_of(words) {
            Some(gx) => {
                let cbv = gx.raw & 0x07 == code(NullKind::Uniform);
                (
                    gx.address,
                    u64::from(gx.len),
                    if cbv { 0 } else { gx.stride },
                    cbv,
                    None,
                )
            }
            None => {
                let view = crate::descriptor::view_of_words(words)?;
                let buffer_base = |r: usize| {
                    crate::resource::buffer_bytes(r as This).map(|(base, _)| base as u64)
                };
                let nul = |kind: NullKind, st: (u32, u64)| Want {
                    b0: b.heap.null_slot_bytes(kind),
                    st,
                    b1: tnull,
                    b2: None,
                    img: None,
                };
                match plan(&view, buffer_base) {
                    Plan::Null(
                        k @ (NullKind::Storage | NullKind::UniformTexel | NullKind::StorageTexel),
                    ) => return Some(nul(k, (0, 0))),
                    // V4 part 1 (binding 2 depends on what the slot held).
                    Plan::Null(k @ (NullKind::SampledImage | NullKind::StorageImage))
                        if null_img_on() =>
                    {
                        return Some(nul(k, (0, 0)));
                    }
                    // V4: a texture view the card makes: its image table
                    // entry's descriptor in binding 0 and binding 2 (the
                    // entry made by the CPU path's own view lookup).
                    Plan::Texture { .. } => {
                        let (bytes, ver) = img::entry_now(words[1], words[2])?;
                        return Some(Want {
                            b0: bytes,
                            st: (0, 0),
                            b1: tnull,
                            b2: Some(bytes),
                            img: Some((words[1], words[2], ver)),
                        });
                    }
                    Plan::Cbv { size: 0, .. } => return Some(nul(NullKind::Uniform, (0, 0))),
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
                            return Some(nul(kind, (stride, address)));
                        }
                        match shape {
                            Shape::Texel(format) if both => {
                                (address, len, stride, false, Some((format, writable)))
                            }
                            _ => return None,
                        }
                    }
                    _ => return None,
                }
            }
        },
        // V5: a texture view of placed memory: its entry's descriptor.
        3 => {
            let (i, generation) = img::placed::entry_of(words)?;
            let (bytes, ver) = img::entry_now(i, generation)?;
            return Some(Want {
                b0: bytes,
                st: (0, 0),
                b1: tnull,
                b2: Some(bytes),
                img: Some((i, generation, ver)),
            });
        }
        _ => return None,
    };
    let (b0, b1) = if len == 0 {
        (null, tnull)
    } else {
        match s.resolve(va, len) {
            Ok(r) => {
                let b0 = match u32::try_from(len) {
                    Ok(l) if cbv => {
                        if victory_vk::desc::cbv_vec4::align_probe() {
                            victory_vk::desc::cbv_vec4::probe_note(r.address, u64::from(l));
                        }
                        let (a, l) = xl::cbv_rows(vec4, r.address, l);
                        b.heap.pack_storage(a, u64::from(l))
                    }
                    _ => b.heap.pack_storage(r.address, len),
                }
                .unwrap_or(null);
                let b1 = match texel {
                    Some((format, writable)) => b
                        .heap
                        .texel_desc_bytes(&b.dev, r.address, len, format, writable),
                    None => tnull,
                };
                (b0, b1)
            }
            Err(victory_vk::addr::Miss::Unbound(..)) => return None,
            Err(_) => (null, tnull),
        }
    };
    Some(Want {
        b0,
        st: if cbv { (0, 0) } else { (stride, va) },
        b1,
        b2: None,
        img: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn verify_note(
    b: &Backend,
    xg: &XlatGpu,
    x: &XCore,
    s: &victory_vk::addr::AddrTable,
    serial: u64,
    first: u32,
    n: u32,
    rec: &dyn Fn(u32) -> Option<[u8; 32]>,
) {
    let touch = touched();
    let mut out = Vec::new();
    for k in 0..n {
        let slot = first + k;
        if let Some(c) = touch.get(slot as usize) {
            c.fetch_max(serial, Relaxed);
        }
        if !x.gpu.get(slot) || !xl::verify_picks(slot, serial, xl::verify_every()) {
            continue;
        }
        let Some(r) = rec(k) else { continue };
        let words = words32(&r);
        match expected(b, s, xg.cbv_vec4(), words) {
            Some(want) => out.push((serial, slot, words, want)),
            None => add(C_VERIFY_SKIP, 1),
        }
    }
    let full = {
        let mut e = EXPECT.lock().unwrap_or_else(|e| e.into_inner());
        if e.len() < VERIFY_CAP {
            e.extend(out);
        } else {
            add(C_VERIFY_SKIP, out.len() as u64);
        }
        e.len() >= VERIFY_CAP / 2
    };
    // Checked as the batches pass, not only every 10 s (a bounded window).
    if full {
        verify_check(b, heap_start());
    }
}

/// Expectations held at most (each ~64 bytes).
const VERIFY_CAP: usize = 1 << 18;

/// The claimed view heap's first record (title address).
fn heap_start() -> Option<u64> {
    let at = VIEWS_HEAP.load(Relaxed);
    // SAFETY: a claimed heap stays registered while claimed.
    (at != 0).then(|| unsafe { &*(at as *const Heap) }.start)
}

/// What [`verify_check`] makes of one expectation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    Ok,
    Bad,
    /// No longer the slot's (written again, given back, staged later).
    Skip,
    Later,
    /// The card deferred it (the storage null, the strides entry made): the
    /// CPU syncs it again once the batch's flags are collected.
    Deferred,
}

/// An expectation of batch `ser` against the slot as it is now: `touched`
/// its last staging's serial, `owned` whether the card has it, `same`
/// whether the title's record is still the expectation's. Binding 1 is
/// compared when the expectation has it.
#[allow(clippy::too_many_arguments)]
fn verdict(
    ser: u64,
    touched: u64,
    owned: bool,
    same: bool,
    want: Want,
    got: Want,
    null: [u8; 16],
) -> Verdict {
    if touched > ser {
        return Verdict::Later;
    }
    if !owned || !same {
        return Verdict::Skip;
    }
    if got.b0 == want.b0
        && got.st == want.st
        && (want.b1.is_none() || got.b1 == want.b1)
        && (want.b2.is_none() || got.b2 == want.b2)
    {
        return Verdict::Ok;
    }
    if got.b0 == null && got.st == want.st && want.b0 != null {
        return Verdict::Deferred;
    }
    Verdict::Bad
}

/// Checks the expectations whose batch is done against what the card wrote
/// (a slot written again since, staged again, or given back to the CPU, is
/// skipped).
fn verify_check(b: &Backend, heap_start: Option<u64>) {
    let Some(g) = b.heap.gpu_desc() else { return };
    g.refresh_done();
    let Some(x) = g.core.x.as_ref() else { return };
    let ready: Vec<Expect> = {
        let mut e = EXPECT.lock().unwrap_or_else(|e| e.into_inner());
        let (ready, keep): (Vec<Expect>, Vec<Expect>) =
            e.drain(..).partition(|(ser, ..)| g.core.done(*ser));
        *e = keep;
        ready
    };
    let (mut ok, mut bad, mut skip, mut later, mut deferred, mut b1) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    // The latest expectation per slot only.
    let mut last: HashMap<u32, Expect> = HashMap::new();
    for e in ready {
        last.insert(e.1, e);
    }
    let null = b.heap.null_slot_bytes(NullKind::Storage);
    let touch = touched();
    // V4: binding 2's first stride bytes (the heap's read gives zeros past).
    let stride = g.xlat.as_ref().map_or(0, |xg| xg.b2_stride()).min(16) as usize;
    let first = |v: [u8; 16]| {
        let mut o = [0u8; 16];
        o[..stride].copy_from_slice(&v[..stride]);
        o
    };
    let mut b2 = 0u64;
    for (_, (ser, slot, words, want)) in last {
        if let Some((i, generation, ver)) = want.img
            && img::entry_now(i, generation).map(|e| e.1) != Some(ver)
        {
            // Re-pointed (or dead) since: no longer the slot's.
            skip += 1;
            continue;
        }
        let want = Want {
            b2: want.b2.map(first),
            ..want
        };
        let now = heap_start.map(|h| crate::descriptor::record_words(h + u64::from(slot) * 32));
        let got = Want {
            b0: b.heap.slot_bytes(slot).unwrap_or_default(),
            st: b.strides.mapped_entry(slot),
            b1: want.b1.and_then(|_| b.heap.texel_heap_bytes(slot)),
            b2: want.b2.and_then(|_| b.heap.image_heap_bytes(slot)),
            img: want.img,
        };
        b1 += u64::from(want.b1.is_some());
        b2 += u64::from(want.b2.is_some());
        let v = verdict(
            ser,
            touch.get(slot as usize).map_or(0, |c| c.load(Relaxed)),
            x.gpu.get(slot),
            now.is_none_or(|w| w == words),
            want,
            got,
            null,
        );
        match v {
            Verdict::Ok => ok += 1,
            Verdict::Skip => skip += 1,
            Verdict::Later => later += 1,
            Verdict::Deferred => deferred += 1,
            Verdict::Bad => {
                bad += 1;
                let mut v = BAD.lock().unwrap_or_else(|e| e.into_inner());
                if v.len() < 16 {
                    v.push((slot, words, want, got));
                }
            }
        }
    }
    add(C_VERIFY_OK, ok);
    add(C_VERIFY_BAD, bad);
    add(C_VERIFY_SKIP, skip);
    add(C_VERIFY_LATER, later);
    add(C_VERIFY_DEFER, deferred);
    add(C_VERIFY_B1, b1);
    add(C_VERIFY_B2, b2);
}

// ---- the 10 s line ---------------------------------------------------------------

/// `vk true-arch-a (10 s): ...` (nothing with the writer off).
pub(crate) fn log_10s(b: &Backend) {
    let Some(g) = b.heap.gpu_desc() else { return };
    let Some(xg) = g.xlat.as_ref() else { return };
    if xl::verify_requested() {
        verify_check(b, heap_start());
    }
    let c: [u64; N] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let card = xg.take_stats();
    let core = victory_vk::desc::gpu::take_counts();
    let ar = xg.arena_counts();
    let ms = |ns: u64| ns as f64 / 1e6;
    let dict = c[C_EXC_DICT_IMG] + c[C_EXC_DICT_TEXEL] + c[C_EXC_DICT_BUSY] + c[C_EXC_DICT_CAP];
    let mut line = format!(
        "vk true-arch-a (10 s): flushes={} dirty_pages={} slots={} stage_mb={:.1} copy_ms={:.1} prefilter_ms={:.1} cpu_path_ms={:.1} cpu_calls={} gpu_slots={} cpu_unch={} cpu_lazy={} exc_cpu={} exc_tex={} exc_class_b={} exc_dict={} exc_dict_img={} exc_dict_texel={} exc_dict_busy={} exc_dict_cap={} exc_state_clr={} exc_other={} claims={} img_claims={} releases={} copies={} singles={} fallback={} deferred={} repoints={} verify_ok={} verify_mismatches={} verify_skip={} verify_later={} verify_deferred={} verify_b1={} gpu_texel={} tx_seeds={} dx=[sampler={} accel={} null_img={} texel_cpu={} other={} moved={}] leave_batches={}",
        c[C_FLUSHES],
        c[C_PAGES],
        c[C_SLOTS],
        c[C_STAGE_BYTES] as f64 / 1048576.0,
        ms(c[C_COPY_NS]),
        ms(c[C_PREFILTER_NS]),
        ms(c[C_CPU_NS]),
        c[C_CPU_CALLS],
        c[C_GPU],
        c[C_CPU_UNCH],
        c[C_CPU_LAZY],
        c[C_EXC_TEX] + c[C_EXC_CLASS_B] + dict + c[C_EXC_STATE] + c[C_EXC_OTHER],
        c[C_EXC_TEX],
        c[C_EXC_CLASS_B],
        dict,
        c[C_EXC_DICT_IMG],
        c[C_EXC_DICT_TEXEL],
        c[C_EXC_DICT_BUSY],
        c[C_EXC_DICT_CAP],
        c[C_EXC_STATE],
        c[C_EXC_OTHER],
        c[C_CLAIMS],
        c[C_IMG_CLAIMS],
        c[C_RELEASES],
        c[C_COPIES],
        c[C_SINGLES],
        c[C_FALLBACK],
        c[C_DEFERRED],
        c[C_REPOINTS],
        c[C_VERIFY_OK],
        c[C_VERIFY_BAD],
        c[C_VERIFY_SKIP],
        c[C_VERIFY_LATER],
        c[C_VERIFY_DEFER],
        c[C_VERIFY_B1],
        c[C_GPU_TEXEL],
        c[C_TX_SEEDS],
        c[C_DX_SAMPLER],
        c[C_DX_ACCEL],
        c[C_DX_NULL_IMG],
        c[C_DX_TEXEL_CPU],
        c[C_DX_OTHER],
        c[C_DX_MOVED],
        c[C_LEAVE_BATCHES],
    );
    // V4: texture views on the card, the pre-filter's split, the book.
    let ic: [u64; img::I_N] = std::array::from_fn(|i| img::ICOUNTS[i].swap(0, Relaxed));
    let (live, dead, unordered) = img::sizes();
    let pf_loop = c[C_PREFILTER_NS]
        .saturating_sub(c[C_PF_IMG_NS])
        .saturating_sub(c[C_PF_LOCK_NS])
        .saturating_sub(c[C_PF_STAGE_NS]);
    line.push_str(&format!(
        " gpu_img={} img_skip_static={} img_busy={} verify_b2={} pf=[img={:.1} lock={:.1} stage={:.1} loop={:.1}] img_book=[live={} dead={} sets={} kills={} fixes={} kept={} alt={} retry={} sticky={} named={}]",
        c[C_GPU_IMG],
        c[C_IMG_SKIP_STATIC],
        c[C_IMG_BUSY],
        c[C_VERIFY_B2],
        ms(c[C_PF_IMG_NS]),
        ms(c[C_PF_LOCK_NS]),
        ms(c[C_PF_STAGE_NS]),
        ms(pf_loop),
        live,
        dead,
        ic[img::I_SETS],
        ic[img::I_KILLS],
        ic[img::I_FIXES],
        ic[img::I_KEPT],
        ic[img::I_ALT],
        ic[img::I_RETRY],
        ic[img::I_STICKY],
        ic[img::I_NAMED],
    ));
    // V5: its entries (unordered views of any kind, keys of placed views held,
    // given and let go for age).
    line.push_str(&format!(
        " v5=[on={} unordered={unordered} placed_held={} placed_new={} placed_aged={}]",
        u8::from(img::v5_on(xg)),
        img::placed::held(),
        ic[img::I_PLACED],
        ic[img::I_AGED],
    ));
    // The title's view table: entries in use, its highest, and the first the
    // card has no room for; the shapes of placed views, and the first the card
    // has none for; and the released texture handles whose views waited once
    // more, as records still named them.
    let (used, top, shapes) = crate::descriptor::view_table_sizes();
    line.push_str(&format!(
        " views=[entries={used}/{top} of={} shapes={shapes} of={} handles_waited={}]",
        img::placed::OWN_BASE,
        xl::SHAPE_CAP,
        crate::descriptor::handles_waited(),
    ));
    if xl::verify_requested() {
        let (same, other, none) = img::audit(b);
        line.push_str(&format!(
            " img_audit=[same={same} other={other} none={none}]"
        ));
    }
    line.push_str(" card=[");
    for (k, name) in xl::STAT_NAMES.iter().enumerate() {
        if k > 0 {
            line.push(' ');
        }
        line.push_str(&format!("{name}={}", card[k]));
    }
    line.push_str("] core=[");
    let mut sep = "";
    for (name, v) in victory_vk::desc::gpu::COUNT_NAMES.iter().zip(core) {
        if v == 0 {
            continue;
        }
        line.push_str(&format!("{sep}{name}={v}"));
        sep = " ";
    }
    line.push_str(&format!(
        "] arenas=[builds={} full={} busy={} entries={}]",
        ar[0], ar[1], ar[2], ar[3]
    ));
    eprintln!("{line}");
    tracing::info!("{line}");
    if victory_vk::desc::cbv_vec4::align_probe() {
        // cbv-ubo-lab REPORT §3: the host's heap CBVs and the card's
        // translated ones by base mod 64 and range (`xlat.comp` cbv_probe).
        let host = victory_vk::desc::cbv_vec4::probe_take();
        let mut p = String::from("vk heap cbv align (10 s): host=[");
        for (i, (name, v)) in victory_vk::desc::cbv_vec4::PROBE_NAMES
            .iter()
            .zip(host)
            .enumerate()
        {
            p.push_str(&format!("{}{name}={v}", if i > 0 { " " } else { "" }));
        }
        p.push_str("] xlat=[");
        for (i, name) in xl::PROBE_STAT_NAMES.iter().enumerate() {
            p.push_str(&format!(
                "{}{name}={}",
                if i > 0 { " " } else { "" },
                card[xl::PROBE_STAT_AT + i]
            ));
        }
        p.push(']');
        eprintln!("{p}");
        tracing::info!("{p}");
    }
    let bad = std::mem::take(&mut *BAD.lock().unwrap_or_else(|e| e.into_inner()));
    for (slot, words, want, got) in bad.iter().take(8) {
        let msg = format!(
            "vk true-arch-a VERIFY: slot {slot} record {words:08x?}: the CPU path makes {:02x?} strides {:x?} binding 1 {:02x?} binding 2 {:02x?}, the card wrote {:02x?} strides {:x?} binding 1 {:02x?} binding 2 {:02x?}",
            want.b0, want.st, want.b1, want.b2, got.b0, got.st, got.b1, got.b2
        );
        eprintln!("{msg}");
        tracing::warn!("{msg}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A group's lanes as two words, at every start and length.
    #[test]
    fn vk_cpu_arch_a_lane_masks_cover_the_lanes() {
        for lane0 in 0..GROUP_SLOTS {
            for take in 1..=GROUP_SLOTS - lane0 {
                let m = lane_mask(lane0, take);
                for lane in 0..GROUP_SLOTS {
                    let on = m[lane as usize >> 6] >> (lane & 63) & 1 != 0;
                    assert_eq!(on, (lane0..lane0 + take).contains(&lane), "{lane0} {take}");
                }
            }
        }
    }

    /// The lanes the pre-filter passes over on a card slot are the ones
    /// `classify` calls the card's plain ones with nothing to note.
    #[test]
    fn vk_cpu_arch_a_plain_lanes_need_nothing_of_the_cpu() {
        let mut stage = vec![0u128; xl::STAGE_RUNS * xl::RUN_BYTES / 16];
        // SAFETY: the bytes outlive the core.
        let x = unsafe { XCore::new(stage.as_mut_ptr().cast(), 256) };
        x.shape_state[5].store(1, Relaxed);
        x.shape_state[6].store(2, Relaxed);
        let tag = crate::descriptor::VIEW_TAG;
        let placed = |kind: u32, n: u32, base: u64| {
            [tag, base as u32, kind << 30 | n << 8 | (base >> 32) as u32]
        };
        let cases: [([u32; 3], bool); 12] = [
            ([0; 3], true),
            ([1, 2, 3], true),
            ([u32::MAX, 2, 3], true),
            // A record past the page.
            ([u32::MAX; 3], false),
            // A constant buffer view.
            ([tag, 0x1000, 1 << 30], true),
            // Placed buffer views: of a shape on the card, of one the CPU's,
            // of one not seen, at no address, past the card's shapes.
            (placed(2, 5, 0x12_3456_7890), true),
            (placed(2, 6, 0x12_3456_7890), false),
            (placed(2, 7, 0x12_3456_7890), false),
            (placed(2, 5, 0), false),
            (placed(2, xl::SHAPE_CAP as u32 + 5, 0x1000), false),
            // A placed texture view, a dictionary record.
            (placed(3, 5, 0x1000), false),
            ([tag, 9, 1], false),
        ];
        let mut words = [[0u32; 3]; GROUP_SLOTS as usize];
        for (k, w) in words.iter_mut().enumerate() {
            *w = cases[k % cases.len()].0;
        }
        let m = plain_lanes(&x, &words, 3, 120);
        for lane in 0..GROUP_SLOTS as usize {
            let on = m[lane >> 6] >> (lane & 63) & 1 != 0;
            let want = (3..123).contains(&lane) && cases[lane % cases.len()].1;
            assert_eq!(on, want, "lane {lane}: {:x?}", words[lane]);
        }
    }

    #[test]
    fn vk_cpu_arch_a_only_plain_cpu_state_is_handed_to_the_card() {
        for texel in [false, true] {
            assert!(handable(0, 0, texel));
            assert!(handable(code(NullKind::Uniform), 0, texel));
            assert!(handable(code(NullKind::Storage) | HAS_STRIDE, 0, texel));
            assert!(handable(code(NullKind::Uniform) | HAS_TITLE, 0, texel));
            assert!(!handable(code(NullKind::Storage), 7, texel), "a texture id");
            assert!(!handable(code(NullKind::SampledImage), 0, texel));
            assert!(!handable(code(NullKind::StorageImage), 0, texel));
            assert!(!handable(code(NullKind::UniformTexel), 0, texel));
            assert!(!handable(code(NullKind::Storage) | HAS_REC, 0, texel));
            assert!(!handable(
                code(NullKind::SampledImage) | HAS_ACCEL,
                0,
                texel
            ));
        }
        // V3: a typed view's slot (a storage descriptor, its texel one in
        // binding 1) is the card's when the card writes binding 1.
        let typed = code(NullKind::Storage) | HAS_TEXEL | HAS_STRIDE;
        assert!(!handable(typed, 0, false));
        assert!(handable(typed, 0, true));
        assert!(!handable(typed | HAS_REC, 0, true));
    }

    #[test]
    fn vk_cpu_arch_a_a_plain_image_slot_is_handed_over_once_let_go_of() {
        // Fix 1b: sampled and storage images (pinned or not) are let go of
        // and handed over; texel, BDA record and structure state is not.
        assert!(image_plain(code(NullKind::SampledImage)));
        assert!(image_plain(code(NullKind::StorageImage)));
        assert!(image_plain(code(NullKind::SampledImage) | HAS_TITLE));
        assert!(!image_plain(code(NullKind::SampledImage) | HAS_ACCEL));
        assert!(!image_plain(code(NullKind::StorageImage) | HAS_TEXEL));
        assert!(!image_plain(code(NullKind::SampledImage) | HAS_REC));
        assert!(!image_plain(code(NullKind::Storage)));
        assert!(!image_plain(code(NullKind::UniformTexel)));
        assert!(!image_plain(0));
        // Never both: a plain buffer slot is `handable`, an image one is not.
        for k in 0..=255u8 {
            for texel in [false, true] {
                assert!(
                    !(image_plain(k) && handable(k, 0, texel)),
                    "kind byte {k:#x}"
                );
            }
        }
    }

    #[test]
    fn vk_cpu_arch_a_cpu_items_keep_slot_order_and_what_was_decoded() {
        let mut c = Cpu::default();
        c.push(7, Some(([1, 2, 3], 9)));
        c.push(8, None);
        c.push(130, Some(([4, 5, 6], 11)));
        let got: Vec<(u32, [u32; 3], u64)> =
            c.items.iter().map(|i| (i.slot, i.words, i.fp)).collect();
        assert_eq!(
            got,
            vec![(7, [1, 2, 3], 9), (8, [0; 3], 0), (130, [4, 5, 6], 11)]
        );
    }

    #[test]
    fn vk_cpu_arch_a_dict_reasons_count_apart() {
        let mut t = Tally::default();
        for why in [
            DictWhy::Img,
            DictWhy::Img,
            DictWhy::Texel(W_SAMPLER),
            DictWhy::Texel(W_MOVED),
            DictWhy::Texel(W_MOVED),
            DictWhy::Busy,
            DictWhy::Cap,
            DictWhy::ImgStatic,
        ] {
            t.dict(why);
        }
        assert_eq!(t.dict, [2, 3, 1, 1, 1]);
        // V4: the card kinds `dict_state` keeps apart (6 bits).
        let kinds = [WC_PLAIN, WC_TEXEL, WC_NULL, img::WC_IMG, WC_NULL_IMG];
        for (k, a) in kinds.iter().enumerate() {
            assert!(*a < 64);
            assert!(kinds[k + 1..].iter().all(|b| b != a));
        }
        assert_eq!((t.dx[W_SAMPLER as usize], t.dx[W_MOVED as usize]), (1, 2));
        assert_eq!((D_CARD, D_IMG, D_OTHER), (1, 2, 3));
        // `dict_state`'s words: the generation (30 bits), the reason, the
        // state, apart.
        let generation = xl::DICT_CAP as u32 * 4 - 3;
        let w = dict_word(generation, W_MOVED, D_OTHER);
        assert_eq!(
            (w >> 8, w >> 2 & 0x3f, w & 3),
            (u64::from(generation), 6, D_OTHER)
        );
        let w = dict_word(0x3fff_ffff, WC_TEXEL, D_CARD);
        assert_eq!((w >> 8, w >> 2 & 0x3f, w & 3), (0x3fff_ffff, 1, D_CARD));
        assert!(
            Class::Card {
                texel: true,
                img: false
            }
            .card()
                && Class::PLAIN.card()
        );
        assert!(
            Class::Card {
                texel: false,
                img: true
            }
            .card()
        );
        assert!(!Class::Dict(DictWhy::Img).card() && !Class::Tex.card());
        assert!(!Class::Dict(DictWhy::ImgStatic).card());
    }

    #[test]
    fn vk_cpu_arch_a_verify_skips_a_slot_a_later_batch_staged_or_the_card_deferred() {
        let null = [0u8; 16];
        let desc = [7u8; 16];
        let w = |b0: [u8; 16], st: (u32, u64)| Want {
            b0,
            st,
            b1: None,
            b2: None,
            img: None,
        };
        let want = w(desc, (4, 0x1000));
        // Run 2420's three mismatches: batch N's expectation checked after a
        // later batch's prelude wrote the slot (the record went away and
        // came back in the title meanwhile).
        assert_eq!(
            verdict(10, 11, true, true, want, w(null, (0, 0)), null),
            Verdict::Later
        );
        assert_eq!(
            verdict(
                10,
                12,
                true,
                true,
                w(null, (0, 0)),
                w(desc, (1, 0x42b1fc0)),
                null
            ),
            Verdict::Later
        );
        assert_eq!(verdict(10, 10, true, true, want, want, null), Verdict::Ok);
        assert_eq!(
            verdict(10, 10, true, true, want, w(null, (4, 0x1000)), null),
            Verdict::Deferred
        );
        assert_eq!(
            verdict(10, 10, true, true, want, w(null, (0, 0)), null),
            Verdict::Bad
        );
        assert_eq!(
            verdict(10, 10, false, true, want, w(null, (0, 0)), null),
            Verdict::Skip
        );
        assert_eq!(
            verdict(10, 10, true, false, want, w(null, (0, 0)), null),
            Verdict::Skip
        );
        // V3: binding 1 is compared when the expectation has it (a typed
        // view's texel descriptor, the texel null under anything else).
        let texel = [9u8; 16];
        let want1 = Want {
            b1: Some(texel),
            ..want
        };
        let got1 = |b1| Want { b1, ..want };
        assert_eq!(
            verdict(10, 10, true, true, want1, got1(Some(texel)), null),
            Verdict::Ok
        );
        assert_eq!(
            verdict(10, 10, true, true, want1, got1(Some(null)), null),
            Verdict::Bad,
            "a texel descriptor the card did not write"
        );
        assert_eq!(
            verdict(10, 10, true, true, want, got1(Some(texel)), null),
            Verdict::Ok,
            "binding 1 not checked"
        );
        // V4: binding 2 likewise (a texture view's descriptor).
        let image = [5u8; 16];
        let want2 = Want {
            b0: image,
            st: (0, 0),
            b2: Some(image),
            img: Some((3, 7, 1)),
            ..want
        };
        let got2 = |b2| Want { b2, ..want2 };
        assert_eq!(
            verdict(10, 10, true, true, want2, got2(Some(image)), null),
            Verdict::Ok
        );
        assert_eq!(
            verdict(10, 10, true, true, want2, got2(Some(null)), null),
            Verdict::Bad,
            "an image the card did not write in binding 2"
        );
    }

    #[test]
    fn vk_cpu_arch_a_img_classes_and_eligibility() {
        // A texture view is the card's only in the ring (the sweep's range).
        assert_eq!(DictWhy::ImgStatic.idx(), 4);
        assert_ne!(img::WC_IMG, WC_NULL_IMG);
        assert!(null_img_on() || std::env::var("VICTORY_VK_GPU_DESC_XLAT_NULL_IMG").is_ok());
    }

    #[test]
    fn vk_cpu_arch_a_placed_parts_split_as_the_card_does() {
        // kind 2, shape 5, base 0x12_3456_7890 (40 bits).
        let base = 0x12_3456_7890u64;
        let payload = 5u64 << 40 | base;
        let words = [
            crate::descriptor::VIEW_TAG,
            payload as u32,
            (payload >> 32) as u32 | 2 << 30,
        ];
        assert_eq!(crate::descriptor::placed_parts(words), (base, 5));
    }
}
