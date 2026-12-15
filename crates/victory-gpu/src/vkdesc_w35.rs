//! Wave 35 (`VICTORY_VK_W35_OPT`, default on; `=0`: 0825c37e5's behaviour;
//! a lap A/B with `VICTORY_BENCH_AB=VICTORY_VK_W35_OPT`): the page sync's
//! constant views and lasting nulls without the full path.
//!
//! Run 2273 (city-chaos-fly, ~12k draws a frame): the sync's changed records
//! cost ~640 cycles each, 3.8-6.5M a 10 s missed XLAT-2, and of the full
//! path's outcomes ~0.7-1.3M a 10 s were nulls (`unkept_null`) and ~0.24-
//! 0.44M constant views that wrote a null (`unkept_cbv`), never kept, so the
//! same records took the whole path again every time they came back.
//!
//! - **Constant views** (`[VIEW_TAG, payload, CONSTANT << 30 | ..]`, whole
//!   in their words) that the inline path (Wave 117) did not take are
//!   written by [`cbv_slot`]: the record decoded where it is (no XLAT-2
//!   lookup in the 4 MiB hashed table, no view decode, no plan, no fill of
//!   an entry the title's ring addresses never ask again), then exactly what
//!   `write_view_out` does for `Plan::Cbv`, in its order.
//! - A failed resolve of a home-less address is kept per thread for the
//!   address table's sequence number ([`Neg`]): a home-less address stays
//!   home-less in that table (only a new range, hence a new table, can give
//!   it one; the resolver's hook is never asked for it).
//! - **Lasting nulls**: a view table entry naming no resource (a null view
//!   the title made: `r == 0`), whose plan is a null of a kind read from its
//!   own description only, is kept in XLAT-2's entry for its index
//!   ([`NullXlat`], tag 3, no span: `Xlat::unpack` refuses it, so the old
//!   path reads it as nothing kept). A record that still names it is written
//!   by [`null_slot`]: exactly `write_view_out`'s `Plan::Null` path.
//!
//! The two executors run over [`SlotOps`] (the backend's calls; a recorder
//! in the tests), and the tests hold them to a line-by-line transcription of
//! `write_view_out` for every kind byte a slot can hold.
//!
//! The recorder's push blocks (`victory_vk::list::w35`) are the same
//! switch. Both are counted on the 10 s line `vk w35 (10 s)` ([`line`]).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_mem::Range;
use victory_vk::desc::{BufferDesc, NullKind};

use super::{HAS_ACCEL, HAS_STRIDE, HAS_TEXEL, HAS_TITLE, code, is_image_kind, kind_from, xlat2};

/// `VICTORY_VK_W35_OPT` (default on; `0`: off). Read once a page.
#[inline]
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_VK_W35_OPT", on)
}

// ---- lasting nulls ---------------------------------------------------------

/// XLAT-2's tag of a kept null (the buffer translations use 0..=2).
const NULL_TAG: u64 = 3;

/// A view table entry's lasting null ([`lasting_null`]) as XLAT-2 keeps it:
/// no span, `[0, 3 | code << 8, 0]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NullXlat {
    pub(crate) kind: NullKind,
}

impl xlat2::Pack for NullXlat {
    fn pack(&self) -> Option<(u64, u64, [u64; xlat2::WORDS])> {
        Some((0, 0, [0, NULL_TAG | u64::from(code(self.kind)) << 8, 0]))
    }

    fn unpack(start: u64, len: u64, w: [u64; xlat2::WORDS]) -> Option<Self> {
        if start != 0 || len != 0 || w[0] != 0 || w[2] != 0 || w[1] & 0xFF != NULL_TAG {
            return None;
        }
        let raw = (w[1] >> 8) as u8;
        let kind = kind_from(raw)?;
        (u64::from(code(kind)) << 8 | NULL_TAG == w[1]).then_some(NullXlat { kind })
    }
}

/// The table sequence number a kept null is put with: past every floor, so
/// the old path's buffer lookup (`span_unchanged`) finds it valid and then
/// unpacks nothing from it, counting it as absent, as before Wave 35.
pub(crate) const NULL_VER: u64 = u64::MAX;

/// The validity a kept null is read with (it has no span to check).
#[inline]
pub(crate) fn null_valid(start: u64, len: u64, _ver: u64) -> bool {
    start == 0 && len == 0
}

/// The null a view plans when that plan holds for the view's whole life: a
/// shader or unordered view of no resource (`r == 0`), whose plan reads its
/// own description only (and the process's switches). `None`: anything
/// else (a view of a resource plans from the resource's state too).
pub(crate) fn lasting_null(view: &super::View) -> Option<NullKind> {
    use super::View;
    if !matches!(view, View::Shader(0, _) | View::Unordered(0, _, _)) {
        return None;
    }
    // As `write_view_out`'s `buffer_base`: resource 0 has no bytes.
    match super::plan(view, |_| None) {
        super::Plan::Null(kind) => Some(kind),
        _ => None,
    }
}

// ---- the executors ---------------------------------------------------------

/// What [`cbv_slot`] and [`null_slot`] do to a slot: the backend's calls of
/// `write_view_out`, one each.
pub(crate) trait SlotOps {
    /// `image_defer()` taken (the slot's own image null through the batch).
    fn defer_begin(&mut self);
    /// ... and dropped.
    fn defer_end(&mut self);
    /// `leave_image(b, index, before)`.
    fn leave_image(&mut self, index: u32, before: Option<NullKind>);
    /// `crate::vkrt::forget_slot(index)`.
    fn forget_accel(&mut self, index: u32);
    /// `resolve_with(b, snap, address, len)` (Wave 35: with [`Neg`]).
    fn resolve(&mut self, address: u64, len: u64) -> Option<(u64, victory_mem::Class)>;
    /// `put_buffer_fast(b, index, desc, pin, was_image, had_title)`.
    fn put_buffer(
        &mut self,
        index: u32,
        desc: &BufferDesc,
        pin: Option<Range>,
        was_image: bool,
        had_title: bool,
    ) -> bool;
    /// `put_null(b, index, kind)`.
    fn put_null(&mut self, index: u32, kind: NullKind);
    /// `b.heap.write_null_fast(index, kind, was_image, had_title)`, its old
    /// range unpinned and the null counted when it went in.
    fn write_null_fast(&mut self, index: u32, kind: NullKind, was_image: bool, had_title: bool);
    /// `b.heap.has_texel_array()`.
    fn has_texel_array(&self) -> bool;
    /// `b.heap.write_texel(&b.dev, index, None)` (its result unused).
    fn texel_null(&mut self, index: u32);
    /// `b.strides.clear(index)`.
    fn clear_stride(&mut self, index: u32);
}

/// The slot's state as `write_view_out` reads it from its kind byte.
#[derive(Clone, Copy)]
struct Before {
    before: Option<NullKind>,
    had_texel: bool,
    had_title: bool,
    had_stride: bool,
    had_accel: bool,
    was_image: bool,
}

#[inline]
fn before_of(raw: u8) -> Before {
    let before = kind_from(raw);
    Before {
        before,
        had_texel: raw & HAS_TEXEL != 0,
        had_title: raw & HAS_TITLE != 0,
        had_stride: raw & HAS_STRIDE != 0,
        had_accel: raw & HAS_ACCEL != 0,
        was_image: before.is_some_and(is_image_kind),
    }
}

/// `write_view_out`'s tail for an outcome with no texel descriptor and no
/// strides entry: binding 1's null if the slot had a texel one, its strides
/// entry cleared if it had one.
#[inline]
fn tail<O: SlotOps>(o: &mut O, index: u32, s: Before) {
    if o.has_texel_array() && s.had_texel {
        o.texel_null(index);
    }
    if s.had_stride {
        o.clear_stride(index);
    }
}

/// A constant view of `size` bytes at title address `address` into view slot
/// `index`, whose kind byte is `before_raw`: what `write_view_out` does for
/// `Plan::Cbv { address, size }`, in its order. Returns the slot's kind byte
/// afterwards (the caller stores it, `Release`) and whether the constant
/// view's descriptor went in (else a null did).
pub(crate) fn cbv_slot<O: SlotOps>(
    o: &mut O,
    index: u32,
    before_raw: u8,
    address: u64,
    size: u32,
) -> (u8, bool) {
    cbv_slot_inner(o, index, before_raw, address, size, None)
}

/// Wave H10c: [`cbv_slot`] with an already-computed `resolve(address, size)`
/// result so the unified CBV path never resolves the same address twice when
/// falling back from the inline fast path (e.g. `Class::Section`).
pub(crate) fn cbv_slot_resolved<O: SlotOps>(
    o: &mut O,
    index: u32,
    before_raw: u8,
    address: u64,
    size: u32,
    resolved: Option<(u64, victory_mem::Class)>,
) -> (u8, bool) {
    cbv_slot_inner(o, index, before_raw, address, size, Some(resolved))
}

#[inline(always)]
fn cbv_slot_inner<O: SlotOps>(
    o: &mut O,
    index: u32,
    before_raw: u8,
    address: u64,
    size: u32,
    pre_resolved: Option<Option<(u64, victory_mem::Class)>>,
) -> (u8, bool) {
    let s = before_of(before_raw);
    if s.was_image {
        o.defer_begin();
    }
    o.leave_image(index, s.before);
    if s.had_accel {
        o.forget_accel(index);
    }
    let len = u64::from(size);
    let mut pinned = false;
    let wrote = len > 0
        && match pre_resolved.unwrap_or_else(|| o.resolve(address, len)) {
            Some((card_addr, class)) => {
                let desc = BufferDesc::Cbv {
                    address: card_addr,
                    len,
                };
                let pin =
                    (class == victory_mem::Class::Section).then_some(Range::new(address, len));
                pinned = pin.is_some();
                o.put_buffer(index, &desc, pin, s.was_image, s.had_title)
            }
            None => false,
        };
    if !wrote {
        pinned = false;
        o.put_null(index, NullKind::Uniform);
    }
    if s.was_image {
        o.defer_end();
    }
    tail(o, index, s);
    (
        code(NullKind::Uniform) | if pinned { HAS_TITLE } else { 0 },
        wrote,
    )
}

/// A null of `kind` (a lasting null's plan) into view slot `index`, kind
/// byte `before_raw`: what `write_view_out` does for `Plan::Null(kind)`, in
/// its order. Returns the kind byte afterwards.
pub(crate) fn null_slot<O: SlotOps>(o: &mut O, index: u32, before_raw: u8, kind: NullKind) -> u8 {
    let s = before_of(before_raw);
    if s.was_image {
        o.defer_begin();
    }
    o.leave_image(index, s.before);
    if s.had_accel {
        o.forget_accel(index);
    }
    o.write_null_fast(index, kind, s.was_image, s.had_title);
    if s.was_image {
        o.defer_end();
    }
    tail(o, index, s);
    code(kind)
}

/// [`SlotOps`] on the backend: the very calls `write_view_out` makes.
pub(crate) struct BackendOps<'a> {
    b: &'a victory_vk::backend::Backend,
    snap: Option<&'a mut std::sync::Arc<victory_vk::addr::AddrTable>>,
    defer: Option<victory_vk::desc::heap::ImageDefer>,
    /// Resolves [`Neg`] answered.
    pub(crate) neg_hits: u64,
}

impl<'a> BackendOps<'a> {
    pub(crate) fn new(
        b: &'a victory_vk::backend::Backend,
        snap: Option<&'a mut std::sync::Arc<victory_vk::addr::AddrTable>>,
    ) -> Self {
        Self {
            b,
            snap,
            defer: None,
            neg_hits: 0,
        }
    }
}

impl SlotOps for BackendOps<'_> {
    #[inline]
    fn defer_begin(&mut self) {
        self.defer = super::image_defer();
    }
    #[inline]
    fn defer_end(&mut self) {
        self.defer = None;
    }
    #[inline]
    fn leave_image(&mut self, index: u32, before: Option<NullKind>) {
        super::leave_image(self.b, index, before);
    }
    #[inline]
    fn forget_accel(&mut self, index: u32) {
        crate::vkrt::forget_slot(index);
    }
    #[inline]
    fn resolve(&mut self, address: u64, len: u64) -> Option<(u64, victory_mem::Class)> {
        resolve(
            self.b,
            self.snap.as_deref_mut(),
            address,
            len,
            &mut self.neg_hits,
        )
    }
    #[inline]
    fn put_buffer(
        &mut self,
        index: u32,
        desc: &BufferDesc,
        pin: Option<Range>,
        was_image: bool,
        had_title: bool,
    ) -> bool {
        super::put_buffer_fast(self.b, index, desc, pin, was_image, had_title)
    }
    #[inline]
    fn put_null(&mut self, index: u32, kind: NullKind) {
        super::put_null(self.b, index, kind);
    }
    #[inline]
    fn write_null_fast(&mut self, index: u32, kind: NullKind, was_image: bool, had_title: bool) {
        if let Ok(old) = self
            .b
            .heap
            .write_null_fast(index, kind, was_image, had_title)
        {
            if let Some(old) = old {
                super::slot_unpin(self.b, old);
            }
            super::count(super::NULLS, 1);
        }
    }
    #[inline]
    fn has_texel_array(&self) -> bool {
        self.b.heap.has_texel_array()
    }
    #[inline]
    fn texel_null(&mut self, index: u32) {
        let _ = self.b.heap.write_texel(&self.b.dev, index, None);
    }
    #[inline]
    fn clear_stride(&mut self, index: u32) {
        self.b.strides.clear(index);
    }
}

/// `resolve_with(b, snap, address, len)`, with [`Neg`] asked after the
/// per-thread hit cache and told the home-less misses (`neg_hits` counts
/// the answers it gave).
pub(crate) fn resolve(
    b: &victory_vk::backend::Backend,
    snap: Option<&mut std::sync::Arc<victory_vk::addr::AddrTable>>,
    address: u64,
    len: u64,
    neg_hits: &mut u64,
) -> Option<(u64, victory_mem::Class)> {
    let Some(s) = snap else {
        return super::resolve_with(b, None, address, len);
    };
    if let Some(hit) = super::resolve_cached(s, address, len) {
        return Some(hit);
    }
    if Neg::has(s.seq(), address) {
        *neg_hits += 1;
        return None;
    }
    match b.resolve(s, address, Some(len)) {
        Ok(r) => Some((r.address, r.class)),
        Err(m) => {
            super::count(super::RESOLVE_MISSES, 1);
            if matches!(m, victory_vk::addr::Miss::Homeless(_)) {
                Neg::put(s.seq(), address);
            }
            None
        }
    }
}

// ---- home-less addresses ---------------------------------------------------

/// Entries of [`Neg`].
const NEG_N: usize = 4;

std::thread_local! {
    /// The last home-less addresses this thread resolved, by the address
    /// table's sequence number (0: empty; no table has it).
    static NEG: std::cell::Cell<([(u64, u64); NEG_N], usize)> =
        const { std::cell::Cell::new(([(0, 0); NEG_N], 0)) };
}

/// The per-thread memory of home-less addresses ([`NEG`]).
pub(crate) struct Neg;

impl Neg {
    /// Whether `address` was home-less in the table of sequence `seq`.
    #[inline]
    pub(crate) fn has(seq: u64, address: u64) -> bool {
        seq != 0
            && NEG
                .try_with(|c| c.get().0.iter().any(|&e| e == (seq, address)))
                .unwrap_or(false)
    }

    /// `address` is home-less in the table of sequence `seq`.
    #[inline]
    pub(crate) fn put(seq: u64, address: u64) {
        if seq == 0 {
            return;
        }
        let _ = NEG.try_with(|c| {
            let (mut e, next) = c.get();
            e[next % NEG_N] = (seq, address);
            c.set((e, next.wrapping_add(1)));
        });
    }
}

// ---- the 10 s line ---------------------------------------------------------

/// Constant views written by [`cbv_slot`], and of those the ones whose
/// descriptor was a null (nothing resolved, or no size).
pub(crate) const CBV_FAST: usize = 0;
pub(crate) const CBV_NULL: usize = 1;
/// Resolves answered by [`Neg`] (not asked of the table or the resolver;
/// the resolver's own home-less count misses these).
pub(crate) const NEG_HITS: usize = 2;
/// Lasting nulls written from XLAT-2 ([`null_slot`]), and kept by the full
/// path.
pub(crate) const NULL_FAST: usize = 3;
pub(crate) const NULL_FILLS: usize = 4;
/// The full path's other nulls of view records: a record that names no
/// view (an entry that went), and a null of a view of a resource or an
/// acceleration structure.
pub(crate) const NULL_NOVIEW: usize = 5;
pub(crate) const NULL_OTHER: usize = 6;
pub(crate) const N: usize = 7;
const NAMES: [&str; N] = [
    "cbv_fast",
    "cbv_fast_null",
    "neg_hits",
    "null_fast",
    "null_fills",
    "null_noview",
    "null_other",
];

static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

std::thread_local! {
    static HERE: std::cell::Cell<([u64; N], u32)> = const { std::cell::Cell::new(([0; N], 0)) };
}

/// Adds a page's counts (shared every 64 pages, as Wave 31's).
#[inline]
pub(crate) fn add(page: &[u64; N]) {
    if page.iter().all(|&v| v == 0) {
        return;
    }
    let _ = HERE.try_with(|c| {
        let (mut acc, mut n) = c.get();
        for (a, v) in acc.iter_mut().zip(page) {
            *a += v;
        }
        n += 1;
        if n >= 64 {
            for (g, a) in COUNTS.iter().zip(&mut acc) {
                let v = std::mem::take(a);
                if v != 0 {
                    g.fetch_add(v, Relaxed);
                }
            }
            n = 0;
        }
        c.set((acc, n));
    });
}

/// The 10 s line (taken: the counters restart), with the recorders' push
/// blocks (`victory_vk::list::w35`).
pub(crate) fn line() -> Option<String> {
    let v: [u64; N] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let p = victory_vk::list::w35::take_counts();
    if v.iter().all(|&x| x == 0) && p.iter().all(|&x| x == 0) {
        return None;
    }
    let desc = NAMES
        .iter()
        .zip(v)
        .map(|(n, x)| format!("{n}={x}"))
        .collect::<Vec<_>>()
        .join(" ");
    let push = victory_vk::list::w35::NAMES
        .iter()
        .zip(p)
        .map(|(n, x)| format!("{n}={x}"))
        .collect::<Vec<_>>()
        .join(" ");
    let total = p[victory_vk::list::w35::PUSHED] + p[victory_vk::list::w35::PUSH_SKIPPED];
    Some(format!(
        "on={} desc=[{desc}] rec=[{push} push_skip_pct={:.1}]",
        u8::from(on()),
        if total == 0 {
            0.0
        } else {
            100.0 * p[victory_vk::list::w35::PUSH_SKIPPED] as f64 / total as f64
        }
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::VIEW_TAG;
    use victory_mem::Class;

    /// One backend call, with its arguments.
    #[derive(Clone, Debug, PartialEq)]
    enum Op {
        DeferBegin,
        DeferEnd,
        LeaveImage(u32, Option<NullKind>),
        ForgetAccel(u32),
        Resolve(u64, u64),
        PutBuffer(u32, BufferDesc, Option<Range>, bool, bool),
        PutNull(u32, NullKind),
        WriteNullFast(u32, NullKind, bool, bool),
        TexelNull(u32),
        ClearStride(u32),
    }

    /// A heap's slot as the calls leave it (the bytes a null or a constant
    /// descriptor would be: a stand-in packing, one per call and argument),
    /// beside the recorded calls.
    #[derive(Clone, Debug, PartialEq, Default)]
    struct Slot {
        bytes: [u8; 16],
        image: [u8; 16],
        texel: [u8; 16],
        title: Option<Range>,
        stride: bool,
    }

    struct Rec {
        ops: Vec<Op>,
        slot: Slot,
        texel_array: bool,
        resolved: Option<(u64, Class)>,
        put_ok: bool,
    }

    fn null_bytes(kind: NullKind) -> [u8; 16] {
        [0xA0 | code(kind); 16]
    }

    impl SlotOps for Rec {
        fn defer_begin(&mut self) {
            self.ops.push(Op::DeferBegin);
        }
        fn defer_end(&mut self) {
            self.ops.push(Op::DeferEnd);
        }
        fn leave_image(&mut self, index: u32, before: Option<NullKind>) {
            self.ops.push(Op::LeaveImage(index, before));
        }
        fn forget_accel(&mut self, index: u32) {
            self.ops.push(Op::ForgetAccel(index));
        }
        fn resolve(&mut self, address: u64, len: u64) -> Option<(u64, Class)> {
            self.ops.push(Op::Resolve(address, len));
            self.resolved
        }
        fn put_buffer(
            &mut self,
            index: u32,
            desc: &BufferDesc,
            pin: Option<Range>,
            was_image: bool,
            had_title: bool,
        ) -> bool {
            self.ops
                .push(Op::PutBuffer(index, *desc, pin, was_image, had_title));
            if self.put_ok {
                if let BufferDesc::Cbv { address, len } = *desc {
                    self.slot.bytes[..8].copy_from_slice(&address.to_le_bytes());
                    self.slot.bytes[8..].copy_from_slice(&len.to_le_bytes());
                }
                if was_image {
                    self.slot.image = null_bytes(NullKind::SampledImage);
                }
                if pin.is_some() || had_title {
                    self.slot.title = pin;
                }
            }
            self.put_ok
        }
        fn put_null(&mut self, index: u32, kind: NullKind) {
            self.ops.push(Op::PutNull(index, kind));
            self.slot.bytes = null_bytes(kind);
            self.slot.image = null_bytes(NullKind::SampledImage);
            self.slot.title = None;
        }
        fn write_null_fast(
            &mut self,
            index: u32,
            kind: NullKind,
            was_image: bool,
            had_title: bool,
        ) {
            self.ops
                .push(Op::WriteNullFast(index, kind, was_image, had_title));
            self.slot.bytes = null_bytes(kind);
            if was_image {
                self.slot.image = null_bytes(if kind == NullKind::StorageImage {
                    NullKind::StorageImage
                } else {
                    NullKind::SampledImage
                });
            }
            if had_title {
                self.slot.title = None;
            }
        }
        fn has_texel_array(&self) -> bool {
            self.texel_array
        }
        fn texel_null(&mut self, index: u32) {
            self.ops.push(Op::TexelNull(index));
            self.slot.texel = [0; 16];
        }
        fn clear_stride(&mut self, index: u32) {
            self.ops.push(Op::ClearStride(index));
            self.slot.stride = false;
        }
    }

    /// `write_view_out` (0825c37e5) for a view whose plan is `Plan::Cbv` or
    /// `Plan::Null`, statement by statement on [`SlotOps`] (the stage
    /// meters and `out` left out: they write nothing). Returns the kind
    /// byte it stores.
    fn reference<O: SlotOps>(
        o: &mut O,
        index: u32,
        before_raw: u8,
        plan: super::super::Plan,
    ) -> u8 {
        use super::super::Plan;
        let before = kind_from(before_raw);
        let had_texel = before_raw & HAS_TEXEL != 0;
        let had_title = before_raw & HAS_TITLE != 0;
        let had_stride = before_raw & HAS_STRIDE != 0;
        let had_accel = before_raw & HAS_ACCEL != 0;
        let was_image = before.is_some_and(is_image_kind);
        // let mut defer = if was_image { image_defer() } else { None };
        if was_image {
            o.defer_begin();
        }
        let texel_array = o.has_texel_array();
        let texel: Option<BufferDesc> = None;
        // if !matches!(planned, Plan::Texture { .. } | Plan::Sampler)
        o.leave_image(index, before);
        // if had_accel && !matches!(planned, Plan::Accel(_))
        if had_accel {
            o.forget_accel(index);
        }
        let (now, strides, now_has_title): (NullKind, Option<(u32, u64)>, bool) = match plan {
            Plan::Cbv { address, size } => {
                let len = u64::from(size);
                let mut pinned = false;
                let wrote = len > 0
                    && o.resolve(address, len).is_some_and(|(card_addr, class)| {
                        let desc = BufferDesc::Cbv {
                            address: card_addr,
                            len,
                        };
                        let pin = (class == Class::Section).then_some(Range::new(address, len));
                        pinned = pin.is_some();
                        o.put_buffer(index, &desc, pin, was_image, had_title)
                    });
                if !wrote {
                    pinned = false;
                    o.put_null(index, NullKind::Uniform);
                }
                (NullKind::Uniform, None, pinned)
            }
            Plan::Null(kind) => {
                o.write_null_fast(index, kind, was_image, had_title);
                (kind, None, false)
            }
            _ => unreachable!("only constant views and nulls"),
        };
        // drop(defer);
        if was_image {
            o.defer_end();
        }
        let has_texel = if texel_array && (texel.is_some() || had_texel) {
            o.texel_null(index);
            false
        } else {
            false
        };
        let has_stride = match strides {
            Some(_) => unreachable!(),
            None => {
                if had_stride {
                    o.clear_stride(index);
                }
                false
            }
        };
        let flags = (if has_texel { HAS_TEXEL } else { 0 })
            | (if now_has_title { HAS_TITLE } else { 0 })
            | (if has_stride { HAS_STRIDE } else { 0 });
        code(now) | flags
    }

    fn rec(texel_array: bool, resolved: Option<(u64, Class)>, put_ok: bool) -> Rec {
        Rec {
            ops: Vec::new(),
            slot: Slot {
                bytes: [0x11; 16],
                image: [0x22; 16],
                texel: [0x33; 16],
                title: Some(Range::new(0x9000, 0x100)),
                stride: true,
            },
            texel_array,
            resolved,
            put_ok,
        }
    }

    const KINDS: [NullKind; 6] = [
        NullKind::SampledImage,
        NullKind::StorageImage,
        NullKind::UniformTexel,
        NullKind::StorageTexel,
        NullKind::Uniform,
        NullKind::Storage,
    ];

    // Every kind byte a slot can hold, with and without the texel array, a
    // resolve that misses, finds class A or C memory, or class B (pinned),
    // a heap that takes the descriptor or refuses it, sizes 0 and not: the
    // constant view's calls, their arguments and order, the slot's bytes
    // and the kind byte after are the full path's.
    #[test]
    fn vk_cpu_w35_cbv_slot_is_write_view_outs_cbv() {
        let mut cases = 0;
        for before_raw in 0..=255u8 {
            for texel_array in [false, true] {
                for resolved in [
                    None,
                    Some((0x7_0000_1000, Class::InPlace)),
                    Some((0x7_0000_2000, Class::Section)),
                ] {
                    for put_ok in [true, false] {
                        for size in [0u32, 256, 0x4000] {
                            let address = 0x2_0000_0040;
                            let mut a = rec(texel_array, resolved, put_ok);
                            let mut b = rec(texel_array, resolved, put_ok);
                            let (got, wrote) = cbv_slot(&mut a, 7, before_raw, address, size);
                            assert_eq!(
                                wrote,
                                size > 0 && resolved.is_some() && put_ok,
                                "what went in"
                            );
                            let want = reference(
                                &mut b,
                                7,
                                before_raw,
                                super::super::Plan::Cbv { address, size },
                            );
                            assert_eq!(a.ops, b.ops, "calls, kind byte {before_raw:#x}");
                            assert_eq!(a.slot, b.slot, "bytes, kind byte {before_raw:#x}");
                            assert_eq!(got, want, "kind byte after, from {before_raw:#x}");
                            cases += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(cases, 256 * 2 * 3 * 2 * 3);
    }

    #[test]
    fn vk_cpu_w35_null_slot_is_write_view_outs_null() {
        for before_raw in 0..=255u8 {
            for texel_array in [false, true] {
                for kind in KINDS {
                    let mut a = rec(texel_array, None, true);
                    let mut b = rec(texel_array, None, true);
                    let got = null_slot(&mut a, 9, before_raw, kind);
                    let want = reference(&mut b, 9, before_raw, super::super::Plan::Null(kind));
                    assert_eq!(a.ops, b.ops, "calls, {kind:?} over {before_raw:#x}");
                    assert_eq!(a.slot, b.slot, "bytes, {kind:?} over {before_raw:#x}");
                    assert_eq!(got, want, "kind byte, {kind:?} over {before_raw:#x}");
                }
            }
        }
    }

    /// xorshift64*: the tests' own numbers.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
    }

    // The constant view the fast path decodes from a record's words is the
    // full path's (`constant_in` then `plan`), address and size, for any
    // words: of a constant view, of another kind, or not ours.
    #[test]
    fn vk_cpu_w35_cbv_decode_is_the_full_paths() {
        let mut r = Rng(0x5EED_0035_CB0F_0001);
        let mut constants = 0;
        for _ in 0..200_000 {
            let kind = (r.next() % 4) as u32;
            let tag = if r.next() % 8 == 0 {
                r.next() as u32
            } else {
                VIEW_TAG
            };
            let words = [tag, r.next() as u32, kind << 30 | (r.next() as u32 >> 2)];
            let fast = crate::descriptor::constant_addr_size(words);
            let full = crate::descriptor::constant_in(words).map(|v| {
                match super::super::plan(&v, |_| None) {
                    super::super::Plan::Cbv { address, size } => (address, size),
                    p => panic!("a constant view planned {p:?}"),
                }
            });
            assert_eq!(fast, full, "{words:x?}");
            constants += usize::from(fast.is_some());
        }
        assert!(constants > 30_000, "{constants} constant views");
    }

    // A kept null packs and unpacks whole, under its own validity only, and
    // the old path's buffer lookup reads it as nothing kept.
    #[test]
    fn vk_cpu_w35_kept_nulls_round_trip_and_stay_apart() {
        use xlat2::Pack;
        let x = xlat2::DenseXlat::new();
        for (i, kind) in KINDS.into_iter().enumerate() {
            let n = NullXlat { kind };
            let (start, len, w) = n.pack().unwrap();
            assert_eq!(NullXlat::unpack(start, len, w), Some(n));
            assert!(super::super::Xlat::unpack(start, len, w).is_none());
            let at = xlat2::At::Dense(100 + i as u32);
            let key = 7 << 32 | (100 + i as u64);
            assert!(x.put(at, key, NULL_VER, &n));
            assert_eq!(x.get::<NullXlat>(at, key, null_valid), Some(n));
            // The old path's lookup: valid past any floor, then absent (as
            // before Wave 35, not stale).
            assert_eq!(
                x.lookup::<super::super::Xlat>(at, key, |_, _, ver| ver >= 1 << 40)
                    .err(),
                Some(xlat2::Why::Absent),
                "the buffer cache keeps nothing for a null"
            );
            // Another generation of the entry: nothing.
            assert!(x.get::<NullXlat>(at, key + (1 << 32), null_valid).is_none());
        }
        // Words of a buffer translation are not a null.
        assert!(NullXlat::unpack(0x1000, 64, [0x7_0000_0000, 1 | 5 << 8, 0]).is_none());
        assert!(NullXlat::unpack(0, 0, [0, NULL_TAG | 0x77 << 8, 0]).is_none());
        assert!(NullXlat::unpack(0, 0, [0, NULL_TAG | 0x45 << 8, 0]).is_none());
    }

    // Only views of no resource are lasting nulls, with the kind the full
    // path plans for them.
    #[test]
    fn vk_cpu_w35_lasting_nulls_are_views_of_nothing() {
        use super::super::View;
        let srv = |d1: u32| {
            let mut d = [0u32; 10];
            d[1] = d1;
            Some(d)
        };
        for (view, want) in [
            (View::Shader(0, srv(4)), Some(NullKind::SampledImage)),
            (View::Shader(0, None), Some(NullKind::SampledImage)),
            (View::Unordered(0, 0, srv(4)), Some(NullKind::StorageImage)),
            (
                View::Unordered(0, 0x1234, srv(4)),
                Some(NullKind::StorageImage),
            ),
            (View::Shader(0, srv(1)), Some(NullKind::Storage)),
            (View::Unordered(0, 0, srv(1)), Some(NullKind::Storage)),
            (View::Shader(0x5000, srv(4)), None),
            (View::Unordered(0x5000, 0, srv(4)), None),
            (View::Constant(0x1000, 256), None),
        ] {
            assert_eq!(lasting_null(&view), want, "{view:?}");
            if let Some(k) = want {
                assert_eq!(
                    super::super::plan(&view, |_| None),
                    super::super::Plan::Null(k)
                );
            }
        }
    }

    // A home-less address is kept per table: another table, or another
    // address, asks again; the last few are kept.
    #[test]
    fn vk_cpu_w35_homeless_addresses_are_kept_per_table() {
        std::thread::spawn(|| {
            assert!(!Neg::has(5, 0x10));
            Neg::put(5, 0x10);
            assert!(Neg::has(5, 0x10));
            assert!(!Neg::has(6, 0x10), "another table");
            assert!(!Neg::has(5, 0x20), "another address");
            Neg::put(0, 0x30);
            assert!(!Neg::has(0, 0x30), "sequence 0 is no table");
            for a in 1..=NEG_N as u64 {
                Neg::put(5, 0x1000 * a);
            }
            assert!(!Neg::has(5, 0x10), "the oldest made room");
            assert!((1..=NEG_N as u64).all(|a| Neg::has(5, 0x1000 * a)));
        })
        .join()
        .unwrap();
    }

    #[test]
    fn vk_cpu_w35_switch_defaults_on() {
        if std::env::var_os("VICTORY_VK_W35_OPT").is_none() {
            assert!(on());
        }
    }
}
