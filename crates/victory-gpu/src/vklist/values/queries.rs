//! Queries begun, ended and resolved.

use super::*;

/// Whether an occlusion query no recording ended (skipped as nested, or never
/// begun) resolves as visible, as on D3D12 (`VICTORY_VK_SKIPPED_QUERY_VISIBLE`,
/// on unless `0`). Zero samples read as occluded: the title culls what it
/// believes hidden.
#[inline]
fn skipped_query_visible() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_SKIPPED_QUERY_VISIBLE").as_deref() != Ok("0"))
}

/// `VICTORY_VK_ALL_QUERIES_VISIBLE` (on unless `0`; `VICTORY_AB` can flip it):
/// every occlusion and binary occlusion query resolves visible, as on D3D12,
/// and none runs on the card (module notes). Off: one card query at a time,
/// nested ones visible ([`skipped_query_visible`]).
#[inline]
pub(super) fn all_queries_visible() -> bool {
    crate::toggled!("VICTORY_VK_ALL_QUERIES_VISIBLE", on)
}

/// Whether a BeginQuery of `kind` opens a card query: not an occlusion or
/// binary occlusion one under `all_visible`.
pub(super) fn query_runs(kind: u32, all_visible: bool) -> bool {
    !(all_visible && family(kind) == Some(Family::Occlusion))
}

/// What a resolve writes for a run of queries of one kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fill {
    /// The pool's results.
    Copy,
    /// This value in every query's first 8 bytes.
    Value(u64),
    Zero,
}

/// [`Fill`] of a run of queries of `kind` that a recording has `ended` or
/// not: occlusion ones the visible value under `all_visible`; else ended ones
/// the pool's results; never-ended occlusion ones visible under
/// `skipped_visible` ([`skipped_query_visible`]); the rest zero.
pub(super) fn resolve_fill(
    kind: u32,
    ended: bool,
    all_visible: bool,
    skipped_visible: bool,
) -> Fill {
    let visible = match victory_decode::misc::resolved(kind).0 {
        victory_decode::misc::Resolved::Value(v) if family(kind) == Some(Family::Occlusion) => {
            Some(v)
        }
        _ => None,
    };
    match visible {
        Some(v) if all_visible => Fill::Value(v),
        _ if ended => Fill::Copy,
        Some(v) if skipped_visible => Fill::Value(v),
        _ => Fill::Zero,
    }
}
impl Side {
    // ---- queries --------------------------------------------------------------

    /// `BeginQuery(heap, type, index)`: the query is reset (outside a pass) and
    /// begun. Pipeline statistics have nothing to run (zeros at the resolve).
    pub(crate) fn query_begin(&mut self, heap: This, kind: u32, index: u32) {
        self.invalidate_draw_fastpath_why(super::super::InvReason::Work);
        if kind == STATISTICS {
            // Pipeline statistics: zeros at the resolve.
            return;
        }
        let Some(h) = crate::query::vk_heap(heap) else {
            bad(C::NoHeap, "BeginQuery");
            return;
        };
        let Some(Parts { b, rec, st, .. }) = self.parts() else {
            return;
        };
        if family(kind) != Some(Family::Occlusion) {
            bad(C::BadQuery, "BeginQuery of a type that is not an occlusion");
            return;
        }
        if !query_runs(kind, all_queries_visible()) {
            // All visible: no card query (no pool, no reset, no pass end).
            // An end of an earlier frame no longer counts.
            if h.other_family(Family::Occlusion) {
                bad(C::BadQuery, "BeginQuery on a heap of another kind");
                return;
            }
            if index >= h.count {
                bad(C::OutOfRange, "BeginQuery");
                return;
            }
            h.clear_ended(index);
            count(C::AllVisible, 1);
            return;
        }
        let Some(pool) = h.pool(kind) else {
            bad(C::BadQuery, "BeginQuery on a heap of another kind");
            return;
        };
        if index >= pool.count {
            bad(C::OutOfRange, "BeginQuery");
            return;
        }
        if st.open.is_some() {
            bad(C::Nested, "BeginQuery inside an open query");
            if skipped_query_visible() {
                h.clear_ended(index);
            }
            return;
        }
        outside_pass(b, rec);
        pool.record_reset(&b.dev, rec.cb(), index, 1);
        count(C::Resets, 1);
        rec.query_begin(pool, index, kind == OCCLUSION);
        st.open = Some((heap as usize, index));
        count(C::Begins, 1);
    }

    /// `EndQuery(heap, type, index)`: ends an occlusion query; for a timestamp
    /// query it writes the card's timestamp into the heap.
    pub(crate) fn query_end(&mut self, heap: This, kind: u32, index: u32) {
        self.invalidate_draw_fastpath_why(super::super::InvReason::Work);
        let Some(h) = crate::query::vk_heap(heap) else {
            bad(C::NoHeap, "EndQuery");
            return;
        };
        let Some(Parts { b, rec, st, .. }) = self.parts() else {
            return;
        };
        match family(kind) {
            Some(Family::Occlusion) => {
                let open = st.open == Some((heap as usize, index));
                if !open && !query_runs(kind, all_queries_visible()) {
                    // All visible: its begin opened no card query. (One
                    // opened before a `VICTORY_AB` flip is still ended.)
                    return;
                }
                let Some(pool) = h.pool(kind) else {
                    bad(C::BadQuery, "EndQuery on a heap of another kind");
                    return;
                };
                if !open {
                    bad(C::Unmatched, "EndQuery of a query not begun");
                    return;
                }
                rec.query_end(pool, index);
                st.open = None;
                h.mark_ended(index);
                count(C::Ends, 1);
            }
            Some(Family::Timestamp) => {
                let Some(pool) = h.pool(kind) else {
                    bad(C::BadQuery, "EndQuery on a heap of another kind");
                    return;
                };
                if index >= pool.count {
                    bad(C::OutOfRange, "EndQuery");
                    return;
                }
                if st.open.is_some() {
                    bad(C::Nested, "a timestamp inside an open query");
                    return;
                }
                outside_pass(b, rec);
                pool.record_reset(&b.dev, rec.cb(), index, 1);
                count(C::Resets, 1);
                // SAFETY: recording outside a pass; the pool is the heap's, the
                // query was reset just above.
                unsafe {
                    b.dev.device.cmd_write_timestamp2(
                        rec.cb(),
                        vk::PipelineStageFlags2::ALL_COMMANDS,
                        pool.pool,
                        index,
                    )
                };
                h.mark_ended(index);
                count(C::StampEnds, 1);
            }
            None => {
                // Pipeline statistics and other types: nothing to run.
            }
        }
    }

    /// `ResolveQueryData(heap, type, first, count, buffer, offset)`: the results
    /// go into the title's buffer, as a GPU write. Pipeline statistics (and an
    /// unknown type) write zeros, as on D3D12; so does a query no recording has
    /// ended.
    pub(crate) fn resolve_queries(
        &mut self,
        heap: This,
        kind: u32,
        first: u32,
        queries: u32,
        buffer: This,
        offset: u64,
    ) {
        self.invalidate_draw_fastpath_why(super::super::InvReason::Work);
        let Some((base, size)) = crate::resource::buffer_bytes(buffer) else {
            return;
        };
        let (_, bytes) = victory_decode::misc::resolved(kind);
        let len = u64::from(queries) * bytes;
        if queries == 0 || offset.checked_add(len).is_none_or(|end| end > size) {
            return;
        }
        let at = base as u64 + offset;
        let fam = family(kind);
        let h = if fam.is_some() {
            let Some(h) = crate::query::vk_heap(heap) else {
                bad(C::NoHeap, "ResolveQueryData");
                return;
            };
            Some(h)
        } else {
            None
        };
        let Some(Parts { b, snap, rec, .. }) = self.parts() else {
            return;
        };
        // Copies and fills are in dwords (the results in qwords).
        if at % 8 != 0 {
            bad(C::Unaligned, "ResolveQueryData into an unaligned buffer");
            return;
        }
        let Ok(r) = b.resolve(snap, at, Some(len)) else {
            bad(
                C::Unresolved,
                "ResolveQueryData into memory the card does not know",
            );
            return;
        };
        outside_pass(b, rec);
        // Recorded on the recorder's command buffer behind its back.
        rec.note_cb_write();
        let cb = rec.cb();
        match h {
            Some(h) if !query_runs(kind, all_queries_visible()) => {
                // All visible: the same value for every query, with no pool
                // (none ran on the card).
                if h.other_family(Family::Occlusion) {
                    bad(C::BadQuery, "ResolveQueryData on a heap of another kind");
                    return;
                }
                if first.checked_add(queries).is_none_or(|end| end > h.count) {
                    bad(C::OutOfRange, "ResolveQueryData");
                    return;
                }
                match resolve_fill(kind, false, true, false) {
                    Fill::Value(v) => visible(b, cb, r.buffer, r.offset, len, v),
                    Fill::Copy | Fill::Zero => zero(b, cb, r.buffer, r.offset, len),
                }
                count(C::VisibleResolved, u64::from(queries));
            }
            Some(h) => {
                let Some(pool) = h.pool(kind) else {
                    bad(C::BadQuery, "ResolveQueryData on a heap of another kind");
                    return;
                };
                if first
                    .checked_add(queries)
                    .is_none_or(|end| end > pool.count)
                {
                    bad(C::OutOfRange, "ResolveQueryData");
                    return;
                }
                for (from, n, ended) in runs(|i| h.is_ended(i), first, queries) {
                    let to = r.offset + u64::from(from - first) * bytes;
                    let span = u64::from(n) * bytes;
                    match resolve_fill(kind, ended, false, skipped_query_visible()) {
                        Fill::Copy => {
                            pool.record_resolve(&b.dev, cb, from, n, (r.buffer, to));
                            count(C::Resolves, 1);
                        }
                        Fill::Value(v) => {
                            visible(b, cb, r.buffer, to, span, v);
                            count(C::Unwritten, u64::from(n));
                        }
                        Fill::Zero => {
                            zero(b, cb, r.buffer, to, span);
                            count(C::Unwritten, u64::from(n));
                        }
                    }
                }
            }
            None => {
                zero(b, cb, r.buffer, r.offset, len);
                count(C::StatsZeros, 1);
            }
        }
        rec.note_gpu_write_as(Range::new(at, len), "value-run");
    }
}

/// Writes `len` zero bytes at `offset` of `buffer` (dwords).
fn zero(b: &Backend, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, len: u64) {
    // SAFETY: recording outside a pass; the buffer is the title's resolved
    // memory (transfer destination), the range is inside it (`resolve` named
    // all of it) and in dwords.
    unsafe { b.dev.device.cmd_fill_buffer(cb, buffer, offset, len, 0) };
}

/// The bytes of `len / 8` qwords of `value`, little endian (`len` a multiple of 8).
pub(super) fn qwords(value: u64, len: u64) -> Vec<u8> {
    std::iter::repeat_n(value.to_le_bytes(), (len / 8) as usize)
        .flatten()
        .collect()
}

/// Writes `len` bytes of qwords `value` at `offset` of `buffer`, in updates of
/// at most 64 KiB (qwords: the offset and `len` are multiples of 8).
pub(super) fn visible(
    b: &Backend,
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: u64,
    len: u64,
    value: u64,
) {
    let data = qwords(value, len);
    for (i, chunk) in data.chunks(65536).enumerate() {
        // SAFETY: recording outside a pass; the buffer is the title's resolved
        // memory (transfer destination), the range is inside it (`resolve`
        // named all of it), and each update is in dwords of at most 64 KiB.
        unsafe {
            b.dev
                .device
                .cmd_update_buffer(cb, buffer, offset + (i * 65536) as u64, chunk)
        };
    }
}
