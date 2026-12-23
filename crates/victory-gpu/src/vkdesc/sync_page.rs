//! The page sync (H08): every changed record of a page of the claimed heap,
//! written with the table, the address snapshot and the meters taken once.

use super::*;

/// Wave 29: batched per-page descriptor sync that hoists `active()`, `table()`,
/// `claimed()`, `residency_on()`, `frame::current()`, and `RAW_SLOTS` counting
/// to once per page instead of once per slot (~30M slots / 10 s).
/// Returns `(unchanged_count, changed_count)`.
pub(crate) fn sync_page_fast(
    heap: &Heap,
    page_bytes: &[u8],
    from: usize,
    start: u64,
    step: u64,
    indices: std::ops::Range<u64>,
    mut snap: Option<&mut std::sync::Arc<victory_vk::addr::AddrTable>>,
) -> (u64, u64) {
    let Some(b) = active() else {
        return (0, 0);
    };
    // True Architecture A: the page's records staged for the card; only the
    // CPU's slots come back here (inner).
    if let Some(r) = arch_a::page(
        b,
        heap,
        page_bytes,
        from,
        start,
        step,
        indices.clone(),
        snap.as_deref_mut(),
    ) {
        return r;
    }
    sync_page_body(b, heap, page_bytes, from, start, step, indices, snap, None)
}

/// True Architecture A's CPU slots of a page for [`sync_page_body`]: the
/// pre-filter's list (in slot order, at most [`w31::LIST`]), each item's
/// words and fingerprint decoded already for slots `lo..hi` (the others are
/// read from the page bytes); the list replaces Wave 31's scan.
pub(super) struct Listed<'a> {
    pub(super) items: &'a [w31::W31Item],
    pub(super) lo: u32,
    pub(super) hi: u32,
}

/// [`sync_page_fast`]'s CPU path: every slot of `indices`, or only the
/// pre-filter's `listed` ones (True Architecture A: one call a page, one
/// setup).
#[allow(clippy::too_many_arguments)]
pub(super) fn sync_page_body(
    b: &'static Backend,
    heap: &Heap,
    page_bytes: &[u8],
    from: usize,
    start: u64,
    step: u64,
    indices: std::ops::Range<u64>,
    mut snap: Option<&mut std::sync::Arc<victory_vk::addr::AddrTable>>,
    listed: Option<Listed<'_>>,
) -> (u64, u64) {
    // Wave 31: the switch's state for this page, and the page's cycles by
    // it (the 10 s line's per-variant cost).
    let w31_t0 = tsc();
    let w31_want = w31::on();
    let cyc_on = sync_cyc_on();
    let page_t0 = if cyc_on { tsc() } else { 0 };
    let samplers = heap.samplers();
    // vk-desc-fast-wave8: the page's binding 0/1 and strides-table stores go
    // to the write-combined mapping together when this drops (at the page's
    // end, before the submission that reads them), not one partial line a
    // slot drained by the next locked instruction (`Heap::wc_batch`).
    let _wc = (!samplers).then(|| b.heap.wc_batch_with(Some(&b.strides)));
    let is_claimed = claimed(heap as *const Heap as usize, samplers);
    let t = table(samplers);
    let resid = !samplers && crate::vk_tex::residency_on();
    let frame = if resid {
        crate::frame::current() as u32
    } else {
        0
    };
    let timed = view_split_on();
    let step_us = step as usize;
    let (mut unch_n, mut chg_n, mut extra_n, mut refused_n) = (0u64, 0u64, 0u64, 0u64);
    // The translated-record cache (`Xlat`): view slots of the claimed heap,
    // without the split's timers.
    let xlat_ok = !samplers && !timed && is_claimed;
    let (mut xlat_hits, mut xlat_fills) = (0u64, 0u64);
    // XLAT-2 replaces the per-thread cache while on (the address epochs
    // are stamped from the first page it is on).
    let xlat2 = xlat_ok && xlat2_on();
    // T2.1b: texture views too (`VICTORY_VK_XLAT2_TEX`, on with XLAT-2).
    let xlat2_tex = xlat2 && xlat2_tex_on();
    // H18b-A: the upload ring, whose placed buffer views XLAT-2 neither
    // looks up nor keeps (`xlat2::xlat2_opt_on`).
    let ring = if xlat2 { xlat2_ring_now() } else { None };
    // vk-desc-micro-opt: the wide apply (pinned, image and texel slots).
    let xlat_wide = xlat_wide_now();
    // Wave 11B: kept typed views are applied (off: a miss).
    let texel_keep = xlat_ok && xlat2_texel_on();
    if xlat2 && !victory_vk::addr::epoch::on() {
        victory_vk::addr::epoch::enable();
    }
    // Wave 35: constant views written where they are decoded, lasting nulls
    // kept by XLAT-2 ([`w35`]); off: as before. Its lasting nulls stay out
    // of the way of XLAT-2's checker.
    let w35_on = xlat_ok && xlat2 && w35::on();
    let w35_nulls = w35_on && xlat2_check_every() == 0;
    let mut w35c = [0u64; w35::N];
    // T3.1: kind-0 records the view table holds are skipped (one flag with
    // t251's binding); the table's queued work and remaps first.
    let vt_skip = !samplers && is_claimed && bindless::skip_kind0();
    if !samplers && bindless::on() {
        bindless::pass(snap.as_deref().map(|s| s.seq()));
    }
    let mut m = SyncMeters {
        cyc_on,
        variant: usize::from(ab_off() != 0),
        ..SyncMeters::default()
    };
    // B4: plain buffer slots go to the card as ops, pushed at the page's
    // end (no lock is held across the CPU path's work).
    let mut card = if !samplers && !timed && is_claimed {
        gpu::Page::open(b)
    } else {
        None
    };
    // vk-l3-desc-shrink (uProf 1710: this loop at IPC 0.60, L3/DRAM-miss
    // bound): the page's `SlotMeta`s (16 B, 4 a cache line; `seen` and `tex`
    // are both read on the unchanged path, so they stay together) are
    // prefetched `META_AHEAD` slots ahead, one line per 4 slots. The page's
    // bytes need none: `sync_pages` has just copied them into a stack buffer.
    let meta_end = indices.end.min(t.slots.len() as u64);
    let mut meta_pf = indices.start;
    while meta_pf < meta_end && meta_pf < indices.start + META_AHEAD {
        prefetch(t.slots.as_ptr().wrapping_add(meta_pf as usize));
        meta_pf += META_PER_LINE;
    }
    // vk-desc-sync-opt (uProf 1737: `write_buffer_fast` / `write_null_fast`
    // IPC 0.65, each a load of the heap's 20 MiB shadow): from a page's
    // first changed slot on, the heap shadow's lines (16 bytes a slot, as
    // the metas) are prefetched with the metas'. A page with no change
    // prefetches none.
    // vk-desc-micro-opt: the lazy path (CPU path only: B4's card path
    // writes its nulls as before).
    let ab = ab_off();
    let lazy_not_ours =
        !samplers && is_claimed && card.is_none() && desc_lazy_not_ours_on() && ab & AB_LAZY == 0;
    let heap_pf = !samplers;
    let mut shadow_pf = false;
    // vk-desc-micro-opt: with the heap's shadow, binding 1's shadow and the
    // strides table's (the null, buffer and texel writes read them all).
    let side_pf = heap_pf && sync_side_pf_on() && ab & AB_SIDE == 0;
    // vk-desc-micro-opt: the record `pf_ahead` slots on, if it changed, has
    // its XLAT-2 entry and its entry's `LIVE` word prefetched (both random
    // reads of tables far past L2; the metas above are sequential).
    let pf_ahead = if xlat2 && ab & AB_PF == 0 {
        sync_pf_ahead()
    } else {
        0
    };
    let pf_end = indices.end;
    if cyc_on {
        m.page[m.variant][2] = tsc().wrapping_sub(page_t0);
    }
    // Wave 31: the page's unchanged, empty and lazy records first, in one
    // tight pass ([`w31::scan`]); the loop below runs over the others only.
    // Views of the CPU path (B4's card path and the split's timers: as
    // before).
    let mut w31_list = [const { std::mem::MaybeUninit::<w31::W31Item>::uninit() }; w31::LIST];
    let w31_scan = if let Some(l) = listed {
        // True Architecture A: the pre-filter did the scan's records.
        let n = l.items.len().min(w31::LIST);
        for (k, it) in l.items[..n].iter().enumerate() {
            w31_list[k].write(*it);
        }
        meta_pf = meta_end;
        shadow_pf = true;
        if heap_pf {
            for it in &l.items[..n.min(w31::SHADOW_AHEAD)] {
                b.heap.prefetch_slot(it.slot);
                if side_pf {
                    prefetch_side(b, it.slot);
                }
            }
        }
        Some(w31::Scanned {
            n,
            scanned_lo: l.lo,
            scanned_hi: l.hi.min(t.slots.len() as u32),
            ..w31::Scanned::default()
        })
    } else if w31_want && !samplers && !timed && card.is_none() {
        let t_scan = if cyc_on { tsc() } else { 0 };
        let s = w31::scan(
            t,
            page_bytes,
            from,
            start,
            step,
            indices.clone(),
            resid,
            frame,
            lazy_not_ours,
            &mut w31_list,
        );
        if let Some(s) = s {
            unch_n += s.unch + s.empty + s.lazy;
            m.paths[P_UNCH] += s.unch;
            m.paths[P_EMPTY] += s.empty;
            m.paths[P_LAZY] += s.lazy;
            if cyc_on {
                // The pass's cycles, shared out by its records.
                let cyc = tsc().wrapping_sub(t_scan);
                let done = s.unch + s.empty + s.lazy;
                for (p, n) in [(P_UNCH, s.unch), (P_EMPTY, s.empty), (P_LAZY, s.lazy)] {
                    m.cyc[m.variant][p] += cyc * n / done.max(1);
                    m.cyc_n[m.variant][p] += n;
                }
            }
            // The metas are read; the listed slots' shadow lines are
            // prefetched `w31::SHADOW_AHEAD` listed records ahead.
            meta_pf = meta_end;
            shadow_pf = true;
            if heap_pf {
                for k in 0..s.n.min(w31::SHADOW_AHEAD) {
                    // SAFETY: the scan wrote the first `s.n` entries.
                    let slot = unsafe { w31_list[k].assume_init() }.slot;
                    b.heap.prefetch_slot(slot);
                    if side_pf {
                        prefetch_side(b, slot);
                    }
                }
            }
        }
        s
    } else {
        None
    };
    let w31_n = w31_scan.map(|s| s.n);
    let rounds = w31_n.unwrap_or((indices.end - indices.start) as usize);
    'records: for round in 0..rounds {
        let mut pre_decoded: Option<([u32; 3], u64)> = None;
        let index = match w31_scan {
            // SAFETY: the scan wrote the first `s.n` entries.
            Some(s) => {
                let n = s.n;
                let k = round + w31::SHADOW_AHEAD;
                if heap_pf && k < n {
                    // SAFETY: as above (`k < n`).
                    let ahead = unsafe { w31_list[k].assume_init() }.slot;
                    b.heap.prefetch_slot(ahead);
                    if side_pf {
                        prefetch_side(b, ahead);
                    }
                }
                if pf_ahead != 0 && round + (pf_ahead as usize) < n {
                    // SAFETY: as above.
                    let ahead = unsafe { w31_list[round + pf_ahead as usize].assume_init() };
                    if ahead.slot >= s.scanned_lo && ahead.slot < s.scanned_hi {
                        prefetch_listed_words(t, ahead.words, u64::from(ahead.slot), xlat2_tex);
                    } else {
                        let slot = u64::from(ahead.slot);
                        prefetch_listed(t, page_bytes, from, start + slot * step, slot, xlat2_tex);
                    }
                }
                // SAFETY: `round < n`.
                let item = unsafe { w31_list[round].assume_init() };
                if item.slot >= s.scanned_lo && item.slot < s.scanned_hi {
                    pre_decoded = Some((item.words, item.fp));
                }
                u64::from(item.slot)
            }
            None => indices.start + round as u64,
        };
        if cyc_on {
            m.t0 = tsc();
        }
        if meta_pf < meta_end && index + META_AHEAD >= meta_pf {
            prefetch(t.slots.as_ptr().wrapping_add(meta_pf as usize));
            if shadow_pf {
                b.heap.prefetch_slot(meta_pf as u32);
                if side_pf {
                    prefetch_side(b, meta_pf as u32);
                }
            }
            meta_pf += META_PER_LINE;
        }
        if pf_ahead != 0 && w31_n.is_none() && index + pf_ahead < pf_end {
            prefetch_ahead(
                t,
                page_bytes,
                from,
                start + (index + pf_ahead) * step,
                index + pf_ahead,
                xlat2_tex,
            );
        }
        let (words, meta, fp) = if let Some((words, fp)) = pre_decoded {
            // Wave H12a: `w31::scan` already bounds-checked `index < t.slots.len()`,
            // decoded `words`, computed `fp`, and filtered unchanged/empty/lazy slots.
            // SAFETY: `s.scanned_hi <= t.slots.len()` and `index < s.scanned_hi`.
            let meta = unsafe { t.slots.get_unchecked(index as usize) };
            (words, meta, fp)
        } else {
            let handle = start + index * step;
            let Some(off) = (handle as usize).checked_sub(from) else {
                continue;
            };
            let Some(record) = page_bytes.get(off..off + step_us) else {
                continue;
            };
            let Some(words) = words_of(record) else {
                unch_n += 1;
                m.hit(P_UNCH);
                continue;
            };
            let Some(meta) = t.slots.get(index as usize) else {
                refused_n += 1;
                unch_n += 1;
                m.hit(P_UNCH);
                continue;
            };
            let fp = fingerprint(words);
            if meta.seen.load(Relaxed) == fp {
                // A slot left lazily under words not of ours stamps nothing.
                if resid && words[0] == crate::descriptor::VIEW_TAG {
                    let id = meta.tex.load(Relaxed);
                    if id != 0 {
                        crate::vk_tex::note_use(victory_mem::TextureId(id), frame);
                    }
                }
                unch_n += 1;
                m.hit(P_UNCH);
                continue;
            }
            // Fast path: non-view words written over an already-empty slot (common in
            // the 27 MiB ring-buffer overlap with the descriptor heap) require no
            // descriptor write, Acquire load, or `write_view` call.
            if !samplers && words[0] != crate::descriptor::VIEW_TAG && meta.kind.load(Relaxed) == 0
            {
                meta.seen.store(fp, Relaxed);
                unch_n += 1;
                m.hit(P_EMPTY);
                continue;
            }
            // vk-desc-micro-opt: nonzero words not of ours (the title's ring data
            // over a descriptor it is done with) leave the slot's descriptor and
            // all that follows it (reverse map, view index, pins, kind) as they
            // are: no shader reads a slot through such words. Zero words still
            // write the null (a console title's empty slot). Run 1931: ~5.8M
            // records / 10 s at ~630 cycles each.
            if lazy_not_ours && words[0] != crate::descriptor::VIEW_TAG && words != [0; 3] {
                meta.seen.store(fp, Relaxed);
                unch_n += 1;
                m.hit(P_LAZY);
                continue;
            }
            (words, meta, fp)
        };
        // The page's first slot the heap is written for: its shadow lines
        // from here to the metas' prefetch point, then on with the metas.
        if heap_pf && !shadow_pf {
            shadow_pf = true;
            let mut s = index & !(META_PER_LINE - 1);
            while s < meta_pf {
                b.heap.prefetch_slot(s as u32);
                if side_pf {
                    prefetch_side(b, s as u32);
                }
                s += META_PER_LINE;
            }
        }
        // T3.1: the shader finds a kind-0 record's view in the view table, not
        // in this slot: no translation. The slot keeps the entry's texture id
        // for the use stamps of the unchanged path above. Every `n`-th one
        // (`VICTORY_VK_BINDLESS_CHECK=n`) is translated the old way and
        // compared with the table.
        if vt_skip && let Some(tex_id) = bindless::skips(words) {
            chg_n += 1;
            if bindless::check_due() {
                let view = crate::descriptor::view_of_words(words);
                if view.is_none() {
                    count_no_view(words);
                }
                let _ = write_view(b, index as u32, view, snap.as_deref_mut());
                bindless::check(b, index as u32, words);
            } else if resid && tex_id != 0 {
                crate::vk_tex::note_use(victory_mem::TextureId(tex_id), frame);
            }
            meta.tex.store(tex_id, Relaxed);
            meta.seen.store(fp, Relaxed);
            m.hit(P_VT);
            continue;
        }
        if let Some(p) = card.as_mut()
            && p.take(b, index as u32, words, fp, meta)
        {
            chg_n += 1;
            m.hit(P_CARD);
            continue;
        }
        // Wave 117 + Wave D + Wave H10c: unified single-decode, single-resolve
        // CBV path. Handles inline non-Section CBV overwrites, lock-free null
        // CBVs on plain slots (~580k/10s), and pre-resolved Section fallbacks
        // without re-decoding or re-resolving.
        if !samplers
            && !timed
            && is_claimed
            && words[0] == crate::descriptor::VIEW_TAG
            && (words[2] >> 30) == 1
            && let Some((address, size)) = crate::descriptor::constant_addr_size(words)
        {
            let before_raw = meta.kind.load(Relaxed);
            let before_no_stride = before_raw & !HAS_STRIDE;
            let plain_before = before_no_stride == code(NullKind::Uniform)
                || before_no_stride == code(NullKind::Storage)
                || before_no_stride == 0;
            if plain_before {
                let resolved = if size > 0 {
                    if w35_on {
                        w35::resolve(
                            b,
                            snap.as_deref_mut(),
                            address,
                            u64::from(size),
                            &mut w35c[w35::NEG_HITS],
                        )
                    } else {
                        resolve_with(b, snap.as_deref_mut(), address, u64::from(size))
                    }
                } else {
                    None
                };
                if let Some((card_addr, class)) = resolved
                    && class != victory_mem::Class::Section
                    && b.heap
                        .write_cbv_ssbo_inline(index as u32, card_addr, u64::from(size))
                {
                    if before_raw & HAS_STRIDE != 0 {
                        b.strides.clear(index as u32);
                    }
                    if before_raw != code(NullKind::Uniform) {
                        meta.kind.store(
                            code(NullKind::Uniform),
                            std::sync::atomic::Ordering::Release,
                        );
                    }
                    meta.seen.store(fp, Relaxed);
                    chg_n += 1;
                    m.hit(P_INLINE_CBV);
                    continue;
                }
                if w35_on && (index as u32) < b.heap.slots {
                    chg_n += 1;
                    if resolved.is_none() {
                        // Plain slot with no image/title/accel/texel state: write
                        // the uniform null directly without touching title or
                        // image locks, and without resolving a second time.
                        if b.heap
                            .write_null_fast(index as u32, NullKind::Uniform, false, false)
                            .is_ok()
                        {
                            count(NULLS, 1);
                        }
                        if before_raw & HAS_STRIDE != 0 {
                            b.strides.clear(index as u32);
                        }
                        if before_raw != code(NullKind::Uniform) {
                            meta.kind.store(
                                code(NullKind::Uniform),
                                std::sync::atomic::Ordering::Release,
                            );
                        }
                        w35c[w35::CBV_FAST] += 1;
                        w35c[w35::CBV_NULL] += 1;
                        meta.seen.store(fp, Relaxed);
                        m.hit(P_SLOW_CBV);
                        continue;
                    }
                    let mut ops = w35::BackendOps::new(b, snap.as_deref_mut());
                    let (after, wrote) = w35::cbv_slot_resolved(
                        &mut ops,
                        index as u32,
                        before_raw,
                        address,
                        size,
                        resolved,
                    );
                    meta.kind.store(after, std::sync::atomic::Ordering::Release);
                    w35c[w35::NEG_HITS] += ops.neg_hits;
                    w35c[w35::CBV_FAST] += 1;
                    if !wrote {
                        w35c[w35::CBV_NULL] += 1;
                    }
                    meta.seen.store(fp, Relaxed);
                    m.hit(P_SLOW_CBV);
                    continue;
                }
            } else if w35_on && (index as u32) < b.heap.slots {
                chg_n += 1;
                let before_raw = meta.kind.load(std::sync::atomic::Ordering::Acquire);
                let mut ops = w35::BackendOps::new(b, snap.as_deref_mut());
                let (after, wrote) =
                    w35::cbv_slot(&mut ops, index as u32, before_raw, address, size);
                meta.kind.store(after, std::sync::atomic::Ordering::Release);
                w35c[w35::NEG_HITS] += ops.neg_hits;
                w35c[w35::CBV_FAST] += 1;
                if !wrote {
                    w35c[w35::CBV_NULL] += 1;
                }
                meta.seen.store(fp, Relaxed);
                m.hit(P_SLOW_CBV);
                continue;
            }
        }
        chg_n += 1;
        if !is_claimed {
            extra_n += 1;
            m.hit(P_UNCLAIMED);
            continue;
        }
        // Wave 35: timed/sampler-exempt fallback when `cbv_slot` was skipped above.
        if w35_on
            && (samplers || timed)
            && (index as u32) < b.heap.slots
            && let Some((address, size)) = crate::descriptor::constant_addr_size(words)
        {
            let before_raw = meta.kind.load(std::sync::atomic::Ordering::Acquire);
            let mut ops = w35::BackendOps::new(b, snap.as_deref_mut());
            let (after, wrote) = w35::cbv_slot(&mut ops, index as u32, before_raw, address, size);
            meta.kind.store(after, std::sync::atomic::Ordering::Release);
            w35c[w35::NEG_HITS] += ops.neg_hits;
            w35c[w35::CBV_FAST] += 1;
            if !wrote {
                w35c[w35::CBV_NULL] += 1;
            }
            meta.seen.store(fp, Relaxed);
            m.hit(P_SLOW_CBV);
            continue;
        }
        let xkey = (xlat_ok && words[0] == crate::descriptor::VIEW_TAG)
            .then(|| crate::descriptor::record_key(words));
        // XLAT-2: where the record's translation is kept; a hit the checker
        // takes goes on to the full path with what was kept.
        let x2at = if xlat2 {
            xkey.and_then(|_| xlat2_at(words))
        } else {
            None
        };
        // H18b-A: a placed buffer view in the upload ring (its addresses
        // churn every frame): try the inline placed storage fast path FIRST
        // (zero XLAT-2 probe/fill and zero eviction of world buffers). If the
        // view is not inlineable (misaligned RO SSBO, typed buffer, or a
        // non-plain previous slot), fall through to 4-way XLAT-2 instead of
        // dumping it into `slow_buf`.
        let ring_placed = ring.is_some()
            && matches!(x2at, Some(xlat2::At::Hashed))
            && ring_placed_in(words, ring);
        if ring_placed && !samplers && !timed {
            let before_raw = meta.kind.load(std::sync::atomic::Ordering::Acquire);
            let before_no_stride = before_raw & !HAS_STRIDE;
            if (before_no_stride == code(NullKind::Storage)
                || before_no_stride == code(NullKind::Uniform)
                || before_no_stride == 0)
                && let Some((address, len, stride, _writable)) =
                    crate::descriptor::placed_storage_inline(words)
                && let Some((card_addr, class)) = if w35_on {
                    w35::resolve(
                        b,
                        snap.as_deref_mut(),
                        address,
                        len,
                        &mut w35c[w35::NEG_HITS],
                    )
                } else {
                    resolve_with(b, snap.as_deref_mut(), address, len)
                }
                && class != victory_mem::Class::Section
                && card_addr % 16 == 0
                && b.heap.write_storage_inline(index as u32, card_addr, len)
            {
                count(WRITTEN, 1);
                b.strides.set(index as u32, stride, address);
                let want = code(NullKind::Storage) | HAS_STRIDE;
                if before_raw != want {
                    meta.kind.store(want, std::sync::atomic::Ordering::Release);
                }
                m.x2[xlat2::RING_SKIP] += 1;
                m.x2[xlat2::RING_FAST] += 1;
                meta.seen.store(fp, Relaxed);
                m.hit(P_INLINE_CBV);
                continue;
            }
        }
        let mut checking: Option<Xlat> = None;
        let mut checking_tex: Option<TexXlat> = None;
        // Wave H6b: keep texture views for both dense view-table entries and
        // placed texture records (`At::Hashed`). Placed records check
        // `is_placed_texture` so placed textures go straight to `XLAT2_TEX`
        // without probing the buffer cache, and cold placed buffers skip
        // `XLAT2_TEX` completely.
        let placed_tex =
            matches!(x2at, Some(xlat2::At::Hashed)) && crate::descriptor::is_placed_texture(words);
        let tex_at = xlat2_tex && (matches!(x2at, Some(xlat2::At::Dense(_))) || placed_tex);
        if let (Some(key), Some(at)) = (xkey, x2at) {
            let t_x2 = if cyc_on { tsc() } else { 0 };
            let before_raw = meta.kind.load(std::sync::atomic::Ordering::Acquire);
            // Wave 35 + Wave H12a: single-probe XLAT2 for dense slots so
            // `w35::NullXlat` and `Xlat` share one seqlock read (~15.7M fewer
            // atomic seqlock probes / 10 s).
            let mut raw_x2: Option<Result<(u64, u64, u64, [u64; xlat2::WORDS]), xlat2::Why>> = None;
            if w35_nulls && matches!(at, xlat2::At::Dense(_)) && (index as u32) < b.heap.slots {
                let r = XLAT2.read_raw(at, key);
                if let Ok((ver, start, len, w)) = r
                    && w35::null_valid(start, len, ver)
                    && let Some(n) = <w35::NullXlat as xlat2::Pack>::unpack(start, len, w)
                    && crate::descriptor::record_still_names(words)
                {
                    let mut ops = w35::BackendOps::new(b, snap.as_deref_mut());
                    let after = w35::null_slot(&mut ops, index as u32, before_raw, n.kind);
                    meta.kind.store(after, std::sync::atomic::Ordering::Release);
                    w35c[w35::NULL_FAST] += 1;
                    meta.seen.store(fp, Relaxed);
                    m.hit(P_NULL);
                    continue 'records;
                }
                raw_x2 = Some(r);
            }
            // The buffer cache's miss, counted if the texture cache has
            // nothing either; the texture cache is asked when the buffer one
            // has nothing for the key.
            let mut missed: Option<usize> = None;
            let mut miss_split: Option<usize> = None;
            let mut ask_tex = tex_at && tex_xlat_plain_before(before_raw);
            let mut ask_buf = !placed_tex && xlat_ok_before(before_raw, xlat_wide);
            if !placed_tex && !ask_buf {
                m.why[why_skip(before_raw)] += 1;
            }
            // vk-desc-micro-opt: with the wide apply a slot holding an image
            // asks the texture cache first (a texture's record over one is
            // the common case) and the buffer one only if that has nothing
            // for the key; any other slot asks the buffer cache first.
            let tex_first = ask_tex && (placed_tex || matches!(before_raw & 0x07, 1 | 2));
            for turn in 0..2 {
                if (turn == 0) != tex_first {
                    if !ask_buf {
                        continue;
                    }
                    let t_ask = st_now();
                    let found = match raw_x2.take() {
                        Some(r) => r.and_then(|(ver, start, len, w)| {
                            if victory_vk::addr::epoch::span_unchanged(start, len, ver) {
                                <Xlat as xlat2::Pack>::unpack(start, len, w)
                                    .ok_or(xlat2::Why::Absent)
                            } else {
                                Err(xlat2::Why::Stale)
                            }
                        }),
                        None => {
                            XLAT2.lookup::<Xlat>(at, key, victory_vk::addr::epoch::span_unchanged)
                        }
                    };
                    let t_found = st_now();
                    match found {
                        // A pinned translation is the wide apply's only.
                        Ok(x) if !xlat_wide && x.raw & HAS_TITLE != 0 => {
                            ask_tex = false;
                            missed = Some(xlat2::MISS_BY_WHY);
                        }
                        // Wave 11B: a typed view with its switch off.
                        Ok(x) if x.texel.is_some() && !texel_keep => {
                            ask_tex = false;
                            missed = Some(xlat2::MISS_BY_WHY);
                        }
                        Ok(x) if crate::descriptor::record_still_names(words) => {
                            ask_tex = false;
                            let t_named = st_now();
                            if xlat2_check_due() {
                                checking = Some(x);
                            } else if xlat_apply(b, index as u32, &meta.kind, before_raw, &x) {
                                if cyc_on {
                                    let case = if matches!(before_raw & 0x07, 1 | 2) {
                                        2
                                    } else if (before_raw | x.raw) & HAS_TITLE != 0 {
                                        1
                                    } else {
                                        0
                                    };
                                    st_add(S_X2B_PRE, t_ask.wrapping_sub(m.t0));
                                    st_add(S_X2B_LOOKUP, t_found.wrapping_sub(t_ask));
                                    st_add(S_X2B_NAMES, t_named.wrapping_sub(t_found));
                                    let t_applied = st(S_X2B_APPLY + case, t_named);
                                    meta.seen.store(fp, Relaxed);
                                    m.x2[xlat2::HITS] += 1;
                                    st(S_X2B_TAIL, t_applied);
                                    m.hit(P_XLAT2);
                                    continue 'records;
                                }
                                meta.seen.store(fp, Relaxed);
                                m.x2[xlat2::HITS] += 1;
                                m.hit(P_XLAT2);
                                continue 'records;
                            }
                        }
                        Ok(_) => {
                            ask_tex = false;
                            missed = Some(xlat2::MISS_GONE);
                        }
                        Err(why) => {
                            ask_tex &= why == xlat2::Why::Absent;
                            missed = Some(why.counter());
                            // H18b-A: where an absent key was missed.
                            if why == xlat2::Why::Absent {
                                miss_split = Some(match at {
                                    xlat2::At::Dense(_) => xlat2::DENSE_MISS,
                                    xlat2::At::Hashed if XLAT2.hashed_has_empty(key) => {
                                        xlat2::HASHED_EMPTY
                                    }
                                    xlat2::At::Hashed => xlat2::HASHED_CONFLICT,
                                });
                            }
                        }
                    }
                } else {
                    if !ask_tex {
                        continue;
                    }
                    // Asked first: the buffer cache only if this has
                    // nothing kept for the key.
                    let mut absent = false;
                    match XLAT2_TEX.lookup::<TexXlat>(at, key, |_, _, _| true) {
                        Ok(x) if crate::descriptor::record_still_names(words) => {
                            if xlat2_check_due() {
                                checking_tex = Some(x);
                            } else {
                                if cyc_on {
                                    st(S_X2T_ASK, m.t0);
                                }
                                match tex_xlat_apply(b, index as u32, words, &x) {
                                    Ok(()) => {
                                        if before_raw & HAS_STRIDE != 0 {
                                            b.strides.clear(index as u32);
                                        }
                                        meta.seen.store(fp, Relaxed);
                                        m.x2[xlat2::TEX_HITS] += 1;
                                        m.hit(P_XLAT2);
                                        continue 'records;
                                    }
                                    Err(TexMiss::Gone) => m.x2[xlat2::TEX_GONE] += 1,
                                    Err(TexMiss::Stale) => m.x2[xlat2::TEX_STALE] += 1,
                                    Err(TexMiss::Refused) => m.x2[xlat2::TEX_REFUSED] += 1,
                                }
                            }
                        }
                        Ok(_) => m.x2[xlat2::TEX_GONE] += 1,
                        Err(xlat2::Why::Busy) => m.x2[xlat2::TEX_BUSY] += 1,
                        Err(_) => absent = true,
                    }
                    if tex_first && !absent {
                        ask_buf = false;
                    }
                }
            }
            if let Some(c) = missed {
                m.x2[xlat2::MISSES] += 1;
                m.x2[c] += 1;
                if let Some(s) = miss_split {
                    m.x2[s] += 1;
                }
            }
            if cyc_on {
                st(S_X2_MISS_ASK, t_x2);
            }
        } else if let (Some(key), Some(s), false) = (xkey, snap.as_deref(), xlat2) {
            let owner = std::sync::Arc::as_ptr(s) as usize;
            let before_raw = meta.kind.load(std::sync::atomic::Ordering::Acquire);
            if xlat_ok_before(before_raw, xlat_wide)
                && let Ok(Some(x)) = XLAT.try_with(|c| c.borrow().get(owner, key))
                && (xlat_wide || x.raw & HAS_TITLE == 0)
                && (texel_keep || x.texel.is_none())
                && crate::descriptor::record_still_names(words)
                && xlat_apply(b, index as u32, &meta.kind, before_raw, &x)
            {
                meta.seen.store(fp, Relaxed);
                xlat_hits += 1;
                m.hit(P_XLAT);
                continue;
            }
        }
        // Wave H4a-v2: inline placed storage buffer fast path AFTER XLAT2 miss
        // (avoids stealing XLAT2 hits on repeated buffers, while skipping the
        // 112-byte Shape copy, `View` decoding, and `write_view_out` on cold
        // misses, and populates XLAT2 for subsequent reuse).
        if !samplers
            && !timed
            && checking.is_none()
            && checking_tex.is_none()
            && words[0] == crate::descriptor::VIEW_TAG
            && (words[2] >> 30) == 2
        {
            let before_raw = meta.kind.load(std::sync::atomic::Ordering::Acquire);
            let before_no_stride = before_raw & !HAS_STRIDE;
            if (before_no_stride == code(NullKind::Storage)
                || before_no_stride == code(NullKind::Uniform)
                || before_no_stride == 0)
                && let Some((address, len, stride, writable)) =
                    crate::descriptor::placed_storage_inline(words)
            {
                let ver = snap.as_deref().map(|s| s.seq());
                if let Some((card_addr, class)) = if w35_on {
                    w35::resolve(
                        b,
                        snap.as_deref_mut(),
                        address,
                        len,
                        &mut w35c[w35::NEG_HITS],
                    )
                } else {
                    resolve_with(b, snap.as_deref_mut(), address, len)
                } && class != victory_mem::Class::Section
                    && card_addr % 16 == 0
                    && b.heap.write_storage_inline(index as u32, card_addr, len)
                {
                    count(WRITTEN, 1);
                    b.strides.set(index as u32, stride, address);
                    let want = code(NullKind::Storage) | HAS_STRIDE;
                    if before_raw != want {
                        meta.kind.store(want, std::sync::atomic::Ordering::Release);
                    }
                    if xlat2
                        && let (Some(key), Some(at), Some(ver), Some(s)) =
                            (xkey, x2at, ver, snap.as_deref())
                        && s.seq() == ver
                        && victory_vk::addr::epoch::Epochs::trackable(address, len)
                        && crate::descriptor::record_still_names(words)
                    {
                        let x = Xlat {
                            desc: BufferDesc::Storage {
                                address: card_addr,
                                len,
                                writable,
                            },
                            raw: want,
                            stride,
                            address,
                            title: address,
                            texel: None,
                        };
                        if let Some(kept) = XLAT2.put_at(at, key, ver, &x) {
                            m.x2[xlat2::FILLS] += 1;
                            if kept == xlat2::Kept::Evicted {
                                m.x2[xlat2::EVICT] += 1;
                            }
                        }
                    }
                    if ring_placed {
                        m.x2[xlat2::RING_FAST] += 1;
                    }
                    meta.seen.store(fp, Relaxed);
                    m.hit(P_INLINE_CBV);
                    continue;
                }
            }
        }
        let t_slow = if cyc_on { st(S_SLOW_PRE, m.t0) } else { 0 };
        let t_look = timed.then(std::time::Instant::now);
        let view = if words[0] != crate::descriptor::VIEW_TAG {
            if words != [0; 3] {
                count(NOT_OURS, 1);
            }
            None
        } else if (words[2] >> 30) == 1 {
            // Wave 32: direct CBV fast-path (skips `view_of_words` / TLS `QUICK`).
            crate::descriptor::constant_in(words)
        } else {
            let v = crate::descriptor::view_of_words(words);
            if v.is_none() {
                count_no_view(words);
            }
            v
        };
        // Wave 35: a lasting null of a view table entry, kept below.
        let w35_null = if w35_nulls && matches!(x2at, Some(xlat2::At::Dense(_))) {
            view.as_ref().and_then(w35::lasting_null)
        } else {
            None
        };
        let w35_no_view = view.is_none();
        let look_ns = t_look.map_or(0, |t0| t0.elapsed().as_nanos() as u64);
        let t_viewed = if cyc_on { st(S_SLOW_VIEW, t_slow) } else { 0 };
        let mut t_written = 0u64;
        let mut bucket = 3;
        if samplers {
            write_sampler(b, index as u32, view);
        } else if timed {
            let t_w = std::time::Instant::now();
            bucket = write_view(b, index as u32, view, snap.as_deref_mut());
            record_view_split(look_ns, bucket, t_w.elapsed().as_nanos() as u64);
        } else if let Some(key) = xkey {
            let mut out = None;
            let mut tex_out = None;
            // The table the translation is made in (a resolve that binds a
            // missing arena keeps its number; one that changed it: not kept).
            let ver = snap.as_deref().map(|s| s.seq());
            bucket = write_view_out(
                b,
                index as u32,
                view,
                snap.as_deref_mut(),
                Some(&mut out),
                tex_at.then_some(&mut tex_out),
            );
            if cyc_on {
                t_written = st(S_SLOW_W + bucket.min(3), t_viewed);
            }
            if let Some(kept) = checking {
                xlat2_check(words, &kept, out.as_ref(), &mut m);
            }
            if let Some(kept) = checking_tex {
                xlat2_tex_check(
                    words,
                    &kept,
                    tex_out.as_ref(),
                    meta.kind.load(Relaxed),
                    meta.tex.load(Relaxed),
                    &mut m,
                );
            }
            // Kept for the address table the descriptor was resolved in (a
            // resolve may have taken a newer one), while the record still
            // names its view.
            if xlat2 && let Some(at) = x2at {
                if let (Some(x), Some(ver), Some(s)) = (out, ver, snap.as_deref())
                    && s.seq() == ver
                    && victory_vk::addr::epoch::Epochs::trackable(x.title, x.card().1)
                    && crate::descriptor::record_still_names(words)
                    && let Some(kept) = XLAT2.put_at(at, key, ver, &x)
                {
                    m.x2[xlat2::FILLS] += 1;
                    if kept == xlat2::Kept::Evicted {
                        m.x2[xlat2::EVICT] += 1;
                    }
                } else if let (Some(x), true) = (tex_out, tex_at)
                    && crate::descriptor::record_still_names(words)
                    && XLAT2_TEX.put(at, key, 0, &x)
                {
                    m.x2[xlat2::TEX_FILLS] += 1;
                } else if out.is_none() {
                    m.x2[xlat2::UNKEPT_NONE] += 1;
                    if bucket == 2 {
                        m.x2[xlat2::TEX_UNKEPT] += 1;
                    } else {
                        m.why[why_unkept(bucket, meta.kind.load(Relaxed))] += 1;
                    }
                } else {
                    m.x2[xlat2::UNKEPT_OTHER] += 1;
                }
            } else if !ring_placed
                && let (Some(x), Some(s)) = (out, snap.as_deref())
                && crate::descriptor::record_still_names(words)
            {
                let owner = std::sync::Arc::as_ptr(s) as usize;
                let _ = XLAT.try_with(|c| {
                    let mut c = c.borrow_mut();
                    c.own(owner, || s.clone());
                    c.put(owner, key, x);
                });
                xlat_fills += 1;
            }
            // Wave 35: the full path's nulls of view records; a lasting one
            // is kept in its entry's XLAT-2 line while the record still
            // names its view.
            if w35_on && bucket == 3 {
                if let (Some(kind), Some(at)) = (w35_null, x2at)
                    && crate::descriptor::record_still_names(words)
                    && XLAT2.put(at, key, w35::NULL_VER, &w35::NullXlat { kind })
                {
                    w35c[w35::NULL_FILLS] += 1;
                } else if w35_no_view {
                    w35c[w35::NULL_NOVIEW] += 1;
                } else if w35_null.is_none() {
                    w35c[w35::NULL_OTHER] += 1;
                }
            }
        } else {
            bucket = write_view(b, index as u32, view, snap.as_deref_mut());
            if cyc_on {
                t_written = st(S_SLOW_W + bucket.min(3), t_viewed);
            }
        }
        if cyc_on && t_written != 0 {
            st(S_SLOW_KEEP, t_written);
        }
        // M6: the full path's outcome.
        m.hit(if samplers {
            P_SAMPLER
        } else if words[0] != crate::descriptor::VIEW_TAG {
            if words != [0; 3] { P_NOT_OURS } else { P_NULL }
        } else {
            match bucket {
                0..=2 => P_SLOW_CBV + bucket,
                _ => P_NULL,
            }
        });
        meta.seen.store(fp, Relaxed);
    }
    let settle_t0 = if cyc_on { tsc() } else { 0 };
    if let Some(p) = card {
        p.close(b, t, snap);
    }
    // The page's batched stores reach the mapping here (they did at the
    // function's end before; nothing after this reads the heap).
    drop(_wc);
    if cyc_on {
        let now = tsc();
        let v = m.variant;
        m.page[v][0] = 1;
        m.page[v][1] = now.wrapping_sub(page_t0);
        m.page[v][3] = now.wrapping_sub(settle_t0);
    }
    if xlat_hits | xlat_fills != 0 {
        XLAT_COUNTS[0].fetch_add(xlat_hits, Relaxed);
        XLAT_COUNTS[1].fetch_add(xlat_fills, Relaxed);
    }
    flush_meters(&m);
    w35::add(&w35c);
    if chg_n != 0 {
        count(RAW_SLOTS, chg_n);
    }
    if extra_n != 0 {
        count(EXTRA_HEAP_WRITES, extra_n);
    }
    if refused_n != 0 {
        count(REFUSED, refused_n);
    }
    let cyc = tsc().wrapping_sub(w31_t0);
    let slots = unch_n + chg_n;
    match w31_scan {
        Some(s) => w31::add(&[
            (w31::PAGES_ON, 1),
            (w31::CYC_ON, cyc),
            (w31::SLOTS_ON, slots),
            (w31::UNCH, s.unch),
            (w31::EMPTY, s.empty),
            (w31::LAZY, s.lazy),
            (w31::LISTED, s.n as u64),
            (w31::USES, s.uses),
            (w31::USE_REPEATS, s.use_repeats),
        ]),
        None if w31_want => w31::add(&[
            (w31::PAGES_ON, 1),
            (w31::CYC_ON, cyc),
            (w31::SLOTS_ON, slots),
            (w31::FALLBACK, 1),
        ]),
        None => w31::add(&[
            (w31::PAGES_OFF, 1),
            (w31::CYC_OFF, cyc),
            (w31::SLOTS_OFF, slots),
        ]),
    }
    (unch_n, chg_n)
}

/// The sync (H08) read `record` at title slot `index` of the claimed heap:
/// mirrored unless it is the record last seen there. True if it was.
pub(crate) fn sync_record_with_snap(
    heap: &Heap,
    index: u32,
    record: &[u8],
    snap: Option<&mut std::sync::Arc<victory_vk::addr::AddrTable>>,
) -> bool {
    let Some(words) = words_of(record) else {
        return false;
    };
    // True Architecture A: a record over a slot the card owns is the card's
    // (or the slot comes back to the CPU, its fingerprint forgotten).
    if !heap.samplers()
        && let Some(b) = active()
        && arch_a::gpu_owned(b, index)
        && arch_a::single(b, heap, index, words)
    {
        return true;
    }
    let Some(meta) = table(heap.samplers()).slots.get(index as usize) else {
        count(REFUSED, 1);
        return false;
    };
    if meta.seen.load(Relaxed) == fingerprint(words) {
        // WP-M17: a record the title wrote again names its texture again (the
        // use stamp is "last named"; the title's per-frame tables re-stamp
        // what they re-write). Only with residency on: it takes the map's lock.
        if !heap.samplers() && crate::vk_tex::residency_on() {
            let id = meta.tex.load(Relaxed);
            if id != 0 {
                crate::vk_tex::note_use(victory_mem::TextureId(id), crate::frame::current() as u32);
            }
        }
        return false;
    }
    count(RAW_SLOTS, 1);
    mirror_words_with_snap(heap, index, words, snap);
    true
}
