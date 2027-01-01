//! The sync's pages, the title's copies and single writes over card slots.

use super::*;

/// `sync_page_fast`'s true Architecture A: the page's records staged for the
/// card, its CPU slots through the CPU path. `None`: not on (or the page is
/// not the claimed view heap's); the caller runs the CPU path as before.
#[allow(clippy::too_many_arguments)]
pub(in crate::vkdesc) fn page(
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
    let mut cpu = Cpu::new();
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
        Some(g),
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
        release_held_writer();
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
pub(in crate::vkdesc) fn copy(
    b: &'static Backend,
    heap: &Heap,
    to: u32,
    dst: u64,
    count_: u32,
) -> bool {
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
    let mut cpu = Cpu::new();
    let mut tally = Tally::default();
    let Some(serial) = stage(
        b, g, None, xg, x, &snap, to, count_, &rec, None, true, None, &mut cpu, &mut tally,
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
pub(in crate::vkdesc) fn single(
    b: &'static Backend,
    heap: &Heap,
    index: u32,
    words: [u32; 3],
) -> bool {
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
    let mut cpu = Cpu::new();
    let mut tally = Tally::default();
    let Some(serial) = stage(
        b, g, None, xg, x, &snap, index, 1, &rec, None, false, None, &mut cpu, &mut tally,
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
