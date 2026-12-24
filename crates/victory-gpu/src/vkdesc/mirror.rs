//! A record the title wrote reaches the heap: from a call or a copy
//! ([`mirror()`]), or from a page the sync read ([`mirror_words`]).

use super::*;

/// What names the record `words` for the sync: `key ^ tag * K`, 0 only for
/// the empty record. Two records of ours with equal words are the same view
/// (the key is `generation << 32 | i`, `descriptor::record_key`).
pub(crate) fn fingerprint(words: [u32; 3]) -> u64 {
    let f = (u64::from(words[2]) << 32 | u64::from(words[1]))
        ^ u64::from(words[0]).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    if f == 0 && words != [0; 3] { 1 } else { f }
}

/// The first three words of a record's bytes.
pub(super) fn words_of(record: &[u8]) -> Option<[u32; 3]> {
    let w = |i: usize| {
        Some(u32::from_le_bytes(
            record.get(i * 4..i * 4 + 4)?.try_into().ok()?,
        ))
    };
    Some([w(0)?, w(1)?, w(2)?])
}

// ---- writing ----------------------------------------------------------

/// Title descriptor `index` of `heap` was written with the record at
/// `handle`: the funnel of the `Create*View` calls and the copies (H02-H07).
pub(crate) fn mirror(heap: &Heap, index: u32, handle: u64) {
    mirror_words(heap, index, crate::descriptor::record_words(handle));
}

/// [`mirror()`] for a record read from a page copy (the sync, H08).
pub(crate) fn mirror_words(heap: &Heap, index: u32, words: [u32; 3]) {
    mirror_words_with_snap(heap, index, words, None);
}

/// Wave 10: per-branch CPU-time & count split of `mirror_words_with_snap` /
/// `write_view` (10 s totals summed across worker threads):
/// `[lookup_ns, cbv_ns, buf_ns, tex_ns, null_ns, cbv_n, buf_n, tex_n, null_n]`.
pub(crate) static VIEW_SPLIT: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

std::thread_local! {
    static VIEW_SPLIT_TL: std::cell::Cell<([u64; 9], u32)> = const { std::cell::Cell::new(([0; 9], 0)) };
}

#[inline]
pub(super) fn record_view_split(lookup_ns: u64, bucket: usize, ns: u64) {
    let _ = VIEW_SPLIT_TL.try_with(|c| {
        let (mut a, mut n) = c.get();
        a[0] += lookup_ns;
        a[1 + bucket] += ns;
        a[5 + bucket] += 1;
        n += 1;
        if n >= 4096 {
            for (dst, src) in VIEW_SPLIT.iter().zip(&mut a) {
                dst.fetch_add(std::mem::take(src), Relaxed);
            }
            n = 0;
        }
        c.set((a, n));
    });
}

#[inline]
pub(super) fn view_split_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_VIEW_SPLIT").as_deref() == Ok("1"))
}

pub(super) fn mirror_words_with_snap(
    heap: &Heap,
    index: u32,
    words: [u32; 3],
    snap: Option<&mut std::sync::Arc<victory_vk::addr::AddrTable>>,
) {
    let Some(b) = active() else { return };
    let samplers = heap.samplers();
    if !claimed(heap as *const Heap as usize, samplers) {
        count(EXTRA_HEAP_WRITES, 1);
        return;
    }
    // True Architecture A: as in `sync_record_with_snap`.
    if !samplers && arch_a::gpu_owned(b, index) && arch_a::single(b, heap, index, words) {
        return;
    }
    let timed = view_split_on();
    let t_look = timed.then(std::time::Instant::now);
    let view = if words[0] != crate::descriptor::VIEW_TAG {
        if words != [0; 3] {
            count(NOT_OURS, 1);
        }
        None
    } else {
        let v = crate::descriptor::view_of_words(words);
        if v.is_none() {
            count_no_view(words);
        }
        v
    };
    let look_ns = t_look.map_or(0, |t| t.elapsed().as_nanos() as u64);
    if samplers {
        write_sampler(b, index, view);
    } else if timed {
        let t_w = std::time::Instant::now();
        let bucket = write_view(b, index, view, snap);
        record_view_split(look_ns, bucket, t_w.elapsed().as_nanos() as u64);
    } else {
        let _ = write_view(b, index, view, snap);
    }
    if let Some(meta) = table(samplers).slots.get(index as usize) {
        meta.seen.store(fingerprint(words), Relaxed);
    }
}

/// Wave 9: snapshot the active backend's `AddrTable` once per `sync_pages`
/// worker thread instead of calling `b.addr()` (2 global RwLocks + 2 Arc
/// refcount bounces) on every buffer descriptor slot.
pub(crate) fn addr_snapshot() -> Option<std::sync::Arc<victory_vk::addr::AddrTable>> {
    active().map(|b| b.addr())
}
