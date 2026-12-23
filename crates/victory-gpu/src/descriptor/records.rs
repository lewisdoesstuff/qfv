//! Records written at a descriptor slot, forgotten with their resource, and
//! read back as views.

use super::*;

/// Stores a record's words at descriptor slot `handle`. vk-eliminate-11mb-
/// cpu-watch: into a CPU-watched heap past the watch (`record` mirrors the
/// slot from these bytes itself, so the watch need not hear of them).
///
/// # Safety
/// `handle` is a descriptor slot of at least `4 * N` bytes.
pub(super) unsafe fn store_record<const N: usize>(handle: u64, words: [u32; N]) {
    #[cfg(windows)]
    {
        let mut bytes = [0u8; 32];
        if N <= 8 {
            for (k, w) in words.iter().enumerate() {
                bytes[k * 4..k * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            if crate::vkdesc::own_write(handle, &bytes[..N * 4]) {
                crate::desc_ring_hook::api_wrote(handle, (N * 4) as u64);
                return;
            }
        }
    }
    #[cfg(windows)]
    crate::desc_ring_hook::api_will_write(handle, (N * 4) as u64);
    // SAFETY: the caller's.
    unsafe { (handle as *mut [u32; N]).write_unaligned(words) };
    // The descriptor-table hooks' page marks (`crate::desc_ring_hook`),
    // after the bytes.
    #[cfg(windows)]
    crate::desc_ring_hook::api_wrote(handle, (N * 4) as u64);
}

pub(super) fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let sampler = matches!(view, View::Sampler(_) | View::ConsoleSampler(_));
    // `VICTORY_RECORD_BUFFERS=1`: a buffer view's bytes and stride, inline.
    let inline = (victory_shader::emit::record_buffers_on() && !sampler)
        .then(|| {
            buffer_view::buffer_range(&view)
                .map(|r| (r, buffer_view::buffer_stride(&view).unwrap_or(0)))
        })
        .flatten();
    // T3.1 (`VICTORY_VK_BINDLESS_VIEWS=1`): the view, kept for its view
    // table entry (nothing kept with the switch off).
    let for_table = (!sampler && bindless::on()).then(|| view.clone());
    let [i, generation] = words_for(view);
    // A table entry's view is translated into the view table now, outside
    // the view lock and before the title can submit anything naming it.
    if let Some(v) = for_table
        && generation >> KIND_SHIFT == 0
    {
        bindless::recorded(i, generation, &v);
    }
    // `VICTORY_RECORD_INDEX=1`: a view's record is written whole, dwords
    // 3-7 zero, so a record made over another never carries the old one's
    // host index, and the heap sync stamps dword 3 only into bytes that are
    // all a record of ours (the title reuses heap memory for its own data,
    // a stale tag left in front of it, run 677). Sampler records are 16 bytes: as before.
    // `VICTORY_RECORD_TEXTURES` (with or without 2a): the same whole
    // record, with the entry in dword 3.
    let whole = (victory_shader::emit::record_buffers_on()
        || victory_shader::emit::record_index_on())
        && !sampler;
    if victory_shader::emit::record_buffers_on() && !sampler {
        // `VICTORY_RECORD_BUFFERS=1` (stage 2a): a buffer view's record
        // holds the view inline in its upper half (`RECORD_BUFFER_TAG`'s
        // layout: dwords 4-5 the title address of its first byte and its
        // structure stride, 6 its bytes, 7 the check of dwords 0-2), which
        // translated shaders read on the card; any other view's dwords 3-7
        // are zero. Written whole here, inside the title's own call, and
        // never later.
        let mut words = [VIEW_TAG, i, generation, 0, 0, 0, 0, 0];
        if let Some(((address, len), stride)) = inline {
            words[4] = address as u32;
            words[5] = (address >> 32) as u32 & 0xFF | stride << 8;
            words[6] = len.min(u64::from(u32::MAX)) as u32;
            words[7] = victory_shader::emit::record_buffer_check(VIEW_TAG, i, generation);
        }
        // SAFETY: as below; a view descriptor is 32 bytes.
        unsafe { store_record(handle, words) };
    } else if whole {
        // SAFETY: as below; a view descriptor is 32 bytes.
        unsafe { store_record(handle, [VIEW_TAG, i, generation, 0, 0, 0, 0, 0]) };
    } else {
        // SAFETY: the handle is a descriptor slot, at least 16 bytes.
        unsafe { store_record(handle, [VIEW_TAG, i, generation]) };
    }
    #[cfg(windows)]
    mirror(handle);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    forget_unless(resource, |_| false);
}

/// [`forget`], but nothing (`false`) while an entry of its views is `used`.
pub(super) fn forget_unless(resource: usize, used: impl Fn(u32) -> bool) -> bool {
    let mut views = views_write();
    let Some(entries) = views.by_resource.get(&resource) else {
        return true;
    };
    if entries.iter().any(|&i| used(i)) {
        return false;
    }
    for i in views.by_resource.remove(&resource).unwrap_or_default() {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !owners(&view).contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        views.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        set_live(i, 0);
        // T3.1: the view table's entry names nothing from now (lock-free:
        // this runs under the view lock).
        bindless::forgot(i, generation);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
    }
    true
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
pub(super) fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 if views_quick() => entry_quick(i, generation),
        0 => {
            count_view_at(At::Locked);
            view_at_locked(i, generation)
        }
        CONSTANT => {
            count_view_at(At::Constant);
            Some(constant_of(i, generation))
        }
        PLACED | PLACED_TEX if views_quick() => placed_quick(i, generation),
        PLACED | PLACED_TEX => {
            count_view_at(At::Locked);
            views_read().placed_of(i, generation)
        }
        _ => {
            count_view_at(At::Other);
            None
        }
    }
}

/// What a [`view_at`] call found its view by (counted for its frame line).
#[derive(Clone, Copy)]
pub(super) enum At {
    /// An entry from this thread's [`QUICK`].
    EntryKept,
    /// An entry looked up under the lock (and kept, with [`views_quick`]).
    Locked,
    /// A constant buffer view, from its record words.
    Constant,
    /// A placed view's shape from the shared table.
    ShapeKept,
    /// A placed view of a shape not in it, looked up under the lock.
    ShapeLocked,
    /// No view: another kind, or an entry gone.
    Other,
}

/// [`view_at`] calls by [`At`], summed from each thread's counts every
/// 1024 calls (so the counting writes no line other threads share).
static VIEW_AT: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

std::thread_local! {
    static VIEW_AT_HERE: std::cell::Cell<([u32; 6], u32)> = const { std::cell::Cell::new(([0; 6], 0)) };
}

#[cfg(feature = "diagnostics")]
pub(super) fn count_view_at(at: At) {
    let _ = VIEW_AT_HERE.try_with(|c| {
        let (mut counts, mut n) = c.get();
        counts[at as usize] += 1;
        n += 1;
        if n >= 1024 {
            for (sum, k) in VIEW_AT.iter().zip(&mut counts) {
                sum.fetch_add(
                    u64::from(std::mem::take(k)),
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
            n = 0;
        }
        c.set((counts, n));
    });
}

#[cfg(not(feature = "diagnostics"))]
#[inline(always)]
pub(super) fn count_view_at(_at: At) {}

/// The frame line of [`view_at`]: calls by how they found the view.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn view_at_line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let c = VIEW_AT
        .each_ref()
        .map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "view lookups per frame (VICTORY_VIEW_TAGS={}): {:.0} entries kept by the thread, {:.0} under the lock, {:.0} constant buffer views, \
         {:.0} placed with the shape kept, {:.0} placed with the shape under the lock, {:.0} no view",
        u8::from(view_tags()),
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5]
    );
}

/// Entry `i`'s generation while it holds a view, from [`LIVE`] without
/// the lock (0: free or not kept). The view table's publish check, which
/// may run under a lock `forget` takes, so it must take none.
#[cfg(windows)]
pub(crate) fn entry_live(i: u32) -> u32 {
    live(i).unwrap_or(0)
}

/// Entry `i`'s view if `generation` is still its own (the view table's
/// rewrites; takes the view lock to read).
#[cfg(windows)]
pub(crate) fn entry_view(i: u32, generation: u32) -> Option<View> {
    view_at_locked(i, generation)
}

/// Every entry below `cap` that holds a view now, with its generation (the
/// view table's first sweep).
#[cfg(windows)]
pub(crate) fn live_entries(cap: u32) -> Vec<(u32, u32)> {
    let views = views_read();
    views
        .index
        .values()
        .filter(|&&i| i < cap)
        .filter_map(|&i| views.list.get(i as usize).map(|&(_, g)| (i, g)))
        .collect()
}

/// The view of entry `i` if `generation` is still its own, under the lock.
pub(super) fn view_at_locked(i: u32, generation: u32) -> Option<View> {
    let views = views_read();
    let (view, current) = views.list.get(i as usize)?;
    (*current == generation).then(|| view.clone())
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}
