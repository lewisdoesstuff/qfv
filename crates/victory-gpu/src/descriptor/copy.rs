//! The device's descriptor copies.

use super::*;

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let step = u64::from(increment(kind).unwrap_or(0));
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // Over slots that hold these records already: nothing to do.
        #[cfg(windows)]
        if crate::vkdesc::copy_same::same(kind, dst, src, count) {
            return;
        }
        // Arch A Step 2 (`crate::create_pin`): a view copy into a heap that
        // is not shader-visible moves the source handles' Class B ranges to
        // the destination handles, before the bytes land. Copies into a
        // shader-visible heap take none (the source handle holds its pin).
        // One relaxed load when off.
        #[cfg(windows)]
        if kind == 0 && crate::create_pin::on() && snap_find(dst).is_none() {
            crate::create_pin::copied(dst, src, count, step);
        }
        // vk-eliminate-11mb-cpu-watch: into a CPU-watched heap, our copy goes
        // past the watch (no fault, no walk of the page); what the walk would
        // have done for these slots is done below.
        #[cfg(windows)]
        let copied = crate::vkdesc::own_copy(dst, src, len as usize);
        #[cfg(not(windows))]
        let copied: Option<bool> = None;
        #[cfg(windows)]
        crate::desc_ring_hook::api_will_write(dst, len);
        if copied.is_none() {
            // SAFETY: both ranges are descriptor slots the title owns.
            unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
        }
        // The descriptor-table hooks' page marks (`crate::desc_ring_hook`),
        // after the bytes.
        #[cfg(windows)]
        crate::desc_ring_hook::api_wrote(dst, len);
        #[cfg(windows)]
        let own = copied == Some(true);
        // P3, vk-lead 12-02 (H07): under vk, copies inside the view heap are
        // slot copies of victory-vk's heap; the rest are decoded slot by slot
        // by `mirror`'s vk branch (samplers have no slot copy).
        #[cfg(windows)]
        let handled = crate::vkdesc::copy_views(kind, dst, src, count);
        // A slot copy carries the source's last-seen record: checked against
        // the bytes copied (the walk's check), as no fault sends it there.
        #[cfg(windows)]
        if own && handled {
            crate::vkdesc::own_copied(dst, count, step);
        }
        #[cfg(windows)]
        if !handled {
            for i in 0..u64::from(count) {
                mirror(dst + i * step);
            }
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}
