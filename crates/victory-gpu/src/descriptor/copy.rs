//! The device's descriptor copies.

use super::*;

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let step = u64::from(increment(kind).unwrap_or(0));
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        #[cfg(windows)]
        let ends = crate::vkdesc::CopyEnds::find(kind, dst, src);
        // Over slots that hold these records already: nothing to do.
        #[cfg(windows)]
        if crate::vkdesc::copy_same::same(&ends, kind, dst, src, count) {
            return;
        }
        #[cfg(windows)]
        let _up = lock_ceiling();
        // Arch A Step 2 (`crate::create_pin`): a view copy into a heap that
        // is not shader-visible moves the source handles' Class B ranges to
        // the destination handles, before the bytes land. Copies into a
        // shader-visible heap take none (the source handle holds its pin).
        // One relaxed load when off. (A shader-visible heap of no descriptors
        // still has the bytes of one: `snap_find` knows it by those.)
        #[cfg(windows)]
        if kind == 0 && crate::create_pin::on() && ends.to.is_none() && snap_find(dst).is_none() {
            crate::create_pin::copied(dst, src, count, step);
        }
        // vk-eliminate-11mb-cpu-watch: into a CPU-watched heap, our copy goes
        // past the watch (no fault, no walk of the page); what the walk would
        // have done for these slots is done below.
        #[cfg(windows)]
        let copied = crate::vkdesc::own_copy(dst, src, len as usize);
        #[cfg(not(windows))]
        let copied: Option<bool> = None;
        if copied.is_none() {
            // Single REGION lookup + page_range for pre- and post-mark.
            #[cfg(windows)]
            crate::desc_ring_hook::api_write(dst, len, || {
                // SAFETY: both ranges are descriptor slots the title owns.
                unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
            });
            #[cfg(not(windows))]
            // SAFETY: both ranges are descriptor slots the title owns.
            unsafe {
                std::ptr::copy(src as *const u8, dst as *mut u8, len as usize)
            };
        } else {
            // The descriptor-table hooks' page marks (`crate::desc_ring_hook`),
            // after the bytes.
            #[cfg(windows)]
            crate::desc_ring_hook::api_wrote(dst, len);
        }
        #[cfg(windows)]
        let own = copied == Some(true);
        // P3, vk-lead 12-02 (H07): under vk, copies inside the view heap are
        // slot copies of victory-vk's heap; the rest are decoded slot by slot
        // by `mirror`'s vk branch (samplers have no slot copy).
        #[cfg(windows)]
        let handled = crate::vkdesc::copy_views(&ends, kind, dst, count);
        // A slot copy carries the source's last-seen record: checked against
        // the bytes copied (the walk's check), as no fault sends it there.
        #[cfg(windows)]
        if own && handled {
            crate::vkdesc::own_copied(&ends, dst, count, step);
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
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| {
        (0..n as usize).map(move |i| {
            // SAFETY: the title passes `n` starts and sizes (or null sizes),
            // and leaves them alone during the call.
            unsafe {
                (
                    *starts.add(i),
                    if sizes.is_null() { 1 } else { *sizes.add(i) },
                )
            }
        })
    };
    let from = ranges(src_ranges, src_starts, src_sizes);
    let to = ranges(dst_ranges, dst_starts, dst_sizes);
    pair_ranges(from, to, u64::from(step), |n, to, from| {
        copy_simple(std::ptr::null(), n, to, from, kind);
    });
}

/// Pairs the descriptors of `from`'s ranges with those of `to`'s, in order,
/// as the runs both sides hold in one piece: `run(count, to, from)` for each.
/// Ends with the shorter side.
fn pair_ranges(
    from: impl Iterator<Item = (u64, u32)>,
    mut to: impl Iterator<Item = (u64, u32)>,
    step: u64,
    mut run: impl FnMut(u32, u64, u64),
) {
    let (mut dst, mut room) = (0, 0);
    for (mut src, mut left) in from {
        while left > 0 {
            while room == 0 {
                let Some(next) = to.next() else { return };
                (dst, room) = next;
            }
            let n = left.min(room);
            run(n, dst, src);
            let bytes = u64::from(n) * step;
            (dst, src, room, left) = (dst + bytes, src + bytes, room - n, left - n);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The runs of two range lists, one descriptor at a time.
    fn singles(ranges: &[(u64, u32)], step: u64) -> Vec<u64> {
        ranges
            .iter()
            .flat_map(|&(at, n)| (0..u64::from(n)).map(move |i| at + i * step))
            .collect()
    }

    /// Whatever the two sides' ranges are, descriptor `i` of the sources goes
    /// to place `i` of the destinations, in order, up to the shorter side,
    /// and no run crosses a range of either.
    #[test]
    fn ranges_pair_descriptor_by_descriptor() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rand = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for step in [16u64, 32, 128] {
            for _ in 0..500 {
                // Each range in a place of its own, some of them empty.
                let mut side = |base: u64| -> Vec<(u64, u32)> {
                    (0..rand(6))
                        .map(|i| (base + i * 0x10000, rand(5) as u32))
                        .collect()
                };
                let (from, to) = (side(0x100_0000), side(0x900_0000));
                let mut got = Vec::new();
                pair_ranges(
                    from.iter().copied(),
                    to.iter().copied(),
                    step,
                    |n, dst, src| {
                        assert!(n > 0);
                        for (side, at) in [(&from, src), (&to, dst)] {
                            assert!(side.iter().any(|&(s, c)| {
                                at >= s && at + u64::from(n) * step <= s + u64::from(c) * step
                            }));
                        }
                        got.extend((0..u64::from(n)).map(|i| (dst + i * step, src + i * step)));
                    },
                );
                let want: Vec<(u64, u64)> = singles(&to, step)
                    .into_iter()
                    .zip(singles(&from, step))
                    .collect();
                assert_eq!(got, want, "{from:x?} -> {to:x?}");
            }
        }
    }

    /// `CopyDescriptors` moves the records between heaps that are not
    /// shader-visible as its ranges say; null sizes are ranges of one.
    #[test]
    fn copies_gather_and_scatter_records() {
        let src: Vec<[u64; 4]> = (0..16u64).map(|i| [i + 1; 4]).collect();
        let mut dst = vec![[0u64; 4]; 16];
        let (s, d) = (src.as_ptr() as u64, dst.as_mut_ptr() as u64);
        let (starts, sizes) = ([s, s + 5 * 32, s + 9 * 32], [2u32, 0, 3]);
        let to = [d + 32, d + 4 * 32, d + 7 * 32, d + 9 * 32, d + 11 * 32];
        // Each destination range is one descriptor.
        copy(
            std::ptr::null(),
            5,
            to.as_ptr(),
            std::ptr::null(),
            3,
            starts.as_ptr(),
            sizes.as_ptr(),
            0,
        );
        let mut want = vec![[0u64; 4]; 16];
        for (at, from) in [(1, 0), (4, 1), (7, 9), (9, 10), (11, 11)] {
            want[at] = src[from];
        }
        assert_eq!(dst, want);
        // An unknown heap type or a missing list: nothing.
        for (kind, starts) in [(9, starts.as_ptr()), (0, std::ptr::null())] {
            copy(
                std::ptr::null(),
                1,
                to.as_ptr(),
                std::ptr::null(),
                1,
                starts,
                std::ptr::null(),
                kind,
            );
        }
        assert_eq!(dst, want);
    }
}
