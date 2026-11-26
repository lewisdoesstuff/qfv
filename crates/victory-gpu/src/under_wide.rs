//! Title bytes under flights' shader writes compared wide
//! (`VICTORY_UNDER_WIDE=1`; off by default; after avatarmanz b6202840,
//! without its `UNDER_WORDS`).
//!
//! `Shadow::merge_under_writes` reads each stale page of a range shaders
//! may be writing from title memory and compares it with the copy's CPU
//! side, a page at a time on the submitting thread, eight bytes a step
//! (`crate::merge_mask::diff_mask`). With the switch, for a copy in the
//! card's memory with two or more such pages, the reads and the compares
//! run on the kept helper threads of `crate::shadow::wide_run` (three on a
//! 12-thread PC) and the submitting thread, 32 bytes a step with AVX2; the
//! pages are then put in and noted in order on the submitting thread, as
//! before. The compare's lock on the copy's reference is held over the
//! whole batch (it was held per page from the read until the bytes were
//! in), so the copy-back thread cannot merge between a page's read and its
//! compare either way.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Whether the switch is on.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_UNDER_WIDE").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "title bytes under flights' shader writes are read and compared on the helper threads, 32 bytes a step \
                 where the CPU has AVX2 (VICTORY_UNDER_WIDE=1)"
            );
        }
        on
    })
}

/// A page read and compared: the title's bytes, the mask of the bytes that
/// differ from the copy's, and how many runs they make; `None` if a page
/// of title memory was not there (the caller leaves it, as before).
pub(crate) type Compared = Option<(Vec<u8>, Vec<u64>, usize)>;

/// One page to read and compare: the page number, the title address, the
/// bytes, and the address of the copy's bytes held for it (read only while
/// the caller holds the reference's lock and waits here).
pub(crate) struct Page {
    pub(crate) page: usize,
    pub(crate) title: usize,
    pub(crate) len: usize,
    pub(crate) held: usize,
}

/// Reads and compares `pages` on the helper threads and this one; returns
/// when all are done. The caller holds the copy's reference lock, and the
/// copy's CPU side is written only by the calling (submitting) thread.
pub(crate) fn compare(pages: Vec<Page>) -> HashMap<usize, Compared> {
    let out: Arc<Mutex<HashMap<usize, Compared>>> =
        Arc::new(Mutex::new(HashMap::with_capacity(pages.len())));
    let jobs: Vec<Box<dyn FnOnce() + Send>> = pages
        .into_iter()
        .map(|p| {
            let out = out.clone();
            Box::new(move || {
                let mut title = vec![0u8; p.len];
                let done = if crate::host::read_into(p.title as *const u8, &mut title) {
                    // SAFETY: the copy's CPU side, `len` bytes at `held`,
                    // which nobody writes while the caller waits (above).
                    let held = unsafe { std::slice::from_raw_parts(p.held as *const u8, p.len) };
                    let (bits, count) = diff_mask(&title, held);
                    Some((title, bits, count))
                } else {
                    None
                };
                out.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(p.page, done);
            }) as Box<dyn FnOnce() + Send>
        })
        .collect();
    // Only our own jobs on this thread: we hold the reference's lock, which
    // the relay's merges on the same threads take (`wide_run_own`).
    crate::shadow::wide_run_own(jobs);
    std::mem::take(&mut *out.lock().unwrap_or_else(|e| e.into_inner()))
}

/// `crate::merge_mask::diff_mask`, 32 bytes a step where the CPU has AVX2.
pub(crate) fn diff_mask(new: &[u8], old: &[u8]) -> (Vec<u64>, usize) {
    #[cfg(target_arch = "x86_64")]
    if crate::bytes::avx2() {
        // SAFETY: the CPU has AVX2.
        return unsafe { diff_mask_avx2(new, old) };
    }
    crate::merge_mask::diff_mask(new, old)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn diff_mask_avx2(new: &[u8], old: &[u8]) -> (Vec<u64>, usize) {
    use std::arch::x86_64::{__m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8};
    assert_eq!(new.len(), old.len());
    let n = new.len();
    let mut bits = vec![0u64; n.div_ceil(64)];
    let whole = n / 32;
    for i in 0..whole {
        // SAFETY: `32 * i + 32 <= n`, the length of both; unaligned loads.
        let equal = unsafe {
            let a = _mm256_loadu_si256(new.as_ptr().add(32 * i).cast::<__m256i>());
            let b = _mm256_loadu_si256(old.as_ptr().add(32 * i).cast::<__m256i>());
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)) as u32
        };
        let differ = u64::from(!equal);
        if differ != 0 {
            let byte = 32 * i;
            bits[byte / 64] |= differ << (byte % 64);
        }
    }
    for i in whole * 32..n {
        if new[i] != old[i] {
            bits[i / 64] |= 1 << (i % 64);
        }
    }
    let runs = crate::merge_mask::run_count(&bits);
    (bits, runs)
}

#[cfg(test)]
mod tests {
    /// The wide mask is the eight-byte one, at every length around the
    /// steps and for bytes that differ here and there or in stretches.
    #[test]
    fn the_wide_mask_is_the_narrow_one() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..4000u32 {
            let n = match case % 4 {
                0 => (next() % 70) as usize,
                1 => 4096 + (next() % 70) as usize,
                2 => 65536,
                _ => (next() % 3000) as usize,
            };
            let old: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            let mut new = old.clone();
            let rarity = [1u64, 2, 9, 70, 5000][(next() % 5) as usize];
            for b in new.iter_mut() {
                if next() % rarity == 0 {
                    *b ^= 1 + (next() % 255) as u8;
                }
            }
            assert_eq!(
                super::diff_mask(&new, &old),
                crate::merge_mask::diff_mask(&new, &old),
                "case {case}, {n} bytes"
            );
        }
    }

    /// Pages read from title memory and compared on the helper threads give
    /// what one thread gives; a page that is not there gives `None`.
    #[test]
    fn pages_compared_on_threads_are_as_on_one() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
            VirtualFree,
        };
        const PAGE: usize = 64 << 10;
        // SAFETY: memory of the test's own: five pages, the last not committed.
        let title = unsafe { VirtualAlloc(std::ptr::null(), 5 * PAGE, MEM_RESERVE, PAGE_NOACCESS) }
            as usize;
        assert_ne!(title, 0);
        // SAFETY: the first four pages of that reservation.
        assert!(
            !unsafe { VirtualAlloc(title as *const _, 4 * PAGE, MEM_COMMIT, PAGE_READWRITE) }
                .is_null()
        );
        // SAFETY: committed above.
        let bytes = unsafe { std::slice::from_raw_parts_mut(title as *mut u8, 4 * PAGE) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i * 7 + 1) as u8;
        }
        let mut held = bytes.to_vec();
        held.extend(std::iter::repeat_n(0u8, PAGE));
        for (i, at) in [5usize, 70_000, 140_000, 140_001, 200_000]
            .into_iter()
            .enumerate()
        {
            held[at] ^= 1 + i as u8;
        }
        let pages: Vec<super::Page> = (0..5)
            .map(|p| super::Page {
                page: p,
                title: title + p * PAGE,
                len: PAGE,
                held: held.as_ptr() as usize + p * PAGE,
            })
            .collect();
        let out = super::compare(pages);
        assert_eq!(out.len(), 5);
        for p in 0..4 {
            let (t, bits, count) = out[&p].clone().expect("there");
            assert_eq!(t, bytes[p * PAGE..(p + 1) * PAGE]);
            assert_eq!(
                (bits, count),
                crate::merge_mask::diff_mask(
                    &bytes[p * PAGE..(p + 1) * PAGE],
                    &held[p * PAGE..(p + 1) * PAGE]
                )
            );
        }
        assert!(out[&4].is_none(), "not committed");
        // SAFETY: the test's reservation.
        unsafe { VirtualFree(title as *mut _, 0, MEM_RELEASE) };
    }
}
