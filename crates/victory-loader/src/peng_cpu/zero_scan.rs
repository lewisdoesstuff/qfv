//! uProf-guided AVX2 4× `ymm` (128 B/iter) zero-skip scan replacement for
//! GTA 6 `0x04da9ec0..0x04da9f41` (`129 B`, `1,151` ops in IBS #3265,
//! `728` ops = 63% on 5RT `L`).
//!
//! Retail calls `0x04e8aa10(ctx)` and then linearly scans `[ctx + 0xdb40 ..
//! ctx + 0x12180)` (`2,248` qwords = `17,984 B`) one `u64` at a time, calling
//! `0x04da9f50(ctx, val)` and zeroing `[ctx + off]` on any non-zero entry.
//! Because 99.9%+ of entries are zero, scanning 128 B per iteration with
//! `4× vmovdqu + vpor + vptest` skips zero regions in 140 iterations instead
//! of 2,248. On any non-zero chunk we re-read and process its qwords in exact
//! ascending order so even mutating callbacks behave identically.

use std::arch::x86_64::*;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) const FN_START: usize = 0x04DA_9EC0;
pub(crate) const PRE_CALL_RVA: usize = 0x04E8_AA10;
pub(crate) const HIT_CALL_RVA: usize = 0x04DA_9F50;

pub(crate) const SCAN_START: usize = 0xDB40;
pub(crate) const SCAN_END: usize = 0x12180;
pub(crate) const SCAN_BYTES: usize = SCAN_END - SCAN_START; // 17,984 B = 140 * 128 + 64

/// Local-site check bytes at `0x04da9ec0` (`push rsi; push rdi; sub rsp, 0x28;
/// mov rsi, rcx; call 0x4e8aa10`).
pub(crate) const FN_ENTRY: [u8; 14] = [
    0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCE, 0xE8, 0x42, 0x0B, 0x0E, 0x00,
];
/// Check bytes confirming the two contiguous scan bounds (`0xe800`, `0x12180`).
pub(crate) const SCAN_MID_RVA: usize = 0x04DA_9F0A;
pub(crate) const SCAN_MID_BYTES: [u8; 5] = [0xBF, 0x00, 0xE8, 0x00, 0x00];
pub(crate) const SCAN_END_RVA: usize = 0x04DA_9F1D;
pub(crate) const SCAN_END_BYTES: [u8; 7] = [0x48, 0x81, 0xFF, 0x80, 0x21, 0x01, 0x00];

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

#[inline]
unsafe fn scan_chunk_scalar(
    ctx: *mut u8,
    off: usize,
    qwords: usize,
    on_hit: unsafe extern "system" fn(*mut u8, u64),
) {
    for q in 0..qwords {
        // SAFETY: caller ensures `ctx + off + q * 8` is mapped and writable.
        let slot = unsafe { ctx.add(off + q * 8).cast::<u64>() };
        let val = unsafe { slot.read() };
        if val != 0 {
            unsafe {
                on_hit(ctx, val);
                slot.write(0);
            }
        }
    }
}

/// AVX2 4× `ymm` (128 B/iter) zero-skip scan over `[ctx + SCAN_START .. ctx + SCAN_END)`.
///
/// # Safety
/// `ctx` must be valid and writable across `SCAN_START..SCAN_END`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn zero_scan_avx2(ctx: *mut u8, on_hit: unsafe extern "system" fn(*mut u8, u64)) {
    let mut off = SCAN_START;
    let main_end = SCAN_START + (SCAN_BYTES & !127);
    while off < main_end {
        // SAFETY: `off + 128 <= SCAN_END`.
        let nonzero = unsafe {
            let p = ctx.add(off);
            let v0 = _mm256_loadu_si256(p.cast::<__m256i>());
            let v1 = _mm256_loadu_si256(p.add(32).cast::<__m256i>());
            let v2 = _mm256_loadu_si256(p.add(64).cast::<__m256i>());
            let v3 = _mm256_loadu_si256(p.add(96).cast::<__m256i>());
            let o01 = _mm256_or_si256(v0, v1);
            let o23 = _mm256_or_si256(v2, v3);
            let all = _mm256_or_si256(o01, o23);
            _mm256_testz_si256(all, all) == 0
        };
        if nonzero {
            // SAFETY: within `SCAN_START..SCAN_END`.
            unsafe { scan_chunk_scalar(ctx, off, 16, on_hit) };
        }
        off += 128;
    }

    // Exact remainder: 64 bytes (8 qwords).
    if off + 64 <= SCAN_END {
        // SAFETY: `off + 64 <= SCAN_END`.
        let nonzero = unsafe {
            let p = ctx.add(off);
            let v0 = _mm256_loadu_si256(p.cast::<__m256i>());
            let v1 = _mm256_loadu_si256(p.add(32).cast::<__m256i>());
            let all = _mm256_or_si256(v0, v1);
            _mm256_testz_si256(all, all) == 0
        };
        if nonzero {
            // SAFETY: within `SCAN_START..SCAN_END`.
            unsafe { scan_chunk_scalar(ctx, off, 8, on_hit) };
        }
        off += 64;
    }

    if off < SCAN_END {
        // SAFETY: within `SCAN_START..SCAN_END`.
        unsafe { scan_chunk_scalar(ctx, off, (SCAN_END - off) / 8, on_hit) };
    }
}

/// Win64 ABI entry point installed at `0x04da9ec0`.
#[cfg(all(windows, target_arch = "x86_64"))]
unsafe extern "system" fn zero_scan_hook(ctx: *mut u8) {
    let base = IMAGE_BASE.load(Ordering::Relaxed);
    // SAFETY: verified retail image base stored before entry patch is active.
    let pre: unsafe extern "system" fn(*mut u8) =
        unsafe { std::mem::transmute(base + PRE_CALL_RVA) };
    let on_hit: unsafe extern "system" fn(*mut u8, u64) =
        unsafe { std::mem::transmute(base + HIT_CALL_RVA) };
    unsafe {
        pre(ctx);
        zero_scan_avx2(ctx, on_hit);
    }
}

/// Verifies local-site bytes and redirects `0x04da9ec0` to `zero_scan_hook`.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<(), &'static str> {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return Err("AVX2 not available");
    }
    // SAFETY: caller's promise.
    unsafe {
        super::patch::check_bytes(base, size, FN_START, &FN_ENTRY)?;
        super::patch::check_bytes(base, size, SCAN_MID_RVA, &SCAN_MID_BYTES)?;
        super::patch::check_bytes(base, size, SCAN_END_RVA, &SCAN_END_BYTES)?;
        IMAGE_BASE.store(base, Ordering::Relaxed);
        super::patch::replace_entry(
            base,
            size,
            arena,
            FN_START,
            &FN_ENTRY,
            zero_scan_hook as *const () as usize,
        )?;
    }
    tracing::info!("peng_cpu zero_scan: replaced 0x04da9ec0 with AVX2 4x ymm zero-skip scan");
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use std::cell::RefCell;

    thread_local! {
        static HITS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    }

    unsafe extern "system" fn record_hit(ctx: *mut u8, val: u64) {
        HITS.with(|h| h.borrow_mut().push(val));
        // If sentinel 0xCAFE, also mutate a later qword in the same 128 B chunk.
        if val == 0xCAFE {
            unsafe {
                ctx.add(SCAN_START + 16).cast::<u64>().write(0xBEEF);
            }
        }
    }

    fn ref_scan(ctx: &mut [u8]) -> Vec<u64> {
        let mut hits = Vec::new();
        for off in (SCAN_START..SCAN_END).step_by(8) {
            let val = u64::from_le_bytes(ctx[off..off + 8].try_into().unwrap());
            if val != 0 {
                hits.push(val);
                if val == 0xCAFE {
                    ctx[SCAN_START + 16..SCAN_START + 24].copy_from_slice(&0xBEEFu64.to_le_bytes());
                }
                ctx[off..off + 8].fill(0);
            }
        }
        hits
    }

    #[test]
    fn zero_scan_avx2_matches_scalar_including_tail_and_mutation() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut ref_buf = vec![0u8; SCAN_END + 64];
        let mut got_buf = vec![0u8; SCAN_END + 64];

        // Plant hits at start (with mutation), mid, boundary 0xe800, 64B tail, and last qword.
        for &(off, val) in &[
            (SCAN_START, 0xCAFEu64),
            (SCAN_START + 120, 0x1111u64),
            (0xE7F8, 0x2222u64),
            (0xE800, 0x3333u64),
            (SCAN_END - 64, 0x4444u64),
            (SCAN_END - 8, 0x5555u64),
        ] {
            ref_buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
            got_buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
        }

        let want_hits = ref_scan(&mut ref_buf);
        HITS.with(|h| h.borrow_mut().clear());
        unsafe {
            zero_scan_avx2(got_buf.as_mut_ptr(), record_hit);
        }
        let got_hits = HITS.with(|h| h.borrow().clone());

        assert_eq!(got_hits, want_hits);
        assert_eq!(got_buf, ref_buf);
    }

    #[test]
    fn zero_scan_avx2_all_zero_buffer_no_hits() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut buf = vec![0u8; SCAN_END + 64];
        HITS.with(|h| h.borrow_mut().clear());
        unsafe {
            zero_scan_avx2(buf.as_mut_ptr(), record_hit);
        }
        assert!(HITS.with(|h| h.borrow().is_empty()));
    }
}
