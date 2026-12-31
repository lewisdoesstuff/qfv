//! AVX2 job dependency bitplane updates (PengVIn 0.3.1 / Bedrock `420813ba`,
//! GPL-3.0-or-later):
//!
//! - `release_dependencies` (`+0x4E5_3AD0`)
//! - `add_dependencies` loop (`+0x4E5_4025..+0x4E5_4135`)
//! - `merge_pending` loop (`+0x4E5_421E..+0x4E5_45C8`)

use std::arch::x86_64::*;

pub const RELEASE_DEPS_RVA: usize = 0x4e5_3ad0;
pub const RELEASE_DEPS_ENTRY: [u8; 11] = [
    0x48, 0x0f, 0xbf, 0xc2, 0x48, 0xc7, 0xc2, 0xe0, 0xfd, 0xff, 0xff,
];

pub const ADD_DEPS_START: usize = 0x4e5_4025;
pub const ADD_DEPS_END: usize = ADD_DEPS_START + 0x110;
pub const ADD_DEPS_BLAKE3: &str =
    "3a4b78fb2563100f6be6e4e2d8270e01d4f676c85fb86f05776803399c2a5c70";

pub const COMBINE_DEPS_START: usize = 0x4e5_421e;
pub const COMBINE_DEPS_END: usize = COMBINE_DEPS_START + 0x3aa;
pub const COMBINE_DEPS_BLAKE3: &str =
    "d1adfa199fa78e72c655613be52b0135679f6a102fbbd861927ec96e4b34f38c";

const STRIDE: usize = 0x220;

#[target_feature(enable = "avx2")]
unsafe extern "win64" fn release_dependencies(graph: *mut u8, job: i16) {
    unsafe { update_dependencies::<false>(graph, job as u32) };
}

#[target_feature(enable = "avx2")]
unsafe extern "win64" fn add_dependencies(graph: *mut u8, job: u32) {
    unsafe { update_dependencies::<true>(graph, job) };
}

#[inline(always)]
unsafe fn update_dependencies<const ADD: bool>(graph: *mut u8, job: u32) {
    unsafe {
        let rows = graph.add(0x1aa0).cast::<*const u8>().read();
        let row = rows.add(job as usize * STRIDE);
        let counts = graph.add(0x310);
        let update = |offset: usize, half: bool| {
            let load = |p: *const u8| {
                if half {
                    _mm256_zextsi128_si256(_mm_loadu_si128(p.cast()))
                } else {
                    _mm256_loadu_si256(p.cast())
                }
            };
            let store = |p: *mut u8, value| {
                if half {
                    _mm_storeu_si128(p.cast(), _mm256_castsi256_si128(value));
                } else {
                    _mm256_storeu_si256(p.cast(), value);
                }
            };
            let mut carry = load(row.add(offset));
            let mut pending = _mm256_setzero_si256();
            if _mm256_testz_si256(carry, carry) != 0 {
                for bit in 0..7 {
                    pending = _mm256_or_si256(pending, load(counts.add(bit * STRIDE + offset)));
                }
                store(counts.add(7 * STRIDE + offset), pending);
                return;
            }
            for bit in 0..7 {
                let plane = counts.add(bit * STRIDE + offset);
                let old = load(plane);
                let next = _mm256_xor_si256(old, carry);
                carry = if ADD {
                    _mm256_and_si256(old, carry)
                } else {
                    _mm256_andnot_si256(old, carry)
                };
                pending = _mm256_or_si256(pending, next);
                store(plane, next);
            }
            store(counts.add(7 * STRIDE + offset), pending);
        };
        let head = counts.addr() & 16;
        if head != 0 {
            update(0, true);
        }
        for offset in (head..STRIDE - head).step_by(32) {
            update(offset, false);
        }
        if head != 0 {
            update(STRIDE - 16, true);
        }
        if !ADD {
            graph.add(0x1850).write(1);
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe extern "win64" fn merge_pending(out: *mut u8, pending: *const u8) {
    unsafe {
        for offset in (0..STRIDE).step_by(32) {
            let active = _mm256_loadu_si256(pending.add(offset).cast());
            let blocked = _mm256_loadu_si256(out.add(STRIDE + offset).cast());
            _mm256_storeu_si256(out.add(offset).cast(), _mm256_or_si256(active, blocked));
        }
    }
}

/// Returns the number of dependency sites placed (0..=3).
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<usize, &'static str> {
    if !is_x86_feature_detected!("avx2") {
        return Err("AVX2 not available");
    }
    let mut placed = 0usize;

    // SAFETY: caller's promise.
    let loops_ok = unsafe {
        super::patch::check_blake3(base, size, ADD_DEPS_START, ADD_DEPS_END, ADD_DEPS_BLAKE3)
            .is_ok()
            && super::patch::check_blake3(
                base,
                size,
                COMBINE_DEPS_START,
                COMBINE_DEPS_END,
                COMBINE_DEPS_BLAKE3,
            )
            .is_ok()
    };
    if loops_ok {
        let mut add = vec![
            0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x48, 0x83, 0xec, 0x28, 0x89, 0xc2, 0x48,
            0xb8,
        ];
        add.extend((add_dependencies as *const () as usize).to_le_bytes());
        add.extend([
            0xff, 0xd0, 0x48, 0x83, 0xc4, 0x28, 0x41, 0x59, 0x41, 0x58, 0x5a, 0x59, 0x58,
        ]);
        add.extend(super::patch::rel_jump(
            base + ADD_DEPS_START + add.len(),
            base + ADD_DEPS_END,
        )?);

        let mut merge = vec![0x48, 0xb8];
        merge.extend((merge_pending as *const () as usize).to_le_bytes());
        merge.extend([
            0xff, 0xd0, 0x4c, 0x89, 0xf1, 0x4c, 0x89, 0xe2, 0x49, 0x89, 0xd8, 0x45, 0x89, 0xe9,
            0x48, 0x89, 0xf8,
        ]);
        merge.extend(super::patch::rel_jump(
            base + COMBINE_DEPS_START + merge.len(),
            base + COMBINE_DEPS_END,
        )?);

        // SAFETY: verified both BLAKE3 digests above; no title thread runs yet.
        match unsafe {
            super::patch::write_group(
                base,
                size,
                &[
                    (ADD_DEPS_START, add.as_slice()),
                    (COMBINE_DEPS_START, merge.as_slice()),
                ],
            )
        } {
            Ok(()) => {
                tracing::info!("peng_cpu deps: add_dependencies & merge_pending (AVX2) placed");
                placed += 2;
            }
            Err(why) => tracing::warn!(why, "peng_cpu deps: loops skipped"),
        }
    } else {
        tracing::warn!("peng_cpu deps: loops skipped (digest differs)");
    }

    // SAFETY: caller's promise.
    match unsafe {
        super::patch::replace_entry(
            base,
            size,
            arena,
            RELEASE_DEPS_RVA,
            &RELEASE_DEPS_ENTRY,
            release_dependencies as *const () as usize,
        )
    } {
        Ok(()) => {
            tracing::info!("peng_cpu deps: release_dependencies (AVX2) placed");
            placed += 1;
        }
        Err(why) => tracing::warn!(why, "peng_cpu deps: release_dependencies skipped"),
    }

    Ok(placed)
}
