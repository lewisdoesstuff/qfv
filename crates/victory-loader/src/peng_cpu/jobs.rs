//! AVX2 replacements for hot title job bodies (PengVIn 0.3.1 / Bedrock
//! `420813ba`, GPL-3.0-or-later):
//!
//! 1. **`sphere_select`** (`+0x54C_03E0`): AVX2+FMA+POPCNT sphere culling and
//!    compaction (8 spheres per iteration with a 256-entry pack lookup table).
//! 2. **`recycle_buckets`** (`+0x55A_E100`): AVX2 hash-bucket slot scanning
//!    (16 slots per iteration).

use std::arch::x86_64::*;

pub const RECYCLE_BUCKETS_RVA: usize = 0x55a_e100;
pub const RECYCLE_BUCKETS_ENTRY: [u8; 8] = [0x56, 0x48, 0x8b, 0x81, 0x10, 0x00, 0x0f, 0x00];

pub const SPHERE_SELECT_RVA: usize = 0x54c_03e0;
pub const SPHERE_SELECT_ENTRY: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x48];

#[derive(Clone, Copy)]
#[repr(C)]
struct Spheres {
    count: i32,
    x: *const f32,
    y: *const f32,
    z: *const f32,
    radius_squared: *const f32,
}

#[repr(align(64))]
struct Lookup([[u8; 8]; 256]);

static PACK: Lookup = {
    let mut rows = [[0; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut bits = mask;
        let mut row = [mask.trailing_ones() as u8; 8];
        let mut i = 0;
        while bits != 0 {
            row[i] = bits.trailing_zeros() as u8;
            bits &= bits - 1;
            i += 1;
        }
        rows[mask] = row;
        mask += 1;
    }
    Lookup(rows)
};

#[target_feature(enable = "avx2,fma,popcnt")]
unsafe extern "win64" fn select(
    indices: *mut u32,
    distances: *mut f32,
    written: u32,
    spheres: *const Spheres,
    first: u32,
    end: u32,
    center: *const f32,
) -> u32 {
    match end.checked_sub(first) {
        None | Some(0) => written,
        Some(1) => unsafe {
            compact::<1>(indices, distances, written, spheres, first, end, center)
        },
        Some(2) => unsafe {
            select_batches::<2>(indices, distances, written, spheres, first, end, center)
        },
        _ => unsafe {
            select_batches::<0>(indices, distances, written, spheres, first, end, center)
        },
    }
}

#[inline(never)]
#[target_feature(enable = "avx2,fma,popcnt")]
unsafe extern "win64" fn select_batches<const N: u32>(
    indices: *mut u32,
    distances: *mut f32,
    written: u32,
    spheres: *const Spheres,
    first: u32,
    end: u32,
    center: *const f32,
) -> u32 {
    unsafe { compact::<N>(indices, distances, written, spheres, first, end, center) }
}

#[inline(always)]
unsafe fn compact<const N: u32>(
    indices: *mut u32,
    distances: *mut f32,
    mut written: u32,
    spheres: *const Spheres,
    first: u32,
    end: u32,
    center: *const f32,
) -> u32 {
    unsafe {
        let spheres = *spheres;
        let count = _mm256_set1_epi32(spheres.count);
        let x = _mm256_set1_ps(*center);
        let y = _mm256_set1_ps(*center.add(1));
        let z = _mm256_set1_ps(*center.add(2));
        let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let mut ids = _mm256_or_si256(_mm256_set1_epi32((first << 3) as i32), lanes);
        let blocks = if N == 0 { end - first } else { N };
        let x_ptr = spheres.x;
        let y_ptr = spheres.y;
        let z_ptr = spheres.z;
        let r_ptr = spheres.radius_squared;
        for i in 0..blocks {
            let block = first + i;
            let start = block as usize * 8;
            if N == 0 && (i & 1) == 0 && i + 4 < blocks {
                let pf = start + 32;
                _mm_prefetch::<_MM_HINT_T0>(x_ptr.add(pf).cast());
                _mm_prefetch::<_MM_HINT_T0>(y_ptr.add(pf).cast());
                _mm_prefetch::<_MM_HINT_T0>(z_ptr.add(pf).cast());
                _mm_prefetch::<_MM_HINT_T0>(r_ptr.add(pf).cast());
            }
            let dx = _mm256_sub_ps(_mm256_loadu_ps(x_ptr.add(start)), x);
            let dy = _mm256_sub_ps(_mm256_loadu_ps(y_ptr.add(start)), y);
            let dz = _mm256_sub_ps(_mm256_loadu_ps(z_ptr.add(start)), z);
            let xy = _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx));
            let d2 = _mm256_fmadd_ps(dz, dz, xy);
            let radius = _mm256_loadu_ps(r_ptr.add(start));
            let inside = _mm256_cmp_ps::<_CMP_LE_OS>(d2, radius);
            let valid = _mm256_and_ps(inside, _mm256_castsi256_ps(_mm256_cmpgt_epi32(count, ids)));
            let mask = _mm256_movemask_ps(valid) as u8;
            if mask != 0 {
                let order = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    PACK.0[usize::from(mask)].as_ptr().cast(),
                ));
                let positions = _mm256_and_si256(ids, _mm256_castps_si256(valid));
                let values = _mm256_and_ps(d2, valid);
                _mm256_storeu_si256(
                    indices.add(written as usize).cast(),
                    _mm256_permutevar8x32_epi32(positions, order),
                );
                _mm256_storeu_ps(
                    distances.add(written as usize),
                    _mm256_permutevar8x32_ps(values, order),
                );
                written = written.wrapping_add(mask.count_ones());
            }
            ids = _mm256_add_epi32(ids, _mm256_set1_epi32(8));
        }
    }
    written
}

#[repr(C)]
struct Buckets {
    slots: *mut *mut Node,
    capacity: u32,
    _reserved: u32,
    count: u32,
    _storage: [u8; 20],
    free: *mut Node,
}

#[repr(C)]
struct Node {
    free_next: *mut Node,
    _payload: [u8; 24],
    next: *mut Node,
}

const _: () = {
    assert!(std::mem::offset_of!(Buckets, count) == 0x10);
    assert!(std::mem::offset_of!(Buckets, free) == 0x28);
    assert!(std::mem::offset_of!(Node, next) == 0x20);
};

#[target_feature(enable = "avx2")]
unsafe extern "win64" fn recycle(owner: *mut u8) -> *mut Buckets {
    unsafe {
        let table = owner.add(0xf0010).cast::<*mut Buckets>().read();
        let capacity = (*table).capacity as usize;
        let mut left = (*table).count;
        if left != 0 && capacity != 0 {
            let slots = (*table).slots;
            let mut head = (*table).free;
            let mut i = 0;
            while left != 0 && capacity - i >= 16 {
                let mut used = 0;
                for j in (0..16).step_by(4) {
                    let row = _mm256_loadu_si256(slots.add(i + j).cast());
                    let empty = _mm256_cmpeq_epi64(row, _mm256_setzero_si256());
                    used |= (!(_mm256_movemask_pd(_mm256_castsi256_pd(empty)) as u32) & 15) << j;
                }
                while used != 0 && left != 0 {
                    let at = i + used.trailing_zeros() as usize;
                    used &= used - 1;
                    release_chain(slots.add(at), &mut head, &mut left);
                }
                i += 16;
            }
            while left != 0 && i < capacity {
                if !slots.add(i).read().is_null() {
                    release_chain(slots.add(i), &mut head, &mut left);
                }
                i += 1;
            }
            (*table).free = head;
        }
        (*table).count = 0;
        owner.add(0xf001c).cast::<u32>().write(0x3000);
        table
    }
}

#[inline(always)]
unsafe fn release_chain(slot: *mut *mut Node, head: &mut *mut Node, left: &mut u32) {
    unsafe {
        let mut node = slot.read();
        while !node.is_null() {
            let next = (*node).next;
            (*node).free_next = *head;
            *head = node;
            *left = left.wrapping_sub(1);
            node = next;
        }
        slot.write(std::ptr::null_mut());
    }
}

/// Returns the number of job replacements placed (0..=2).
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
    if is_x86_feature_detected!("popcnt") && is_x86_feature_detected!("fma") {
        // SAFETY: caller's promise.
        match unsafe {
            super::patch::replace_entry(
                base,
                size,
                arena,
                SPHERE_SELECT_RVA,
                &SPHERE_SELECT_ENTRY,
                select as *const () as usize,
            )
        } {
            Ok(()) => {
                tracing::info!("peng_cpu jobs: sphere_select (AVX2+FMA) placed");
                placed += 1;
            }
            Err(why) => tracing::warn!(why, "peng_cpu jobs: sphere_select skipped"),
        }
    }
    // SAFETY: caller's promise.
    match unsafe {
        super::patch::replace_entry(
            base,
            size,
            arena,
            RECYCLE_BUCKETS_RVA,
            &RECYCLE_BUCKETS_ENTRY,
            recycle as *const () as usize,
        )
    } {
        Ok(()) => {
            tracing::info!("peng_cpu jobs: recycle_buckets (AVX2) placed");
            placed += 1;
        }
        Err(why) => tracing::warn!(why, "peng_cpu jobs: recycle_buckets skipped"),
    }
    Ok(placed)
}
