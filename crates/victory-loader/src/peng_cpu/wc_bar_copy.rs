//! uProf-guided AVX2 `vmovntdqa` streaming-load `memcpy` replacement for the 5
//! PCIe-BAR Write-Combined CPU readback sites (`sub_82c770` = `10.17%` proc T2R
//! / `38.45%` render-thread T2R, plus 4 sites in `sub_1f50b0` = `0.94%` proc
//! T2R in AMD uProf IBS #3240 `city-dense-drive`).
//!
//! Ordinary `memcpy` reads Write-Combined (WC) PCIe-BAR mappings with cached
//! `vmovdqu` loads that bypass the CPU's streaming-load fill buffers and stall
//! on uncached single-beat PCIe reads. Replacing these 5 `call memcpy` sites
//! with an AVX2 `vmovntdqa` (`_mm256_stream_load_si256`) streaming-load path
//! coalesces 64-byte WC line fills through the streaming load buffers while
//! remaining 100% functionally identical on Write-Back RAM.

/// Retail `1.0.2.1` `memcpy` import thunk RVA targeted by all 5 sites.
#[cfg(test)]
pub(crate) const MEMCPY_THUNK_RVA: usize = 0x5F4_0560;

/// Verified retail `call memcpy` site + surrounding context bytes.
pub(crate) struct Site {
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    pub call_rva: usize,
    pub ctx_rva: usize,
    pub ctx_bytes: &'static [u8],
}

/// All 5 PCIe-BAR WC readback `call 0x5f40560` (`memcpy`) sites verified
/// against retail `1.0.2.1`.
pub(crate) const SITES: &[Site] = &[
    // sub_82c770:
    //   0x082c83f: mov rcx, [rip + 0x06e49d52]
    //   0x082c846: shl r8, 3
    //   0x082c84a: call 0x5f40560 (memcpy)
    //   0x082c84f: lea rcx, [rsp + 0x20]
    Site {
        name: "sub_82c770",
        call_rva: 0x082_C84A,
        ctx_rva: 0x082_C83F,
        ctx_bytes: &[
            0x48, 0x8B, 0x0D, 0x52, 0x9D, 0xE4, 0x06, 0x49, 0xC1, 0xE0, 0x03, 0xE8, 0x11, 0x3D,
            0x71, 0x05, 0x48, 0x8D, 0x4C, 0x24, 0x20,
        ],
    },
    // sub_1f50b0 site 1:
    //   0x01f570b: mov rdx, rdi
    //   0x01f570e: mov rcx, r14
    //   0x01f5711: vzeroupper
    //   0x01f5714: call 0x5f40560 (memcpy)
    //   0x01f5719: lea r15, [rip + 0x09e25688]
    Site {
        name: "sub_1f50b0_1",
        call_rva: 0x01F_5714,
        ctx_rva: 0x01F_570B,
        ctx_bytes: &[
            0x48, 0x89, 0xFA, 0x4C, 0x89, 0xF1, 0xC5, 0xF8, 0x77, 0xE8, 0x47, 0xAE, 0xD4, 0x05,
            0x4C, 0x8D, 0x3D, 0x88, 0x56, 0xE2, 0x09,
        ],
    },
    // sub_1f50b0 site 2:
    //   0x01f5727: mov r8d, 0x214
    //   0x01f572d: mov rdx, r15
    //   0x01f5730: call 0x5f40560 (memcpy)
    //   0x01f5735: lea rcx, [rdi + 0x3d0]
    Site {
        name: "sub_1f50b0_2",
        call_rva: 0x01F_5730,
        ctx_rva: 0x01F_5727,
        ctx_bytes: &[
            0x41, 0xB8, 0x14, 0x02, 0x00, 0x00, 0x4C, 0x89, 0xFA, 0xE8, 0x2B, 0xAE, 0xD4, 0x05,
            0x48, 0x8D, 0x8F, 0xD0, 0x03, 0x00, 0x00,
        ],
    },
    // sub_1f50b0 site 3:
    //   0x01f5765: mov r8d, 0x214
    //   0x01f576b: mov rcx, r15
    //   0x01f576e: mov rdx, rbx
    //   0x01f5771: call 0x5f40560 (memcpy)
    //   0x01f5776: mov eax, [rip + 0x09dfa950]
    Site {
        name: "sub_1f50b0_3",
        call_rva: 0x01F_5771,
        ctx_rva: 0x01F_5765,
        ctx_bytes: &[
            0x41, 0xB8, 0x14, 0x02, 0x00, 0x00, 0x4C, 0x89, 0xF9, 0x48, 0x89, 0xDA, 0xE8, 0xEA,
            0xAD, 0xD4, 0x05, 0x8B, 0x05, 0x50, 0xA9, 0xDF, 0x09,
        ],
    },
    // sub_1f50b0 site 4:
    //   0x01f5783: mov rdx, rsi
    //   0x01f5786: shl rax, 4
    //   0x01f578a: lea r8, [rax + rax*8]
    //   0x01f578e: call 0x5f40560 (memcpy)
    //   0x01f5793: cmp byte ptr [rip + 0x09dfa818], 0
    Site {
        name: "sub_1f50b0_4",
        call_rva: 0x01F_578E,
        ctx_rva: 0x01F_5783,
        ctx_bytes: &[
            0x48, 0x89, 0xF2, 0x48, 0xC1, 0xE0, 0x04, 0x4C, 0x8D, 0x04, 0xC0, 0xE8, 0xCD, 0xAD,
            0xD4, 0x05, 0x80, 0x3D, 0x18, 0xA8, 0xDF, 0x09, 0x00,
        ],
    },
];

/// AVX2 streaming-load (`vmovntdqa`) `memcpy` replacement for WC PCIe-BAR reads.
///
/// # Safety
/// Matches C `memcpy`: `src` and `dst` must be valid, non-overlapping regions of
/// `len` bytes, and AVX2 must be supported on the current CPU.
unsafe extern "system" fn wc_bar_memcpy(dst: *mut u8, src: *const u8, len: usize) -> *mut u8 {
    // SAFETY: caller upholds `memcpy` contract; `install` gates on AVX2.
    unsafe {
        copy_nt_load_avx2(dst, src, len);
    }
    dst
}

#[target_feature(enable = "avx2")]
unsafe fn copy_nt_load_avx2(mut dst: *mut u8, mut src: *const u8, mut len: usize) {
    use std::arch::x86_64::{__m256i, _mm256_storeu_si256, _mm256_stream_load_si256};

    if len == 0 {
        return;
    }
    if len < 64 {
        // SAFETY: caller's `memcpy` contract.
        unsafe {
            std::ptr::copy_nonoverlapping(src, dst, len);
        }
        return;
    }

    // Align `src` up to a 32-byte boundary for `vmovntdqa`.
    let head = (32 - (src as usize & 31)) & 31;
    if head != 0 {
        // SAFETY: `head <= 31 < 64 <= len`.
        unsafe {
            std::ptr::copy_nonoverlapping(src, dst, head);
            src = src.add(head);
            dst = dst.add(head);
        }
        len -= head;
    }
    debug_assert_eq!(src as usize & 31, 0);

    // 128-byte unrolled streaming-load loop (`vmovntdqa` -> `vmovdqu`).
    while len >= 128 {
        // SAFETY: `src` is 32-byte aligned and `len >= 128`; `dst` uses unaligned stores.
        unsafe {
            let v0 = _mm256_stream_load_si256(src.cast::<__m256i>());
            let v1 = _mm256_stream_load_si256(src.add(32).cast::<__m256i>());
            let v2 = _mm256_stream_load_si256(src.add(64).cast::<__m256i>());
            let v3 = _mm256_stream_load_si256(src.add(96).cast::<__m256i>());
            _mm256_storeu_si256(dst.cast::<__m256i>(), v0);
            _mm256_storeu_si256(dst.add(32).cast::<__m256i>(), v1);
            _mm256_storeu_si256(dst.add(64).cast::<__m256i>(), v2);
            _mm256_storeu_si256(dst.add(96).cast::<__m256i>(), v3);
            src = src.add(128);
            dst = dst.add(128);
        }
        len -= 128;
    }

    // 32-byte streaming-load loop.
    while len >= 32 {
        // SAFETY: `src` is 32-byte aligned and `len >= 32`.
        unsafe {
            let v = _mm256_stream_load_si256(src.cast::<__m256i>());
            _mm256_storeu_si256(dst.cast::<__m256i>(), v);
            src = src.add(32);
            dst = dst.add(32);
        }
        len -= 32;
    }

    // Remaining tail (`0..31` bytes).
    if len != 0 {
        // SAFETY: caller's `memcpy` contract.
        unsafe {
            std::ptr::copy_nonoverlapping(src, dst, len);
        }
    }
}

/// Verifies all 5 retail `memcpy` call sites, emits a single far-jump stub in
/// `arena`, and retargets all 5 calls atomically to `wc_bar_memcpy`.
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

    for site in SITES {
        // SAFETY: caller's promise.
        unsafe {
            super::patch::check_bytes(base, size, site.ctx_rva, site.ctx_bytes)?;
        }
    }

    let stub_addr = arena.emit_far_jump(wc_bar_memcpy as *const () as usize)?;
    let mut call_bytes = [[0u8; 5]; 5];
    for (i, site) in SITES.iter().enumerate() {
        call_bytes[i] = super::patch::rel_call(base + site.call_rva, stub_addr)?;
    }

    let patches: Vec<(usize, &[u8])> = SITES
        .iter()
        .enumerate()
        .map(|(i, site)| (site.call_rva, call_bytes[i].as_slice()))
        .collect();
    // SAFETY: all 5 sites verified above; no title thread runs yet.
    unsafe {
        super::patch::write_group(base, size, &patches)?;
    }

    tracing::info!(
        sites = SITES.len(),
        "peng_cpu wc_bar_copy: redirected 5 WC BAR readback memcpy sites to AVX2 vmovntdqa"
    );
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::{MEMCPY_THUNK_RVA, SITES, wc_bar_memcpy};

    #[test]
    fn site_table_calls_memcpy_thunk() {
        assert_eq!(SITES.len(), 5);
        for site in SITES {
            assert!(site.call_rva >= site.ctx_rva, "{}", site.name);
            let off = site.call_rva - site.ctx_rva;
            assert!(off + 5 <= site.ctx_bytes.len(), "{}", site.name);
            let call = &site.ctx_bytes[off..off + 5];
            assert_eq!(call[0], 0xE8, "{}: expected CALL rel32", site.name);
            let disp = i32::from_le_bytes([call[1], call[2], call[3], call[4]]);
            let target = (site.call_rva as i64 + 5 + disp as i64) as usize;
            assert_eq!(
                target, MEMCPY_THUNK_RVA,
                "{}: call target {target:#x} != {MEMCPY_THUNK_RVA:#x}",
                site.name
            );
        }
    }

    #[test]
    fn wc_bar_memcpy_exact_across_alignments_and_lengths() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }

        const LENGTHS: &[usize] = &[
            0, 1, 7, 15, 16, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 129, 255, 256, 513, 2048,
            5120,
        ];
        const MAX_LEN: usize = 5120;
        const GUARD: usize = 64;
        const SENTINEL: u8 = 0xA5;

        let mut src_buf = vec![0u8; MAX_LEN + 128];
        for (i, b) in src_buf.iter_mut().enumerate() {
            // Non-repeating pattern across 32-byte and 128-byte boundaries.
            *b = ((i.wrapping_mul(131) ^ (i >> 3) ^ 0x5A) & 0xFF) as u8;
        }
        let mut dst_buf = vec![SENTINEL; MAX_LEN + 128 + GUARD];

        for src_off in 0..64usize {
            for dst_off in 0..64usize {
                for &len in LENGTHS {
                    // SAFETY: `src_off + len <= 63 + 5120 < src_buf.len()`,
                    // `dst_off + len + GUARD <= 63 + 5120 + 64 <= dst_buf.len()`,
                    // and `src_buf` / `dst_buf` are distinct allocations.
                    unsafe {
                        let dst_ptr = dst_buf.as_mut_ptr().add(dst_off);
                        let src_ptr = src_buf.as_ptr().add(src_off);
                        let ret = wc_bar_memcpy(dst_ptr, src_ptr, len);
                        assert_eq!(
                            ret, dst_ptr,
                            "return ptr mismatch: src_off={src_off}, dst_off={dst_off}, len={len}"
                        );
                    }

                    // Leading bytes before `dst_off` must remain untouched.
                    assert!(
                        dst_buf[..dst_off].iter().all(|&b| b == SENTINEL),
                        "underflow before dst: src_off={src_off}, dst_off={dst_off}, len={len}"
                    );
                    // Copied region must match byte-for-byte.
                    assert_eq!(
                        &dst_buf[dst_off..dst_off + len],
                        &src_buf[src_off..src_off + len],
                        "data mismatch: src_off={src_off}, dst_off={dst_off}, len={len}"
                    );
                    // Trailing guard bytes after `dst_off + len` must remain untouched.
                    assert!(
                        dst_buf[dst_off + len..dst_off + len + GUARD]
                            .iter()
                            .all(|&b| b == SENTINEL),
                        "overflow after dst: src_off={src_off}, dst_off={dst_off}, len={len}"
                    );

                    // Restore only the written region to sentinel for the next case.
                    dst_buf[dst_off..dst_off + len].fill(SENTINEL);
                }
            }
        }

        assert!(dst_buf.iter().all(|&b| b == SENTINEL));
    }
}
