//! uProf-guided AVX2 4-wide key scan replacement for `0x4f42240..0x4f4227e`
//! (GTA6 #1 unpatched title function in AMD uProf IBS #3240 `city-dense-drive`:
//! `5,117` ops = `0.45%` proc, `0.65%` T2R; 25% render + 71% sim).
//!
//! Signature: `fn(rcx: *const u8, edx: u32) -> *const u8`.
//!
//! Retail semantics:
//! - `count = *(u8*)(rcx + 3)`; if `count == 0`, return null.
//! - `entries = rcx + *(u16*)(rcx + 0xe)` (array of 8-byte entries).
//! - `key = edx & 0x3fff_ffff`.
//! - Linearly scans `i in 0..count`; returns `entries + i * 8` for the first
//!   entry with `(*(u32*)(entries + i * 8) >> 2) == key`, else null.
//!
//! Because `(word >> 2) == (edx & 0x3fff_ffff)` is identical to
//! `(word & 0xffff_fffc) == (edx << 2)`, arrays with `count >= 4` scan 4
//! entries (32 bytes) per iteration with AVX2 (`vmovdqu` + `vpand` + `vpcmpeqd`
//! + `vmovmskps` + `and eax, 0x55`), never reading past `entries + count * 8`.
//! Short arrays (`count < 4`) branch directly to the scalar loop with zero YMM
//! or `vzeroupper` overhead.

/// Entry RVA of the retail key-scan function (62 bytes).
pub(crate) const FN_RVA: usize = 0x4F4_2240;

/// Exact retail `1.0.2.1` bytes at `0x4f42240..0x4f4227e` (62 bytes).
pub(crate) const FN_BYTES: [u8; 62] = [
    0x44, 0x0F, 0xB6, 0x41, 0x03, // movzx r8d, byte ptr [rcx + 3]
    0x4D, 0x85, 0xC0, // test r8, r8
    0x74, 0x31, // je +0x31 (.empty)
    0x44, 0x0F, 0xB7, 0x49, 0x0E, // movzx r9d, word ptr [rcx + 0xe]
    0x81, 0xE2, 0xFF, 0xFF, 0xFF, 0x3F, // and edx, 0x3fffffff
    0x31, 0xC0, // xor eax, eax
    0x49, 0x01, 0xC9, // add r9, rcx
    0x31, 0xC9, // xor ecx, ecx
    0x0F, 0x1F, 0x40, 0x00, // nop dword ptr [rax]
    0x45, 0x8B, 0x14, 0xC9, // mov r10d, dword ptr [r9 + rcx*8]
    0x41, 0xC1, 0xEA, 0x02, // shr r10d, 2
    0x44, 0x39, 0xD2, // cmp edx, r10d
    0x74, 0x09, // je +0x09 (.found)
    0x48, 0xFF, 0xC1, // inc rcx
    0x49, 0x39, 0xC8, // cmp r8, rcx
    0x75, 0xEB, // jne -0x15
    0xC3, // ret
    0x49, 0x8D, 0x04, 0xC9, // lea rax, [r9 + rcx*8]
    0xC3, // ret
    0x31, 0xC0, // xor eax, eax
    0xC3, // ret
];

/// Zero-stack-frame 136-byte x86-64 AVX2 replacement stub.
///
/// Uses only Win64 volatile registers (`rax, rcx, rdx, r8, r9, r10, ymm0..2`)
/// and executes `vzeroupper` on every exit path that touches YMM state.
pub(crate) const STUB: [u8; 136] = [
    0x44, 0x0F, 0xB6, 0x41, 0x03, //   0: movzx r8d, byte ptr [rcx + 3]
    0x45, 0x85, 0xC0, //   5: test r8d, r8d
    0x74, 0x6B, //   8: jz .empty (117)
    0x44, 0x0F, 0xB7, 0x49, 0x0E, //  10: movzx r9d, word ptr [rcx + 0xe]
    0x49, 0x01, 0xC9, //  15: add r9, rcx
    0xC1, 0xE2, 0x02, //  18: shl edx, 2
    0x31, 0xC9, //  21: xor ecx, ecx
    0x41, 0x83, 0xF8, 0x04, //  23: cmp r8d, 4
    0x72, 0x43, //  27: jb .scalar (96)
    // AVX2 setup (r8 >= 4):
    0xC5, 0xF9, 0x6E, 0xCA, //  29: vmovd xmm1, edx
    0xC4, 0xE2, 0x7D, 0x58, 0xC9, //  33: vpbroadcastd ymm1, xmm1
    0xB8, 0xFC, 0xFF, 0xFF, 0xFF, //  38: mov eax, 0xfffffffc
    0xC5, 0xF9, 0x6E, 0xD0, //  43: vmovd xmm2, eax
    0xC4, 0xE2, 0x7D, 0x58, 0xD2, //  47: vpbroadcastd ymm2, xmm2
    0x4D, 0x8D, 0x50, 0xFD, //  52: lea r10, [r8 - 3]
    // .avx_loop (56):
    0xC4, 0xC1, 0x7E, 0x6F, 0x04, 0xC9, //  56: vmovdqu ymm0, ymmword ptr [r9 + rcx*8]
    0xC5, 0xFD, 0xDB, 0xC2, //  62: vpand ymm0, ymm0, ymm2
    0xC5, 0xFD, 0x76, 0xC1, //  66: vpcmpeqd ymm0, ymm0, ymm1
    0xC5, 0xFC, 0x50, 0xC0, //  70: vmovmskps eax, ymm0
    0x83, 0xE0, 0x55, //  74: and eax, 0x55
    0x75, 0x29, //  77: jnz .found_avx (120)
    0x48, 0x83, 0xC1, 0x04, //  79: add rcx, 4
    0x4C, 0x39, 0xD1, //  83: cmp rcx, r10
    0x72, 0xE0, //  86: jb .avx_loop (56)
    0xC5, 0xF8, 0x77, //  88: vzeroupper
    0x4C, 0x39, 0xC1, //  91: cmp rcx, r8
    0x73, 0x15, //  94: jae .empty (117)
    // .scalar (96):
    0x45, 0x8B, 0x14, 0xC9, //  96: mov r10d, dword ptr [r9 + rcx*8]
    0x41, 0x83, 0xE2, 0xFC, // 100: and r10d, -4 (0xfffffffc)
    0x41, 0x39, 0xD2, // 104: cmp r10d, edx
    0x74, 0x16, // 107: je .found_scalar (131)
    0x48, 0xFF, 0xC1, // 109: inc rcx
    0x4C, 0x39, 0xC1, // 112: cmp rcx, r8
    0x72, 0xEB, // 115: jb .scalar (96)
    // .empty (117):
    0x31, 0xC0, // 117: xor eax, eax
    0xC3, // 119: ret
    // .found_avx (120):
    0x0F, 0xBC, 0xC0, // 120: bsf eax, eax
    0xD1, 0xE8, // 123: shr eax, 1
    0x48, 0x01, 0xC1, // 125: add rcx, rax
    0xC5, 0xF8, 0x77, // 128: vzeroupper
    // .found_scalar (131):
    0x49, 0x8D, 0x04, 0xC9, // 131: lea rax, [r9 + rcx*8]
    0xC3, // 135: ret
];

/// Verifies all 62 retail bytes at `0x4f42240`, emits `STUB` into `arena`, and
/// redirects `0x4f42240` to it via a 5-byte relative jump.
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
        super::patch::check_bytes(base, size, FN_RVA, &FN_BYTES)?;
    }

    let stub_addr = arena.emit_bytes(&STUB)?;
    let entry_jmp = super::patch::rel_jump(base + FN_RVA, stub_addr)?;

    // SAFETY: all 62 retail bytes verified above; no title thread runs yet.
    unsafe {
        super::patch::write_in_place(base, size, FN_RVA, &FN_BYTES[..5], &entry_jmp)?;
    }
    tracing::info!("peng_cpu key_scan: placed AVX2 4-wide key scan at 0x4f42240");
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::STUB;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_NOACCESS, PAGE_READWRITE,
        VirtualAlloc, VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    type KeyScanFn = unsafe extern "system" fn(*const u8, u32) -> *const u8;

    const PAGE_SIZE: usize = 4096;

    struct ExecStub {
        base: *mut u8,
    }

    impl ExecStub {
        fn new(code: &[u8]) -> Self {
            assert!(code.len() <= PAGE_SIZE);
            // SAFETY: allocating our own RW page, copying stub bytes, then sealing RX.
            unsafe {
                let base = VirtualAlloc(
                    std::ptr::null(),
                    PAGE_SIZE,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                ) as *mut u8;
                assert!(!base.is_null(), "VirtualAlloc(exec stub) failed");
                std::ptr::copy_nonoverlapping(code.as_ptr(), base, code.len());
                let mut old = 0u32;
                assert_ne!(
                    VirtualProtect(base.cast(), PAGE_SIZE, PAGE_EXECUTE_READ, &mut old),
                    0,
                    "VirtualProtect(PAGE_EXECUTE_READ) failed"
                );
                FlushInstructionCache(GetCurrentProcess(), base.cast(), code.len());
                Self { base }
            }
        }

        fn as_fn(&self) -> KeyScanFn {
            // SAFETY: `self.base` points to sealed executable x86-64 code matching `KeyScanFn`.
            unsafe { std::mem::transmute::<usize, KeyScanFn>(self.base as usize) }
        }
    }

    impl Drop for ExecStub {
        fn drop(&mut self) {
            // SAFETY: `self.base` was returned by `VirtualAlloc`.
            unsafe {
                VirtualFree(self.base.cast(), 0, MEM_RELEASE);
            }
        }
    }

    struct GuardedPage {
        base: *mut u8,
    }

    impl GuardedPage {
        fn new() -> Self {
            // SAFETY: allocating two pages and marking the second page `PAGE_NOACCESS`.
            unsafe {
                let base = VirtualAlloc(
                    std::ptr::null(),
                    PAGE_SIZE * 2,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                ) as *mut u8;
                assert!(!base.is_null(), "VirtualAlloc(guarded page) failed");
                let mut old = 0u32;
                assert_ne!(
                    VirtualProtect(
                        base.add(PAGE_SIZE).cast(),
                        PAGE_SIZE,
                        PAGE_NOACCESS,
                        &mut old
                    ),
                    0,
                    "VirtualProtect(PAGE_NOACCESS) failed"
                );
                Self { base }
            }
        }
    }

    impl Drop for GuardedPage {
        fn drop(&mut self) {
            // SAFETY: `self.base` was returned by `VirtualAlloc`.
            unsafe {
                VirtualFree(self.base.cast(), 0, MEM_RELEASE);
            }
        }
    }

    /// Pure-Rust reference matching retail `0x4f42240..0x4f4227e`.
    unsafe fn ref_key_scan(obj: *const u8, edx: u32) -> *const u8 {
        // SAFETY: caller provides valid object header and entry array.
        unsafe {
            let count = *obj.add(3) as usize;
            if count == 0 {
                return std::ptr::null();
            }
            let off = u16::from_le_bytes([*obj.add(0x0E), *obj.add(0x0F)]) as usize;
            let entries = obj.add(off);
            let key = edx & 0x3FFF_FFFF;
            for i in 0..count {
                let p = entries.add(i * 8);
                let word = u32::from_le_bytes([*p, *p.add(1), *p.add(2), *p.add(3)]);
                if (word >> 2) == key {
                    return p;
                }
            }
            std::ptr::null()
        }
    }

    unsafe fn write_header(obj: *mut u8, count: u8, entries_off: u16) {
        // SAFETY: caller ensures `obj..obj+16` is writable.
        unsafe {
            std::ptr::write_bytes(obj, 0xCC, 16);
            *obj.add(3) = count;
            let off_bytes = entries_off.to_le_bytes();
            *obj.add(0x0E) = off_bytes[0];
            *obj.add(0x0F) = off_bytes[1];
        }
    }

    unsafe fn write_entry(entries: *mut u8, idx: usize, key: u32, flags: u32, payload: u32) {
        let word = ((key & 0x3FFF_FFFF) << 2) | (flags & 3);
        // SAFETY: caller ensures `entries + idx * 8` has 8 writable bytes.
        unsafe {
            let p = entries.add(idx * 8);
            std::ptr::copy_nonoverlapping(word.to_le_bytes().as_ptr(), p, 4);
            std::ptr::copy_nonoverlapping(payload.to_le_bytes().as_ptr(), p.add(4), 4);
        }
    }

    #[test]
    fn stub_matches_reference_all_lengths_and_guard_page() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let exec = ExecStub::new(&STUB);
        let stub_fn = exec.as_fn();
        let guarded = GuardedPage::new();

        // Key present ONLY in odd payload lanes, never in an actual key word.
        let payload_only_key: u32 = 0x2AAA_AAA9;
        let payload_bait: u32 = payload_only_key << 2;

        // Exhaustively test every possible 8-bit count 0..=255 placed flush
        // against the PAGE_NOACCESS guard page so any 1-byte over-read faults.
        for n in 0..=255usize {
            let entries_off = PAGE_SIZE - n * 8;
            // SAFETY: `guarded.base..guarded.base+4096` is writable; `n*8 <= 2040`,
            // so header `[0..16)` never overlaps `[entries_off..4096)`.
            unsafe {
                let obj = guarded.base;
                write_header(obj, n as u8, entries_off as u16);
                let entries = obj.add(entries_off);
                for i in 0..n {
                    let key = (i as u32) * 0x1003 + 7;
                    let flags = (i & 3) as u32;
                    // Put another entry's shifted key or the bait key in the odd
                    // payload lane to verify `and eax, 0x55` ignores odd lanes.
                    let payload = if i & 1 == 0 {
                        payload_bait
                    } else {
                        (((i as u32 + 1) * 0x1003 + 7) << 2) | 3
                    };
                    write_entry(entries, i, key, flags, payload);
                }

                // Every index 0..n must hit with both plain key and top-2-bits set.
                for i in 0..n {
                    let key = (i as u32) * 0x1003 + 7;
                    let expected_ptr = entries.add(i * 8) as *const u8;
                    for hi in [0u32, 0xC000_0000] {
                        let q = key | hi;
                        let got = stub_fn(obj, q);
                        let want = ref_key_scan(obj, q);
                        assert_eq!(want, expected_ptr);
                        assert_eq!(got, want, "mismatch for n={n}, i={i}, q={q:#x}");
                    }
                }

                // Misses (including key present only in payload lanes and edge keys).
                for miss_key in [0u32, 1, 0x3FFF_FFFF, 0xFFFF_FFFF, payload_only_key] {
                    let got = stub_fn(obj, miss_key);
                    let want = ref_key_scan(obj, miss_key);
                    assert!(want.is_null());
                    assert_eq!(got, want, "miss mismatch for n={n}, key={miss_key:#x}");
                }
            }
        }
    }

    #[test]
    fn stub_duplicates_flags_top_bits_and_offsets() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let exec = ExecStub::new(&STUB);
        let stub_fn = exec.as_fn();

        // 1. Duplicate keys: first matching entry must win in every lane combination.
        let mut buf = vec![0u8; 4096];
        let dup_key: u32 = 0x1234_5678;
        for &n in &[2usize, 3, 4, 5, 6, 7, 8, 9, 11, 16, 31, 64, 255] {
            let entries_off = 32usize;
            // SAFETY: `buf` is 4096 bytes, `32 + 255 * 8 = 2072 <= 4096`.
            unsafe {
                let obj = buf.as_mut_ptr();
                write_header(obj, n as u8, entries_off as u16);
                let entries = obj.add(entries_off);

                // Place duplicates at `(first, second)` pairs covering same AVX2
                // vector, across vectors, and spanning AVX2 + scalar tail.
                let mut pairs: Vec<(usize, usize)> = vec![(0, n - 1)];
                if n >= 4 {
                    pairs.extend_from_slice(&[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]);
                }
                if n >= 6 {
                    pairs.push((n - 3, n - 1));
                    pairs.push((n - 2, n - 1));
                }
                for (first, second) in pairs {
                    for i in 0..n {
                        let k = if i == first || i == second {
                            dup_key
                        } else {
                            (i as u32) + 100
                        };
                        write_entry(entries, i, k, (i & 3) as u32, dup_key << 2);
                    }
                    let got = stub_fn(obj, dup_key | 0xC000_0000);
                    let want = ref_key_scan(obj, dup_key | 0xC000_0000);
                    assert_eq!(want, entries.add(first * 8) as *const u8);
                    assert_eq!(
                        got, want,
                        "duplicate first-match mismatch: n={n}, pair=({first},{second})"
                    );
                }

                // All entries equal to dup_key -> index 0 wins.
                for i in 0..n {
                    write_entry(entries, i, dup_key, (i & 3) as u32, 0);
                }
                let got = stub_fn(obj, dup_key);
                let want = ref_key_scan(obj, dup_key);
                assert_eq!(got, want);
                assert_eq!(got, entries as *const u8);
            }
        }

        // 2. All 4 flag values (0..=3) x all 4 top-2-bit combinations across
        // both scalar (n = 1..=3) and AVX2 (n = 4..=8) paths.
        let test_key: u32 = 0x3A5A_A5A5;
        for n in 1..=8usize {
            for target_idx in 0..n {
                for flag in 0..=3u32 {
                    // SAFETY: `buf` is 4096 bytes.
                    unsafe {
                        let obj = buf.as_mut_ptr();
                        write_header(obj, n as u8, 24);
                        let entries = obj.add(24);
                        for i in 0..n {
                            let (k, f) = if i == target_idx {
                                (test_key, flag)
                            } else {
                                (0x10 + i as u32, (i & 3) as u32)
                            };
                            write_entry(entries, i, k, f, test_key << 2);
                        }
                        for hi in [0u32, 0x4000_0000, 0x8000_0000, 0xC000_0000] {
                            let got = stub_fn(obj, test_key | hi);
                            let want = ref_key_scan(obj, test_key | hi);
                            assert_eq!(
                                got, want,
                                "flag/hi mismatch: n={n}, idx={target_idx}, flag={flag}, hi={hi:#x}"
                            );
                        }
                    }
                }
            }
        }

        // 3. Unaligned offsets (0x11..0x20) and large u16 offset >= 0x8000
        // (verifies `movzx r9d, word [rcx + 0xe]` zero-extends rather than sign-extends).
        let mut big_buf = vec![0u8; 0x8200];
        for entries_off in (0x11usize..0x20).chain(std::iter::once(0x8010)) {
            let n = 13usize;
            // SAFETY: `entries_off + 13 * 8 <= 0x8078 < 0x8200`.
            unsafe {
                let obj = big_buf.as_mut_ptr();
                write_header(obj, n as u8, entries_off as u16);
                let entries = obj.add(entries_off);
                for i in 0..n {
                    write_entry(entries, i, 0x500 + i as u32, (i & 3) as u32, 0);
                }
                for i in 0..n {
                    let q = 0x500 + i as u32;
                    let got = stub_fn(obj, q);
                    let want = ref_key_scan(obj, q);
                    assert_eq!(got, want, "offset {entries_off:#x}, i={i}");
                }
                assert!(stub_fn(obj, 0x999).is_null());
            }
        }
    }
}
