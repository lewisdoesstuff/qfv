//! uProf-guided `gs:[0x58]` TLS double-deref hoist replacement for GTA 6
//! `0x04e55390..0x04e555a0` (`528 B`, `1,040` ops in IBS #3265, **100% on 5RT `L`**).
//!
//! Retail performs 5 separate `mov reg, gs:[0x58]` + `[reg]` TLS double-derefs
//! and 3 redundant `cmp byte [tls_slot + 8], 0` checks on the same TLS index,
//! plus up to 3 more `gs:[0x58]` double-derefs inside the tiny leaf helpers
//! `0x04e555{a0,c0,e0}`. Replacing it with a single hoisted `gs:[0x58]` load
//! cuts up to 8× TLS double-derefs down to 1× while preserving exact semantics.

use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) const FN_START: usize = 0x04E5_5390;
pub(crate) const TABLE_OR_RVA: usize = 0x08FC_F900; // [0x04e55419 + 0x417a4e7]
pub(crate) const TABLE_OUT_RVA: usize = 0x08FC_F8E0; // [0x04e55420 + 0x417a4c0]
pub(crate) const TLS_INIT_RVA: usize = 0x055D_B994;

/// Local-site check bytes at `0x04e55390` (`push r15; push r14; push rsi;
/// push rdi; push rbx; sub rsp, 0x20; mov ebx, edx`).
pub(crate) const FN_ENTRY: [u8; 13] = [
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x89, 0xD3,
];
/// Non-relocated tail bytes of the 3 tiny TLS-flag leaf helpers (the leading
/// `mov rax, gs:[0x58]` is rewritten by `crate::tls::redirect` before `peng_cpu` runs).
pub(crate) const HELPER_A0_TAIL_RVA: usize = 0x04E5_55AC;
pub(crate) const HELPER_A0_TAIL_BYTES: [u8; 8] = [0x0F, 0xB6, 0x80, 0xB1, 0x07, 0x00, 0x00, 0xC3];
pub(crate) const HELPER_C0_TAIL_RVA: usize = 0x04E5_55CC;
pub(crate) const HELPER_C0_TAIL_BYTES: [u8; 8] = [0x0F, 0xB6, 0x80, 0xBE, 0x07, 0x00, 0x00, 0xC3];
pub(crate) const HELPER_E0_TAIL_RVA: usize = 0x04E5_55EC;
pub(crate) const HELPER_E0_TAIL_BYTES: [u8; 8] = [0x0F, 0xB6, 0x80, 0xC8, 0x07, 0x00, 0x00, 0xC3];

/// Check bytes confirming the final state-update block at `0x04e55480`.
pub(crate) const TAIL_RVA: usize = 0x04E5_5480;
pub(crate) const TAIL_BYTES: [u8; 13] = [
    0x48, 0x8B, 0x80, 0xA8, 0x12, 0x00, 0x00, 0x39, 0xB0, 0x68, 0x23, 0x01, 0x00,
];

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

/// Core hoisted body (also directly unit-testable with a fake `tls0`).
///
/// # Safety
/// `tls0`, `table_or`, and `table_out` must be valid for the offsets accessed
/// by retail `0x04e55390`.
#[inline]
pub(crate) unsafe fn tls_hoist_body(
    tls0: *mut u8,
    table_or: *const u32,
    table_out: *mut u32,
    val: u32,
    flag: u8,
) {
    // SAFETY: caller guarantees valid pointers matching retail layout.
    unsafe {
        let b1294 = tls0.add(0x1294).read() as usize;
        let b1110 = tls0.add(0x1110).read();
        let idx = b1110 as usize + b1294;

        let cond = tls0.add(0x0A18).read() != 0
            || tls0.add(0x07BE).read() != 0
            || tls0.add(0x07C8).read() != 0
            || tls0.add(0x07B1).read() != 0
            || flag != 0;
        if !cond {
            return;
        }

        let out_val = val | table_or.add(idx).read();
        let slot_out = table_out.add(idx);
        slot_out.write(out_val);

        if b1110 == 0 {
            // Matches `vmovdqa [0x08fcf8e0], xmm0; mov [0x08fcf8f0], esi; mov [0x08fcf8f4], esi`.
            for k in 0..6 {
                table_out.add(k).write(out_val);
            }
        }

        let esi_byte = slot_out.cast::<u8>().read() as u32;
        let obj = tls0.add(0x12A8).cast::<*mut u8>().read();
        let cur_ptr = obj.add(0x12368).cast::<u32>();
        if cur_ptr.read() != esi_byte {
            cur_ptr.write(esi_byte);
            let cmp_val = obj.add(0x123E8).cast::<u32>().read();
            let bit: u64 = if cmp_val != esi_byte { 1 << 25 } else { 0 };
            let flags_ptr = obj.add(0x12520).cast::<u64>();
            let old = flags_ptr.read();
            flags_ptr.write((old & !0x0200_0000u64) | bit);
        }
    }
}

/// Win64 ABI entry point installed at `0x04e55390`.
#[cfg(all(windows, target_arch = "x86_64"))]
unsafe extern "system" fn tls_hoist_hook(val: u32, flag: u8) {
    let base = IMAGE_BASE.load(Ordering::Relaxed);
    let tls_array: *const *mut u8;
    // SAFETY: `gs:[0x58]` is the Windows x64 ThreadLocalStoragePointer slot in TEB.
    // Once `crate::tls::redirect` maps the title as a DLL, the title's static TLS
    // block lives at `title_tls_index()` (not slot 0).
    unsafe {
        std::arch::asm!(
            "mov {}, gs:[0x58]",
            out(reg) tls_array,
            options(nostack, pure, readonly),
        );
        let title_idx = crate::tls::title_tls_index().unwrap_or(0) as usize;
        let slot = tls_array.add(title_idx).read();
        if slot.add(8).read() == 0 {
            let init: unsafe extern "system" fn() = std::mem::transmute(base + TLS_INIT_RVA);
            init();
        }
        let tls0 = tls_array.add(title_idx).read();
        tls_hoist_body(
            tls0,
            (base + TABLE_OR_RVA) as *const u32,
            (base + TABLE_OUT_RVA) as *mut u32,
            val,
            flag,
        );
    }
}

/// Verifies local-site bytes and redirects `0x04e55390` to `tls_hoist_hook`.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<(), &'static str> {
    // SAFETY: caller's promise.
    unsafe {
        super::patch::check_bytes(base, size, FN_START, &FN_ENTRY)?;
        super::patch::check_bytes(base, size, HELPER_A0_TAIL_RVA, &HELPER_A0_TAIL_BYTES)?;
        super::patch::check_bytes(base, size, HELPER_C0_TAIL_RVA, &HELPER_C0_TAIL_BYTES)?;
        super::patch::check_bytes(base, size, HELPER_E0_TAIL_RVA, &HELPER_E0_TAIL_BYTES)?;
        super::patch::check_bytes(base, size, TAIL_RVA, &TAIL_BYTES)?;
        IMAGE_BASE.store(base, Ordering::Relaxed);
        super::patch::replace_entry(
            base,
            size,
            arena,
            FN_START,
            &FN_ENTRY,
            tls_hoist_hook as *const () as usize,
        )?;
    }
    tracing::info!("peng_cpu tls_hoist: replaced 0x04e55390 with single gs:[0x58] TLS hoist");
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn tls_hoist_body_handles_fast_early_out_broadcast_and_flag_bit() {
        let mut tls0 = vec![0u8; 0x1300];
        let mut obj = vec![0u8; 0x12600];
        let mut table_or = [0u32; 512];
        let mut table_out = [0u32; 512];

        // Link tls0+0x12a8 -> obj
        let obj_ptr = obj.as_mut_ptr() as u64;
        tls0[0x12A8..0x12B0].copy_from_slice(&obj_ptr.to_le_bytes());

        // Case 1: all flags 0 -> early return, nothing written.
        table_or[0] = 0x1234_5678;
        unsafe {
            tls_hoist_body(
                tls0.as_mut_ptr(),
                table_or.as_ptr(),
                table_out.as_mut_ptr(),
                0x0000_000A,
                0,
            );
        }
        assert_eq!(table_out[0], 0);

        // Case 2: b1110 == 0 and flag == 1 -> OR, broadcast 6 u32s, update obj state & bit 25.
        obj[0x12368..0x1236C].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        obj[0x123E8..0x123EC].copy_from_slice(&0x0000_0001u32.to_le_bytes());
        obj[0x12520..0x12528].copy_from_slice(&0x0000_0000_0000_0007u64.to_le_bytes());
        unsafe {
            tls_hoist_body(
                tls0.as_mut_ptr(),
                table_or.as_ptr(),
                table_out.as_mut_ptr(),
                0x0000_0003,
                1,
            );
        }
        let want = 0x1234_5678u32 | 0x0000_0003u32;
        for k in 0..6 {
            assert_eq!(table_out[k], want, "broadcast slot {k}");
        }
        let cur = u32::from_le_bytes(obj[0x12368..0x1236C].try_into().unwrap());
        let flags = u64::from_le_bytes(obj[0x12520..0x12528].try_into().unwrap());
        assert_eq!(cur, want & 0xFF);
        assert_eq!(flags, 0x7 | (1 << 25));

        // Case 3: b1110 != 0 -> no broadcast to 0..6, only updates idx.
        tls0[0x1110] = 2;
        tls0[0x1294] = 3; // idx = 5
        tls0[0x07C8] = 1; // helper e0 enabled
        table_or[5] = 0x0000_0000;
        table_out[0] = 0xAAAA_BBBB;
        unsafe {
            tls_hoist_body(
                tls0.as_mut_ptr(),
                table_or.as_ptr(),
                table_out.as_mut_ptr(),
                0x0000_0001,
                0,
            );
        }
        assert_eq!(table_out[0], 0xAAAA_BBBB);
        assert_eq!(table_out[5], 1);
        let cur = u32::from_le_bytes(obj[0x12368..0x1236C].try_into().unwrap());
        let flags = u64::from_le_bytes(obj[0x12520..0x12528].try_into().unwrap());
        assert_eq!(cur, 1);
        // Matches cmp_val (1), so bit 25 is cleared!
        assert_eq!(flags, 0x7);
    }
}
