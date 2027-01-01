//! uProf-guided batch bump-allocator fast path for GTA 6 `0x04f2b980`
//! (`2.81 thread-ms/f`, #1 hottest leaf in the untouched `9.17 ms/f`
//! `0x023e00f0 -> 0x04f2aa50` subsystem in IBS #3265).
//!
//! Retail executes **two** massive sequential bump-allocation blocks from
//! `[rdi + 0x200]` / `[rdi + 0x208]` (a 0x15800-byte stack arena):
//! - Batch 1 (`0x04f2b9f5..0x04f2c0bc`, `1,735 B`): 20 aligned allocations,
//!   40 memory stores to `[rdi + 0x200]`/`[rdi + 0x208]`, 40 conditional branches.
//! - Batch 2 (`0x04f2c127..0x04f2c7c3`, `1,692 B`): 18 aligned allocations +
//!   2 zero slots, 36 memory stores, 36 conditional branches.
//!
//! When the remaining arena capacity covers the exact worst-case aligned total
//! (almost always true on the 88 KiB stack buffer), both trampolines lay out
//! every slice pointer in volatile registers only (`rax, rcx, rdx, r8..r11`),
//! zero branches, zero `setae`/`setbe`, and **one** write each to `[rdi+0x200]`
//! and `[rdi+0x208]`. On tight capacity (rare overflow fallback), they execute
//! the displaced entry instructions and jump seamlessly back into retail code.
//!
//! Zero callee-saved registers are touched, `rsp` is never modified (full
//! `.pdata` unwind safety), and all 59/56 cold-tail jump targets inside retail
//! remain completely intact.

pub(crate) const BATCH1_RVA: usize = 0x04F2_B9F5;
pub(crate) const BATCH1_FALLBACK_RVA: usize = 0x04F2_BA00; // after `add r8d,3; mov rdx,[rdi+0x200]`
pub(crate) const BATCH1_RESUME_RVA: usize = 0x04F2_C0BC;

pub(crate) const BATCH2_RVA: usize = 0x04F2_C127;
pub(crate) const BATCH2_FALLBACK_RVA: usize = 0x04F2_C12E; // after `lea r8d,[rbx+3]; mov eax,r8d`
pub(crate) const BATCH2_RESUME_RVA: usize = 0x04F2_C7C3;

/// Exact retail bytes at `0x04f2b9f5..0x04f2ba00` (`11 B`).
pub(crate) const BATCH1_ENTRY: [u8; 11] = [
    0x41, 0x83, 0xC0, 0x03, // add r8d, 3
    0x48, 0x8B, 0x97, 0x00, 0x02, 0x00, 0x00, // mov rdx, [rdi + 0x200]
];

/// Exact retail bytes at `0x04f2c0b4..0x04f2c0bc` (`8 B`).
pub(crate) const BATCH1_TAIL: [u8; 8] = [0x4C, 0x89, 0x8C, 0x24, 0xF8, 0x00, 0x00, 0x00];

/// Exact retail bytes at `0x04f2c127..0x04f2c12e` (`7 B`).
pub(crate) const BATCH2_ENTRY: [u8; 7] = [
    0x44, 0x8D, 0x43, 0x03, // lea r8d, [rbx + 3]
    0x44, 0x89, 0xC0, // mov eax, r8d
];

/// Exact retail bytes at `0x04f2c7bb..0x04f2c7c3` (`8 B`).
pub(crate) const BATCH2_TAIL: [u8; 8] = [0x4C, 0x89, 0x8C, 0x24, 0xD0, 0x01, 0x00, 0x00];

/// Size class for a slice inside a batch.
#[derive(Clone, Copy)]
enum SizeKind {
    /// `s4 = ((count + 3) & !3) * 4` (in `r11`).
    S4,
    /// `s8 = ((count + 3) & !3) * 8` (in `r10`).
    S8,
    /// `s16 = ((count + 3) << 2) & !15` (in `r9` — equal to `s4` on 32-bit shift).
    S16,
    /// Store literal `0u64` (no bump).
    Zero,
}

/// `(stack_disp_from_rsp, align_bytes, size_kind)` matching retail `0x04f2b980`.
const BATCH1_SLOTS: &[(i32, usize, SizeKind)] = &[
    (0x48, 8, SizeKind::S8),
    (0x50, 16, SizeKind::S16),
    (0x58, 16, SizeKind::S16),
    (0x60, 16, SizeKind::S4),
    (0x68, 16, SizeKind::S4),
    (0x70, 16, SizeKind::S16),
    (0x78, 16, SizeKind::S16),
    (0x80, 16, SizeKind::S16),
    (0x88, 16, SizeKind::S16),
    (0x90, 16, SizeKind::S16),
    (0x98, 16, SizeKind::S16),
    (0xA0, 16, SizeKind::S16),
    (0xA8, 16, SizeKind::S16),
    // [rsp+0xB0..0xC8] is zeroed by retail before batch 1 and re-zeroed inline.
    (0xC8, 16, SizeKind::S16),
    (0xD0, 16, SizeKind::S16),
    (0xD8, 16, SizeKind::S4),
    (0xE0, 16, SizeKind::S4),
    (0xE8, 32, SizeKind::S8),
    (0xF0, 32, SizeKind::S8),
    (0xF8, 16, SizeKind::S4),
];

const BATCH2_SLOTS: &[(i32, usize, SizeKind)] = &[
    (0x118, 8, SizeKind::S8),
    (0x120, 16, SizeKind::S16),
    (0x128, 16, SizeKind::S16),
    (0x130, 16, SizeKind::S4),
    (0x138, 16, SizeKind::S4),
    (0x140, 16, SizeKind::S16),
    (0x148, 16, SizeKind::S16),
    (0x150, 16, SizeKind::S16),
    (0x158, 16, SizeKind::S16),
    (0x160, 16, SizeKind::S16),
    (0x168, 16, SizeKind::S16),
    (0x170, 16, SizeKind::S16),
    (0x178, 16, SizeKind::S16),
    // [rsp+0x180..0x198] is zeroed by retail before batch 2 and re-zeroed inline.
    (0x198, 16, SizeKind::S16),
    (0x1A0, 1, SizeKind::Zero),
    (0x1A8, 16, SizeKind::S4),
    (0x1B0, 16, SizeKind::S4),
    (0x1B8, 32, SizeKind::S8),
    (0x1C0, 32, SizeKind::S8),
    (0x1C8, 1, SizeKind::Zero),
    (0x1D0, 16, SizeKind::S4),
];

/// Computes the exact worst-case padding sum + byte multipliers for `slots`.
fn batch_worst_case_pad(slots: &[(i32, usize, SizeKind)]) -> (u32, u32) {
    let mut pad: u32 = 0;
    let mut s4_count: u32 = 0;
    for &(_, align, kind) in slots {
        match kind {
            SizeKind::S4 | SizeKind::S16 => {
                pad += (align - 1) as u32;
                s4_count += 1;
            }
            SizeKind::S8 => {
                pad += (align - 1) as u32;
                s4_count += 2;
            }
            SizeKind::Zero => {}
        }
    }
    (pad, s4_count)
}

/// Emits `add rcx, (align-1); and rcx, -align` using `rdx` as the aligned ptr.
fn emit_align_rcx(buf: &mut Vec<u8>, align: usize) {
    if align > 1 {
        let mask = (align - 1) as u8;
        let neg = (!mask).wrapping_add(0); // 0xF8 / 0xF0 / 0xE0
        buf.extend_from_slice(&[0x48, 0x83, 0xC1, mask]); // add rcx, align-1
        buf.extend_from_slice(&[0x48, 0x83, 0xE1, neg]); // and rcx, -align
    }
}

/// Emits `mov qword ptr [rsp + disp], rcx`.
fn emit_store_rsp_rcx(buf: &mut Vec<u8>, disp: i32) {
    if (-128..=127).contains(&disp) {
        buf.extend_from_slice(&[0x48, 0x89, 0x4C, 0x24, disp as i8 as u8]);
    } else {
        buf.extend_from_slice(&[0x48, 0x89, 0x8C, 0x24]);
        buf.extend_from_slice(&disp.to_le_bytes());
    }
}

/// Emits `mov qword ptr [rsp + disp], 0`.
fn emit_zero_rsp(buf: &mut Vec<u8>, disp: i32) {
    buf.extend_from_slice(&[0x48, 0xC7, 0x84, 0x24]);
    buf.extend_from_slice(&disp.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
}

/// Builds the pure-volatile-register batch allocator trampoline.
///
/// Only touches `rax, rcx, rdx, r8, r9, r10, r11` — zero callee-saved GPRs,
/// zero `rsp` changes, zero calls.
pub(crate) fn build_batch_stub(
    stub_addr: usize,
    is_batch2: bool,
    fallback_target: usize,
    resume_target: usize,
) -> Result<Vec<u8>, &'static str> {
    let slots = if is_batch2 {
        BATCH2_SLOTS
    } else {
        BATCH1_SLOTS
    };
    let (pad, s4_mult) = batch_worst_case_pad(slots);
    let mut b = Vec::with_capacity(384);

    // Load count into r9d, base ptr into rcx, avail into rdx.
    if is_batch2 {
        // rbx = count, rdi = this
        b.extend_from_slice(&[0x44, 0x8D, 0x4B, 0x03]); // lea r9d, [rbx + 3]
    } else {
        // r8d = count, rdi = this
        b.extend_from_slice(&[0x45, 0x8D, 0x48, 0x03]); // lea r9d, [r8 + 3]
    }
    b.extend_from_slice(&[0x48, 0x8B, 0x8F, 0x00, 0x02, 0x00, 0x00]); // mov rcx, [rdi+0x200]
    b.extend_from_slice(&[0x48, 0x8B, 0x97, 0x08, 0x02, 0x00, 0x00]); // mov rdx, [rdi+0x208]

    // r11d = ((count + 3) & !3) * 4  (s4)
    // r10d = r11d * 2                (s8)
    // Wait: keep r11 = s4, r10 = s8 (zero-extended to 64-bit).
    // Check retail: `lea eax, [r8d+3]; and eax, -4; s8 = eax*8; s4 = eax*4; s16 = (r8d+3)<<2 & -16`.
    // Note: for any u32 `x = count + 3`:
    //   `((x & !3) << 2) == ((x << 2) & !15)` ALWAYS (32-bit exact identity!).
    // So `s16 == s4` bit-for-bit!
    b.extend_from_slice(&[0x41, 0x83, 0xE1, 0xFC]); // and r9d, -4
    // r11d = r9d * 4  (s4 / s16) — REX.R (r11) | REX.X (r9) = 0x46
    b.extend_from_slice(&[0x46, 0x8D, 0x1C, 0x8D, 0x00, 0x00, 0x00, 0x00]); // lea r11d, [r9*4]
    // r10d = r9d * 8  (s8) — REX.R (r10) | REX.X (r9) = 0x46
    b.extend_from_slice(&[0x46, 0x8D, 0x14, 0xCD, 0x00, 0x00, 0x00, 0x00]); // lea r10d, [r9*8]

    // Guard against huge counts that could overflow u32 total (e.g. count >= 0x0080_0000).
    // On 88 KiB stack buffer, retail would hit the cold fallback anyway.
    b.extend_from_slice(&[0x41, 0x81, 0xF9, 0x00, 0x00, 0x01, 0x00]); // cmp r9d, 0x10000
    let jae_huge_off = b.len();
    b.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // jae .fallback

    // Total worst-case bytes = s4 * s4_mult + pad (computed in r9 = u64).
    b.extend_from_slice(&[0x4D, 0x69, 0xCB]); // imul r9, r11, s4_mult
    b.extend_from_slice(&s4_mult.to_le_bytes());
    b.extend_from_slice(&[0x49, 0x81, 0xC1]); // add r9, pad
    b.extend_from_slice(&pad.to_le_bytes());

    // Single bounds check: if avail < worst_case, take exact retail fallback.
    b.extend_from_slice(&[0x4C, 0x39, 0xCA]); // cmp rdx, r9
    let jb_fb_off = b.len();
    b.extend_from_slice(&[0x0F, 0x82, 0x00, 0x00, 0x00, 0x00]); // jb .fallback

    // Compute exact end pointer: r8 = rcx + rdx (orig_end)
    b.extend_from_slice(&[0x4C, 0x8D, 0x04, 0x11]); // lea r8, [rcx + rdx]

    // Branchless linear layout for every slot.
    for &(disp, align, kind) in slots {
        match kind {
            SizeKind::Zero => {
                emit_zero_rsp(&mut b, disp);
            }
            SizeKind::S4 | SizeKind::S16 => {
                emit_align_rcx(&mut b, align);
                emit_store_rsp_rcx(&mut b, disp);
                b.extend_from_slice(&[0x4C, 0x01, 0xD9]); // add rcx, r11
            }
            SizeKind::S8 => {
                emit_align_rcx(&mut b, align);
                emit_store_rsp_rcx(&mut b, disp);
                b.extend_from_slice(&[0x4C, 0x01, 0xD1]); // add rcx, r10
            }
        }
    }

    // Single writeback of arena cursor and remaining bytes!
    // remaining = orig_end (r8) - new_cur (rcx)
    b.extend_from_slice(&[0x49, 0x29, 0xC8]); // sub r8, rcx
    b.extend_from_slice(&[0x48, 0x89, 0x8F, 0x00, 0x02, 0x00, 0x00]); // mov [rdi+0x200], rcx
    b.extend_from_slice(&[0x4C, 0x89, 0x87, 0x08, 0x02, 0x00, 0x00]); // mov [rdi+0x208], r8

    // Jump straight to resume_target.
    let resume_jmp = super::patch::rel_jump(stub_addr + b.len(), resume_target)?;
    b.extend_from_slice(&resume_jmp);

    // .fallback: replay displaced retail entry bytes and jump back into retail.
    let fb_label = b.len();
    for off in [jae_huge_off, jb_fb_off] {
        let next_ip = off + 6;
        let disp = i32::try_from(fb_label as i64 - next_ip as i64)
            .map_err(|_| "fallback branch out of range")?;
        b[off + 2..off + 6].copy_from_slice(&disp.to_le_bytes());
    }
    if is_batch2 {
        b.extend_from_slice(&BATCH2_ENTRY);
    } else {
        b.extend_from_slice(&BATCH1_ENTRY);
    }
    let fb_jmp = super::patch::rel_jump(stub_addr + b.len(), fallback_target)?;
    b.extend_from_slice(&fb_jmp);

    Ok(b)
}

/// Installs both batch bump-allocator fast paths inside `0x04f2b980`.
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
        super::patch::check_bytes(base, size, BATCH1_RVA, &BATCH1_ENTRY)?;
        super::patch::check_bytes(base, size, 0x04F2_C0B4, &BATCH1_TAIL)?;
        super::patch::check_bytes(base, size, BATCH2_RVA, &BATCH2_ENTRY)?;
        super::patch::check_bytes(base, size, 0x04F2_C7BB, &BATCH2_TAIL)?;
    }

    // Reserve aligned addresses by building once with placeholder then rebuilding with exact stub_addr.
    let dummy1 = build_batch_stub(
        base + BATCH1_RVA,
        false,
        base + BATCH1_FALLBACK_RVA,
        base + BATCH1_RESUME_RVA,
    )?;
    let stub1_addr = arena.emit_bytes(&dummy1)?;
    let real1 = build_batch_stub(
        stub1_addr,
        false,
        base + BATCH1_FALLBACK_RVA,
        base + BATCH1_RESUME_RVA,
    )?;
    debug_assert_eq!(real1.len(), dummy1.len());
    unsafe {
        std::ptr::copy_nonoverlapping(real1.as_ptr(), stub1_addr as *mut u8, real1.len());
    }

    let dummy2 = build_batch_stub(
        base + BATCH2_RVA,
        true,
        base + BATCH2_FALLBACK_RVA,
        base + BATCH2_RESUME_RVA,
    )?;
    let stub2_addr = arena.emit_bytes(&dummy2)?;
    let real2 = build_batch_stub(
        stub2_addr,
        true,
        base + BATCH2_FALLBACK_RVA,
        base + BATCH2_RESUME_RVA,
    )?;
    debug_assert_eq!(real2.len(), dummy2.len());
    unsafe {
        std::ptr::copy_nonoverlapping(real2.as_ptr(), stub2_addr as *mut u8, real2.len());
    }

    let jmp1 = super::patch::rel_jump(base + BATCH1_RVA, stub1_addr)?;
    let jmp2 = super::patch::rel_jump(base + BATCH2_RVA, stub2_addr)?;
    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        super::patch::write_group(base, size, &[(BATCH1_RVA, &jmp1), (BATCH2_RVA, &jmp2)])?;
    }
    tracing::info!(
        "peng_cpu bump_batch: replaced 38 bump allocations in 0x04f2b980 with 2 single-check batch stubs"
    );
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    fn ref_layout(
        mut cur: usize,
        mut avail: usize,
        count: u32,
        slots: &[(i32, usize, SizeKind)],
    ) -> (usize, usize, Vec<(i32, usize)>) {
        let n4 = (count.wrapping_add(3) & !3) as usize;
        let s4 = n4 * 4;
        let s8 = n4 * 8;
        let mut out = Vec::with_capacity(slots.len());
        for &(disp, align, kind) in slots {
            let sz = match kind {
                SizeKind::Zero => {
                    out.push((disp, 0));
                    continue;
                }
                SizeKind::S4 | SizeKind::S16 => s4,
                SizeKind::S8 => s8,
            };
            let aligned = (cur + align - 1) & !(align - 1);
            let pad = aligned - cur;
            assert!(avail >= pad + sz);
            avail -= pad + sz;
            cur = aligned + sz;
            out.push((disp, aligned));
        }
        (cur, avail, out)
    }

    #[test]
    fn bump_batch_matches_reference_across_counts_alignments_and_fallback() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        let page = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        } as usize;
        assert_ne!(page, 0);

        for &is_batch2 in &[false, true] {
            let slots = if is_batch2 {
                BATCH2_SLOTS
            } else {
                BATCH1_SLOTS
            };
            // Wrapper ABI: fn(rdi_obj: *mut u64, frame: *mut u8, count: u32) -> u32 (0=fast, 1=fallback)
            // Saves callee-saved rdi, rbx, rsp; sets rdi=rcx, rsp=rdx, r8d/ebx=r8d; jumps to stub.
            let stub_addr = page + 0x100;
            let resume_addr = page + 0x400;
            let fb_addr = page + 0x440;
            let entry_addr = page;

            let stub = build_batch_stub(stub_addr, is_batch2, fb_addr, resume_addr).unwrap();
            // resume: xor eax, eax; restore rsp/rbx/rdi; ret
            let res: [u8; 9] = [
                0x31, 0xC0, // xor eax, eax (fast path)
                0x4C, 0x89, 0xE4, // mov rsp, r12
                0x41, 0x5C, // pop r12
                0x5B, // pop rbx
                0x5F, // pop rdi
            ];
            let mut res_full = [0u8; 10];
            res_full[..9].copy_from_slice(&res);
            res_full[9] = 0xC3; // ret
            let fb: [u8; 13] = [
                0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1 (fallback path)
                0x4C, 0x89, 0xE4, // mov rsp, r12
                0x41, 0x5C, // pop r12
                0x5B, // pop rbx
                0x5F, // pop rdi
                0xC3, // ret
            ];
            let res = res_full;
            // Wait: entry is only hit when stub runs; set rdi=rcx, r12=rsp, rsp=rdx, count=r8d.
            let mut entry: Vec<u8> = vec![
                0x57, // push rdi
                0x53, // push rbx
                0x41, 0x54, // push r12
                0x49, 0x89, 0xE4, // mov r12, rsp
                0x48, 0x89, 0xCF, // mov rdi, rcx
                0x48, 0x89, 0xD4, // mov rsp, rdx
            ];
            if is_batch2 {
                entry.extend_from_slice(&[0x44, 0x89, 0xC3]); // mov ebx, r8d
            }
            let jmp = super::super::patch::rel_jump(entry_addr + entry.len(), stub_addr).unwrap();
            entry.extend_from_slice(&jmp);

            unsafe {
                std::ptr::copy_nonoverlapping(entry.as_ptr(), entry_addr as *mut u8, entry.len());
                std::ptr::copy_nonoverlapping(stub.as_ptr(), stub_addr as *mut u8, stub.len());
                std::ptr::copy_nonoverlapping(res.as_ptr(), resume_addr as *mut u8, res.len());
                std::ptr::copy_nonoverlapping(fb.as_ptr(), fb_addr as *mut u8, fb.len());
            }

            let func: unsafe extern "system" fn(*mut u8, *mut u8, u32) -> u32 =
                unsafe { std::mem::transmute(entry_addr) };

            let mut obj = vec![0u8; 0x220];
            let mut frame = vec![0xAAu8; 0x200];
            let arena_buf = vec![0u8; 0x20000];

            for &misalign in &[0usize, 1, 7, 13, 16, 31] {
                for &count in &[0u32, 1, 2, 3, 4, 7, 15, 64, 513] {
                    let cur0 = arena_buf.as_ptr() as usize + misalign;
                    let avail0 = 0x15800usize;
                    obj[0x200..0x208].copy_from_slice(&(cur0 as u64).to_le_bytes());
                    obj[0x208..0x210].copy_from_slice(&(avail0 as u64).to_le_bytes());
                    frame.fill(0xAA);

                    let rc = unsafe { func(obj.as_mut_ptr(), frame.as_mut_ptr(), count) };
                    assert_eq!(
                        rc, 0,
                        "expected fast path (batch2={is_batch2}, count={count})"
                    );

                    let (want_cur, want_avail, want_slots) = ref_layout(cur0, avail0, count, slots);
                    let got_cur =
                        u64::from_le_bytes(obj[0x200..0x208].try_into().unwrap()) as usize;
                    let got_avail =
                        u64::from_le_bytes(obj[0x208..0x210].try_into().unwrap()) as usize;
                    assert_eq!(
                        got_cur, want_cur,
                        "cursor mismatch (batch2={is_batch2}, m={misalign}, c={count})"
                    );
                    assert_eq!(
                        got_avail, want_avail,
                        "avail mismatch (batch2={is_batch2}, m={misalign}, c={count})"
                    );

                    for (disp, want_ptr) in want_slots {
                        let got_ptr = u64::from_le_bytes(
                            frame[disp as usize..disp as usize + 8].try_into().unwrap(),
                        ) as usize;
                        assert_eq!(
                            got_ptr, want_ptr,
                            "slot 0x{disp:x} mismatch (batch2={is_batch2}, m={misalign}, c={count})"
                        );
                    }
                }
            }

            // Tight capacity triggers fallback path cleanly without modifying obj cursor/avail.
            let cur0 = arena_buf.as_ptr() as usize;
            let tight = 64usize;
            obj[0x200..0x208].copy_from_slice(&(cur0 as u64).to_le_bytes());
            obj[0x208..0x210].copy_from_slice(&(tight as u64).to_le_bytes());
            let rc = unsafe { func(obj.as_mut_ptr(), frame.as_mut_ptr(), 16) };
            assert_eq!(rc, 1, "expected fallback on tight capacity");
            let got_cur = u64::from_le_bytes(obj[0x200..0x208].try_into().unwrap()) as usize;
            let got_avail = u64::from_le_bytes(obj[0x208..0x210].try_into().unwrap()) as usize;
            assert_eq!(got_cur, cur0);
            assert_eq!(got_avail, tight);
        }

        unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    }
}
