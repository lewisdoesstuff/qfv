//! uProf-guided `gs:[0x58]` TLS hoist for GTA 6 skeletal/transform node runner
//! `0x0395d660..0x0395d7b4` (hot callee of `0x0395d500`, `2.20 thread-ms/f`
//! under `0x0256fa70` in IBS #3265), plus `prefetchw` lookahead in
//! `0x0395d500`'s child `lock dec word ptr [rdx + 0x1fe]` loop (`0x0395d5b2`).
//!
//! Retail `0x0395d660` (`340 B`) executes **up to 5 `mov rax, gs:[0x58]` reads
//! and 3 redundant `cmp byte [tls_slot + 8], 0` init checks** on every single
//! skeletal node in the DAG! Hoisting `gs:[0x58]` once (same pattern as
//! `peng_cpu::tls_hoist`) cuts that down to 1× while preserving exact semantics.
//!
//! In `0x0395d500`'s child-decrement loop (`0x0395d5b2..0x0395d5c2`), we also
//! issue `prefetchw` for the next child pointer (`[rsi + rcx + 0x180]`) before
//! the `lock dec word ptr [rdx + 0x1fe]`, hiding L3/DRAM RFO latency.

use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) const FN_START: usize = 0x0395_D660;
pub(crate) const ARRAY_BASE_RVA: usize = 0x0909_0798;
pub(crate) const SENTINEL_RVA: usize = 0x0909_07A0;
pub(crate) const FLOAT_CONST_RVA: usize = 0x06BD_1664;
pub(crate) const FLAG_BYTE_RVA: usize = 0x0909_0778;
pub(crate) const COUNTER_RVA: usize = 0x0909_077C;

pub(crate) const CALL_INIT_OBJ_RVA: usize = 0x04ED_3140;
pub(crate) const CALL_TLS_INIT_RVA: usize = 0x055D_B994;
pub(crate) const CALL_UPDATE_NODE_RVA: usize = 0x03BE_2840;
pub(crate) const CALL_POST_OBJ_RVA: usize = 0x04EA_4DA0;

pub(crate) const CHILD_LOOP_RVA: usize = 0x0395_D5B2;
pub(crate) const CHILD_LOOP_RESUME_RVA: usize = 0x0395_D5C2;

/// Non-relocated prologue bytes of `0x0395d660..0x0395d667` (`7 B`).
pub(crate) const SKEL_NODE_ENTRY: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20];

/// Non-relocated mid bytes at `0x0395d676..0x0395d687` (`17 B`).
pub(crate) const SKEL_NODE_MID: [u8; 17] = [
    0xC6, 0x83, 0x25, 0x0B, 0x00, 0x00, 0x01, 0x80, 0x89, 0x04, 0x02, 0x00, 0x00, 0x04, 0x0F, 0xB7,
    0x81,
];

/// Non-relocated tail bytes at `0x0395d74b..0x0395d75b` (`16 B`).
pub(crate) const SKEL_NODE_TAIL: [u8; 16] = [
    0x80, 0x3D, 0x26, 0x30, 0x73, 0x05, 0x01, 0x75, 0x09, 0xF0, 0xFF, 0x05, 0x21, 0x30, 0x73, 0x05,
];

/// Exact retail bytes of `0x0395d5b2..0x0395d5c2` (`16 B`).
pub(crate) const CHILD_LOOP_BYTES: [u8; 16] = [
    0x48, 0x8B, 0x94, 0x0E, 0x78, 0x01, 0x00, 0x00, // mov rdx, [rsi + rcx + 0x178]
    0x66, 0xF0, 0xFF, 0x8A, 0xFE, 0x01, 0x00, 0x00, // lock dec word ptr [rdx + 0x1fe]
];

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

/// Core hoisted body (also directly unit-testable with fake pointers & callbacks).
///
/// # Safety
/// All pointers and function pointers must match retail `0x0395d660` invariants.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) unsafe fn skel_node_hoist_body(
    node: *mut u8,
    tls0: *mut u8,
    array_base: *const u8,
    sentinel: *mut u8,
    float_const: f32,
    flag_byte: *const u8,
    counter: *const std::sync::atomic::AtomicU32,
    init_obj: unsafe extern "system" fn(*mut u8),
    update_node: unsafe extern "system" fn(*mut u8, f32),
    post_obj: unsafe extern "system" fn(*mut u8),
) {
    // SAFETY: caller guarantees valid pointers matching retail layout.
    unsafe {
        tls0.add(0xB25).write(1);
        let flags_ptr = node.add(0x204);
        flags_ptr.write(flags_ptr.read() | 4);

        let idx = node.add(0x1FA).cast::<u16>().read();
        let rdi: *mut u8;
        if idx != 0xFFFF {
            let elem = array_base.add(idx as usize * 0x118).cast_mut();
            if elem.add(0x108).cast::<*mut u8>().read().is_null() {
                init_obj(elem);
            }
            tls0.add(0x1400).cast::<*mut u8>().write(elem);
            rdi = elem.add(0x108).cast::<*mut u8>().read();
        } else {
            tls0.add(0x1400).cast::<*mut u8>().write(sentinel);
            rdi = std::ptr::null_mut();
        }

        if (flags_ptr.read() & 2) == 0 {
            update_node(node, float_const);
        }

        if flag_byte.read() == 1 {
            (*counter).fetch_add(1, Ordering::SeqCst);
        } else if !rdi.is_null() {
            post_obj(rdi);
        }

        tls0.add(0xB25).write(0);
        tls0.add(0x1400)
            .cast::<*mut u8>()
            .write(std::ptr::null_mut());
    }
}

/// Win64 ABI entry point installed at `0x0395d660`.
#[cfg(all(windows, target_arch = "x86_64"))]
unsafe extern "system" fn skel_node_hoist_hook(node: *mut u8) {
    let base = IMAGE_BASE.load(Ordering::Relaxed);
    let tls_array: *const *mut u8;
    // SAFETY: `gs:[0x58]` is the Windows x64 ThreadLocalStoragePointer in TEB.
    unsafe {
        std::arch::asm!(
            "mov {}, gs:[0x58]",
            out(reg) tls_array,
            options(nostack, pure, readonly),
        );
        let title_idx = crate::tls::title_tls_index().unwrap_or(0) as usize;
        let slot = tls_array.add(title_idx).read();
        if slot.add(8).read() == 0 {
            let init: unsafe extern "system" fn() = std::mem::transmute(base + CALL_TLS_INIT_RVA);
            init();
        }
        let tls0 = tls_array.add(title_idx).read();
        let array_base = ((base + ARRAY_BASE_RVA) as *const *const u8).read();
        let sentinel = (base + SENTINEL_RVA) as *mut u8;
        let float_const = ((base + FLOAT_CONST_RVA) as *const f32).read();
        let flag_byte = (base + FLAG_BYTE_RVA) as *const u8;
        let counter = (base + COUNTER_RVA) as *const std::sync::atomic::AtomicU32;
        let init_obj: unsafe extern "system" fn(*mut u8) =
            std::mem::transmute(base + CALL_INIT_OBJ_RVA);
        let update_node: unsafe extern "system" fn(*mut u8, f32) =
            std::mem::transmute(base + CALL_UPDATE_NODE_RVA);
        let post_obj: unsafe extern "system" fn(*mut u8) =
            std::mem::transmute(base + CALL_POST_OBJ_RVA);
        skel_node_hoist_body(
            node,
            tls0,
            array_base,
            sentinel,
            float_const,
            flag_byte,
            counter,
            init_obj,
            update_node,
            post_obj,
        );
    }
}

/// Builds the `prefetchw` trampoline for `0x0395d5b2..0x0395d5c2`:
/// ```asm
/// mov rdx, [rsi + rcx + 0x178]
/// lea r8,  [rcx + 8]
/// cmp r8,  rax
/// jae .no_pf
/// mov r8,  [rsi + rcx + 0x180]
/// prefetchw byte ptr [r8 + 0x1fe]
/// .no_pf:
/// lock dec word ptr [rdx + 0x1fe]
/// jmp 0x0395d5c2
/// ```
/// Only clobbers `r8` (immediately overwritten at `0x0395d5c4` before use).
pub(crate) fn build_child_prefetch_stub(
    stub_addr: usize,
    resume_addr: usize,
) -> Result<Vec<u8>, &'static str> {
    let mut b = Vec::with_capacity(48);
    // mov rdx, [rsi + rcx + 0x178]
    b.extend_from_slice(&[0x48, 0x8B, 0x94, 0x0E, 0x78, 0x01, 0x00, 0x00]);
    // lea r8, [rcx + 8]
    b.extend_from_slice(&[0x4C, 0x8D, 0x41, 0x08]);
    // cmp r8, rax
    b.extend_from_slice(&[0x49, 0x39, 0xC0]);
    // jae .no_pf (16 B forward: 8 + 8)
    b.extend_from_slice(&[0x73, 0x10]);
    // mov r8, [rsi + rcx + 0x180]
    b.extend_from_slice(&[0x4C, 0x8B, 0x84, 0x0E, 0x80, 0x01, 0x00, 0x00]);
    // prefetchw byte ptr [r8 + 0x1fe]  (41 0F 0D 88 FE 01 00 00)
    b.extend_from_slice(&[0x41, 0x0F, 0x0D, 0x88, 0xFE, 0x01, 0x00, 0x00]);
    // .no_pf:
    // lock dec word ptr [rdx + 0x1fe]
    b.extend_from_slice(&[0x66, 0xF0, 0xFF, 0x8A, 0xFE, 0x01, 0x00, 0x00]);
    let jmp = super::patch::rel_jump(stub_addr + b.len(), resume_addr)?;
    b.extend_from_slice(&jmp);
    Ok(b)
}

/// Installs the `0x0395d660` TLS hoist and `0x0395d5b2` child `prefetchw`.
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
        super::patch::check_bytes(base, size, FN_START, &SKEL_NODE_ENTRY)?;
        super::patch::check_bytes(base, size, 0x0395_D676, &SKEL_NODE_MID)?;
        super::patch::check_bytes(base, size, 0x0395_D74B, &SKEL_NODE_TAIL)?;
        super::patch::check_bytes(base, size, CHILD_LOOP_RVA, &CHILD_LOOP_BYTES)?;

        IMAGE_BASE.store(base, Ordering::Relaxed);
        super::patch::replace_entry(
            base,
            size,
            arena,
            FN_START,
            &SKEL_NODE_ENTRY,
            skel_node_hoist_hook as *const () as usize,
        )?;

        let dummy = build_child_prefetch_stub(base + CHILD_LOOP_RVA, base + CHILD_LOOP_RESUME_RVA)?;
        let stub_addr = arena.emit_bytes(&dummy)?;
        let real = build_child_prefetch_stub(stub_addr, base + CHILD_LOOP_RESUME_RVA)?;
        debug_assert_eq!(real.len(), dummy.len());
        std::ptr::copy_nonoverlapping(real.as_ptr(), stub_addr as *mut u8, real.len());
        let jmp = super::patch::rel_jump(base + CHILD_LOOP_RVA, stub_addr)?;
        super::patch::write_group(base, size, &[(CHILD_LOOP_RVA, &jmp)])?;
    }
    tracing::info!(
        "peng_cpu skel_tls_hoist: hoisted 0x0395d660 gs:[0x58] (5x->1x) + 0x0395d5b2 child prefetchw"
    );
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, AtomicUsize};

    static INIT_CALLS: AtomicUsize = AtomicUsize::new(0);
    static UPDATE_CALLS: AtomicUsize = AtomicUsize::new(0);
    static POST_CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn fake_init(ptr: *mut u8) {
        INIT_CALLS.fetch_add(1, Ordering::Relaxed);
        unsafe {
            ptr.add(0x108).cast::<u64>().write(0xCAFE_0000);
        }
    }
    unsafe extern "system" fn fake_update(_node: *mut u8, v: f32) {
        assert_eq!(v, 1.5);
        UPDATE_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    unsafe extern "system" fn fake_post(ptr: *mut u8) {
        assert_eq!(ptr as usize, 0xCAFE_0000);
        POST_CALLS.fetch_add(1, Ordering::Relaxed);
    }

    #[test]
    fn skel_node_hoist_body_matches_all_branches() {
        INIT_CALLS.store(0, Ordering::Relaxed);
        UPDATE_CALLS.store(0, Ordering::Relaxed);
        POST_CALLS.store(0, Ordering::Relaxed);

        let mut node = vec![0u8; 0x220];
        let mut tls0 = vec![0u8; 0x1500];
        let array = vec![0u8; 0x118 * 2];
        let mut sentinel = [0u8; 16];
        let mut flag = 0u8;
        let counter = AtomicU32::new(7);

        // Case 1: idx == 0xFFFF -> sentinel, flag_byte == 0, rdi == null -> no post_obj.
        node[0x1FA..0x1FC].copy_from_slice(&0xFFFFu16.to_le_bytes());
        unsafe {
            skel_node_hoist_body(
                node.as_mut_ptr(),
                tls0.as_mut_ptr(),
                array.as_ptr(),
                sentinel.as_mut_ptr(),
                1.5,
                &flag,
                &counter,
                fake_init,
                fake_update,
                fake_post,
            );
        }
        assert_eq!(node[0x204], 4);
        assert_eq!(tls0[0xB25], 0);
        assert_eq!(
            u64::from_le_bytes(tls0[0x1400..0x1408].try_into().unwrap()),
            0
        );
        assert_eq!(INIT_CALLS.load(Ordering::Relaxed), 0);
        assert_eq!(UPDATE_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(POST_CALLS.load(Ordering::Relaxed), 0);
        assert_eq!(counter.load(Ordering::Relaxed), 7);

        // Case 2: idx == 1, elem+0x108 == 0 -> calls init_obj, then post_obj; bit 2 already set -> skips update.
        node[0x1FA..0x1FC].copy_from_slice(&1u16.to_le_bytes());
        node[0x204] = 2;
        unsafe {
            skel_node_hoist_body(
                node.as_mut_ptr(),
                tls0.as_mut_ptr(),
                array.as_ptr(),
                sentinel.as_mut_ptr(),
                1.5,
                &flag,
                &counter,
                fake_init,
                fake_update,
                fake_post,
            );
        }
        assert_eq!(node[0x204], 6);
        assert_eq!(INIT_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(UPDATE_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(POST_CALLS.load(Ordering::Relaxed), 1);

        // Case 3: flag_byte == 1 -> atomic increment instead of post_obj.
        flag = 1;
        unsafe {
            skel_node_hoist_body(
                node.as_mut_ptr(),
                tls0.as_mut_ptr(),
                array.as_ptr(),
                sentinel.as_mut_ptr(),
                1.5,
                &flag,
                &counter,
                fake_init,
                fake_update,
                fake_post,
            );
        }
        assert_eq!(counter.load(Ordering::Relaxed), 8);
        assert_eq!(POST_CALLS.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn child_prefetch_stub_decrements_and_handles_last_element() {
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

        let entry_addr = page;
        let stub_addr = page + 0x100;
        let resume_addr = page + 0x200;
        let stub = build_child_prefetch_stub(stub_addr, resume_addr).unwrap();
        // Wrapper: fn(rsi_node: *mut u8, rcx_off: usize, rax_end: usize) -> u32 (1 if ZF=1 else 0)
        let mut entry = vec![
            0x56, // push rsi
            0x48, 0x89, 0xCE, // mov rsi, rcx
            0x48, 0x89, 0xD1, // mov rcx, rdx
            0x4C, 0x89, 0xC0, // mov rax, r8
        ];
        entry.extend_from_slice(
            &super::super::patch::rel_jump(entry_addr + entry.len(), stub_addr).unwrap(),
        );
        let resume: [u8; 9] = [
            0x0F, 0x94, 0xC0, // sete al
            0x0F, 0xB6, 0xC0, // movzx eax, al
            0x5E, // pop rsi
            0xC3, // ret
            0,
        ];

        unsafe {
            std::ptr::copy_nonoverlapping(entry.as_ptr(), entry_addr as *mut u8, entry.len());
            std::ptr::copy_nonoverlapping(stub.as_ptr(), stub_addr as *mut u8, stub.len());
            std::ptr::copy_nonoverlapping(resume.as_ptr(), resume_addr as *mut u8, 8);
        }

        let func: unsafe extern "system" fn(*mut u8, usize, usize) -> u32 =
            unsafe { std::mem::transmute(entry_addr) };

        let mut c0 = vec![0u8; 0x200];
        let mut c1 = vec![0u8; 0x200];
        c0[0x1FE..0x200].copy_from_slice(&2u16.to_le_bytes());
        c1[0x1FE..0x200].copy_from_slice(&1u16.to_le_bytes());

        let mut parent = vec![0u8; 0x200];
        parent[0x178..0x180].copy_from_slice(&(c0.as_mut_ptr() as u64).to_le_bytes());
        parent[0x180..0x188].copy_from_slice(&(c1.as_mut_ptr() as u64).to_le_bytes());

        // First element (prefetches c1), decrements c0: 2 -> 1 (ZF=0).
        assert_eq!(unsafe { func(parent.as_mut_ptr(), 0, 16) }, 0);
        assert_eq!(u16::from_le_bytes(c0[0x1FE..0x200].try_into().unwrap()), 1);

        // Last element (no prefetch past end), decrements c1: 1 -> 0 (ZF=1).
        assert_eq!(unsafe { func(parent.as_mut_ptr(), 8, 16) }, 1);
        assert_eq!(u16::from_le_bytes(c1[0x1FE..0x200].try_into().unwrap()), 0);

        unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    }
}
