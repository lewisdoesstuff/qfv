//! The graphics-heap feed's hook (`VICTORY_VK_HEAP_FEED`,
//! `VICTORY_VK_HEAP_CHECK`; victory-mem `heap_feed`, victory-gpu
//! `heap_feed`): the title's per-context bump allocator tells us every
//! range it hands out of its GPU page pool.
//!
//! **The site** (game_scarlett_master.exe 1.0.2.1, image offsets; found
//! from our own write-site profile, `victory-notes/write-sites/REPORT.md`,
//! and the image's code): +0x4d9d9a0, a 69-byte leaf with no `.pdata`
//! entry, reached through two thunks (+0x4d9d990 `add rcx, 12780h; jmp`, and
//! +0x49a0). `(rcx ctx, edx size, r8d align)`:
//!
//! ```text
//! mov  r10, [rcx+90h]          ; top (the allocator carves downward)
//! mov  r11, [+0x75df1b8]       ; the page pool's base
//! mov  eax, edx
//! mov  r9d, [rcx+98h]          ; bytes left
//! dec  r8d
//! add  rax, r11
//! mov  rdx, r10
//! sub  rdx, rax
//! andn rax, r8, rdx            ; align_down(top - base - size)
//! add  rax, r11                ; the new top: the allocation's start
//! sub  r10d, eax               ; bytes taken (with the alignment)
//! sub  r9d, r10d
//! jb   fail
//! mov  [rcx+90h], rax
//! mov  [rcx+98h], r9d
//! ret                          ; rax = [new top, old top) handed out
//! fail: xor eax, eax ; ret
//! ```
//!
//! It is the one bump of the allocator behind the descriptor tables,
//! constant-buffer uploads, list nodes and their callers (~8 MB a frame in
//! the profile). Its fresh-page path (+0x4d9f450 → +0x1400049b0 → the pool
//! +0x144e9b470) writes a 0x18-byte page header at the top of each page,
//! which this hook does not see: the check reports it.
//!
//! **The hook.** The site's first 14 bytes become `jmp [rip+0]; dq stub`.
//! The stub is the same code with the pool base read through an absolute
//! address, and on success it appends `[rax, old top)` to the feed ring:
//! `i = lock xadd [head], 1`; slot `i & mask` (32 bytes): `start`, `end`,
//! then `seq = i + 1`. It clobbers only what the original clobbers (rax,
//! rdx, r8-r11, flags), keeps rcx, and touches no stack. The original's
//! bytes, the RIP-relative displacement included, are compared before
//! anything is written (as `resolution.rs` does); another build is left
//! alone.

use crate::resolution::{Patched, Site};

/// The bump allocator.
pub const BUMP: Site = Site {
    at: 0x4d9d9a0,
    what: "the GPU page pool's bump allocator (heap feed)",
    bytes: &[
        0x4c, 0x8b, 0x91, 0x90, 0x00, 0x00, 0x00, // mov r10, [rcx+90h]
        0x4c, 0x8b, 0x1d, 0x0a, 0x18, 0x84, 0x02, // mov r11, [rip+0x284180a]
        0x89, 0xd0, // mov eax, edx
        0x44, 0x8b, 0x89, 0x98, 0x00, 0x00, 0x00, // mov r9d, [rcx+98h]
        0x41, 0xff, 0xc8, // dec r8d
        0x4c, 0x01, 0xd8, // add rax, r11
        0x4c, 0x89, 0xd2, // mov rdx, r10
        0x48, 0x29, 0xc2, // sub rdx, rax
        0xc4, 0xe2, 0xb8, 0xf2, 0xc2, // andn rax, r8, rdx
        0x4c, 0x01, 0xd8, // add rax, r11
        0x41, 0x29, 0xc2, // sub r10d, eax
        0x45, 0x29, 0xd1, // sub r9d, r10d
        0x72, 0x0f, // jb fail
        0x48, 0x89, 0x81, 0x90, 0x00, 0x00, 0x00, // mov [rcx+90h], rax
        0x44, 0x89, 0x89, 0x98, 0x00, 0x00, 0x00, // mov [rcx+98h], r9d
        0xc3, // ret
        0x31, 0xc0, // fail: xor eax, eax
        0xc3, // ret
    ],
};

/// The page pool's base (a pointer the allocator reads), image offset.
pub const POOL_BASE: usize = 0x75df1b8;

/// Offset in [`BUMP`] of the displacement of `mov r11, [rip+d]`, and of the
/// end of that instruction (the tests check the site with them).
#[cfg(test)]
const DISP_AT: usize = 10;
#[cfg(test)]
const DISP_END: usize = 14;
/// [`BUMP`]'s instructions after the two loads, up to `jb` (exclusive).
const BODY: std::ops::Range<usize> = 14..49;
/// The two stores and the `ret` of the success path.
const STORES: std::ops::Range<usize> = 51..66;

/// What goes at the site: `jmp [rip+0]` and the stub's address.
pub fn entry_code(stub: usize) -> Vec<u8> {
    let mut c = vec![0xff, 0x25, 0, 0, 0, 0];
    c.extend((stub as u64).to_le_bytes());
    c
}

/// The stub for an image whose pool-base pointer is at `pool_base` (an
/// absolute address), announcing into the ring whose head counter is at
/// `head`, first 32-byte slot at `slots`, index mask `mask`.
pub fn stub_code(pool_base: usize, head: usize, slots: usize, mask: u32) -> Vec<u8> {
    let b = BUMP.bytes;
    let mut c = Vec::with_capacity(160);
    c.extend_from_slice(&b[..7]); // mov r10, [rcx+90h]
    c.extend([0x49, 0xbb]); // mov r11, imm64
    c.extend((pool_base as u64).to_le_bytes());
    c.extend([0x4d, 0x8b, 0x1b]); // mov r11, [r11]
    c.extend_from_slice(&b[BODY]);
    // jb fail: filled once the success block's length is known.
    let jb = c.len();
    c.extend([0x72, 0x00]);
    let ok = c.len();
    c.extend_from_slice(&b[STORES.start..STORES.end - 1]); // the two stores
    c.extend([0x4e, 0x8d, 0x04, 0x10]); // lea r8, [rax+r10]: the old top
    c.extend([0x49, 0xbb]); // mov r11, head
    c.extend((head as u64).to_le_bytes());
    c.extend([0xba, 0x01, 0x00, 0x00, 0x00]); // mov edx, 1
    c.extend([0xf0, 0x49, 0x0f, 0xc1, 0x13]); // lock xadd [r11], rdx
    c.extend([0x49, 0x89, 0xd1]); // mov r9, rdx (the ticket)
    c.extend([0x81, 0xe2]); // and edx, mask
    c.extend(mask.to_le_bytes());
    c.extend([0x48, 0xc1, 0xe2, 0x05]); // shl rdx, 5
    c.extend([0x49, 0xbb]); // mov r11, slots
    c.extend((slots as u64).to_le_bytes());
    c.extend([0x49, 0x01, 0xd3]); // add r11, rdx
    c.extend([0x49, 0x89, 0x03]); // mov [r11], rax       (start)
    c.extend([0x4d, 0x89, 0x43, 0x08]); // mov [r11+8], r8  (end)
    c.extend([0x49, 0xff, 0xc1]); // inc r9
    c.extend([0x4d, 0x89, 0x4b, 0x10]); // mov [r11+16], r9 (seq, last)
    c.push(0xc3); // ret
    let skip = c.len() - ok;
    c[jb + 1] = u8::try_from(skip).expect("the success block fits a rel8");
    c.extend([0x31, 0xc0, 0xc3]); // fail: xor eax, eax ; ret
    c
}

/// The stub's length (for its allocation).
pub fn stub_len() -> usize {
    stub_code(0, 0, 0, 0).len()
}

/// Puts the hook in: the stub in memory of its own (read-execute once
/// written), then [`entry_code`] over [`BUMP`] if its bytes are the ones
/// expected. The ring's addresses are victory-mem's `FeedRing::
/// producer_addrs`.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet; `head`/`slots`/`mask` describe a ring that lives for the
/// process.
#[cfg(windows)]
pub unsafe fn install(base: usize, size: usize, head: usize, slots: usize, mask: u32) -> Patched {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: the caller's promise.
    let found = unsafe { crate::resolution::matches(base, size, &BUMP) };
    if found != Patched::Done {
        return found;
    }
    let code = stub_code(base + POOL_BASE, head, slots, mask);
    // SAFETY: fresh memory of our own.
    let stub = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            code.len(),
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    };
    if stub.is_null() {
        return Patched::Failed("no memory for the stub");
    }
    let mut old = 0;
    // SAFETY: `stub` holds at least `code.len()` writable bytes; then made
    // read-execute (never writable again) and its lines flushed.
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), stub.cast::<u8>(), code.len());
        if VirtualProtect(stub, code.len(), PAGE_EXECUTE_READ, &mut old) == 0 {
            VirtualFree(stub, 0, MEM_RELEASE);
            return Patched::Failed("Windows would not make the stub executable");
        }
        FlushInstructionCache(GetCurrentProcess(), stub, code.len());
    }
    // SAFETY: the caller's promise.
    let done = unsafe { crate::resolution::write(base, size, &BUMP, &entry_code(stub as usize)) };
    if done != Patched::Done {
        // SAFETY: nothing jumps to it.
        unsafe { VirtualFree(stub, 0, MEM_RELEASE) };
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_site_is_the_titles_bump() {
        let b = BUMP.bytes;
        assert_eq!(b.len(), 0x45);
        // The load of the pool base reaches +0x75df1b8.
        let d = i32::from_le_bytes(b[DISP_AT..DISP_END].try_into().unwrap());
        assert_eq!((BUMP.at + DISP_END) as i64 + i64::from(d), POOL_BASE as i64);
        // jb +0x0f lands on `xor eax, eax`.
        assert_eq!(b[49], 0x72);
        assert_eq!(51 + b[50] as usize, 66);
        assert_eq!(&b[66..69], &[0x31, 0xc0, 0xc3]);
        assert_eq!(b[STORES.end - 1], 0xc3);
        // The entry jump covers exactly the first two instructions.
        assert_eq!(entry_code(0x1234_5678_9abc).len(), DISP_END);
    }

    #[test]
    fn the_stub_keeps_the_branch_and_the_order_of_stores() {
        let c = stub_code(0x1111_2222_3333, 0x4444_5555_6666, 0x7777_8888_9999, 0xffff);
        assert_eq!(c.len(), stub_len());
        let jb = c.iter().position(|&x| x == 0x72).unwrap();
        let fail = jb + 2 + c[jb + 1] as usize;
        assert_eq!(&c[fail..], &[0x31, 0xc0, 0xc3]);
        assert_eq!(
            c[fail - 1],
            0xc3,
            "the success path returns before the failure path"
        );
        // `seq` is the last store before the `ret`.
        assert_eq!(&c[fail - 5..fail - 1], &[0x4d, 0x89, 0x4b, 0x10]);
    }

    /// The stub run against the title's own bytes: the same results, the same
    /// context afterwards, and each allocation announced in the ring.
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn the_stub_bumps_as_the_title_does_and_announces() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        if !std::is_x86_feature_detected!("bmi1") {
            return; // `andn` (the title needs it too)
        }
        #[repr(C)]
        struct Slot {
            start: u64,
            end: u64,
            seq: u64,
            pad: u64,
        }
        const POOL: u64 = 0x2_0000_0000;
        // SAFETY: fresh memory of our own: the original at 0, its pool-base
        // pointer at 0x800 (the displacement moved to reach it), the stub
        // at 0x1000.
        unsafe {
            let mem = VirtualAlloc(
                std::ptr::null(),
                0x2000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as *mut u8;
            assert!(!mem.is_null());
            let mut orig = BUMP.bytes.to_vec();
            orig[DISP_AT..DISP_END].copy_from_slice(&(0x800i32 - DISP_END as i32).to_le_bytes());
            std::ptr::copy_nonoverlapping(orig.as_ptr(), mem, orig.len());
            mem.add(0x800).cast::<u64>().write(POOL);
            let mut head = 0u64;
            let mut slots: Vec<Slot> = (0..8)
                .map(|_| Slot {
                    start: 0,
                    end: 0,
                    seq: 0,
                    pad: 0,
                })
                .collect();
            let stub = stub_code(
                mem.add(0x800) as usize,
                &raw mut head as usize,
                slots.as_mut_ptr() as usize,
                7,
            );
            std::ptr::copy_nonoverlapping(stub.as_ptr(), mem.add(0x1000), stub.len());
            type Bump = unsafe extern "win64" fn(*mut u8, u32, u32) -> u64;
            let f_orig: Bump = std::mem::transmute(mem);
            let f_stub: Bump = std::mem::transmute(mem.add(0x1000));
            // Context: top at +0x90, bytes left at +0x98.
            let mut a = vec![0u8; 0xa0];
            let mut b = vec![0u8; 0xa0];
            let top = POOL + 0x1_0000 - 0x18;
            for ctx in [&mut a, &mut b] {
                ctx[0x90..0x98].copy_from_slice(&top.to_le_bytes());
                ctx[0x98..0x9c].copy_from_slice(&(0x1_0000u32 - 0x18).to_le_bytes());
            }
            let asks: [(u32, u32); 9] = [
                (0x40, 16),
                (0x18, 8),
                (0x80, 16),
                (0x3, 1),
                (0x100, 256),
                (0x2000, 16),
                (0x1_0000, 16), // too big: fails, nothing changes
                (0x30, 64),
                (0, 16),
            ];
            let mut announced = 0u64;
            for (i, &(size, align)) in asks.iter().enumerate() {
                let top_before = u64::from_le_bytes(b[0x90..0x98].try_into().unwrap());
                let ra = f_orig(a.as_mut_ptr(), size, align);
                let rb = f_stub(b.as_mut_ptr(), size, align);
                assert_eq!(ra, rb, "ask {i}: the same address");
                assert_eq!(a, b, "ask {i}: the same context");
                if ra != 0 {
                    assert!(ra % u64::from(align) == 0 || POOL % u64::from(align) != 0);
                    let s = &slots[(announced & 7) as usize];
                    assert_eq!(s.seq, announced + 1, "ask {i}: announced");
                    assert_eq!(
                        (s.start, s.end),
                        (ra, top_before),
                        "ask {i}: [new, old top)"
                    );
                    assert!(s.end - s.start >= u64::from(size));
                    announced += 1;
                }
                assert_eq!(head, announced, "ask {i}: one ticket per success");
            }
            assert_eq!(announced, 8);
            VirtualFree(mem.cast(), 0, MEM_RELEASE);
        }
    }

    /// The hook through `install`: an image copy with the site's bytes gets
    /// the jump; a call through the site reaches the stub and announces.
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn install_patches_only_the_titles_bytes() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        if !std::is_x86_feature_detected!("bmi1") {
            return;
        }
        // A fake image big enough for the site and the pool pointer.
        let size = POOL_BASE + 0x1000;
        // SAFETY: fresh reserved memory; only two pages committed.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_EXECUTE_READWRITE)
                as *mut u8;
            assert!(!base.is_null());
            let code_page = base.add(BUMP.at & !0xfff);
            assert!(
                !VirtualAlloc(code_page.cast(), 0x2000, MEM_COMMIT, PAGE_EXECUTE_READWRITE)
                    .is_null()
            );
            let data_page = base.add(POOL_BASE & !0xfff);
            assert!(
                !VirtualAlloc(data_page.cast(), 0x1000, MEM_COMMIT, PAGE_EXECUTE_READWRITE)
                    .is_null()
            );
            std::ptr::copy_nonoverlapping(BUMP.bytes.as_ptr(), base.add(BUMP.at), BUMP.bytes.len());
            base.add(POOL_BASE).cast::<u64>().write(0x5000_0000);
            let mut head = 0u64;
            let mut slots = [[0u64; 4]; 2];
            let done = install(
                base as usize,
                size,
                &raw mut head as usize,
                slots.as_mut_ptr() as usize,
                1,
            );
            assert_eq!(done, Patched::Done);
            assert_eq!(
                &*std::ptr::slice_from_raw_parts(base.add(BUMP.at), 2),
                &[0xff, 0x25]
            );
            let mut ctx = vec![0u8; 0xa0];
            ctx[0x90..0x98].copy_from_slice(&0x5000_1000u64.to_le_bytes());
            ctx[0x98..0x9c].copy_from_slice(&0x1000u32.to_le_bytes());
            type Bump = unsafe extern "win64" fn(*mut u8, u32, u32) -> u64;
            let f: Bump = std::mem::transmute(base.add(BUMP.at));
            assert_eq!(f(ctx.as_mut_ptr(), 0x100, 16), 0x5000_0f00);
            assert_eq!(head, 1);
            assert_eq!(slots[0][..3], [0x5000_0f00, 0x5000_1000, 1]);
            // Its bytes are ours now: a second install is refused.
            assert_eq!(
                install(
                    base as usize,
                    size,
                    &raw mut head as usize,
                    slots.as_mut_ptr() as usize,
                    1
                ),
                Patched::Differs
            );
            VirtualFree(base.cast(), 0, MEM_RELEASE);
        }
    }
}
