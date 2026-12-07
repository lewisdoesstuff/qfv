//! The graphics-heap feed's hooks (`VICTORY_VK_HEAP_FEED`,
//! `VICTORY_VK_HEAP_CHECK`; victory-mem `heap_feed`, victory-gpu
//! `heap_feed`): the title's per-context bump allocator tells us every
//! range it hands out of its GPU page pool, and its frame-ring allocator
//! every range of the ring's other two parts.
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
//! which the bump does not see: [`TAKE_GFX`] / [`TAKE_COMPUTE`] announce
//! that header (or, with `VICTORY_VK_HEAP_FEED_PAGE=whole`, each fresh page
//! whole).
//!
//! **The second bump** (run 1632: `missed_slots` at the same pool offsets
//! in page after page): +0x4e3cc00 ([`BUMP16`]), a 65-byte leaf with the
//! same shape but a fixed 16-byte alignment, `(rcx ctx, edx size)`, reached
//! through the thunk +0x4e3cbf0 (`add rcx, 12780h; jmp`) and +0x2aadc0
//! (`jmp` to the thunk). Its one caller, +0x517a480, bumps (+0x517a49c),
//! takes a fresh page through +0x49b0 when that fails (+0x517a4ce), and
//! bumps again (+0x517a4f6). It hands out the same pool's pages as
//! [`BUMP`], so it gets the same kind of hook ([`install_bump16`]).
//!
//! **The rest of the ring** (`VICTORY_VK_HEAP_FEED_COVER=ring`): the 0x2404
//! and 0x2004 splits after the pool are handed out by the title's per-kind
//! frame-ring allocator, whose one exit [`KIND_EXIT`] announces each
//! allocation ([`install_kind`]). The 0x2004 split is cached memory on the
//! console, so the title also writes back every line it stores there
//! (victory-gpu `writeback`, hooked already); with the ring cover those
//! write-backs feed the ring too.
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

// ---- the second bump ---------------------------------------------------

/// The pool's second bump allocator (see the module doc): [`BUMP`] with a
/// fixed 16-byte alignment and other registers.
///
/// ```text
/// mov  r9, [rcx+90h]           ; top
/// mov  r10, [+0x75df1b8]       ; the page pool's base
/// mov  edx, edx
/// mov  r8d, [rcx+98h]          ; bytes left
/// add  rdx, r10
/// mov  rax, r9
/// sub  rax, rdx
/// and  rax, -16
/// add  rax, r10                ; the new top: the allocation's start
/// sub  r9d, eax                ; bytes taken
/// sub  r8d, r9d
/// jb   fail
/// mov  [rcx+90h], rax
/// mov  [rcx+98h], r8d
/// ret
/// fail: xor eax, eax ; ret
/// ```
///
/// It does not touch r11, so its stub uses only rax, rdx and r8-r10.
pub const BUMP16: Site = Site {
    at: 0x4e3cc00,
    what: "the GPU page pool's second bump allocator (heap feed)",
    bytes: &[
        0x4c, 0x8b, 0x89, 0x90, 0x00, 0x00, 0x00, // mov r9, [rcx+90h]
        0x4c, 0x8b, 0x15, 0xaa, 0x25, 0x7a, 0x02, // mov r10, [rip+0x27a25aa]
        0x89, 0xd2, // mov edx, edx
        0x44, 0x8b, 0x81, 0x98, 0x00, 0x00, 0x00, // mov r8d, [rcx+98h]
        0x4c, 0x01, 0xd2, // add rdx, r10
        0x4c, 0x89, 0xc8, // mov rax, r9
        0x48, 0x29, 0xd0, // sub rax, rdx
        0x48, 0x83, 0xe0, 0xf0, // and rax, -16
        0x4c, 0x01, 0xd0, // add rax, r10
        0x41, 0x29, 0xc1, // sub r9d, eax
        0x45, 0x29, 0xc8, // sub r8d, r9d
        0x72, 0x0f, // jb fail
        0x48, 0x89, 0x81, 0x90, 0x00, 0x00, 0x00, // mov [rcx+90h], rax
        0x44, 0x89, 0x81, 0x98, 0x00, 0x00, 0x00, // mov [rcx+98h], r8d
        0xc3, // ret
        0x31, 0xc0, // fail: xor eax, eax
        0xc3, // ret
    ],
};

/// [`BUMP16`]'s instructions after the two loads, up to `jb` (exclusive).
const BODY16: std::ops::Range<usize> = 14..45;
/// [`BUMP16`]'s two stores and the `ret` of the success path.
const STORES16: std::ops::Range<usize> = 47..62;

/// [`stub_code`] for [`BUMP16`]: the same code with the pool base read
/// through an absolute address, and on success `[rax, old top)` appended to
/// the ring, in rax, rdx and r8-r10 only (what the original clobbers).
pub fn bump16_stub_code(pool_base: usize, head: usize, slots: usize, mask: u32) -> Vec<u8> {
    let b = BUMP16.bytes;
    let mut c = Vec::with_capacity(160);
    c.extend_from_slice(&b[..7]); // mov r9, [rcx+90h]
    c.extend([0x49, 0xba]); // mov r10, imm64
    c.extend((pool_base as u64).to_le_bytes());
    c.extend([0x4d, 0x8b, 0x12]); // mov r10, [r10]
    c.extend_from_slice(&b[BODY16]);
    let jb = c.len();
    c.extend([0x72, 0x00]);
    let ok = c.len();
    c.extend_from_slice(&b[STORES16.start..STORES16.end - 1]); // the two stores
    c.extend([0x4e, 0x8d, 0x04, 0x08]); // lea r8, [rax+r9]: the old top
    c.extend([0x49, 0xba]); // mov r10, head
    c.extend((head as u64).to_le_bytes());
    c.extend([0xba, 0x01, 0x00, 0x00, 0x00]); // mov edx, 1
    c.extend([0xf0, 0x49, 0x0f, 0xc1, 0x12]); // lock xadd [r10], rdx
    c.extend([0x49, 0x89, 0xd1]); // mov r9, rdx (the ticket)
    c.extend([0x81, 0xe2]); // and edx, mask
    c.extend(mask.to_le_bytes());
    c.extend([0x48, 0xc1, 0xe2, 0x05]); // shl rdx, 5
    c.extend([0x49, 0xba]); // mov r10, slots
    c.extend((slots as u64).to_le_bytes());
    c.extend([0x49, 0x01, 0xd2]); // add r10, rdx
    c.extend([0x49, 0x89, 0x02]); // mov [r10], rax       (start)
    c.extend([0x4d, 0x89, 0x42, 0x08]); // mov [r10+8], r8  (end)
    c.extend([0x49, 0xff, 0xc1]); // inc r9
    c.extend([0x4d, 0x89, 0x4a, 0x10]); // mov [r10+16], r9 (seq, last)
    c.push(0xc3); // ret
    let skip = c.len() - ok;
    c[jb + 1] = u8::try_from(skip).expect("the success block fits a rel8");
    c.extend([0x31, 0xc0, 0xc3]); // fail: xor eax, eax ; ret
    c
}

/// Puts [`BUMP16`]'s hook in, as [`install`] does [`BUMP`]'s.
///
/// # Safety
/// As [`install`].
#[cfg(windows)]
pub unsafe fn install_bump16(
    base: usize,
    size: usize,
    head: usize,
    slots: usize,
    mask: u32,
) -> Patched {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    if POOL_BASE + 8 > size {
        return Patched::Failed("outside the image");
    }
    // SAFETY: the caller's promise.
    let found = unsafe { crate::resolution::matches(base, size, &BUMP16) };
    if found != Patched::Done {
        return found;
    }
    let code = bump16_stub_code(base + POOL_BASE, head, slots, mask);
    let Some(stub) = executable(&code) else {
        return Patched::Failed("no executable memory for the stub");
    };
    // SAFETY: the caller's promise.
    let done = unsafe { crate::resolution::write(base, size, &BUMP16, &entry_code(stub)) };
    if done != Patched::Done {
        // SAFETY: nothing jumps to it.
        unsafe { VirtualFree(stub as *mut _, 0, MEM_RELEASE) };
    }
    done
}

// ---- the fresh page ---------------------------------------------------

/// The page take of the allocator's fresh-page path, after the pool handed
/// out a page (run 1625: the unfed misses of `VICTORY_VK_HEAP_CHECK` sat in
/// pages the bump never announced whole). +0x49b0 (the graphics context)
/// and its copy +0x31b90 (the compute context) call the pool
/// (+0x4e9b470 / +0x50b8960, `(rcx ctx, rdx &begin, r8 &size)`), which takes a
/// page, stores its start at `[rdx]`, writes the page's 0x18-byte header at
/// `begin + page_size - 0x18` and returns the page's record in rax (0: none).
/// On success both continue at the site, with `r14 = &begin`:
///
/// ```text
/// lock add dword ptr [rdi], 100h      ; f0 81 07 00 01 00 00
/// mov  qword ptr [rax+18h], -2        ; 48 c7 40 18 fe ff ff ff
/// mov  dword ptr [rax+20h], 1         ; (next: the site's end)
/// ```
///
/// The 15 bytes become `jmp [rip+0]; dq stub; int3`. The stub runs the two
/// instructions, announces the header the pool wrote, `[begin + page_size -
/// 0x18, begin + page_size)` (the page size read from its global,
/// +0x75df1cc; the rest of the page the bumps announce as they hand it out),
/// or with `whole` the page `[begin, begin + page_size)`, and jumps back. The only branches to the
/// site's bytes (+0x4b21, +0x31d03) land on its first. It clobbers rcx,
/// rdx, r8, r9, r11 and the flags, all written before they are read on the
/// way out (`lea rdx, [rax+30h]`, `mov rcx, [rsi+121F8h]`, then `ret`), and
/// keeps rax (the record).
pub const TAKE_GFX: Site = Site {
    at: 0x4a53,
    what: "the GPU page pool's fresh page, graphics context (heap feed)",
    bytes: &TAKE_BYTES,
};

/// [`TAKE_GFX`]'s copy in the compute context's page take.
pub const TAKE_COMPUTE: Site = Site {
    at: 0x31c33,
    what: "the GPU page pool's fresh page, compute context (heap feed)",
    bytes: &TAKE_BYTES,
};

const TAKE_BYTES: [u8; 15] = [
    0xf0, 0x81, 0x07, 0x00, 0x01, 0x00, 0x00, // lock add dword [rdi], 100h
    0x48, 0xc7, 0x40, 0x18, 0xfe, 0xff, 0xff, 0xff, // mov qword [rax+18h], -2
];

/// The pool's page size (a u32 the pool reads), image offset.
pub const PAGE_SIZE: usize = 0x75df1cc;

/// The pool's total bytes (a u64: page count times page size), image
/// offset. The pool's init (+0x247ac20, `(rcx base, edx pages, r8d page
/// size)`) stores base +0x75df1b8, pages +0x75df1c8, page size +0x75df1cc
/// and their product here.
pub const POOL_TOTAL: usize = 0x75df1d0;

/// The page header's size: the pool writes it at the top of each page it
/// takes when the context asks for one.
pub const PAGE_HEADER: u64 = 0x18;

/// The fresh-page stub: the site's two instructions, the announce of the
/// page's header (or, with `whole`, the page; page-size global at
/// `page_size`, an absolute address), then a jump to `back` (the site's
/// end).
pub fn take_stub_code(
    page_size: usize,
    head: usize,
    slots: usize,
    mask: u32,
    back: usize,
    whole: bool,
) -> Vec<u8> {
    let mut c = Vec::with_capacity(96);
    c.extend_from_slice(&TAKE_BYTES);
    c.extend([0x4d, 0x8b, 0x06]); // mov r8, [r14]       (begin)
    c.extend([0x49, 0xbb]); // mov r11, page_size
    c.extend((page_size as u64).to_le_bytes());
    c.extend([0x45, 0x8b, 0x0b]); // mov r9d, [r11]
    c.extend([0x4d, 0x01, 0xc1]); // add r9, r8          (end)
    if !whole {
        c.extend([0x4d, 0x8d, 0x41, 0xe8]); // lea r8, [r9-18h] (the header)
    }
    c.extend([0x49, 0xbb]); // mov r11, head
    c.extend((head as u64).to_le_bytes());
    c.extend([0xba, 0x01, 0x00, 0x00, 0x00]); // mov edx, 1
    c.extend([0xf0, 0x49, 0x0f, 0xc1, 0x13]); // lock xadd [r11], rdx
    c.extend([0x48, 0x89, 0xd1]); // mov rcx, rdx (the ticket)
    c.extend([0x81, 0xe2]); // and edx, mask
    c.extend(mask.to_le_bytes());
    c.extend([0x48, 0xc1, 0xe2, 0x05]); // shl rdx, 5
    c.extend([0x49, 0xbb]); // mov r11, slots
    c.extend((slots as u64).to_le_bytes());
    c.extend([0x49, 0x01, 0xd3]); // add r11, rdx
    c.extend([0x4d, 0x89, 0x03]); // mov [r11], r8       (start)
    c.extend([0x4d, 0x89, 0x4b, 0x08]); // mov [r11+8], r9  (end)
    c.extend([0x48, 0xff, 0xc1]); // inc rcx
    c.extend([0x49, 0x89, 0x4b, 0x10]); // mov [r11+16], rcx (seq, last)
    c.extend(entry_code(back)); // jmp [rip+0]; dq back
    c
}

/// What goes at a fresh-page site: [`entry_code`] and one `int3`.
fn take_entry(stub: usize) -> Vec<u8> {
    let mut c = entry_code(stub);
    c.push(0xcc);
    c
}

/// Copies `code` into fresh read-execute memory of its own.
#[cfg(windows)]
fn executable(code: &[u8]) -> Option<usize> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: fresh memory of our own, filled, then made read-execute
    // (never writable again) and its lines flushed.
    unsafe {
        let p = VirtualAlloc(
            std::ptr::null(),
            code.len(),
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        );
        if p.is_null() {
            return None;
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), p.cast::<u8>(), code.len());
        let mut old = 0;
        if VirtualProtect(p, code.len(), PAGE_EXECUTE_READ, &mut old) == 0 {
            VirtualFree(p, 0, MEM_RELEASE);
            return None;
        }
        FlushInstructionCache(GetCurrentProcess(), p, code.len());
        Some(p as usize)
    }
}

/// Puts the fresh-page hook in at `site` ([`TAKE_GFX`] or
/// [`TAKE_COMPUTE`]) if its bytes are the ones expected; the ring as for
/// [`install`].
///
/// # Safety
/// As [`install`].
#[cfg(windows)]
pub unsafe fn install_take(
    base: usize,
    size: usize,
    site: &Site,
    head: usize,
    slots: usize,
    mask: u32,
    whole: bool,
) -> Patched {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    if PAGE_SIZE + 4 > size {
        return Patched::Failed("outside the image");
    }
    // SAFETY: the caller's promise.
    let found = unsafe { crate::resolution::matches(base, size, site) };
    if found != Patched::Done {
        return found;
    }
    let back = base + site.at + site.bytes.len();
    let code = take_stub_code(base + PAGE_SIZE, head, slots, mask, back, whole);
    let Some(stub) = executable(&code) else {
        return Patched::Failed("no executable memory for the stub");
    };
    // SAFETY: the caller's promise.
    let done = unsafe { crate::resolution::write(base, size, site, &take_entry(stub)) };
    if done != Patched::Done {
        // SAFETY: nothing jumps to it.
        unsafe { VirtualFree(stub as *mut _, 0, MEM_RELEASE) };
    }
    done
}

// ---- the ring's other two parts -----------------------------------------

/// The exit of the title's per-kind frame-ring allocator (+0x31e30), for
/// `VICTORY_VK_HEAP_FEED_COVER=ring`: the ring's 0x2404 and 0x2004 splits
/// after the pool (victory-notes `reaudit/limiter-slots-2026-11-30.md` §5,
/// `reaudit/frame-ring-hook-2026-11-30.md`, and the image's code).
///
/// The allocator `(rcx size, dl top-down, r8d alignment index, r9 count,
/// [rsp+28h] kind)` hands out `size` bytes of kind `k`'s current frame slot
/// with a lock-free `cmpxchg` on the kind's cursor (`[+0x77ae340 + 8k]`):
/// kinds 1-3 live in the 0x2004 split, 4-5 in the 0x2404 split, kind 0 in
/// an allocation of its own (+0xcc8262, outside the ring). Its two callers
/// are the wrappers +0x4e319c0 (top-down, count 1) and +0x4e333d0
/// (bottom-up); no other code writes the cursors (the rotation +0x26784b0
/// and the init +0xcc8170 reset them). Both paths end at +0x320c4 with the
/// offset in r15d; the function spilled the size at entry (`mov [rsp+20h],
/// rcx`, +0x31e4f) and reads it back there itself after its calls:
///
/// ```text
/// mov  eax, r15d               ; 44 89 f8
/// add  rax, [rsi+r12*8]        ; 4a 03 04 e6   (+ the kind's base)
/// add  rsp, 38h                ; 48 83 c4 38
/// pop  rbx ; pop rbp ; pop rdi ; 5b 5d 5f
/// pop  rsi ...                 ; (+0x320d2, the way back)
/// ```
///
/// The 14 bytes become `jmp [rip+0]; dq stub`. The only branch to them
/// (`je` at +0x31fca) lands on the first; a scan of the image's code for
/// rel8/rel32 jumps and calls finds none into +0x320c5..+0x320d2. The stub
/// runs the six instructions, announces `[rax, rax + size)` (size the dword
/// at `[rsp+20h]`, read before the frame is let go) and jumps back. It
/// clobbers rdx, r8, r9, r11 and the flags: volatile, and dead at a return
/// (every path through the function calls out before it); rax, rsi and r12
/// are kept.
pub const KIND_EXIT: Site = Site {
    at: 0x320c4,
    what: "the title's per-kind frame-ring allocator, 0x2404/0x2004 splits (heap feed)",
    bytes: &KIND_EXIT_BYTES,
};

const KIND_EXIT_BYTES: [u8; 14] = [
    0x44, 0x89, 0xf8, // mov eax, r15d
    0x4a, 0x03, 0x04, 0xe6, // add rax, [rsi+r12*8]
    0x48, 0x83, 0xc4, 0x38, // add rsp, 38h
    0x5b, // pop rbx
    0x5d, // pop rbp
    0x5f, // pop rdi
];

/// [`KIND_EXIT`]'s first two instructions (the address), then its
/// epilogue's.
const KIND_RESULT: std::ops::Range<usize> = 0..7;
const KIND_EPILOGUE: std::ops::Range<usize> = 7..14;

/// The ring's parts as the title's reservation setup (+0x1e86440, called
/// from +0x5c5ff00) leaves them, image offsets of u64s: the bases of the
/// 0x8404 pool, the 0x2404 split and the 0x2004 split, back to back...
pub const SPLIT_BASES: [usize; 3] = [0x75df140, 0x75df148, 0x75df150];
/// ...and their sizes (the caller's stores at +0x5c5ffd8 and +0x5c5ffdf).
pub const SPLIT_SIZES: [usize; 3] = [0x75df168, 0x75df170, 0x75df178];

/// The frame ring's tables (image offsets), for the check's report: kind
/// `k`'s slot `i` base is the u64 at `KIND_SLOT_BASES + 0x18k + 8i`, its
/// slot count the u32 at `KIND_SLOTS + 4k`, its slot size the u32 at
/// `KIND_SLOT_SIZE + 4k`, for six kinds.
pub const KIND_SLOT_BASES: usize = 0x77ae1d0;
pub const KIND_SLOTS: usize = 0x77ae280;
pub const KIND_SLOT_SIZE: usize = 0x77ae260;
pub const KINDS: usize = 6;

/// One of the blocks the ring's init (+0xcc8170) puts in the splits beside
/// the kinds' slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingBlock {
    /// Image offset of the absolute pointer (u64) init stores.
    pub base: usize,
    /// Image offset of the block's size in bytes (0: init keeps none).
    pub size: usize,
    /// Whether the size is a u64 (else a u32).
    pub size_u64: bool,
    /// A short name for the report and `VICTORY_VK_HEAP_FEED_CARVE`.
    pub name: &'static str,
}

/// Init's blocks (base stores at +0xcc8691, +0xcc88aa, +0xcc8803,
/// +0xcc8859, +0xcc8883). Each size is stored before its base: `x2f8`'s at
/// +0xcc83f5 (the 0x2404 capacity check adds it), `x370`'s at +0xcc8287,
/// `x380`'s at +0xcc8852, `x390`'s at +0xcc8879; `x2e8`'s lives on init's
/// stack only. `x380` and `x2f8` lie in the 0x2404 split after kinds 4-5
/// (`x2f8` last: its base is init's last store of the five), `x2e8`, `x370`
/// and `x390` in the 0x2004 split after kind 3.
pub const RING_BLOCKS: [RingBlock; 5] = [
    RingBlock {
        base: 0x77ae2e8,
        size: 0,
        size_u64: false,
        name: "x2e8",
    },
    RingBlock {
        base: 0x77ae2f8,
        size: 0x77ae300,
        size_u64: false,
        name: "x2f8",
    },
    RingBlock {
        base: 0x77ae370,
        size: 0x77ae378,
        size_u64: false,
        name: "x370",
    },
    RingBlock {
        base: 0x77ae380,
        size: 0x77ae388,
        size_u64: true,
        name: "x380",
    },
    RingBlock {
        base: 0x77ae390,
        size: 0x77ae398,
        size_u64: true,
        name: "x390",
    },
];

/// A byte init sets to 1 once it is done (+0xcc88f6, after every store
/// above): the blocks, their sizes and the pool objects below are read only
/// after it.
pub const RING_READY: usize = 0x77ae1c0;

/// The pool objects init makes in the 0x2004 split right after kind 3's
/// slots (+0xcc871d..+0xcc876a, one block each, back to back): the image
/// offset of the pointer (u64) to their table of object pointers, and of
/// their count (u16, stored at +0xcc832d / +0xcc8342 before the table is
/// filled at +0xcc875e: read them only after [`RING_READY`]).
pub const RING_OBJS: usize = 0x77ae2d0;
pub const RING_OBJ_COUNT: usize = 0x77ae2d8;

/// Fields of one pool object (u64 each; set by +0x58f4f40): its block's
/// address, its element count and its element size (the block is count x
/// size bytes, its allocation rounded down to whole elements).
pub const OBJ_FIELDS: [usize; 3] = [0x10, 0x18, 0x28];

/// The stub for [`KIND_EXIT`]: the site's work, the announce of `[rax, rax
/// + size)`, and `jmp back` (+0x320d2).
pub fn kind_stub_code(head: usize, slots: usize, mask: u32, back: usize) -> Vec<u8> {
    let b = &KIND_EXIT_BYTES;
    let mut c = Vec::with_capacity(96);
    c.extend_from_slice(&b[KIND_RESULT]); // rax = r15d + base[k]
    c.extend([0x44, 0x8b, 0x44, 0x24, 0x20]); // mov r8d, [rsp+20h] (size)
    c.extend([0x49, 0x01, 0xc0]); // add r8, rax         (end)
    c.extend_from_slice(&b[KIND_EPILOGUE]); // add rsp, 38h; pop rbx, rbp, rdi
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
    c.extend(entry_code(back)); // jmp [rip+0]; dq back
    c
}

/// Puts [`KIND_EXIT`]'s hook in if its bytes are the ones expected; the
/// ring as for [`install`].
///
/// # Safety
/// As [`install`].
#[cfg(windows)]
pub unsafe fn install_kind(
    base: usize,
    size: usize,
    head: usize,
    slots: usize,
    mask: u32,
) -> Patched {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    // SAFETY: the caller's promise.
    let found = unsafe { crate::resolution::matches(base, size, &KIND_EXIT) };
    if found != Patched::Done {
        return found;
    }
    let back = base + KIND_EXIT.at + KIND_EXIT.bytes.len();
    let code = kind_stub_code(head, slots, mask, back);
    let Some(stub) = executable(&code) else {
        return Patched::Failed("no executable memory for the stub");
    };
    // SAFETY: the caller's promise.
    let done = unsafe { crate::resolution::write(base, size, &KIND_EXIT, &entry_code(stub)) };
    if done != Patched::Done {
        // SAFETY: nothing jumps to it.
        unsafe { VirtualFree(stub as *mut _, 0, MEM_RELEASE) };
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

    #[test]
    fn the_take_sites_are_whole_instructions_and_the_entry_fits() {
        assert_eq!(TAKE_GFX.bytes.len(), 15);
        assert_eq!(take_entry(0x1234_5678).len(), TAKE_BYTES.len());
        assert_eq!(*take_entry(0).last().unwrap(), 0xcc);
        for whole in [false, true] {
            let c = take_stub_code(1, 2, 3, 7, 0xdead_beef, whole);
            assert_eq!(&c[..15], &TAKE_BYTES, "the site's own instructions first");
            assert_eq!(&c[c.len() - 14..c.len() - 8], &[0xff, 0x25, 0, 0, 0, 0]);
            assert_eq!(c[c.len() - 8..], 0xdead_beefu64.to_le_bytes());
        }
        assert_eq!(
            take_stub_code(1, 2, 3, 7, 0, false).len(),
            take_stub_code(1, 2, 3, 7, 0, true).len() + 4,
            "the header: one `lea` more"
        );
    }

    /// The fresh-page stub run as the title runs it: the lock word and the
    /// record as the site leaves them, the page announced, rax kept, and the
    /// way back taken.
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn the_take_stub_does_the_sites_work_and_announces_the_page() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: fresh memory of our own: the stub at 0, `ret` at 0x800
        // (its way back); the registers the site needs set around a call.
        unsafe {
            let mem = VirtualAlloc(
                std::ptr::null(),
                0x1000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as *mut u8;
            assert!(!mem.is_null());
            mem.add(0x800).write(0xc3);
            let page_size: u32 = 0x1_0000;
            for whole in [false, true] {
                let mut head = 5u64;
                let mut slots = [[0u64; 4]; 4];
                let stub = take_stub_code(
                    &raw const page_size as usize,
                    &raw mut head as usize,
                    slots.as_mut_ptr() as usize,
                    3,
                    mem.add(0x800) as usize,
                    whole,
                );
                std::ptr::copy_nonoverlapping(stub.as_ptr(), mem, stub.len());
                let mut lock: u32 = 0x0000_0201;
                let mut record = [0u64; 8];
                let begin: u64 = 0x6d65_0000;
                let rec_ptr = record.as_mut_ptr() as u64;
                let out: u64;
                std::arch::asm!(
                    "call {f}",
                    f = in(reg) mem,
                    inout("rax") rec_ptr => out,
                    in("rdi") &raw mut lock,
                    in("r14") &raw const begin,
                    out("rcx") _, out("rdx") _, out("r8") _, out("r9") _,
                    out("r10") _, out("r11") _,
                );
                assert_eq!(out, rec_ptr, "rax (the record) kept");
                assert_eq!(lock, 0x0000_0301);
                assert_eq!(record[3], u64::MAX - 1, "[rax+18h] = -2");
                assert_eq!(head, 6);
                let end = begin + u64::from(page_size);
                let start = if whole { begin } else { end - PAGE_HEADER };
                assert_eq!(slots[1][..3], [start, end, 6], "ticket 5: slot 5 & 3");
            }
            VirtualFree(mem.cast(), 0, MEM_RELEASE);
        }
    }

    /// `install_take` on an image copy: the site jumps to the stub, and a
    /// run through the site comes back to the site's end.
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn install_take_patches_the_site_and_comes_back() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let size = PAGE_SIZE + 0x1000;
        // SAFETY: fresh reserved memory; only the pages used committed.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_EXECUTE_READWRITE)
                as *mut u8;
            assert!(!base.is_null());
            for at in [TAKE_GFX.at & !0xfff, PAGE_SIZE & !0xfff] {
                assert!(
                    !VirtualAlloc(
                        base.add(at).cast(),
                        0x1000,
                        MEM_COMMIT,
                        PAGE_EXECUTE_READWRITE
                    )
                    .is_null()
                );
            }
            let site = base.add(TAKE_GFX.at);
            std::ptr::copy_nonoverlapping(TAKE_BYTES.as_ptr(), site, TAKE_BYTES.len());
            site.add(15).write(0xc3); // the site's end: `ret` here
            base.add(PAGE_SIZE).cast::<u32>().write(0x8000);
            let mut head = 0u64;
            let mut slots = [[0u64; 4]; 2];
            let done = install_take(
                base as usize,
                size,
                &TAKE_GFX,
                &raw mut head as usize,
                slots.as_mut_ptr() as usize,
                1,
                false,
            );
            assert_eq!(done, Patched::Done);
            assert_eq!(*site.add(14), 0xcc);
            let mut lock = 0u32;
            let mut record = [0u64; 8];
            let begin: u64 = 0x5000_0000;
            std::arch::asm!(
                "call {f}",
                f = in(reg) site,
                inout("rax") record.as_mut_ptr() => _,
                in("rdi") &raw mut lock,
                in("r14") &raw const begin,
                out("rcx") _, out("rdx") _, out("r8") _, out("r9") _,
                out("r10") _, out("r11") _,
            );
            assert_eq!((lock, record[3]), (0x100, u64::MAX - 1));
            assert_eq!(slots[0][..3], [0x5000_8000 - PAGE_HEADER, 0x5000_8000, 1]);
            // Its bytes are ours now: a second install is refused.
            assert_eq!(
                install_take(base as usize, size, &TAKE_GFX, 0, 0, 0, false),
                Patched::Differs
            );
            VirtualFree(base.cast(), 0, MEM_RELEASE);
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

    #[test]
    fn the_kind_exit_is_whole_instructions_and_the_entry_fits() {
        assert_eq!(entry_code(0x1234_5678_9abc).len(), KIND_EXIT_BYTES.len());
        assert_eq!(KIND_RESULT.end, KIND_EPILOGUE.start);
        assert_eq!(KIND_EPILOGUE.end, KIND_EXIT_BYTES.len());
        assert_eq!(
            &KIND_EXIT_BYTES[KIND_EPILOGUE],
            &[0x48, 0x83, 0xc4, 0x38, 0x5b, 0x5d, 0x5f]
        );
        let c = kind_stub_code(1, 2, 3, 0xdead_beef);
        assert_eq!(&c[..7], &KIND_EXIT_BYTES[..7], "the address first");
        // The size is read before the frame is let go.
        let size_at = c
            .windows(5)
            .position(|w| w == [0x44, 0x8b, 0x44, 0x24, 0x20])
            .unwrap();
        let epi_at = c
            .windows(7)
            .position(|w| w == &KIND_EXIT_BYTES[KIND_EPILOGUE])
            .unwrap();
        assert!(size_at < epi_at);
        assert_eq!(&c[c.len() - 14..c.len() - 8], &[0xff, 0x25, 0, 0, 0, 0]);
        assert_eq!(c[c.len() - 8..], 0xdead_beefu64.to_le_bytes());
        // `seq` is the last store before the way back.
        assert_eq!(&c[c.len() - 18..c.len() - 14], &[0x4d, 0x89, 0x4b, 0x10]);
        // The split globals: three bases then the sizes, u64s back to back.
        assert_eq!(SPLIT_BASES, [0x75df140, 0x75df148, 0x75df150]);
        assert_eq!(SPLIT_SIZES[0] + 8, SPLIT_SIZES[1]);
        assert_eq!(SPLIT_SIZES[1] + 8, SPLIT_SIZES[2]);
    }

    /// `install_kind` on an image copy: a stand-in for the allocator (its
    /// frame, then the site's bytes, then `ret`) gives the same address and
    /// keeps rbx, rbp, rdi, rsi and r12 as the title's own bytes do; hooked,
    /// it also announces `[address, address + size)`.
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn install_kind_announces_what_the_allocator_returns() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // push rdi; push rbp; push rbx; sub rsp, 38h; mov [rsp+20h], rcx
        const FRAME: [u8; 13] = [
            0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x38, 0x48, 0x89, 0x4c, 0x24, 0x20, 0x90,
        ];
        let size = KIND_EXIT.at + 0x1000;
        // SAFETY: fresh reserved memory; only the site's page committed.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_EXECUTE_READWRITE)
                as *mut u8;
            assert!(!base.is_null());
            assert!(
                !VirtualAlloc(
                    base.add(KIND_EXIT.at & !0xfff).cast(),
                    0x2000,
                    MEM_COMMIT,
                    PAGE_EXECUTE_READWRITE
                )
                .is_null()
            );
            let f = base.add(KIND_EXIT.at - FRAME.len());
            std::ptr::copy_nonoverlapping(FRAME.as_ptr(), f, FRAME.len());
            let site = base.add(KIND_EXIT.at);
            std::ptr::copy_nonoverlapping(KIND_EXIT_BYTES.as_ptr(), site, 14);
            // The way back: `pop rsi` and the rest stand in as a `ret`.
            site.add(14).write(0xc3);
            let kind_bases: [u64; 6] = [0, 0x5c0f_0000, 0x5d0f_0000, 0, 0x591f_0000, 0];
            let call = |sz: u64, off: u64, k: u64| -> (u64, u64) {
                let out: u64;
                let rdi_out: u64;
                std::arch::asm!(
                    "call {f}",
                    f = in(reg) f,
                    inout("rcx") sz => _,
                    in("r15") off | 0xdead_0000_0000_0000,
                    in("rsi") kind_bases.as_ptr(),
                    in("r12") k,
                    inout("rdi") 0x7777_1234u64 => rdi_out,
                    out("rax") out, out("rdx") _, out("r8") _, out("r9") _,
                    out("r10") _, out("r11") _,
                );
                (out, rdi_out)
            };
            let asks = [(0x50u64, 0x1230u64, 1u64), (0x40, 0x80, 4), (0, 0x100, 2)];
            let want: Vec<(u64, u64)> = asks.iter().map(|&(s, o, k)| call(s, o, k)).collect();
            for (i, &(_, o, k)) in asks.iter().enumerate() {
                assert_eq!(want[i], (kind_bases[k as usize] + o, 0x7777_1234));
            }
            let mut head = 0u64;
            let mut slots = [[0u64; 4]; 4];
            let done = install_kind(
                base as usize,
                size,
                &raw mut head as usize,
                slots.as_mut_ptr() as usize,
                3,
            );
            assert_eq!(done, Patched::Done);
            assert_eq!(&*std::ptr::slice_from_raw_parts(site, 2), &[0xff, 0x25]);
            for (i, &(sz, o, k)) in asks.iter().enumerate() {
                assert_eq!(
                    call(sz, o, k),
                    want[i],
                    "ask {i}: the same address, rdi kept"
                );
                assert_eq!(head, i as u64 + 1, "ask {i}: one ticket");
                assert_eq!(
                    slots[i][..3],
                    [want[i].0, want[i].0 + sz, i as u64 + 1],
                    "ask {i}: [address, address + size)"
                );
            }
            assert_eq!(
                install_kind(base as usize, size, 0, 0, 0),
                Patched::Differs,
                "its bytes are ours now"
            );
            VirtualFree(base.cast(), 0, MEM_RELEASE);
        }
    }

    /// Every heap-feed site against the title's exe on this PC (its sections
    /// mapped by hand), and the split globals' stores the report reads:
    /// `cargo test -p victory-loader heap_feed_hook -- --ignored`, with
    /// `VICTORY_TITLE_EXE` (default `D:\Games\Title\game_scarlett_master.exe`).
    /// Reads only; skipped without the exe.
    #[test]
    #[ignore = "reads the title's exe from this PC"]
    fn the_sites_match_the_local_title() {
        let path = std::env::var("VICTORY_TITLE_EXE")
            .unwrap_or_else(|_| r"D:\Games\Title\game_scarlett_master.exe".into());
        let Ok(b) = std::fs::read(&path) else {
            eprintln!("no {path}: skipped");
            return;
        };
        let u16_at = |o: usize| u16::from_le_bytes(b[o..o + 2].try_into().unwrap()) as usize;
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        let pe = u32_at(0x3c);
        let (n, opt) = (u16_at(pe + 6), pe + 24);
        let sec = opt + u16_at(pe + 20);
        let at = |rva: usize| -> &[u8] {
            for i in 0..n {
                let s = sec + 40 * i;
                let (vsize, va, raw_size, raw) = (
                    u32_at(s + 8),
                    u32_at(s + 12),
                    u32_at(s + 16),
                    u32_at(s + 20),
                );
                if va <= rva && rva < va + vsize.max(raw_size) {
                    return &b[raw + rva - va..];
                }
            }
            panic!("{rva:#x} in no section");
        };
        for site in [&BUMP, &BUMP16, &TAKE_GFX, &TAKE_COMPUTE, &KIND_EXIT] {
            assert_eq!(
                &at(site.at)[..site.bytes.len()],
                site.bytes,
                "{} at {:#x}",
                site.what,
                site.at
            );
        }
        // `mov [rip+d], r15 / rbx / rax` at +0x1e86513 / +0x1e86547 /
        // +0x1e86578 store the three bases; `mov [rip+d], rbx` and
        // `vmovdqu [rip+d], xmm6` at +0x5c5ffd8 / +0x5c5ffdf the sizes.
        let rip = |insn: usize, len: usize, disp_at: usize| {
            let d = i32::from_le_bytes(at(insn)[disp_at..disp_at + 4].try_into().unwrap());
            (insn + len).wrapping_add_signed(d as isize)
        };
        assert_eq!(rip(0x1e86513, 7, 3), SPLIT_BASES[0]);
        assert_eq!(rip(0x1e86547, 7, 3), SPLIT_BASES[1]);
        assert_eq!(rip(0x1e86578, 7, 3), SPLIT_BASES[2]);
        assert_eq!(rip(0x5c5ffd8, 7, 3), SPLIT_SIZES[0]);
        assert_eq!(
            rip(0x5c5ffdf, 8, 4),
            SPLIT_SIZES[1],
            "the two sizes as one xmm"
        );
        // The allocator spills its size where the stub reads it, and the
        // only `je` to the site lands on its first byte.
        assert_eq!(&at(0x31e4f)[..5], &[0x48, 0x89, 0x4c, 0x24, 0x20]);
        assert_eq!(&at(0x31fca)[..2], &[0x0f, 0x84]);
        assert_eq!(rip(0x31fca, 6, 2), KIND_EXIT.at);
    }

    #[test]
    fn the_second_site_is_the_titles_16_byte_bump() {
        let b = BUMP16.bytes;
        assert_eq!(b.len(), 65);
        let d = i32::from_le_bytes(b[DISP_AT..DISP_END].try_into().unwrap());
        assert_eq!(
            (BUMP16.at + DISP_END) as i64 + i64::from(d),
            POOL_BASE as i64
        );
        assert_eq!(b[BODY16.end], 0x72);
        assert_eq!(BODY16.end + 2 + b[BODY16.end + 1] as usize, STORES16.end);
        assert_eq!(&b[STORES16.end..], &[0x31, 0xc0, 0xc3]);
        assert_eq!(b[STORES16.end - 1], 0xc3);
        let c = bump16_stub_code(0x1111_2222_3333, 0x4444_5555_6666, 0x7777_8888_9999, 0xffff);
        let jb = 7 + 10 + 3 + BODY16.len();
        assert_eq!(c[jb], 0x72);
        let fail = jb + 2 + c[jb + 1] as usize;
        assert_eq!(&c[fail..], &[0x31, 0xc0, 0xc3]);
        assert_eq!(&c[fail - 5..fail - 1], &[0x4d, 0x89, 0x4a, 0x10]);
    }

    /// [`BUMP16`]'s stub run against the title's own bytes: the same
    /// results and context, each allocation announced, rcx and r11 kept.
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn the_second_stub_bumps_as_the_title_does_and_announces() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const POOL: u64 = 0x3_0000_0000;
        // SAFETY: fresh memory of our own: the original at 0, its pool-base
        // pointer at 0x800, the stub at 0x1000.
        unsafe {
            let mem = VirtualAlloc(
                std::ptr::null(),
                0x2000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as *mut u8;
            assert!(!mem.is_null());
            let mut orig = BUMP16.bytes.to_vec();
            orig[DISP_AT..DISP_END].copy_from_slice(&(0x800i32 - DISP_END as i32).to_le_bytes());
            std::ptr::copy_nonoverlapping(orig.as_ptr(), mem, orig.len());
            mem.add(0x800).cast::<u64>().write(POOL);
            let mut head = 0u64;
            let mut slots = [[0u64; 4]; 8];
            let stub = bump16_stub_code(
                mem.add(0x800) as usize,
                &raw mut head as usize,
                slots.as_mut_ptr() as usize,
                7,
            );
            std::ptr::copy_nonoverlapping(stub.as_ptr(), mem.add(0x1000), stub.len());
            let mut a = vec![0u8; 0xa0];
            let mut b = vec![0u8; 0xa0];
            let top = POOL + 0x2_0000 - 0x18;
            for ctx in [&mut a, &mut b] {
                ctx[0x90..0x98].copy_from_slice(&top.to_le_bytes());
                ctx[0x98..0x9c].copy_from_slice(&(0x2_0000u32 - 0x18).to_le_bytes());
            }
            let asks: [u32; 10] = [
                0x18, 0x40, 0x3, 0x100, 0x1_0000, 0x2_0000, 0x7, 0, 0x8000, 0x30,
            ];
            let mut announced = 0u64;
            for (i, &size) in asks.iter().enumerate() {
                let top_before = u64::from_le_bytes(b[0x90..0x98].try_into().unwrap());
                let call = |f: *mut u8, ctx: &mut Vec<u8>| {
                    let out: u64;
                    let rcx_out: u64;
                    let r11_out: u64;
                    std::arch::asm!(
                        "call {f}",
                        f = in(reg) f,
                        inout("rcx") ctx.as_mut_ptr() as u64 => rcx_out,
                        inout("r11") 0x5a5a_1234u64 => r11_out,
                        inout("rdx") u64::from(size) | 0xdead_0000_0000_0000 => _,
                        out("rax") out, out("r8") _, out("r9") _, out("r10") _,
                    );
                    assert_eq!(rcx_out, ctx.as_mut_ptr() as u64, "ask {i}: rcx kept");
                    assert_eq!(r11_out, 0x5a5a_1234, "ask {i}: r11 kept");
                    out
                };
                let ra = call(mem, &mut a);
                let rb = call(mem.add(0x1000), &mut b);
                assert_eq!(ra, rb, "ask {i}: the same address");
                assert_eq!(a, b, "ask {i}: the same context");
                if ra != 0 {
                    assert_eq!(ra % 16, 0);
                    let s = &slots[(announced & 7) as usize];
                    assert_eq!(s[2], announced + 1, "ask {i}: announced");
                    assert_eq!((s[0], s[1]), (ra, top_before), "ask {i}: [new, old top)");
                    assert!(s[1] - s[0] >= u64::from(size));
                    announced += 1;
                }
                assert_eq!(head, announced, "ask {i}: one ticket per success");
            }
            assert_eq!(announced, 9, "all but the 0x2_0000 ask");
            VirtualFree(mem.cast(), 0, MEM_RELEASE);
        }
    }

    /// `install_bump16` on an image copy: the jump in, a call through the
    /// site announces, a second install is refused.
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn install_bump16_patches_only_the_titles_bytes() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let size = POOL_BASE + 0x1000;
        // SAFETY: fresh reserved memory; only the pages used committed.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_EXECUTE_READWRITE)
                as *mut u8;
            assert!(!base.is_null());
            for at in [BUMP16.at & !0xfff, POOL_BASE & !0xfff] {
                assert!(
                    !VirtualAlloc(
                        base.add(at).cast(),
                        0x1000,
                        MEM_COMMIT,
                        PAGE_EXECUTE_READWRITE
                    )
                    .is_null()
                );
            }
            std::ptr::copy_nonoverlapping(
                BUMP16.bytes.as_ptr(),
                base.add(BUMP16.at),
                BUMP16.bytes.len(),
            );
            base.add(POOL_BASE).cast::<u64>().write(0x5000_0000);
            let mut head = 0u64;
            let mut slots = [[0u64; 4]; 2];
            let done = install_bump16(
                base as usize,
                size,
                &raw mut head as usize,
                slots.as_mut_ptr() as usize,
                1,
            );
            assert_eq!(done, Patched::Done);
            let mut ctx = vec![0u8; 0xa0];
            ctx[0x90..0x98].copy_from_slice(&0x5000_1000u64.to_le_bytes());
            ctx[0x98..0x9c].copy_from_slice(&0x1000u32.to_le_bytes());
            type Bump = unsafe extern "win64" fn(*mut u8, u32) -> u64;
            let f: Bump = std::mem::transmute(base.add(BUMP16.at));
            assert_eq!(f(ctx.as_mut_ptr(), 0x101), 0x5000_0ef0);
            assert_eq!(slots[0][..3], [0x5000_0ef0, 0x5000_1000, 1]);
            assert_eq!(
                install_bump16(base as usize, size, 0, 0, 0),
                Patched::Differs
            );
            VirtualFree(base.cast(), 0, MEM_RELEASE);
        }
    }
}
