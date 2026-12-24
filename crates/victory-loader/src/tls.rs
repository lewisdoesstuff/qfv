//! Static TLS of an executable mapped as a DLL.
//!
//! An exe always gets TLS index 0, so title code reaches its thread-local
//! block as `mov r64, gs:[0x58]` (the thread's TLS array) followed by
//! `[r64]`, without reading `_tls_index`. Mapped as a DLL, the image gets
//! another index. Every such load is turned into a call to a thunk that
//! yields `&array[index]` instead, and the image's `_tls_index` (which CRT
//! code does read, and adds to the array pointer) is set to 0.
//!
//! By default ([`inline`]; `VICTORY_HOOK_TLS_INLINE=0` keeps the thunks) each
//! load reads the answer from
//! a slot of the thread's own instead, with no call. The title has 53,246 such
//! loads, one for every 500 of its instructions, in its allocator, its
//! lock and its render calls among others.

use std::ffi::c_void;

use anyhow::{Result, bail};
use victory_pe::ImageInfo;
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READWRITE,
    VirtualAlloc, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const TLS64_ADDRESS_OF_INDEX: usize = 16;
/// `mov r64, gs:[0x58]` is `65 REX 8B ModRM 25 58 00 00 00`.
const LOAD_LEN: usize = 9;
const THUNK_SIZE: usize = 32;

/// The TLS index the OS gave the title's image (`u32::MAX`: none yet).
/// Ported from LARP (GPL-3.0), `larp-loader/src/tls.rs`.
static TITLE_INDEX: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

/// The slot of the thread's TLS array that holds the title's static TLS
/// block (`gs:[0x58]` then `[index]`): what the title's `[gs:58h][0]`
/// reads once its loads are redirected. The title's own `_tls_index` is
/// 0 by then, and slot 0 is another module's block. `None` before the
/// image is mapped, or if it has no static TLS.
pub fn title_tls_index() -> Option<u32> {
    let index = TITLE_INDEX.load(std::sync::atomic::Ordering::Relaxed);
    (index != u32::MAX).then_some(index)
}

/// Redirects the image's TLS-array loads if the OS gave it an index other
/// than 0. Returns the number of loads patched.
///
/// # Safety
/// `base` is the image `info` describes, mapped and not yet running.
pub(crate) unsafe fn redirect(base: usize, info: &ImageInfo) -> Result<usize> {
    let Some(tls) = &info.tls else { return Ok(0) };
    // SAFETY: the TLS directory and the index it points to are in the image;
    // the OS relocated the pointer and wrote the index.
    let index_at = unsafe {
        ((base + tls.directory_rva as usize + TLS64_ADDRESS_OF_INDEX) as *const usize).read()
    } as *mut u32;
    // SAFETY: as above.
    let index = unsafe { index_at.read() };
    TITLE_INDEX.store(index, std::sync::atomic::Ordering::Relaxed);
    if index == 0 {
        return Ok(0);
    }
    let inline = inline::prepare(index);
    let thunks = match inline {
        Some(_) => 0,
        None => thunks(near(base, info.size_of_image as usize, 4096)?, index)?,
    };
    let mut patched = 0;
    for section in info
        .sections
        .iter()
        .filter(|s| s.characteristics & SCN_MEM_EXECUTE != 0)
    {
        let start = base + section.rva as usize;
        let len = section.virtual_size as usize;
        let mut old = 0;
        // SAFETY: the section is part of the mapped image.
        if unsafe { VirtualProtect(start as _, len, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
            bail!(
                "VirtualProtect(code) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        // SAFETY: writable now, and no title code runs yet.
        let code = unsafe { std::slice::from_raw_parts_mut(start as *mut u8, len) };
        patched += match inline {
            Some(load) => patch(code, |_, rex, modrm| load.code(rex, modrm)),
            None => patch(code, |i, rex, modrm| call(start + i, thunks, rex, modrm)),
        };
        // SAFETY: restoring the protection we changed; flushing our own code.
        unsafe {
            VirtualProtect(start as _, len, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), start as _, len);
        }
    }
    // SAFETY: see `index_at`; `.data` is writable.
    unsafe { index_at.write(0) };
    tracing::info!(
        index,
        patched,
        inline = inline.is_some(),
        "static TLS redirected"
    );
    Ok(patched)
}

/// The register that a load's REX and ModRM name.
fn register(rex: u8, modrm: u8) -> usize {
    usize::from((modrm >> 3) & 7) | if rex & 4 != 0 { 8 } else { 0 }
}

/// Rewrites each `mov r64, gs:[0x58]` in `code` as what `with` gives for its
/// offset, REX and ModRM.
fn patch(code: &mut [u8], with: impl Fn(usize, u8, u8) -> [u8; LOAD_LEN]) -> usize {
    let mut count = 0;
    let mut i = 0;
    while i + LOAD_LEN <= code.len() {
        let c = &code[i..i + LOAD_LEN];
        let rex = c[1];
        // shortcut: a byte match, not a decode. In the title all
        // 53,246 hits are instruction starts and none is missed (checked
        // against a full disassembly); decode .text if a title shows one.
        if c[0] == 0x65
            && (rex == 0x48 || rex == 0x4C)
            && c[2] == 0x8B
            && c[3] & 0xC7 == 0x04
            && c[4..] == [0x25, 0x58, 0, 0, 0]
            && register(rex, c[3]) != 4
        {
            let new = with(i, rex, c[3]);
            code[i..i + LOAD_LEN].copy_from_slice(&new);
            count += 1;
            i += LOAD_LEN;
        } else {
            i += 1;
        }
    }
    count
}

/// `call thunks[r]; nop4` for the load at address `at`. `thunks` must be
/// within 2 GiB of it.
fn call(at: usize, thunks: usize, rex: u8, modrm: u8) -> [u8; LOAD_LEN] {
    let to = thunks + register(rex, modrm) * THUNK_SIZE;
    let rel = (to as i64 - (at + 5) as i64) as i32;
    let mut c = [0xE8, 0, 0, 0, 0, 0x0F, 0x1F, 0x40, 0x00];
    c[1..5].copy_from_slice(&rel.to_le_bytes());
    c
}

/// Every thread has 64 slots in its own environment block for `TlsAlloc`.
/// Two of them stand in for the TLS array:
///
/// ```text
/// slot b: the title's TLS block of this thread
/// slot a: the address of slot b
/// ```
///
/// `mov r, gs:[slot a]` then gives an array of one entry, whose entry 0 is
/// the title's block: what the title's load gave on the console. It is the
/// load that the title has, with another displacement: the same length, no
/// flag, no stack, no call.
///
/// Slot b holds the block and not its place in the array, because Windows may
/// move the array when a DLL is loaded. The block stays for the thread's life.
///
/// The slots are filled before any title code runs on a thread
/// ([`this_thread`], from our TLS callback, which runs the title's own
/// ones after it), and for the threads that exist when the image is mapped.
pub(crate) mod inline {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    use windows_sys::Win32::System::Threading::{TlsAlloc, TlsFree};

    use super::LOAD_LEN;

    /// The thread environment block: the TLS array, and the 64 slots.
    const TEB_TLS_ARRAY: usize = 0x58;
    const TEB_SLOTS: usize = 0x1480;
    const TEB_SLOTS_LEN: u32 = 64;

    static ARMED: AtomicBool = AtomicBool::new(false);
    static ARRAY_SLOT: AtomicU32 = AtomicU32::new(0);
    static BLOCK_SLOT: AtomicU32 = AtomicU32::new(0);
    static INDEX: AtomicU32 = AtomicU32::new(0);

    /// How a load reads the title's TLS.
    #[derive(Clone, Copy)]
    pub(super) struct Load {
        /// Offset of slot a in the thread environment block.
        at: u32,
    }

    impl Load {
        /// `mov r64, gs:[at]` for the register that `rex` and `modrm` name.
        pub(super) fn code(self, rex: u8, modrm: u8) -> [u8; LOAD_LEN] {
            let mut c = [0x65, rex, 0x8B, modrm, 0x25, 0, 0, 0, 0];
            c[5..].copy_from_slice(&self.at.to_le_bytes());
            c
        }
    }

    /// Takes two slots and fills them for every thread, if the switch asks for
    /// it. `None`: the loads go through thunks.
    pub(super) fn prepare(index: u32) -> Option<Load> {
        if !crate::title_hooks::parity_asked("VICTORY_HOOK_TLS_INLINE") {
            return None;
        }
        match arm(index) {
            Ok(load) => Some(load),
            Err(why) => {
                tracing::warn!("title hook tls-inline: {why}; the loads go through thunks");
                None
            }
        }
    }

    pub(super) fn arm(index: u32) -> Result<Load, &'static str> {
        // SAFETY: takes two of the process's slots.
        let (a, b) = unsafe { (TlsAlloc(), TlsAlloc()) };
        if a.max(b) >= TEB_SLOTS_LEN {
            for slot in [a, b] {
                // SAFETY: taken above; one that was not is refused.
                unsafe { TlsFree(slot) };
            }
            return Err("no slot left in the thread environment block");
        }
        ARRAY_SLOT.store(a, Ordering::Relaxed);
        BLOCK_SLOT.store(b, Ordering::Relaxed);
        INDEX.store(index, Ordering::Relaxed);
        // From here on every new thread fills its own.
        ARMED.store(true, Ordering::SeqCst);
        crate::threads::each_environment(|teb| {
            // SAFETY: the environment block of a thread of this process.
            unsafe { fill(teb) }
        })?;
        Ok(Load {
            at: TEB_SLOTS as u32 + 8 * a,
        })
    }

    /// This thread's slots, before title code can run on it.
    pub(crate) fn this_thread() {
        if ARMED.load(Ordering::SeqCst) {
            let teb: usize;
            // SAFETY: `gs:[30h]` is the thread environment block's address.
            unsafe {
                std::arch::asm!("mov {}, gs:[0x30]", out(reg) teb,
                    options(nostack, readonly, preserves_flags));
                fill(teb);
            }
        }
    }

    /// What slot a of this thread holds.
    #[cfg(test)]
    pub(super) fn slot_a() -> usize {
        // SAFETY: a slot taken with `TlsAlloc`.
        let value = unsafe {
            windows_sys::Win32::System::Threading::TlsGetValue(ARRAY_SLOT.load(Ordering::Relaxed))
        };
        value as usize
    }

    /// # Safety
    /// `teb` is the environment block of a live thread of this process.
    unsafe fn fill(teb: usize) {
        let [a, b, index] =
            [&ARRAY_SLOT, &BLOCK_SLOT, &INDEX].map(|v| v.load(Ordering::Relaxed) as usize);
        // SAFETY: the caller's promise. An array that is there has a block for
        // every mapped image.
        unsafe {
            let array = *((teb + TEB_TLS_ARRAY) as *const *const usize);
            if array.is_null() {
                return; // Not started yet: it fills its own.
            }
            let slot = |n: usize| (teb + TEB_SLOTS + 8 * n) as *mut usize;
            slot(b).write_volatile(*array.add(index));
            slot(a).write_volatile(slot(b) as usize);
        }
    }
}

/// Fills `block` with one thunk per register: `mov r, gs:[0x58];
/// lea r, [r + index * 8]; ret` (flags untouched, like the load it replaces).
fn thunks(block: *mut u8, index: u32) -> Result<usize> {
    let disp = (index * 8).to_le_bytes();
    for reg in 0..16u8 {
        let (r, low) = (reg >> 3, reg & 7);
        let mut code = vec![0x65, 0x48 | r << 2, 0x8B, low << 3 | 4, 0x25, 0x58, 0, 0, 0];
        code.extend([0x48 | r << 2 | r, 0x8D, 0x80 | low << 3 | low]);
        if low == 4 {
            code.push(0x24); // SIB: [r12 + disp32]
        }
        code.extend(disp);
        code.push(0xC3);
        // SAFETY: `block` holds 16 thunks and is still writable.
        unsafe {
            std::ptr::copy_nonoverlapping(
                code.as_ptr(),
                block.add(usize::from(reg) * THUNK_SIZE),
                code.len(),
            )
        };
    }
    let mut old = 0;
    // SAFETY: `block` is our allocation of one page.
    if unsafe { VirtualProtect(block as _, 4096, PAGE_EXECUTE_READ, &mut old) } == 0 {
        bail!(
            "VirtualProtect(TLS thunks) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    Ok(block as usize)
}

/// `len` writable bytes within `rel32` reach of `[base, base + size)`. Leaked:
/// title code calls into them for the life of the process.
pub(crate) fn near(base: usize, size: usize, len: usize) -> Result<*mut u8> {
    const GRANULE: usize = 0x1_0000;
    // The search spans 1 GiB each side, so every call site stays in reach.
    if size >= 1 << 30 {
        bail!("image too large for TLS thunks within rel32 reach");
    }
    let above = (base + size).next_multiple_of(GRANULE);
    for k in 0..(1usize << 14) {
        for hint in [
            base.checked_sub((k + 1) * GRANULE),
            Some(above + k * GRANULE),
        ] {
            let Some(hint) = hint else { continue };
            // SAFETY: a fresh allocation at a free address, or null.
            let p = unsafe {
                VirtualAlloc(
                    hint as *const c_void,
                    len,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
            };
            if !p.is_null() {
                return Ok(p.cast());
            }
        }
    }
    bail!("no free page near the image for TLS thunks")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reads the thread's TLS array pointer the way title code does.
    fn tls_array() -> usize {
        let array: usize;
        // SAFETY: reads TEB.ThreadLocalStoragePointer.
        unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array) };
        array
    }

    #[test]
    fn loads_become_calls_that_yield_the_title_slot() {
        let page = near(tls_array as *const () as usize, 0, 4096).unwrap();
        let thunks = thunks(near(page as usize, 4096, 4096).unwrap(), 3).unwrap();
        returned_by_each_load(page, |i, rex, modrm| {
            (
                call(page as usize + i, thunks, rex, modrm),
                tls_array() + 3 * 8,
            )
        });
    }

    /// The loads read slot a, whose array of one entry holds the block: on
    /// this thread, on one that was there before the slots were taken, and on
    /// one that starts after.
    #[test]
    fn inline_loads_yield_an_array_of_the_titles_block() {
        use std::sync::mpsc::channel;
        // Our own image's TLS stands in for the title's.
        unsafe extern "C" {
            static _tls_index: u32;
        }
        // SAFETY: the linker's word, set when the image was mapped.
        let index = unsafe { _tls_index };
        // Entry 0 of the array in slot a, and the block it should be.
        let both = move || {
            // SAFETY: the array has every image's block; slot a is filled.
            unsafe {
                (
                    *(inline::slot_a() as *const usize),
                    *((tls_array() + 8 * index as usize) as *const usize),
                )
            }
        };
        let (ready, is_ready) = channel::<()>();
        let (go, wait) = channel::<()>();
        let before = std::thread::spawn(move || {
            ready.send(()).unwrap();
            wait.recv().unwrap();
            both()
        });
        is_ready.recv().unwrap();
        let load = inline::arm(index).unwrap();
        let page = near(tls_array as *const () as usize, 0, 4096).unwrap();
        returned_by_each_load(page, |_, rex, modrm| {
            (load.code(rex, modrm), inline::slot_a())
        });
        go.send(()).unwrap();
        let after = std::thread::spawn(both);
        for (entry, block) in [both(), before.join().unwrap(), after.join().unwrap()] {
            assert_ne!(block, 0);
            assert_eq!(entry, block);
        }
    }

    /// Runs a load into rax, r8 and r12, rewritten as `with` says (the bytes,
    /// and what the load then gives).
    fn returned_by_each_load(
        page: *mut u8,
        with: impl Fn(usize, u8, u8) -> ([u8; LOAD_LEN], usize),
    ) {
        // (before the load, REX, ModRM, after the load): each case returns
        // the loaded register in rax; r12 is saved, being callee-saved.
        let cases: [(&[u8], u8, u8, &[u8]); 3] = [
            (&[], 0x48, 0x04, &[0xC3]),                   // rax
            (&[], 0x4C, 0x04, &[0x4C, 0x89, 0xC0, 0xC3]), // r8
            (
                &[0x41, 0x54],
                0x4C,
                0x24,
                &[0x4C, 0x89, 0xE0, 0x41, 0x5C, 0xC3],
            ), // r12
        ];
        for (before, rex, modrm, after) in cases {
            let mut code = before.to_vec();
            code.extend([0x65, rex, 0x8B, modrm, 0x25, 0x58, 0, 0, 0]);
            code.extend(after);
            // SAFETY: the page is ours and writable.
            let bytes = unsafe { std::slice::from_raw_parts_mut(page, code.len()) };
            bytes.copy_from_slice(&code);
            let given = std::cell::Cell::new(0);
            let patched = patch(bytes, |i, rex, modrm| {
                let (code, gives) = with(i, rex, modrm);
                given.set(gives);
                code
            });
            assert_eq!(patched, 1);
            let mut old = 0;
            // SAFETY: our page, made executable to run the patched code.
            unsafe { VirtualProtect(page as _, 4096, PAGE_EXECUTE_READ, &mut old) };
            // SAFETY: the page holds the patched load and a return.
            let f: extern "system" fn() -> usize = unsafe { std::mem::transmute(page) };
            assert_eq!(f(), given.get(), "REX {rex:#x} ModRM {modrm:#x}");
            // SAFETY: our page again.
            unsafe { VirtualProtect(page as _, 4096, PAGE_READWRITE, &mut old) };
        }
    }
}
