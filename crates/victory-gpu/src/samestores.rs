//! `VICTORY_SKIP_SAME_STORES` (toggled, on; `=0` off): the title's flag stores that
//! change nothing are not made, so that they do not open a guard.
//!
//! Reaudit's pool-writer-2026-11-30.md ("Run 910"): 85% of the guard faults
//! through the 0x4 alias of the pool's pages come from three title sites
//! that set or clear one flag bit of an object, again every frame. To x86
//! that is a write, so the first one on a read-only guard block faults, the
//! pool's view of the block is opened, and its pages are read and compared
//! (run 910: 3.2 of 3.4 MB a frame of PC copies unchanged; the card copies'
//! 9.3–9.5 MB come from the same opener).
//!
//! Each site is a lone `or byte [m], bit` or `and byte [m], !bit`. Each is
//! replaced by a jump to code of ours, near the image, that reads the byte
//! first and stores only if the bit would change:
//!
//! ```text
//!     cmp  byte [switch], 0 ; je store    (switch off: as the title did)
//!     test byte [m], bit    ; jnz skip    (or: the bit is already set)
//!                           ; jz skip     (and: the bit is already clear)
//! store:
//!     <the title's instruction>
//! skip:
//!     jmp  <the next instruction>
//! ```
//!
//! The originals are not locked, so they are plain read-modify-writes, and
//! leaving out one that would not change the byte is the interleaving where
//! it ran just before any other change of the byte. A read does not fault on
//! a write guard. At each site the flags the store would have set are dead
//! (the next instructions set them again before any read), so `test` leaving
//! other flags is harmless. Reaudit's other 12% (a refcount's `lock inc` and
//! `lock dec`, net zero) are left alone.
//!
//! Run 916 (release in-run A/B, 7 cycles): wall -1.6 +-0.7 ms (t=-4.7),
//! the refresh checks that copy 26.5 -> 8.4 ms a frame summed, 35 -> 23 MB
//! a frame copied in all. On by default since.
//!
//! The patch is made unless the switch is `0` (or when `VICTORY_AB` names
//! it). The switch's byte in our code page follows `toggled!` at each
//! present ([`follow`]), so an in-run A/B flips it.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

const SWITCH: &str = "VICTORY_SKIP_SAME_STORES";

/// A site: its image offset and the instruction there (game_scarlett_master
/// 1.0.2.1, compared before it is patched). Each instruction is the whole
/// window patched, and the next instruction is where it goes back to.
pub struct Site {
    pub at: usize,
    pub bytes: &'static [u8],
}

pub const SITES: [Site; 5] = [
    // 6,826 of 910's 10,488 alias faults: `or byte [r9+0x9e], 1`.
    Site {
        at: 0x4e9d2ae,
        bytes: &[0x41, 0x80, 0x89, 0x9e, 0x00, 0x00, 0x00, 0x01],
    },
    // 1,480: `or byte [r9+0x31], 0x80`, a loop over an array of objects
    // (+0x4e9d800, which the first site's function calls). The next two are
    // the same loop over the function's next two arrays.
    Site {
        at: 0x4e9d821,
        bytes: &[0x41, 0x80, 0x49, 0x31, 0x80],
    },
    Site {
        at: 0x4e9d84f,
        bytes: &[0x41, 0x80, 0x49, 0x31, 0x80],
    },
    Site {
        at: 0x4e9d87d,
        bytes: &[0x41, 0x80, 0x49, 0x31, 0x80],
    },
    // 618: `and byte [rax+0x9c], 0xfb`; +0x4ff4b6f after it is a jump target.
    Site {
        at: 0x4ff4b68,
        bytes: &[0x80, 0xa0, 0x9c, 0x00, 0x00, 0x00, 0xfb],
    },
];

/// The switch's byte in our code page (0 until patched).
static SWITCH_AT: AtomicUsize = AtomicUsize::new(0);
/// Sites patched (the loader's `Done`).
static PATCHED: AtomicU32 = AtomicU32::new(0);

/// Whether the switch can be on in this run: the patch is wanted.
pub fn wanted() -> bool {
    #[cfg(windows)]
    if crate::ab::bit(SWITCH).is_some() {
        return true;
    }
    std::env::var_os(SWITCH).is_none_or(|v| v != "0")
}

/// An `[REX] 80 /1 ib` (or) or `[REX] 80 /4 ib` (and) of one bit, without a
/// RIP-relative operand: (whether it is the `or`, the length of its prefix
/// and memory operand, the bit).
fn parse(b: &[u8]) -> Option<(bool, usize, u8)> {
    let rex = usize::from(b.first().is_some_and(|x| x & 0xf0 == 0x40));
    if *b.get(rex)? != 0x80 {
        return None;
    }
    let modrm = *b.get(rex + 1)?;
    let (md, reg, rm) = (modrm >> 6, (modrm >> 3) & 7, modrm & 7);
    if md == 3 || (md == 0 && rm == 5) {
        return None;
    }
    let sib = usize::from(rm == 4);
    if sib == 1 && md == 0 && b.get(rex + 2)? & 7 == 5 {
        return None;
    }
    let disp = [0usize, 1, 4][usize::from(md)];
    let len = rex + 2 + sib + disp;
    if b.len() != len + 1 {
        return None;
    }
    let imm = b[len];
    let (or, bit) = match reg {
        1 => (true, imm),
        4 => (false, !imm),
        _ => return None,
    };
    (bit.count_ones() == 1).then_some((or, len, bit))
}

/// The code of ours for `site`, whose code is at `at`, the switch's byte at
/// `switch`, going back to `back`.
fn stub(bytes: &[u8], at: usize, switch: usize, back: usize) -> Option<Vec<u8>> {
    let (or, len, bit) = parse(bytes)?;
    let n = bytes.len();
    let mut c = Vec::with_capacity(11 + 2 * n + 14);
    // cmp byte [rip + rel], 0
    let rel = i32::try_from(switch as i64 - (at as i64 + 7)).ok()?;
    c.extend_from_slice(&[0x80, 0x3d]);
    c.extend_from_slice(&rel.to_le_bytes());
    c.push(0);
    // je store
    c.extend_from_slice(&[0x74, u8::try_from(n + 2).ok()?]);
    // test byte [m], bit: the same prefix and operand, F6 /0.
    let rex = usize::from(bytes[0] & 0xf0 == 0x40);
    c.extend_from_slice(&bytes[..rex]);
    c.push(0xf6);
    c.push(bytes[rex + 1] & 0xc7);
    c.extend_from_slice(&bytes[rex + 2..len]);
    c.push(bit);
    // jnz skip (or) / jz skip (and)
    c.extend_from_slice(&[if or { 0x75 } else { 0x74 }, u8::try_from(n).ok()?]);
    // store: the title's instruction.
    c.extend_from_slice(bytes);
    // skip: jmp [rip + 0]; the next instruction.
    c.extend_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
    c.extend_from_slice(&(back as u64).to_le_bytes());
    Some(c)
}

/// The code to write at each of [`SITES`] for an image at `base` of `size`
/// bytes, with our code made near it; `None` (said why) if it could not be.
#[cfg(windows)]
pub fn patches(base: usize, size: usize) -> Option<Vec<Vec<u8>>> {
    // The switch's byte in slot 0, each site's code `CODE_AT` into a slot
    // after it.
    let page = near(base, size, (SITES.len() + 1) * SLOT)?;
    if page <= base || page - base + (SITES.len() + 1) * SLOT > u32::MAX as usize {
        tracing::warn!("same stores: our code is not above the image: not patched");
        return None;
    }
    let mut out = Vec::with_capacity(SITES.len());
    let mut table: Vec<[u32; 3]> = Vec::with_capacity(SITES.len());
    for (i, s) in SITES.iter().enumerate() {
        let slot = page + (i + 1) * SLOT;
        let t = slot + CODE_AT;
        let site = base + s.at;
        // A fault in our code (its store on a guard) is unwound as one at
        // the site: the slot is given the site's function's unwind data. The
        // slot's start is `CODE_AT` before the code, past any prologue, so the
        // unwinder takes the code as the function's body (where the site
        // is). A site in a function without unwind data (a leaf) needs none.
        if let Some(unwind) = unwind_data(site, base) {
            table.push([(slot - base) as u32, (slot + SLOT - base) as u32, unwind]);
        }
        let Some(code) = stub(s.bytes, t, page, site + s.bytes.len()) else {
            tracing::warn!(
                at = format_args!("{:#x}", s.at),
                "same stores: a site not understood"
            );
            return None;
        };
        assert!(CODE_AT + code.len() <= SLOT);
        // SAFETY: our own page, read-write-execute, `SLOT` bytes a site.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), t as *mut u8, code.len()) };
        let rel = i64::try_from(t).ok()? - i64::try_from(site + 5).ok()?;
        let Ok(rel) = i32::try_from(rel) else {
            tracing::warn!(
                at = format_args!("{:#x}", s.at),
                "same stores: our code out of reach"
            );
            return None;
        };
        let mut jump = vec![0xe9];
        jump.extend_from_slice(&rel.to_le_bytes());
        jump.resize(s.bytes.len(), 0xcc);
        out.push(jump);
    }
    // SAFETY: flushing our own page's lines.
    unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            page as *const _,
            (SITES.len() + 1) * SLOT,
        );
    }
    tracing::info!(
        "same stores: {} of {} sites' code unwinds as its site's function",
        table.len(),
        SITES.len()
    );
    if !table.is_empty() {
        let table: &'static [[u32; 3]] = Box::leak(table.into_boxed_slice());
        // SAFETY: entries sorted, not overlapping, for the process's life.
        if unsafe { RtlAddFunctionTable(table.as_ptr(), table.len() as u32, base as u64) } == 0 {
            tracing::warn!(
                "same stores: Windows would not take our code's unwind data: not patched"
            );
            return None;
        }
    }
    SWITCH_AT.store(page, Relaxed);
    follow();
    Some(out)
}

/// Bytes a site's slot.
const SLOT: usize = 512;
/// Where a site's code begins in its slot: past the longest prologue (255).
const CODE_AT: usize = 256;

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn RtlAddFunctionTable(table: *const [u32; 3], count: u32, base: u64) -> u8;
    fn RtlLookupFunctionEntry(
        pc: u64,
        base: *mut u64,
        history: *mut std::ffi::c_void,
    ) -> *const [u32; 3];
}

/// The unwind data (an offset from `base`) of the function holding `at`,
/// if it has any and is of the image at `base`.
#[cfg(windows)]
fn unwind_data(at: usize, base: usize) -> Option<u32> {
    let mut image = 0u64;
    // SAFETY: a lookup in the process's function tables.
    let f = unsafe { RtlLookupFunctionEntry(at as u64, &mut image, std::ptr::null_mut()) };
    // SAFETY: the system's entry, three dwords.
    (!f.is_null() && image == base as u64).then(|| unsafe { (*f)[2] })
}

/// Read-write-execute memory of at least `len` bytes within reach of a
/// rel32 from anywhere in `[base, base + size)`.
#[cfg(windows)]
fn near(base: usize, size: usize, len: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
    };
    const BLOCK: usize = 64 << 10;
    let len = len.div_ceil(BLOCK) * BLOCK;
    let above = (base + size).div_ceil(BLOCK) * BLOCK;
    // Within 1 GiB either side: every site is within 2 GiB of it.
    for k in 0..(1usize << 30) / BLOCK {
        for at in [above + k * BLOCK, base.checked_sub((k + 1) * BLOCK)?] {
            // SAFETY: asks for free address space; nothing is overwritten.
            let got = unsafe {
                VirtualAlloc(
                    at as *const _,
                    len,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_EXECUTE_READWRITE,
                )
            };
            if got as usize == at {
                return Some(at);
            }
        }
    }
    tracing::warn!("same stores: no memory near the image for our code");
    None
}

/// The loader's word on site `i` of [`SITES`].
pub fn said(i: usize, done: &str) {
    if done.ends_with("Done") {
        PATCHED.fetch_add(1, Relaxed);
    }
    tracing::info!(
        done,
        at = format_args!("{:#x}", SITES[i].at),
        "a title flag store checked before it is made (VICTORY_SKIP_SAME_STORES)"
    );
}

/// The switch's byte follows `toggled!` (at each present, and when patched).
pub(crate) fn follow() {
    let at = SWITCH_AT.load(Relaxed);
    if at == 0 {
        return;
    }
    let on = crate::toggled!("VICTORY_SKIP_SAME_STORES", on);
    // SAFETY: our own page's first byte, read by the sites' code only.
    unsafe {
        let p = at as *mut u8;
        if p.read_volatile() != u8::from(on) {
            p.write_volatile(u8::from(on));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_site_is_understood() {
        for s in &SITES {
            assert!(parse(s.bytes).is_some(), "{:#x}", s.at);
        }
        assert_eq!(parse(SITES[0].bytes), Some((true, 7, 1)));
        assert_eq!(parse(SITES[1].bytes), Some((true, 4, 0x80)));
        assert_eq!(parse(SITES[4].bytes), Some((false, 6, 4)));
        // Not one bit, a register, RIP-relative: refused.
        assert_eq!(parse(&[0x41, 0x80, 0x49, 0x31, 0x81]), None);
        assert_eq!(parse(&[0x80, 0xc8, 0x01]), None);
        assert_eq!(parse(&[0x80, 0x0d, 0, 0, 0, 0, 0x01]), None);
    }

    #[test]
    fn the_stub_reads_then_stores_then_goes_back() {
        let c = stub(SITES[1].bytes, 0x1000, 0x0f00, 0xdead_beef).unwrap();
        #[rustfmt::skip]
        let want: &[u8] = &[
            0x80, 0x3d, 0xf9, 0xfe, 0xff, 0xff, 0x00, // cmp byte [rip-0x107], 0
            0x74, 0x07,                               // je store
            0x41, 0xf6, 0x41, 0x31, 0x80,             // test byte [r9+0x31], 0x80
            0x75, 0x05,                               // jnz skip
            0x41, 0x80, 0x49, 0x31, 0x80,             // or byte [r9+0x31], 0x80
            0xff, 0x25, 0, 0, 0, 0,                   // jmp [rip]
            0xef, 0xbe, 0xad, 0xde, 0, 0, 0, 0,
        ];
        assert_eq!(c, want);
        let c = stub(SITES[4].bytes, 0x1000, 0x0f00, 0).unwrap();
        // test byte [rax+0x9c], 4 ; jz skip
        assert_eq!(&c[9..18], &[0xf6, 0x80, 0x9c, 0, 0, 0, 0x04, 0x74, 0x07]);
    }

    /// A guard fault on a stub's store, in a function with a frame of its
    /// own, is unwound through the slot's unwind data to the function's
    /// caller (run 918: a stack walk from a stub without it crashed in the
    /// unwinder).
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn a_fault_in_a_stub_unwinds_to_the_sites_caller() {
        use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::SeqCst};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_READONLY, PAGE_READWRITE,
            VirtualAlloc, VirtualProtect,
        };
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn AddVectoredExceptionHandler(
                first: u32,
                handler: unsafe extern "system" fn(*mut *mut u32) -> i32,
            ) -> *mut std::ffi::c_void;
            fn RemoveVectoredExceptionHandler(h: *mut std::ffi::c_void) -> u32;
            fn RtlVirtualUnwind(
                kind: u32,
                image: u64,
                pc: u64,
                entry: *const [u32; 3],
                context: *mut u8,
                data: *mut *mut std::ffi::c_void,
                frame: *mut u64,
                pointers: *mut std::ffi::c_void,
            ) -> *mut std::ffi::c_void;
            fn GetModuleHandleExW(flags: u32, at: usize, module: *mut usize) -> i32;
        }
        static DATA: AtomicUsize = AtomicUsize::new(0);
        static CODE: AtomicUsize = AtomicUsize::new(0);
        static FAULTS: AtomicU32 = AtomicU32::new(0);
        static IN_EXE: AtomicU32 = AtomicU32::new(0);
        static SEEN: [AtomicUsize; 16] = [const { AtomicUsize::new(0) }; 16];
        unsafe extern "system" fn handler(info: *mut *mut u32) -> i32 {
            // SAFETY: the system's EXCEPTION_POINTERS; the record's code first.
            let code = unsafe { **info };
            let data = DATA.load(SeqCst);
            if code != 0xc000_0005 || data == 0 {
                return 0;
            }
            // Only a fault on this test's own page: the handler is
            // process-wide, and other tests (run beside this one) fault on
            // pages of theirs. EXCEPTION_RECORD: the first two information
            // words, at offset 32, are the access kind and the address.
            // SAFETY: the system's EXCEPTION_POINTERS; its record is read.
            let at = unsafe { (*info as *const u64).add(5).read() } as usize;
            if !(data..data + 0x1000).contains(&at) {
                return 0;
            }
            FAULTS.fetch_add(1, SeqCst);
            // The system's frame search: from the fault's context, function
            // entry and unwind, or a leaf's return address at rsp.
            #[repr(C, align(16))]
            struct Context([u8; 0x4d0]);
            let mut c = Context([0; 0x4d0]);
            // SAFETY: the system's CONTEXT for the fault, copied.
            unsafe {
                std::ptr::copy_nonoverlapping(*info.add(1) as *const u8, c.0.as_mut_ptr(), 0x4d0)
            };
            let get =
                |c: &Context, at: usize| u64::from_le_bytes(c.0[at..at + 8].try_into().unwrap());
            const RSP: usize = 0x98;
            const RIP: usize = 0xf8;
            let mut frames = [0usize; 16];
            let mut n = 0;
            while n < 16 {
                let rip = get(&c, RIP);
                if rip == 0 {
                    break;
                }
                frames[n] = rip as usize;
                n += 1;
                let mut image = 0;
                // SAFETY: lookups and unwinds on our copy of the context.
                unsafe {
                    let entry = RtlLookupFunctionEntry(rip, &mut image, std::ptr::null_mut());
                    if entry.is_null() {
                        let rsp = get(&c, RSP);
                        let back = (rsp as *const u64).read();
                        c.0[RIP..RIP + 8].copy_from_slice(&back.to_le_bytes());
                        c.0[RSP..RSP + 8].copy_from_slice(&(rsp + 8).to_le_bytes());
                    } else {
                        let (mut data, mut frame) = (std::ptr::null_mut(), 0);
                        RtlVirtualUnwind(
                            0,
                            image,
                            rip,
                            entry,
                            c.0.as_mut_ptr(),
                            &mut data,
                            &mut frame,
                            std::ptr::null_mut(),
                        );
                    }
                }
            }
            let mut exe = 0usize;
            let mut me = 0usize;
            // SAFETY: plain queries (from address, refcount unchanged).
            unsafe { GetModuleHandleExW(6, handler as *const () as usize, &mut me) };
            let code_at = CODE.load(SeqCst);
            let frames = &frames[..n];
            let after = frames
                .iter()
                .position(|&f| (code_at..code_at + 0x1000).contains(&f))
                .map_or(frames.len(), |p| p + 1);
            let found = frames[after..]
                .iter()
                .filter(|&&f| unsafe { GetModuleHandleExW(6, f, &mut exe) } != 0 && exe == me)
                .count();
            IN_EXE.store(found as u32, SeqCst);
            for (i, &f) in frames.iter().enumerate() {
                SEEN[i].store(f, SeqCst);
            }
            let mut old = 0;
            // SAFETY: the test's own page made writable again.
            unsafe { VirtualProtect(data as *const _, 0x1000, PAGE_READWRITE, &mut old) };
            -1
        }
        // SAFETY: fresh memory of ours: unwind data at +0x40, a function at
        // +0x100 with a 0x28-byte frame that jumps to the stub in a slot at
        // +0x400 (code at +0x500) and comes back to +0x180 to return.
        unsafe {
            let b = VirtualAlloc(
                std::ptr::null(),
                0x1000,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_EXECUTE_READWRITE,
            ) as usize;
            let data = VirtualAlloc(
                std::ptr::null(),
                0x1000,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            ) as usize;
            let put = |at: usize, bytes: &[u8]| {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), (b + at) as *mut u8, bytes.len())
            };
            *(b as *mut u8) = 1;
            // UNWIND_INFO v1: prologue 4 bytes, one code: at 4, alloc 0x28.
            put(0x40, &[0x01, 0x04, 0x01, 0x00, 0x04, 0x42, 0x00, 0x00]);
            // sub rsp, 0x28; mov r9, rcx; jmp stub
            put(0x100, &[0x48, 0x83, 0xec, 0x28, 0x49, 0x89, 0xc9, 0xe9]);
            let rel = (b + 0x500) as i64 - (b + 0x10c) as i64;
            put(0x108, &(rel as i32).to_le_bytes());
            // add rsp, 0x28; ret
            put(0x180, &[0x48, 0x83, 0xc4, 0x28, 0xc3]);
            let code = stub(SITES[1].bytes, b + 0x500, b, b + 0x180).unwrap();
            put(0x500, &code);
            let table: &'static [[u32; 3]] =
                Box::leak(vec![[0x100, 0x190, 0x40], [0x400, 0x600, 0x40]].into_boxed_slice());
            assert_ne!(RtlAddFunctionTable(table.as_ptr(), 2, b as u64), 0);
            let mut image = 0u64;
            let found =
                RtlLookupFunctionEntry((b + 0x510) as u64, &mut image, std::ptr::null_mut());
            assert!(!found.is_null(), "our slot's entry is not found");
            assert_eq!((image, (*found)[0]), (b as u64, 0x400));
            let found =
                RtlLookupFunctionEntry((b + 0x104) as u64, &mut image, std::ptr::null_mut());
            assert!(!found.is_null(), "the function's entry is not found");
            CODE.store(b, SeqCst);
            DATA.store(data, SeqCst);
            let h = AddVectoredExceptionHandler(1, handler);
            let mut old = 0;
            VirtualProtect(data as *const _, 0x1000, PAGE_READONLY, &mut old);
            let f: extern "C" fn(usize) = std::mem::transmute(b + 0x100);
            f(data);
            DATA.store(0, SeqCst);
            RemoveVectoredExceptionHandler(h);
            assert_eq!(FAULTS.load(SeqCst), 1);
            assert_eq!(*((data + 0x31) as *const u8), 0x80);
            // The walk went past the stub and the function into this test.
            let seen: Vec<String> = SEEN
                .iter()
                .map(|f| f.load(SeqCst))
                .take_while(|&f| f != 0)
                .map(|f| format!("{:#x}", f.wrapping_sub(b)))
                .collect();
            assert!(
                IN_EXE.load(SeqCst) >= 1,
                "the walk stopped in the stub: frames less our base {seen:?}"
            );
        }
    }

    /// The stubs run on real memory: a flag already set is not stored, one
    /// that is not is set, and with the switch off every store is made.
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn the_stubs_run() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_READONLY, VirtualAlloc,
            VirtualProtect,
        };
        // SAFETY: fresh memory of ours; the code below is the stubs plus a
        // `ret` to come back to, called with r9 / rax set by a small entry.
        unsafe {
            let code = VirtualAlloc(
                std::ptr::null(),
                0x1000,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_EXECUTE_READWRITE,
            ) as usize;
            let data =
                VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, 0x04) as usize;
            let switch = code;
            let ret = code + 0x800;
            *(ret as *mut u8) = 0xc3;
            // Entry: mov r9, rcx; mov rax, rcx; then the stub.
            let entry = code + 0x100;
            let pre: [u8; 6] = [0x49, 0x89, 0xc9, 0x48, 0x89, 0xc8];
            let or = stub(SITES[1].bytes, entry + pre.len(), switch, ret).unwrap();
            std::ptr::copy_nonoverlapping(pre.as_ptr(), entry as *mut u8, pre.len());
            std::ptr::copy_nonoverlapping(or.as_ptr(), (entry + 6) as *mut u8, or.len());
            let entry2 = code + 0x200;
            let and = stub(SITES[4].bytes, entry2 + pre.len(), switch, ret).unwrap();
            std::ptr::copy_nonoverlapping(pre.as_ptr(), entry2 as *mut u8, pre.len());
            std::ptr::copy_nonoverlapping(and.as_ptr(), (entry2 + 6) as *mut u8, and.len());
            let run_or: extern "C" fn(usize) = std::mem::transmute(entry);
            let run_and: extern "C" fn(usize) = std::mem::transmute(entry2);
            let byte = |off: usize| ((data + off) as *mut u8).read_volatile();
            let set = |off: usize, v: u8| ((data + off) as *mut u8).write_volatile(v);
            let mut old = 0;
            for on in [0u8, 1] {
                *(switch as *mut u8) = on;
                // A bit not set: set, the rest kept.
                VirtualProtect(data as *const _, 0x1000, 0x04, &mut old);
                set(0x31, 0x05);
                set(0x9c, 0x0c);
                run_or(data);
                run_and(data);
                assert_eq!((byte(0x31), byte(0x9c)), (0x85, 0x08));
                // Already so, on a read-only page: with the switch on no
                // store is made (no fault); off, the store faults.
                if on == 1 {
                    VirtualProtect(data as *const _, 0x1000, PAGE_READONLY, &mut old);
                    run_or(data);
                    run_and(data);
                    VirtualProtect(data as *const _, 0x1000, 0x04, &mut old);
                    assert_eq!((byte(0x31), byte(0x9c)), (0x85, 0x08));
                }
            }
        }
    }
}
