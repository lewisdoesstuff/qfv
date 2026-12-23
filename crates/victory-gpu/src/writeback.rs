//! The title's own write-backs of its processor caches (`VICTORY_CLWB_HOOK`,
//! on by default since run 744, `=0` off), patched to come here.
//!
//! Some of the console's memory is cached by the processor but not coherent
//! with the card (protection 0x2004, cached garlic, and the graphics ring).
//! The title writes its lines back before the card reads them, through a
//! helper (image offset [`HELPER`], `start` in rcx, `length` in rdx, `clwb`
//! per 64-byte line; 33 callers) and five loops inlined in one function
//! ([`INLINED`]). The exe has no `clflush`. The PC's memory is coherent, so
//! the `clwb` itself is not needed; what the ranges say is: these bytes are
//! written now, and the card is to read them.
//!
//! apps/victory has the loader put a jump to [`thunk`] at the helper and a
//! call at each loop ([`entry_code`], [`inlined_code`]); each range goes to
//! the heap feed (`crate::heap_feed::wrote_back`), which with
//! `VICTORY_VK_HEAP_FEED_COVER=ring` takes the graphics ring's writes from
//! here. That needs every site hooked ([`all_hooked`]): a title build whose
//! bytes differ keeps the feed's other cover.
//!
//! The call may come 50,000 times a second (run 727): nothing here locks or
//! allocates.
//!
//! (The D3D12 host also took these ranges for a dirty signal of cached
//! garlic, to leave its guards out there, and matched them against the
//! guards' faults. Both went with the guards.)

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Image offset of the title's write-back helper (game_scarlett_master.exe
/// 1.0.2.1), and its first 16 bytes (`lea rax, [rdx+rcx-1]; and rcx, -64;
/// nop dword [rax+0]`), compared before it is patched.
pub const HELPER: usize = 0x4e4b670;
pub const HELPER_BYTES: [u8; 16] = [
    0x48, 0x8D, 0x44, 0x0A, 0xFF, 0x48, 0x83, 0xE1, 0xC0, 0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00,
];

/// The title's write-back loops inlined in one function (+0x532f140, five:
/// the image holds six clwb, the helper's and these): each from its
/// `mov ecx, eax` (the length, from the call before) through its loop's
/// `jbe`, the start at `[rdi + offset]`.
pub const INLINED: [(usize, u8, &[u8]); 5] = [
    (
        0x532f197,
        0x00,
        &[
            0x89, 0xc1, 0x48, 0x8b, 0x07, 0x48, 0x8d, 0x4c, 0x01, 0xff, 0x48, 0x83, 0xe0, 0xc0,
            0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0f, 0xae,
            0x30, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xc8, 0x76, 0xf3,
        ],
    ),
    (
        0x532f1df,
        0x10,
        &[
            0x89, 0xc1, 0x48, 0x8b, 0x47, 0x10, 0x48, 0x8d, 0x4c, 0x01, 0xff, 0x48, 0x83, 0xe0,
            0xc0, 0x66, 0x90, 0x66, 0x0f, 0xae, 0x30, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xc8,
            0x76, 0xf3,
        ],
    ),
    (
        0x532f21f,
        0x20,
        &[
            0x89, 0xc1, 0x48, 0x8b, 0x47, 0x20, 0x48, 0x8d, 0x4c, 0x01, 0xff, 0x48, 0x83, 0xe0,
            0xc0, 0x66, 0x90, 0x66, 0x0f, 0xae, 0x30, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xc8,
            0x76, 0xf3,
        ],
    ),
    (
        0x532f26d,
        0x30,
        &[
            0x89, 0xc1, 0x48, 0x8b, 0x47, 0x30, 0x48, 0x8d, 0x4c, 0x01, 0xff, 0x48, 0x83, 0xe0,
            0xc0, 0x0f, 0x1f, 0x40, 0x00, 0x66, 0x0f, 0xae, 0x30, 0x48, 0x83, 0xc0, 0x40, 0x48,
            0x39, 0xc8, 0x76, 0xf3,
        ],
    ),
    (
        0x532f2ab,
        0x40,
        &[
            0x89, 0xc1, 0x48, 0x8b, 0x47, 0x40, 0x48, 0x8d, 0x4c, 0x01, 0xff, 0x48, 0x83, 0xe0,
            0xc0, 0x66, 0x0f, 0xae, 0x30, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xc8, 0x76, 0xf3,
        ],
    ),
];

/// The code for [`INLINED`]`[i]`: `mov r11, stub; call r11` (r11 and rdx are
/// dead after the call before each site), then nops to the site's end. The
/// stub gives [`thunk`] the start and length, which notes them and returns;
/// as at the helper, no clwb runs (the PC's memory is coherent).
pub fn inlined_code(i: usize) -> Vec<u8> {
    let stubs: [unsafe extern "C" fn(); 5] = [stub0, stub1, stub2, stub3, stub4];
    let mut code = vec![0x49, 0xBB];
    code.extend_from_slice(&(stubs[i] as usize as u64).to_le_bytes());
    code.extend_from_slice(&[0x41, 0xFF, 0xD3]);
    code.resize(INLINED[i].2.len(), 0x90);
    code
}

macro_rules! stub {
    ($name:ident, $off:literal) => {
        /// An [`INLINED`] site's: rcx the start, rdx the length, then [`thunk`].
        #[unsafe(naked)]
        unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                "mov edx, eax",
                concat!("mov rcx, [rdi + ", $off, "]"),
                "jmp {thunk}",
                thunk = sym thunk,
            );
        }
    };
}
stub!(stub0, "0x00");
stub!(stub1, "0x10");
stub!(stub2, "0x20");
stub!(stub3, "0x30");
stub!(stub4, "0x40");

/// Whether the hook is asked for (`VICTORY_CLWB_HOOK`, on; `=0` off).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CLWB_HOOK").is_none_or(|v| v != "0"))
}

/// Sites patched, of the helper and the five inlined loops.
static PATCHED: AtomicU32 = AtomicU32::new(0);

/// Whether every write-back site is hooked ([`PATCHED`]).
pub fn all_hooked() -> bool {
    PATCHED.load(Relaxed) == 1 + INLINED.len() as u32
}

/// The loader's word on the patch of one site (`Done`, `Differs`, ...).
pub fn said_hooked(done: &str) {
    if done.ends_with("Done") {
        PATCHED.fetch_add(1, Relaxed);
    }
    tracing::info!(
        done,
        at = format_args!("{HELPER:#x}"),
        "the title's write-back helper hooked (VICTORY_CLWB_HOOK=1)"
    );
}

/// The bytes the loader writes at the helper's entry: `mov rax, thunk;
/// jmp rax` (12 bytes).
pub fn entry_code() -> Vec<u8> {
    let mut code = vec![0x48, 0xB8];
    code.extend_from_slice(&(thunk as *const () as usize as u64).to_le_bytes());
    code.extend_from_slice(&[0xFF, 0xE0]);
    code
}

/// The title wrote back `[start, start + len)`.
pub extern "C" fn note(start: usize, len: usize) {
    // `VICTORY_VK_HEAP_FEED_COVER=ring`: the graphics ring's lines feed
    // the heap feed (one relaxed load when off).
    crate::heap_feed::wrote_back(start, len);
    #[cfg(test)]
    tests::NOTED.with(|n| n.borrow_mut().push((start, len)));
}

/// The helper's replacement: the title's registers as a call leaves them
/// (every volatile one kept, so a caller that knows the helper's own few
/// is safe), [`note`] called with its two arguments.
///
/// # Safety
/// Must only be invoked via the patched write-back helper trampoline with the
/// x64 Win64 register state expected by [`note`].
#[unsafe(naked)]
pub unsafe extern "C" fn thunk() {
    core::arch::naked_asm!(
        "push rcx",
        "push rdx",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "sub rsp, 0x88",
        "movdqu [rsp + 0x20], xmm0",
        "movdqu [rsp + 0x30], xmm1",
        "movdqu [rsp + 0x40], xmm2",
        "movdqu [rsp + 0x50], xmm3",
        "movdqu [rsp + 0x60], xmm4",
        "movdqu [rsp + 0x70], xmm5",
        "call {note}",
        "movdqu xmm0, [rsp + 0x20]",
        "movdqu xmm1, [rsp + 0x30]",
        "movdqu xmm2, [rsp + 0x40]",
        "movdqu xmm3, [rsp + 0x50]",
        "movdqu xmm4, [rsp + 0x60]",
        "movdqu xmm5, [rsp + 0x70]",
        "add rsp, 0x88",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rdx",
        "pop rcx",
        "ret",
        note = sym note,
    );
}

#[cfg(test)]
mod tests {
    thread_local! {
        /// The ranges this thread noted.
        pub(super) static NOTED: std::cell::RefCell<Vec<(usize, usize)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Whether this thread noted `[start, start + len)`.
    fn noted(start: usize, len: usize) -> bool {
        NOTED.with(|n| n.borrow().contains(&(start, len)))
    }

    /// Each inlined site's code, run as the title runs it (eax the length,
    /// rdi the struct whose `[rdi + offset]` is the start), notes that range
    /// and comes back to the site's end.
    #[test]
    fn the_inlined_sites_note_their_ranges() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let mut fields = [0u64; 9];
        for (i, &(_, off, bytes)) in super::INLINED.iter().enumerate() {
            let start = 0x6100_0000 + i * 0x1000 + 0x24;
            let len = 300 + i as u32;
            fields[usize::from(off) / 8] = start as u64;
            let code = super::inlined_code(i);
            assert_eq!(code.len(), bytes.len());
            // push rdi; mov rdi, fields; mov eax, len; <site>; pop rdi; ret
            let mut f = vec![0x57, 0x48, 0xBF];
            f.extend_from_slice(&(fields.as_ptr() as u64).to_le_bytes());
            f.push(0xB8);
            f.extend_from_slice(&len.to_le_bytes());
            f.extend_from_slice(&code);
            f.extend_from_slice(&[0x5F, 0xC3]);
            // SAFETY: a fresh executable allocation, freed below.
            unsafe {
                let at = VirtualAlloc(
                    std::ptr::null(),
                    4096,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_EXECUTE_READWRITE,
                );
                assert!(!at.is_null());
                std::ptr::copy_nonoverlapping(f.as_ptr(), at as *mut u8, f.len());
                let run: unsafe extern "C" fn() = std::mem::transmute(at);
                run();
                VirtualFree(at, 0, MEM_RELEASE);
            }
            assert!(noted(start, len as usize), "site {i}");
        }
    }

    /// The thunk keeps the registers a call to the helper leaves, and the
    /// range it notes is the one passed.
    #[test]
    fn the_thunk_notes_the_range_and_keeps_the_registers() {
        let (r8, r9, r10, r11): (u64, u64, u64, u64);
        // SAFETY: the thunk follows the helper's convention (rcx, rdx in;
        // rax the only register it may change).
        unsafe {
            core::arch::asm!(
                "mov r8, 8",
                "mov r9, 9",
                "mov r10, 10",
                "mov r11, 11",
                "call {thunk}",
                thunk = sym super::thunk,
                in("rcx") 0x7000_0000usize,
                in("rdx") 100usize,
                out("r8") r8,
                out("r9") r9,
                out("r10") r10,
                out("r11") r11,
                out("rax") _,
                clobber_abi("C"),
            );
        }
        assert_eq!((r8, r9, r10, r11), (8, 9, 10, 11));
        assert!(noted(0x7000_0000, 100));
    }
}
