//! Whole-function replacements and direct-call retargets in the title's
//! code, for streamed textures' engine hooks (`VICTORY_VK_MIPS_HOOKS`;
//! victory-gpu `vk_tex::mips`, which owns the table of sites and the
//! replacements).
//!
//! Two kinds of change, as larp's loader makes them (larpcity/larp,
//! GPL-3.0, `crates/larp-loader/src/detour.rs` `replace` and `call_site`):
//!
//! - **Replace** a function: its first bytes (whole instructions, compared
//!   first) become `jmp rel32` to a trampoline on a page of ours within
//!   `rel32` reach of the image, which jumps (`jmp [rip+0]`) to the
//!   replacement. The rest of the entry bytes become `int3`. No original is
//!   kept: the replacement is the function.
//! - **Retarget** a direct call: its five bytes (`E8 rel32`, compared
//!   first) call a trampoline to the hook instead, which has the called
//!   function's signature at that one site.
//!
//! [`install`] compares **every** site before it writes any: with one that
//! differs (another build of the title) nothing is changed and the caller
//! keeps its generic path. Call it before any title code runs.

/// A function replaced whole: its image offset, the bytes its entry must
/// hold, and the address of the replacement.
#[derive(Clone, Copy, Debug)]
pub struct Replace {
    pub name: &'static str,
    pub rva: usize,
    pub entry: &'static [u8],
    pub hook: usize,
}

/// A direct call retargeted: its image offset, its five bytes, the hook.
#[derive(Clone, Copy, Debug)]
pub struct Retarget {
    pub name: &'static str,
    pub rva: usize,
    pub bytes: [u8; 5],
    pub hook: usize,
}

/// Why nothing was installed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refused {
    /// A site's bytes are not the ones expected (another build): nothing
    /// was written.
    Differs(&'static str, usize),
    /// A site lies outside the image, or its description is malformed.
    Invalid(&'static str, usize),
    /// No page within reach of the image, or Windows refused a protection
    /// change (before anything was written, or, for `Partial`, after).
    NoRoom,
    /// Some sites were written and one failed: the process must stop (a
    /// half-replaced set hands handles to code that takes them for
    /// addresses). The caller panics on it.
    Partial(&'static str, usize),
}

/// The bytes of a trampoline: `jmp [rip+0]` and the target.
pub fn trampoline(target: usize) -> [u8; 14] {
    let mut c = [0u8; 14];
    c[..6].copy_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
    c[6..].copy_from_slice(&(target as u64).to_le_bytes());
    c
}

/// The `rel32` from the end of a 5-byte instruction at `at` to `to`, if in
/// reach.
pub fn rel32(at: usize, to: usize) -> Option<i32> {
    i32::try_from(to as i64 - (at as i64 + 5)).ok()
}

/// What a replaced entry becomes: `E9 rel32` to `trampoline_at`, `int3`
/// for the rest of `len` bytes.
pub fn entry_jump(at: usize, len: usize, trampoline_at: usize) -> Option<Vec<u8>> {
    if len < 5 {
        return None;
    }
    let mut c = vec![0xE9];
    c.extend(rel32(at, trampoline_at)?.to_le_bytes());
    c.resize(len, 0xCC);
    Some(c)
}

/// What a retargeted call becomes: `E8 rel32` to `trampoline_at`.
pub fn call_to(at: usize, trampoline_at: usize) -> Option<[u8; 5]> {
    let mut c = [0xE8u8; 5];
    c[1..].copy_from_slice(&rel32(at, trampoline_at)?.to_le_bytes());
    Some(c)
}

/// Compares every site in the image of `size` bytes at `base`.
///
/// # Safety
/// The image is mapped.
pub unsafe fn check(
    base: usize,
    size: usize,
    replaces: &[Replace],
    retargets: &[Retarget],
) -> Result<(), Refused> {
    for r in replaces {
        if r.entry.len() < 5 || r.rva.checked_add(r.entry.len()).is_none_or(|e| e > size) {
            return Err(Refused::Invalid(r.name, r.rva));
        }
        // SAFETY: inside the mapped image (checked above).
        let there =
            unsafe { std::slice::from_raw_parts((base + r.rva) as *const u8, r.entry.len()) };
        if there != r.entry {
            return Err(Refused::Differs(r.name, r.rva));
        }
    }
    for c in retargets {
        if c.bytes[0] != 0xE8 || c.rva.checked_add(5).is_none_or(|e| e > size) {
            return Err(Refused::Invalid(c.name, c.rva));
        }
        // SAFETY: as above.
        let there = unsafe { std::slice::from_raw_parts((base + c.rva) as *const u8, 5) };
        if there != c.bytes {
            return Err(Refused::Differs(c.name, c.rva));
        }
    }
    Ok(())
}

/// Puts every replacement and retarget in, all or none (module doc).
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped, no thread runs its
/// code yet, and each hook has the signature of what it stands in for and
/// lives for the process.
#[cfg(windows)]
pub unsafe fn install(
    base: usize,
    size: usize,
    replaces: &[Replace],
    retargets: &[Retarget],
) -> Result<usize, Refused> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: the caller's promise.
    unsafe { check(base, size, replaces, retargets)? };
    let count = replaces.len() + retargets.len();
    if count == 0 {
        return Ok(0);
    }
    let bytes = 16 * count;
    let page = near(base, size, bytes).ok_or(Refused::NoRoom)?;
    // The trampolines, 16 bytes apart; then the page is made read-execute.
    let targets = replaces
        .iter()
        .map(|r| r.hook)
        .chain(retargets.iter().map(|c| c.hook));
    for (i, target) in targets.enumerate() {
        let t = trampoline(target);
        // SAFETY: our fresh page of at least `bytes` writable bytes.
        unsafe { std::ptr::copy_nonoverlapping(t.as_ptr(), page.add(16 * i), t.len()) };
    }
    let mut old = 0;
    // SAFETY: our page.
    unsafe {
        if VirtualProtect(page.cast(), bytes, PAGE_EXECUTE_READ, &mut old) == 0 {
            return Err(Refused::NoRoom);
        }
        FlushInstructionCache(GetCurrentProcess(), page.cast(), bytes);
    }
    let page = page as usize;
    // Every new instruction is worked out before the first is written.
    let mut writes: Vec<(&'static str, usize, Vec<u8>)> = Vec::with_capacity(count);
    for (i, r) in replaces.iter().enumerate() {
        let at = base + r.rva;
        let code = entry_jump(at, r.entry.len(), page + 16 * i).ok_or(Refused::NoRoom)?;
        writes.push((r.name, at, code));
    }
    for (j, c) in retargets.iter().enumerate() {
        let at = base + c.rva;
        let code = call_to(at, page + 16 * (replaces.len() + j)).ok_or(Refused::NoRoom)?;
        writes.push((c.name, at, code.to_vec()));
    }
    for (k, (name, at, code)) in writes.iter().enumerate() {
        // SAFETY: inside the image (checked), made writable for this and
        // given its protection back; nothing runs it yet.
        let ok = unsafe { write_code(*at, code) };
        if !ok {
            return Err(if k == 0 {
                Refused::NoRoom
            } else {
                Refused::Partial(name, at - base)
            });
        }
    }
    Ok(count)
}

/// Writes `code` at `at`.
///
/// # Safety
/// Mapped code nothing runs.
#[cfg(windows)]
unsafe fn write_code(at: usize, code: &[u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut old = 0;
    // SAFETY: the caller's.
    unsafe {
        if VirtualProtect(at as *const _, code.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
        VirtualProtect(at as *const _, code.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, code.len());
    }
    true
}

/// `len` writable bytes (rounded to a page) within `rel32` reach of every
/// byte of `[base, base + size)`. Leaked: title code jumps into it for the
/// life of the process.
#[cfg(windows)]
fn near(base: usize, size: usize, len: usize) -> Option<*mut u8> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    const GRANULE: usize = 0x1_0000;
    if size >= 1 << 30 {
        return None;
    }
    let len = len.next_multiple_of(4096);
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
                    hint as *const std::ffi::c_void,
                    len,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
            };
            if !p.is_null() {
                return Some(p.cast());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trampoline_jumps_through_the_quad_that_follows_it() {
        let t = trampoline(0x1122_3344_5566_7788);
        assert_eq!(&t[..6], &[0xFF, 0x25, 0, 0, 0, 0]);
        assert_eq!(
            u64::from_le_bytes(t[6..].try_into().unwrap()),
            0x1122_3344_5566_7788
        );
    }

    #[test]
    fn an_entry_becomes_a_jump_padded_with_int3() {
        let at = 0x1_4000_1000usize;
        let code = entry_jump(at, 8, at + 0x100).unwrap();
        assert_eq!(code[0], 0xE9);
        assert_eq!(
            i32::from_le_bytes(code[1..5].try_into().unwrap()),
            0x100 - 5
        );
        assert_eq!(&code[5..], &[0xCC; 3]);
        assert!(
            entry_jump(at, 4, at + 0x100).is_none(),
            "no room for a jump"
        );
        assert!(entry_jump(at, 5, at + (3 << 30)).is_none(), "out of reach");
    }

    #[test]
    fn a_call_is_retargeted_relative_to_its_end() {
        let at = 0x1_4000_2000usize;
        let c = call_to(at, at - 0x40).unwrap();
        assert_eq!(c[0], 0xE8);
        assert_eq!(i32::from_le_bytes(c[1..].try_into().unwrap()), -0x40 - 5);
    }

    #[test]
    fn a_site_that_differs_refuses_the_whole_set() {
        let image = vec![
            0x56u8, 0x48, 0x83, 0xEC, 0x20, 0x90, 0x90, 0xE8, 1, 2, 3, 4, 0x90,
        ];
        let base = image.as_ptr() as usize;
        let good = Replace {
            name: "f",
            rva: 0,
            entry: &[0x56, 0x48, 0x83, 0xEC, 0x20],
            hook: 1,
        };
        let bad = Replace {
            name: "g",
            rva: 0,
            entry: &[0x57, 0x48, 0x83, 0xEC, 0x20],
            hook: 1,
        };
        let call = Retarget {
            name: "c",
            rva: 7,
            bytes: [0xE8, 1, 2, 3, 4],
            hook: 1,
        };
        let wrong_call = Retarget {
            name: "d",
            rva: 7,
            bytes: [0xE8, 1, 2, 3, 5],
            hook: 1,
        };
        // SAFETY: our own bytes stand for the image.
        unsafe {
            assert_eq!(check(base, image.len(), &[good], &[call]), Ok(()));
            assert_eq!(
                check(base, image.len(), &[good, bad], &[call]),
                Err(Refused::Differs("g", 0))
            );
            assert_eq!(
                check(base, image.len(), &[good], &[wrong_call]),
                Err(Refused::Differs("d", 7))
            );
            let past = Replace {
                name: "p",
                rva: 10,
                entry: &[0x90; 5],
                hook: 1,
            };
            assert_eq!(
                check(base, image.len(), &[past], &[]),
                Err(Refused::Invalid("p", 10))
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn an_installed_replacement_runs_the_hook_in_place_of_the_function() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };
        extern "system" fn hook(a: u64, b: u64) -> u64 {
            a * 100 + b
        }
        extern "system" fn callee(a: u64) -> u64 {
            a + 1
        }
        extern "system" fn hooked_callee(a: u64) -> u64 {
            a + 1000
        }
        // A small "image": f(a, b) = a + b (lea rax,[rcx+rdx]; ret, padded),
        // and g(a) = callee(a) through a direct call.
        // SAFETY: a fresh page of ours.
        let page = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        } as usize;
        let mut f = vec![0x48, 0x8D, 0x04, 0x11, 0xC3, 0x90, 0x90, 0x90];
        // g: sub rsp,28h; call callee (via an absolute stub at +0x40); add rsp,28h; ret
        let g_at = 0x10;
        let stub_at = 0x40;
        let mut g = vec![
            0x48, 0x83, 0xEC, 0x28, 0xE8, 0, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3,
        ];
        let rel = (stub_at as i64 - (g_at as i64 + 4 + 5)) as i32;
        g[5..9].copy_from_slice(&rel.to_le_bytes());
        let stub = trampoline(callee as *const () as usize);
        f.resize(g_at, 0x90);
        f.extend(&g);
        f.resize(stub_at, 0x90);
        f.extend(stub);
        // SAFETY: our page.
        unsafe { std::ptr::copy_nonoverlapping(f.as_ptr(), page as *mut u8, f.len()) };
        let call_bytes: [u8; 5] = f[g_at + 4..g_at + 9].try_into().unwrap();
        let replaces = [Replace {
            name: "f",
            rva: 0,
            entry: &[0x48, 0x8D, 0x04, 0x11, 0xC3],
            hook: hook as *const () as usize,
        }];
        let retargets = [Retarget {
            name: "g's call",
            rva: g_at + 4,
            bytes: call_bytes,
            hook: hooked_callee as *const () as usize,
        }];
        // SAFETY: our page stands for the image; nothing runs it yet.
        let n = unsafe { install(page, 4096, &replaces, &retargets) }.unwrap();
        assert_eq!(n, 2);
        // SAFETY: our page holds those functions.
        let (ff, gg): (
            extern "system" fn(u64, u64) -> u64,
            extern "system" fn(u64) -> u64,
        ) = unsafe {
            (
                std::mem::transmute::<usize, extern "system" fn(u64, u64) -> u64>(page),
                std::mem::transmute::<usize, extern "system" fn(u64) -> u64>(page + g_at),
            )
        };
        assert_eq!(ff(4, 2), 402);
        assert_eq!(gg(7), 1007);
    }
}
