//! uProf-guided title spin-lock fixes for retail `1.0.2.1`
//! (`game_scarlett_master.exe`, BLAKE3 `b99f876b74d4a77f`).
//!
//! Zero shader changes (no pipeline cache rewarm). Gated by
//! `VICTORY_UPROF_SPIN_FIXES` (default ON; `=0` / `off` / `false` / `no`
//! disables both):
//!
//! 1. **`+0x0004b40` `lock_mutex`** (uProf `3128`: `5,301` cyc, IPC `0.11`):
//!    delegates to [`crate::spin_fixes::install_lock_only`] to replace the
//!    `lock cmpxchg` + `call pause_ret` spin with a TTAS read-only check.
//! 2. **`+0x4f2ab2f..0x4f2ab3f` (`pdata 0x4f2aad0..0x4f2ab54`)**
//!    (uProf `3128`: `1,688` cyc, IPC `0.036`): tight `lock cmpxchg16b [rdi]`
//!    ring spin with zero `pause` across 12 title workers. Redirects those 16
//!    bytes to a 41-byte trampoline in `peng_cpu::patch::Arena` that performs a
//!    read-only zero check on `[rdi]` / `[rdi+8]` before attempting
//!    `lock cmpxchg16b [rdi]`, and executes `pause` on every retry back to
//!    `+0x4f2ab0f`. Zero registers clobbered; exact `lock cmpxchg16b` semantics
//!    preserved.

use crate::resolution::Patched;
use crate::spin_fixes::fnv1a;

/// Context range verified by FNV-1a before patching the `cmpxchg16b` ring spin.
pub const RING_CTX_START: usize = 0x04f2_ab0f;
pub const RING_CTX_END: usize = 0x04f2_ab49;
pub const RING_CTX_FNV: u64 = 0x1906_f9dc_3962_1d6a;

/// Exact 16-byte span overwritten with `jmp rel32` + 11 NOPs.
pub const RING_SITE_RVA: usize = 0x04f2_ab2f;
pub const RING_RETRY_RVA: usize = 0x04f2_ab0f;
pub const RING_AFTER_RVA: usize = 0x04f2_ab3f;
pub const RING_SITE_BYTES: [u8; 16] = [
    0x48, 0x87, 0xf3, // xchg rbx, rsi
    0xf0, 0x48, 0x0f, 0xc7, 0x0f, // lock cmpxchg16b [rdi]
    0x48, 0x87, 0xf3, // xchg rbx, rsi
    0x48, 0x09, 0xc2, // or rdx, rax
    0x75, 0xd0, // jne 0x4f2ab0f
];

/// Encodes the 41-byte TTAS + `pause` trampoline for `RING_SITE_RVA`.
///
/// Returns `None` if `retry_addr` or `after_addr` is outside `rel32` reach of
/// `stub_addr`.
pub fn encode_ring_trampoline(
    stub_addr: usize,
    retry_addr: usize,
    after_addr: usize,
) -> Option<[u8; 41]> {
    let rel = |next_ip: usize, target: usize| -> Option<[u8; 4]> {
        let diff = (target as i128) - (next_ip as i128);
        let d32 = i32::try_from(diff).ok()?;
        Some(d32.to_le_bytes())
    };
    let retry_rel = rel(stub_addr + 0x24, retry_addr)?;
    let after_rel = rel(stub_addr + 0x29, after_addr)?;

    let mut code = [0u8; 41];
    code[..0x1f].copy_from_slice(&[
        0x48, 0x83, 0x3f, 0x00, // +0x00: cmp qword ptr [rdi], 0
        0x75, 0x17, // +0x04: jne .spin_pause (+0x1d)
        0x48, 0x83, 0x7f, 0x08, 0x00, // +0x06: cmp qword ptr [rdi+8], 0
        0x75, 0x10, // +0x0b: jne .spin_pause (+0x1d)
        0x48, 0x87, 0xf3, // +0x0d: xchg rbx, rsi
        0xf0, 0x48, 0x0f, 0xc7, 0x0f, // +0x10: lock cmpxchg16b [rdi]
        0x48, 0x87, 0xf3, // +0x15: xchg rbx, rsi
        0x48, 0x09, 0xc2, // +0x18: or rdx, rax
        0x74, 0x07, // +0x1b: je .done (+0x24)
        0xf3, 0x90, // +0x1d: .spin_pause: pause
    ]);
    code[0x1f] = 0xe9; // +0x1f: jmp retry_addr
    code[0x20..0x24].copy_from_slice(&retry_rel);
    code[0x24] = 0xe9; // +0x24: .done: jmp after_addr
    code[0x25..0x29].copy_from_slice(&after_rel);
    Some(code)
}

/// Encodes the 16-byte site patch (`jmp rel32 stub_addr` + 11 NOPs).
pub fn encode_ring_site_patch(site_addr: usize, stub_addr: usize) -> Option<[u8; 16]> {
    let diff = (stub_addr as i128) - ((site_addr + 5) as i128);
    let d32 = i32::try_from(diff).ok()?;
    let mut patch = [0x90u8; 16];
    patch[0] = 0xe9;
    patch[1..5].copy_from_slice(&d32.to_le_bytes());
    Some(patch)
}

/// What [`install_asked`] did per site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Installed {
    pub lock_mutex: Patched,
    pub cmpxchg16b_ring: Patched,
}

fn switch_on(name: &str) -> bool {
    !std::env::var(name).is_ok_and(|v| {
        let v = v.trim();
        ["0", "off", "false", "no"]
            .iter()
            .any(|o| v.eq_ignore_ascii_case(o))
    })
}

/// Installs the uProf-guided title spin-lock fixes in the mapped image at
/// `base` (`size` bytes). Returns `None` when `VICTORY_UPROF_SPIN_FIXES=0`.
///
/// # Safety
/// The image is mapped, relocated, and TLS-redirected, and none of its code
/// runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install_asked(base: usize, size: usize) -> Option<Installed> {
    if !switch_on("VICTORY_UPROF_SPIN_FIXES") {
        tracing::info!("uprof spin fixes: off (VICTORY_UPROF_SPIN_FIXES=0)");
        return None;
    }

    // 1. `+0x0004b40` lock_mutex TTAS fix (reuses verified `spin_fixes` implementation).
    // SAFETY: caller's contract.
    let lock_mutex = unsafe { crate::spin_fixes::install_lock_only(base, size) };

    // 2. `+0x4f2ab2f..0x4f2ab3f` cmpxchg16b ring spin TTAS + pause trampoline.
    let cmpxchg16b_ring = if !switch_on("VICTORY_UPROF_SPIN_RING") {
        Patched::Failed("off (VICTORY_UPROF_SPIN_RING=0)")
    } else if RING_CTX_END > size || RING_SITE_RVA + RING_SITE_BYTES.len() > size {
        Patched::Failed("outside the image")
    } else {
        // SAFETY: bounds checked above.
        let ctx = unsafe {
            std::slice::from_raw_parts(
                (base + RING_CTX_START) as *const u8,
                RING_CTX_END - RING_CTX_START,
            )
        };
        let site = unsafe {
            std::slice::from_raw_parts((base + RING_SITE_RVA) as *const u8, RING_SITE_BYTES.len())
        };
        if fnv1a(&[ctx]) != RING_CTX_FNV || site != RING_SITE_BYTES {
            Patched::Differs
        } else {
            let Some(mut arena) = crate::peng_cpu::patch::Arena::near(base, size) else {
                tracing::warn!("uprof spin fixes: no executable arena near image for ring spin");
                return Some(Installed {
                    lock_mutex,
                    cmpxchg16b_ring: Patched::Failed("no arena near image"),
                });
            };
            // Reserve a 41-byte slot by writing a placeholder first, or emit
            // once we know the exact aligned address.
            let stub_placeholder = [0u8; 41];
            match arena.emit_bytes(&stub_placeholder) {
                Ok(stub_addr) => {
                    let retry_addr = base + RING_RETRY_RVA;
                    let after_addr = base + RING_AFTER_RVA;
                    let site_addr = base + RING_SITE_RVA;
                    match (
                        encode_ring_trampoline(stub_addr, retry_addr, after_addr),
                        encode_ring_site_patch(site_addr, stub_addr),
                    ) {
                        (Some(trampoline), Some(patch)) => {
                            // SAFETY: `stub_addr` is our freshly allocated writable arena slice.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    trampoline.as_ptr(),
                                    stub_addr as *mut u8,
                                    trampoline.len(),
                                );
                            }
                            if let Err(e) = arena.seal() {
                                Patched::Failed(e)
                            } else {
                                // SAFETY: bounds and bytes checked above; caller's contract.
                                unsafe { crate::resolution::poke(site_addr, &patch) }
                            }
                        }
                        _ => Patched::Failed("rel32 out of range"),
                    }
                }
                Err(e) => Patched::Failed(e),
            }
        }
    };

    let done = Installed {
        lock_mutex,
        cmpxchg16b_ring,
    };
    tracing::info!(
        ?done,
        "uprof spin fixes: +0x4b40 lock_mutex TTAS, +0x4f2ab2f cmpxchg16b ring TTAS+pause"
    );
    Some(done)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_trampoline_encoding_is_exact() {
        let stub = 0x1_4500_0000usize;
        let retry = 0x1_44f2_ab0fusize;
        let after = 0x1_44f2_ab3fusize;
        let code = encode_ring_trampoline(stub, retry, after).unwrap();
        assert_eq!(code.len(), 41);
        // cmp qword ptr [rdi], 0; jne +0x17 (-> +0x1d pause)
        assert_eq!(&code[0x00..0x06], &[0x48, 0x83, 0x3f, 0x00, 0x75, 0x17]);
        // cmp qword ptr [rdi+8], 0; jne +0x10 (-> +0x1d pause)
        assert_eq!(
            &code[0x06..0x0d],
            &[0x48, 0x83, 0x7f, 0x08, 0x00, 0x75, 0x10]
        );
        // xchg; lock cmpxchg16b [rdi]; xchg; or rdx, rax; je +0x07 (-> +0x24 done)
        assert_eq!(
            &code[0x0d..0x1d],
            &[
                0x48, 0x87, 0xf3, 0xf0, 0x48, 0x0f, 0xc7, 0x0f, 0x48, 0x87, 0xf3, 0x48, 0x09, 0xc2,
                0x74, 0x07
            ]
        );
        // pause
        assert_eq!(&code[0x1d..0x1f], &[0xf3, 0x90]);
        // jmp retry
        assert_eq!(code[0x1f], 0xe9);
        let r_rel = i32::from_le_bytes(code[0x20..0x24].try_into().unwrap());
        assert_eq!((stub + 0x24) as isize + r_rel as isize, retry as isize);
        // jmp after
        assert_eq!(code[0x24], 0xe9);
        let a_rel = i32::from_le_bytes(code[0x25..0x29].try_into().unwrap());
        assert_eq!((stub + 0x29) as isize + a_rel as isize, after as isize);

        // Site patch: jmp rel32 + 11 NOPs.
        let site = 0x1_44f2_ab2fusize;
        let patch = encode_ring_site_patch(site, stub).unwrap();
        assert_eq!(patch[0], 0xe9);
        let s_rel = i32::from_le_bytes(patch[1..5].try_into().unwrap());
        assert_eq!((site + 5) as isize + s_rel as isize, stub as isize);
        assert!(patch[5..].iter().all(|&b| b == 0x90));
    }

    #[test]
    fn retail_exe_ring_and_lock_bytes_match() {
        let Ok(path) = std::env::var("VICTORY_TITLE_EXE") else {
            return;
        };
        let data = std::fs::read(&path).expect("read VICTORY_TITLE_EXE");
        let pe_off = u32::from_le_bytes(data[0x3c..0x40].try_into().unwrap()) as usize;
        let num_sec = u16::from_le_bytes(data[pe_off + 6..pe_off + 8].try_into().unwrap()) as usize;
        let opt_sz =
            u16::from_le_bytes(data[pe_off + 20..pe_off + 22].try_into().unwrap()) as usize;
        let sec_off = pe_off + 24 + opt_sz;
        let rva_to_raw = |rva: usize| -> usize {
            for i in 0..num_sec {
                let o = sec_off + i * 40;
                let va = u32::from_le_bytes(data[o + 12..o + 16].try_into().unwrap()) as usize;
                let rsz = u32::from_le_bytes(data[o + 16..o + 20].try_into().unwrap()) as usize;
                let raw = u32::from_le_bytes(data[o + 20..o + 24].try_into().unwrap()) as usize;
                if rva >= va && rva < va + rsz {
                    return raw + (rva - va);
                }
            }
            panic!("RVA {rva:#x} not found in PE sections");
        };

        // Check cmpxchg16b ring spin site + context.
        let ctx_raw = rva_to_raw(RING_CTX_START);
        let ctx = &data[ctx_raw..ctx_raw + (RING_CTX_END - RING_CTX_START)];
        assert_eq!(fnv1a(&[ctx]), RING_CTX_FNV, "ring context FNV mismatch");
        let site_raw = rva_to_raw(RING_SITE_RVA);
        assert_eq!(
            &data[site_raw..site_raw + RING_SITE_BYTES.len()],
            &RING_SITE_BYTES,
            "ring site bytes mismatch"
        );

        // Check lock_mutex signature ranges reused from spin_fixes.
        let lock = crate::spin_fixes::LOCK;
        let lock_raw = rva_to_raw(lock.at);
        let chunks: Vec<&[u8]> = lock
            .ranges
            .iter()
            .map(|&(a, b)| &data[lock_raw + a..lock_raw + b])
            .collect();
        assert_eq!(fnv1a(&chunks), lock.fnv, "lock_mutex FNV mismatch");
    }
}
