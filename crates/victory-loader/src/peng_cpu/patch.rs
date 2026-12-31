//! Minimal patching helpers for `peng_cpu`, built on `crate::resolution::poke`
//! and `crate::tls::near`.

use crate::resolution::{Patched, poke};

/// Executable memory within `rel32` reach of the title's image, filled with
/// 14-byte `jmp [rip+0]; dq target` stubs and sealed read-execute once done.
#[cfg(all(windows, target_arch = "x86_64"))]
pub struct Arena {
    base: *mut u8,
    cap: usize,
    used: usize,
}

#[cfg(all(windows, target_arch = "x86_64"))]
impl Arena {
    const SIZE: usize = 0x4000;

    pub fn near(image_base: usize, image_size: usize) -> Option<Self> {
        let base = crate::tls::near(image_base, image_size, Self::SIZE).ok()?;
        Some(Self {
            base,
            cap: Self::SIZE,
            used: 0,
        })
    }

    /// Writes a 14-byte `jmp [rip+0]; dq target` stub into the arena and
    /// returns its address.
    pub fn emit_far_jump(&mut self, target: usize) -> Result<usize, &'static str> {
        let aligned = self.used.next_multiple_of(16);
        let end = aligned.checked_add(14).ok_or("arena overflow")?;
        if end > self.cap {
            return Err("arena full");
        }
        let mut stub = [0u8; 14];
        stub[..6].copy_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
        stub[6..].copy_from_slice(&(target as u64).to_le_bytes());
        // SAFETY: `self.base` is writable memory of size `self.cap`.
        unsafe {
            std::ptr::copy_nonoverlapping(stub.as_ptr(), self.base.add(aligned), 14);
        }
        self.used = end;
        Ok(self.base as usize + aligned)
    }

    /// Writes arbitrary stub bytes (16-byte aligned) into the arena and returns
    /// the address where they were placed.
    pub fn emit_bytes(&mut self, bytes: &[u8]) -> Result<usize, &'static str> {
        let aligned = self.used.next_multiple_of(16);
        let end = aligned.checked_add(bytes.len()).ok_or("arena overflow")?;
        if end > self.cap {
            return Err("arena full");
        }
        // SAFETY: `self.base` is writable memory of size `self.cap`.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.base.add(aligned), bytes.len());
        }
        self.used = end;
        Ok(self.base as usize + aligned)
    }

    /// Marks the arena read-execute and flushes the instruction cache.
    pub fn seal(self) -> Result<(), &'static str> {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        let mut old = 0;
        // SAFETY: `self.base..self.base+self.cap` is our own allocation.
        let ok = unsafe {
            let ok = VirtualProtect(self.base.cast(), self.cap, PAGE_EXECUTE_READ, &mut old) != 0;
            if ok {
                FlushInstructionCache(GetCurrentProcess(), self.base.cast(), self.cap);
            }
            ok
        };
        if ok {
            Ok(())
        } else {
            Err("VirtualProtect(PAGE_EXECUTE_READ) failed")
        }
    }
}

/// Checks that `base + rva..base + rva + expected.len()` lies in the image and
/// equals `expected`.
///
/// # Safety
/// `base..base + size` is mapped and readable.
pub unsafe fn check_bytes(
    base: usize,
    size: usize,
    rva: usize,
    expected: &[u8],
) -> Result<(), &'static str> {
    let end = rva.checked_add(expected.len()).ok_or("RVA overflow")?;
    if end > size {
        return Err("outside image");
    }
    // SAFETY: bounds checked above.
    let actual = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) };
    if actual == expected {
        Ok(())
    } else {
        Err("bytes differ")
    }
}

/// Checks that `blake3(base[start..end]) == hex`.
///
/// # Safety
/// `base..base + size` is mapped and readable.
pub unsafe fn check_blake3(
    base: usize,
    size: usize,
    start: usize,
    end: usize,
    hex: &str,
) -> Result<(), &'static str> {
    if start > end || end > size {
        return Err("outside image");
    }
    // SAFETY: bounds checked above.
    let slice = unsafe { std::slice::from_raw_parts((base + start) as *const u8, end - start) };
    if blake3::hash(slice).to_hex().as_str() == hex {
        Ok(())
    } else {
        Err("blake3 differs")
    }
}

/// Computes a 5-byte `jmp rel32` from `from` to `to`.
pub fn rel_jump(from: usize, to: usize) -> Result<[u8; 5], &'static str> {
    let disp = i32::try_from(to as i64 - (from as i64 + 5)).map_err(|_| "rel32 out of range")?;
    let [a, b, c, d] = disp.to_le_bytes();
    Ok([0xe9, a, b, c, d])
}

/// Computes a 5-byte `call rel32` from `from` to `to`.
pub fn rel_call(from: usize, to: usize) -> Result<[u8; 5], &'static str> {
    let disp = i32::try_from(to as i64 - (from as i64 + 5)).map_err(|_| "rel32 out of range")?;
    let [a, b, c, d] = disp.to_le_bytes();
    Ok([0xe8, a, b, c, d])
}

/// Verifies `expected` at `rva` and writes `replacement` (same or shorter
/// length).
///
/// # Safety
/// Image mapped at `base`, no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn write_in_place(
    base: usize,
    size: usize,
    rva: usize,
    expected: &[u8],
    replacement: &[u8],
) -> Result<(), &'static str> {
    if replacement.len() > expected.len() {
        return Err("replacement longer than expected");
    }
    // SAFETY: caller's promise.
    unsafe { check_bytes(base, size, rva, expected)? };
    // SAFETY: bounds & bytes checked above; no title thread runs yet.
    match unsafe { poke(base + rva, replacement) } {
        Patched::Done => Ok(()),
        Patched::Differs => Err("bytes differ"),
        Patched::Failed(why) => Err(why),
    }
}

/// Replaces the entry of a function at `rva` (with at least 5 verified bytes)
/// by a `jmp rel32` to a `jmp [rip+0]; dq target` stub in `arena`.
///
/// # Safety
/// Image mapped at `base`, no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn replace_entry(
    base: usize,
    size: usize,
    arena: &mut Arena,
    rva: usize,
    expected: &[u8],
    target: usize,
) -> Result<(), &'static str> {
    if expected.len() < 5 {
        return Err("entry too short");
    }
    // SAFETY: caller's promise.
    unsafe { check_bytes(base, size, rva, expected)? };
    let stub = arena.emit_far_jump(target)?;
    let jmp = rel_jump(base + rva, stub)?;
    // SAFETY: bounds & bytes checked above; no title thread runs yet.
    match unsafe { poke(base + rva, &jmp) } {
        Patched::Done => Ok(()),
        Patched::Differs => Err("bytes differ"),
        Patched::Failed(why) => Err(why),
    }
}

/// Retargets a 5-byte `call rel32` at `rva` to a `jmp [rip+0]; dq target` stub
/// in `arena`.
///
/// # Safety
/// Image mapped at `base`, no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn retarget_call(
    base: usize,
    size: usize,
    arena: &mut Arena,
    rva: usize,
    expected: [u8; 5],
    target: usize,
) -> Result<(), &'static str> {
    // SAFETY: caller's promise.
    unsafe { check_bytes(base, size, rva, &expected)? };
    let stub = arena.emit_far_jump(target)?;
    let call = rel_call(base + rva, stub)?;
    // SAFETY: bounds & bytes checked above; no title thread runs yet.
    match unsafe { poke(base + rva, &call) } {
        Patched::Done => Ok(()),
        Patched::Differs => Err("bytes differ"),
        Patched::Failed(why) => Err(why),
    }
}

/// Writes multiple `(rva, new_bytes)` patches, rolling back already-written
/// patches if any write fails.
///
/// # Safety
/// Caller verified image bounds, digests, and that no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn write_group(
    base: usize,
    size: usize,
    patches: &[(usize, &[u8])],
) -> Result<(), &'static str> {
    let mut saved: Vec<(usize, Vec<u8>)> = Vec::with_capacity(patches.len());
    for &(rva, bytes) in patches {
        let end = rva.checked_add(bytes.len()).ok_or("RVA overflow")?;
        if end > size {
            return Err("outside image");
        }
        // SAFETY: bounds checked above.
        let old =
            unsafe { std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) }.to_vec();
        saved.push((rva, old));
    }
    for (i, &(rva, bytes)) in patches.iter().enumerate() {
        // SAFETY: caller's promise.
        if let Patched::Failed(why) = unsafe { poke(base + rva, bytes) } {
            for (prev_rva, prev_bytes) in saved[..i].iter().rev() {
                // SAFETY: restoring verified bytes.
                let _ = unsafe { poke(base + prev_rva, prev_bytes) };
            }
            return Err(why);
        }
    }
    Ok(())
}
