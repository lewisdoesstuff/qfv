//! Fast-path hook for the title's small-CBV setter (`+0x04da8e70`, 248 B,
//! `.pdata [0x04da8e70, 0x04da8f68)` on 1.0.2.1 BLAKE3 `b99f876b…`).
//!
//! **Why.** Under PC/QFV (`byte [device + 0x18] != 0`), 100% of calls into
//! `0x04da8e70` build a `D3D12_CONSTANT_BUFFER_VIEW_DESC` on the stack and go
//! through COM vtable dispatch (`[vtable + 0x88]`) into
//! [`crate::descriptor::create_cbv`]. Post-Wave-B uProf `#3255` measured
//! `1,672 ops` in `0x04da8e70` + `3,078 ops` in `create_cbv` (`4,750 ops`,
//! `1.80%` of the 5 render threads on critical path `L`).
//!
//! **What it does.** On the hot path (`device.out_of_line != 0`, vtable
//! entry `0x88` is [`crate::descriptor::create_cbv`], CPU-only descriptor
//! handle, inlineable address & size), this hook performs the title's exact
//! `view_obj` and context slot writes and calls
//! [`crate::descriptor::cbv_quick_write`] directly — skipping the COM vtable
//! dispatch, `lock_ceiling()`, `store_record` byte packing, `api_write`
//! region check, and `engine.home_class()` for ring CBVs.
//!
//! Switch: `VICTORY_DESC_RING_CBV_HOOK` (default on; `=0` / `off` leaves the
//! title's original function in place). Under
//! `VICTORY_DESC_RING_NATIVE=verify`, every fast-path CBV write is compared
//! byte-for-byte against `create_cbv`.

use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};

use crate::sharded::Sharded;

const SWITCH: &str = "VICTORY_DESC_RING_CBV_HOOK";

/// Start RVA and byte length of the title's small-CBV setter (`.pdata`).
pub(super) const BODY: usize = 0x04da_8e70;
pub(super) const LEN: usize = 248;
/// Exact BLAKE3 digest of `[BODY, BODY + LEN)` in 1.0.2.1 (`b99f876b…`).
pub(super) const BLAKE3: &str = "324dee4d50f45f2ad50a64fa9040d9c443898a045bc48b62529e31b4dba87a9f";
/// Displaced 9-byte prologue (`push r14; push rsi; push rdi; push rbx; sub rsp, 0x38`).
pub(super) const PROLOGUE: [u8; 9] = [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x38];
/// Direct `E8` call sites targeting `0x04da8e70`.
pub(super) const CALLS: [usize; 3] = [0x3_7918, 0x248_d738, 0x4da_8e59];

/// Title global holding the `ID3D12Device*` (same as `native::DEVICE`).
const DEVICE: usize = 0x875_9d00;
/// `out_of_line` byte offset inside the title's device wrapper.
const DEVICE_OUT_OF_LINE: usize = 0x18;
/// `ID3D12Device::CreateConstantBufferView` vtable offset.
const CBV_METHOD: usize = 0x88;

/// Title context offsets relative to `part` (`rcx`).
const VIEW_OBJS_OFF: isize = -0xb340;
const DIRTY_MASK_OFF: isize = -0x1_2760;
const SMALL_VIEWS_OFF: isize = -0xd240;

type OriginalFn = unsafe extern "system" fn(usize, u32, u64, u32, u64);

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static DEVICE_GLOBAL: AtomicUsize = AtomicUsize::new(0);
static DEVICE_OURS: AtomicUsize = AtomicUsize::new(0);

static FAST: AtomicU64 = AtomicU64::new(0);
static SLOW: AtomicU64 = AtomicU64::new(0);
static VERIFIED: Sharded = Sharded::new();
static MISMATCHED: Sharded = Sharded::new();

#[inline]
fn enabled() -> bool {
    super::flag_on(SWITCH)
}

/// Checks `BODY`'s bounds, prologue, BLAKE3 digest, and direct `E8` callers.
///
/// # Safety
/// The image is mapped at `base` for `size` bytes.
pub(super) unsafe fn check(base: usize, size: usize) -> Result<(), String> {
    if BODY.checked_add(LEN).is_none_or(|e| e > size) {
        return Err("cbv setter lies outside the image".into());
    }
    // SAFETY: inside the mapped image, by the check above.
    let found = unsafe { std::slice::from_raw_parts((base + BODY) as *const u8, LEN) };
    if found[..PROLOGUE.len()] != PROLOGUE {
        return Err(format!("cbv setter prologue differs at +{BODY:#x}"));
    }
    let got = blake3::hash(found).to_hex();
    if !got.as_str().eq_ignore_ascii_case(BLAKE3) {
        return Err(format!(
            "cbv setter differs (blake3 {}, not {BLAKE3})",
            got.as_str()
        ));
    }
    for &c in &CALLS {
        if c + 5 > size {
            return Err(format!(
                "cbv setter's call at +{c:#x} lies outside the image"
            ));
        }
        // SAFETY: inside the mapped image.
        let insn = unsafe { std::slice::from_raw_parts((base + c) as *const u8, 5) };
        let rel = i32::from_le_bytes(insn[1..5].try_into().expect("four bytes"));
        let to = (c + 5).wrapping_add_signed(rel as isize);
        if insn[0] != 0xE8 || to != BODY {
            return Err(format!(
                "+{c:#x} is {insn:02x?}, not a call of cbv setter +{BODY:#x}"
            ));
        }
    }
    Ok(())
}

/// Installs the `0x04da8e70` hook if `VICTORY_DESC_RING_CBV_HOOK` is on.
///
/// # Safety
/// `base` is the mapped title image (`size` bytes), not yet run.
pub(super) unsafe fn install(
    base: usize,
    size: usize,
    detour: &impl Fn(usize, &[u8], &[usize], usize, &'static AtomicUsize) -> Result<(), String>,
) {
    if !enabled() {
        tracing::info!("vk desc-ring-hook: {SWITCH}=0, cbv setter stays the title's own");
        return;
    }
    // SAFETY: caller's mapped image.
    if let Err(why) = unsafe { check(base, size) } {
        tracing::warn!(%why, "vk desc-ring-hook: cbv setter not as expected, not hooked");
        return;
    }
    DEVICE_GLOBAL.store(base + DEVICE, Release);
    match detour(
        base + BODY,
        &PROLOGUE,
        &[],
        cbv_hook as *const () as usize,
        &ORIGINAL,
    ) {
        Ok(()) => {
            tracing::info!("vk desc-ring-hook: cbv setter at +{BODY:#x} uses direct QFV write");
        }
        Err(error) => {
            tracing::warn!(%error, "vk desc-ring-hook: cbv setter not hooked");
        }
    }
}

/// Exact fast-path body for `0x04da8e70`. Extracted so unit tests can verify
/// every single field mutation and descriptor output against `create_cbv`.
///
/// Returns `true` if handled via [`crate::descriptor::cbv_quick_write`],
/// `false` if it fell back to [`crate::descriptor::create_cbv`].
///
/// # Safety
/// `part` points into a live title context with valid offsets, `device` is a
/// valid pointer to our device wrapper whose `CBV_METHOD` is `create_cbv`, and
/// the handle stored at `view_obj + 0x38` is null or a writable descriptor slot.
#[inline]
pub(super) unsafe fn apply_fast(
    part: usize,
    slot_info: u32,
    base_addr: u64,
    offset: u32,
    size: u64,
    device: usize,
) -> bool {
    // SAFETY: matches 0x04da8e79..0x04da8f43 instruction-for-instruction.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};

        let slot = usize::from(slot_info as u16 >> 2);
        let view_obj = part
            .wrapping_add_signed(VIEW_OBJS_OFF)
            .wrapping_add(slot << 6);
        let dirty_ptr = part.wrapping_add_signed(DIRTY_MASK_OFF) as *mut u64;
        let slot_ptr = part
            .wrapping_add_signed(SMALL_VIEWS_OFF)
            .wrapping_add(slot << 3) as *mut usize;

        #[cfg(target_arch = "x86_64")]
        {
            _mm_prefetch::<{ _MM_HINT_T0 }>(dirty_ptr as *const i8);
            _mm_prefetch::<{ _MM_HINT_T0 }>(slot_ptr as *const i8);
        }

        let handle = (view_obj.wrapping_add(0x38) as *const u64).read_unaligned();
        #[cfg(target_arch = "x86_64")]
        if handle != 0 {
            _mm_prefetch::<{ _MM_HINT_T0 }>(handle as *const i8);
        }

        (view_obj.wrapping_add(0x08) as *mut u32).write_unaligned((size >> 4) as u32);
        let flags_ptr = view_obj.wrapping_add(0x0c) as *mut u16;
        flags_ptr.write_unaligned((flags_ptr.read_unaligned() & 0xf000) | 0x10);
        (view_obj.wrapping_add(0x14) as *mut u32).write_unaligned(offset);
        (view_obj.wrapping_add(0x20) as *mut u64).write_unaligned(0);

        let addr = base_addr.wrapping_add(u64::from(offset));
        let aligned_size = (size as u32).wrapping_add(0xf) & !0xf;

        let fast = crate::descriptor::cbv_quick_write(handle, addr, aligned_size);
        if fast {
            if super::native::is_verify() && handle != 0 {
                verify_cbv(device, handle, addr, aligned_size);
            }
        } else {
            let desc: [u32; 4] = [addr as u32, (addr >> 32) as u32, aligned_size, 0];
            crate::descriptor::create_cbv(device as *mut _, &desc, handle);
        }

        let mask = 0x1000u64 << (slot_info & 3);
        dirty_ptr.write_unaligned(dirty_ptr.read_unaligned() | mask);
        slot_ptr.write_unaligned(view_obj);
        fast
    }
}

#[cold]
#[inline(never)]
unsafe fn verify_cbv(device: usize, handle: u64, addr: u64, aligned_size: u32) {
    #[repr(align(16))]
    struct Scratch(UnsafeCell<[u32; 4]>);
    thread_local! {
        static SCRATCH: Scratch = const { Scratch(UnsafeCell::new([0; 4])) };
    }
    VERIFIED.add(1);
    let desc: [u32; 4] = [addr as u32, (addr >> 32) as u32, aligned_size, 0];
    // SAFETY: `handle` was just written by `cbv_quick_write`; `SCRATCH` is
    // thread-local and large enough for a 12-byte record.
    unsafe {
        let ours = (handle as *const [u32; 3]).read_unaligned();
        let ref_words = SCRATCH.with(|s| {
            let ptr = s.0.get();
            ptr.write([0; 4]);
            crate::descriptor::create_cbv(device as *mut _, &desc, ptr as u64);
            (ptr as *const [u32; 3]).read_unaligned()
        });
        if ours != ref_words {
            MISMATCHED.add(1);
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, Relaxed) < 16 {
                tracing::warn!(
                    addr = format_args!("{addr:#x}"),
                    size = aligned_size,
                    ours = format_args!("{ours:08x?}"),
                    ref_words = format_args!("{ref_words:08x?}"),
                    "vk desc-ring-hook: cbv verify mismatch"
                );
            }
        }
    }
}

#[inline]
fn count(fast: bool) {
    thread_local! {
        static HERE: Cell<(u32, u32)> = const { Cell::new((0, 0)) };
    }
    HERE.with(|c| {
        let (mut f, mut s) = c.get();
        if fast {
            f += 1;
        } else {
            s += 1;
        }
        if f + s < 256 {
            c.set((f, s));
            return;
        }
        if f != 0 {
            FAST.fetch_add(u64::from(f), Relaxed);
        }
        if s != 0 {
            SLOW.fetch_add(u64::from(s), Relaxed);
        }
        c.set((0, 0));
    });
}

/// Hook entry point replacing `0x04da8e70`.
unsafe extern "system" fn cbv_hook(
    part: usize,
    slot_info: u32,
    base_addr: u64,
    offset: u32,
    size: u64,
) {
    let dev_global = DEVICE_GLOBAL.load(Acquire);
    // SAFETY: `dev_global` is `base + DEVICE`, mapped for the process's life.
    let device = if dev_global != 0 {
        unsafe { (dev_global as *const usize).read_unaligned() }
    } else {
        0
    };
    if device != 0 {
        // SAFETY: `device` is the title's live device wrapper.
        let out_of_line = unsafe { (device.wrapping_add(DEVICE_OUT_OF_LINE) as *const u8).read() };
        if out_of_line != 0 {
            let is_ours = device == DEVICE_OURS.load(Acquire) || {
                // SAFETY: `device` is a COM object with a vtable pointer at +0.
                let vtbl = unsafe { (device as *const usize).read_unaligned() };
                let method =
                    unsafe { (vtbl.wrapping_add(CBV_METHOD) as *const usize).read_unaligned() };
                if method == crate::descriptor::create_cbv as *const () as usize {
                    DEVICE_OURS.store(device, Release);
                    true
                } else {
                    false
                }
            };
            if is_ours {
                // SAFETY: verified `out_of_line != 0` and vtable matches `create_cbv`.
                let fast = unsafe { apply_fast(part, slot_info, base_addr, offset, size, device) };
                count(fast);
                return;
            }
        }
    }
    // SAFETY: the detour stored the original trampoline before installing.
    unsafe {
        let original = std::mem::transmute::<usize, OriginalFn>(ORIGINAL.load(Acquire));
        original(part, slot_info, base_addr, offset, size);
    }
}

/// Returns the 10 s log fragment for the CBV setter hook.
pub(super) fn line() -> String {
    let fast = FAST.swap(0, Relaxed);
    let slow = SLOW.swap(0, Relaxed);
    if ORIGINAL.load(Relaxed) == 0 {
        return String::new();
    }
    let mut s = format!("cbv_fast={fast} cbv_slow={slow}");
    if super::native::is_verify() {
        s += &format!(
            " cbv_verified={} cbv_mismatched={}",
            VERIFIED.take(),
            MISMATCHED.take()
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_fast_matches_create_cbv_and_updates_title_context() {
        // Synthetic context buffer covering offsets [-0x12760, +0x1000).
        const BEFORE: usize = 0x1_3000;
        const TOTAL: usize = BEFORE + 0x1000;
        let mut ctx = vec![0u8; TOTAL];
        let part = ctx.as_mut_ptr() as usize + BEFORE;

        let slot_info: u32 = (7 << 2) | 2; // slot 7, dirty bit 2 -> 0x1000 << 2 = 0x4000
        let slot: usize = 7;
        let view_obj = part
            .wrapping_add_signed(VIEW_OBJS_OFF)
            .wrapping_add(slot << 6);

        // Pre-seed flags upper nibble (0xf000) to confirm it is preserved.
        let mut slot_fast = [0u32; 4];
        let mut slot_ref = [0u32; 4];
        unsafe {
            (view_obj.wrapping_add(0x0c) as *mut u16).write_unaligned(0xa005);
            (view_obj.wrapping_add(0x20) as *mut u64).write_unaligned(0xdead_beef_cafe_babe);
            (view_obj.wrapping_add(0x38) as *mut u64)
                .write_unaligned(slot_fast.as_mut_ptr() as u64);
        }

        let base_addr: u64 = 0x0000_0001_0000_0000;
        let offset: u32 = 0x140;
        let size: u64 = 0x35; // aligns up to 0x40

        let fast = unsafe { apply_fast(part, slot_info, base_addr, offset, size, 0) };
        assert!(fast, "inlineable CPU-only CBV should take fast path");

        // Compare descriptor bytes against `create_cbv`.
        let addr = base_addr + u64::from(offset);
        let desc: [u32; 4] = [addr as u32, (addr >> 32) as u32, 0x40, 0];
        crate::descriptor::create_cbv(std::ptr::null_mut(), &desc, slot_ref.as_mut_ptr() as u64);
        assert_eq!(slot_fast, slot_ref);

        // Verify exact title context mutations.
        unsafe {
            assert_eq!(
                (view_obj.wrapping_add(0x08) as *const u32).read_unaligned(),
                0x35 >> 4
            );
            assert_eq!(
                (view_obj.wrapping_add(0x0c) as *const u16).read_unaligned(),
                0xa010
            );
            assert_eq!(
                (view_obj.wrapping_add(0x14) as *const u32).read_unaligned(),
                offset
            );
            assert_eq!(
                (view_obj.wrapping_add(0x20) as *const u64).read_unaligned(),
                0
            );
            assert_eq!(
                (part.wrapping_add_signed(DIRTY_MASK_OFF) as *const u64).read_unaligned(),
                0x4000
            );
            assert_eq!(
                (part
                    .wrapping_add_signed(SMALL_VIEWS_OFF)
                    .wrapping_add(slot << 3) as *const usize)
                    .read_unaligned(),
                view_obj
            );
        }
    }

    #[test]
    fn check_rejects_bad_bytes_and_callers() {
        let mut img = vec![0u8; BODY + LEN + 16];
        img[BODY..BODY + PROLOGUE.len()].copy_from_slice(&PROLOGUE);
        let err = unsafe { check(img.as_ptr() as usize, img.len()) }.unwrap_err();
        assert!(err.contains("blake3"), "unexpected error: {err}");
    }
}
