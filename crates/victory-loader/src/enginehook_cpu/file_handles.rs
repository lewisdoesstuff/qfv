//! `create/file-handle-block` from `SavageCore/EngineHook` v3.3.0 (`a0f91fcef`,
//! GPL-3.0-or-later).
//!
//! Replaces the title's fixed 16-block pool of buffered file handles (each a
//! 64 KiB read buffer + fields, `0x10030` bytes) with one native CPU allocation
//! per handle, allocated at handle create and freed at handle close.
//!
//! **Prerequisite for `job_workers`**: raising job queue 1 from 5 to 8 workers
//! opens more concurrent files during boot loading and otherwise exhausts the
//! 16-block pool, hitting the title's `int3` assertion at `+0x15dbf6a`.

use std::alloc::{Layout, alloc, dealloc};
use std::sync::atomic::{AtomicUsize, Ordering};

/// `take` call site inside handle create.
pub(crate) const TAKE_RVA: usize = 0x15D_BED3;
pub(crate) const TAKE_BYTES: [u8; 5] = [0xE8, 0x08, 0xB9, 0xB5, 0xFE];
pub(crate) const TAKE_BLAKE3: &str =
    "60fe802f5586ce1301028a91bfff9f08d49a687443f6426112d832e171fcb1ca";
pub(crate) const TAKE_LIST_LEA_RVA: usize = 0x15D_BEC7;
pub(crate) const SIZE_MOV_RVA: usize = 0x15D_BECE;
pub(crate) const ELEMENT_SIZE: usize = 0x10030;

/// `give` call site inside handle close.
pub(crate) const GIVE_RVA: usize = 0x09D_F7C3;
pub(crate) const GIVE_BYTES: [u8; 5] = [0xE8, 0xB8, 0x63, 0x4C, 0x04];
pub(crate) const GIVE_BLAKE3: &str =
    "bd40f55f897538624473c0c3e8baf21a04af1b5f0195b2e045e78e7ff6832a8f";
pub(crate) const GIVE_LIST_LEA_RVA: usize = 0x09D_F7B9;

/// Shared pool list record RVA passed in `rcx` to both calls.
pub(crate) const LIST_RVA: usize = 0x78F_6A10;

/// `lea rcx, [rip+rel32]` opcode prefix.
const LEA_RCX: [u8; 3] = [0x48, 0x8D, 0x0D];
/// `mov edx, imm32` opcode.
const MOV_EDX: u8 = 0xBA;

/// 16-byte header placed before each allocated block to preserve 16-byte
/// alignment and detect double/foreign frees.
const FRONT: usize = 16;
const HELD: u64 = 0x454E_4746_4842_4C4B;
const FREED: u64 = 0x454E_4746_4844_4F4E;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Shape {
    pub list: usize,
    pub size: usize,
}

static LIST: AtomicUsize = AtomicUsize::new(0);
static SIZE: AtomicUsize = AtomicUsize::new(0);

/// Computes the RVA targeted by a 7-byte `lea rcx, [rip+rel32]` at `rva`.
pub(crate) fn lea_target(rva: usize, bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 7 {
        return None;
    }
    let (op, rel) = bytes[..7].split_at(3);
    if op != LEA_RCX {
        return None;
    }
    let rel: [u8; 4] = rel.try_into().ok()?;
    usize::try_from(rva as i64 + 7 + i64::from(i32::from_le_bytes(rel))).ok()
}

/// Extracts the immediate from a 5-byte `mov edx, imm32`.
pub(crate) fn mov_edx(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 5 || bytes[0] != MOV_EDX {
        return None;
    }
    let imm: [u8; 4] = bytes[1..5].try_into().ok()?;
    Some(u32::from_le_bytes(imm) as usize)
}

fn block_layout(size: usize) -> Result<Layout, &'static str> {
    Layout::from_size_align(size.checked_add(FRONT).ok_or("block size overflow")?, FRONT)
        .map_err(|_| "invalid block layout")
}

pub(crate) fn take_inner(
    expected: Shape,
    list: usize,
    size: usize,
) -> Result<*mut u8, &'static str> {
    if list != expected.list {
        return Err("file-handles: unexpected list pointer");
    }
    if size != expected.size {
        return Err("file-handles: unexpected block size");
    }
    let layout = block_layout(size)?;
    // SAFETY: non-zero size.
    let base = unsafe { alloc(layout) };
    if base.is_null() {
        return Err("file-handles: allocation failed");
    }
    // SAFETY: aligned first word of the new allocation.
    unsafe { base.cast::<u64>().write(HELD) };
    // SAFETY: `base + FRONT` is within the allocation.
    Ok(unsafe { base.add(FRONT) })
}

/// # Safety
/// `block` must be non-null and returned by [`take_inner`] for `expected`,
/// not yet freed.
pub(crate) unsafe fn give_inner(
    expected: Shape,
    list: usize,
    block: *mut u8,
) -> Result<(), &'static str> {
    if list != expected.list {
        return Err("file-handles: unexpected list pointer on release");
    }
    if block.is_null() {
        return Err("file-handles: null block on release");
    }
    let layout = block_layout(expected.size)?;
    // SAFETY: caller's contract guarantees our header precedes `block`.
    let base = unsafe { block.sub(FRONT) };
    let state = base.cast::<u64>();
    // SAFETY: as above.
    if unsafe { state.read() } != HELD {
        return Err("file-handles: unknown or already-freed block on release");
    }
    // SAFETY: allocated by `take_inner` with identical layout; freed once.
    unsafe {
        state.write(FREED);
        dealloc(base, layout);
    }
    Ok(())
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn current_shape() -> Shape {
    Shape {
        list: LIST.load(Ordering::Acquire),
        size: SIZE.load(Ordering::Acquire),
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
extern "system" fn take_block(list: usize, size: usize) -> *mut u8 {
    match take_inner(current_shape(), list, size) {
        Ok(block) => block,
        Err(why) => panic!("{why} (list={list:#x}, size={size:#x})"),
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
extern "system" fn give_block(list: usize, block: *mut u8) -> u64 {
    // SAFETY: passed by the title's handle close for a block returned by `take_block`.
    match unsafe { give_inner(current_shape(), list, block) } {
        Ok(()) => 0,
        Err(why) => panic!("{why} (list={list:#x}, block={block:p})"),
    }
}

/// Verifies both call sites (bytes + BLAKE3), both `lea rcx` instructions, and
/// the `mov edx, 0x10030` block size operand.
///
/// # Safety
/// `base..base + size` is mapped and readable.
pub unsafe fn verify(base: usize, size: usize) -> Result<(), &'static str> {
    use crate::peng_cpu::patch::{check_blake3, check_bytes};

    // SAFETY: caller guarantees mapped image.
    unsafe {
        check_bytes(base, size, TAKE_RVA, &TAKE_BYTES)?;
        check_blake3(
            base,
            size,
            TAKE_RVA,
            TAKE_RVA + TAKE_BYTES.len(),
            TAKE_BLAKE3,
        )?;
        check_bytes(base, size, GIVE_RVA, &GIVE_BYTES)?;
        check_blake3(
            base,
            size,
            GIVE_RVA,
            GIVE_RVA + GIVE_BYTES.len(),
            GIVE_BLAKE3,
        )?;
    }
    for (name, rva) in [
        ("take lea", TAKE_LIST_LEA_RVA),
        ("give lea", GIVE_LIST_LEA_RVA),
    ] {
        let end = rva.checked_add(7).ok_or("lea RVA overflow")?;
        if end > size {
            return Err("lea outside image");
        }
        // SAFETY: bounds checked above.
        let bytes = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, 7) };
        if lea_target(rva, bytes) != Some(LIST_RVA) {
            return Err(match name {
                "take lea" => "take lea target mismatch",
                _ => "give lea target mismatch",
            });
        }
    }
    let mov_end = SIZE_MOV_RVA.checked_add(5).ok_or("mov RVA overflow")?;
    if mov_end > size {
        return Err("mov edx outside image");
    }
    // SAFETY: bounds checked above.
    let mov = unsafe { std::slice::from_raw_parts((base + SIZE_MOV_RVA) as *const u8, 5) };
    if mov_edx(mov) != Some(ELEMENT_SIZE) {
        return Err("block size mismatch");
    }
    Ok(())
}

/// Installs the native buffered file-handle allocator before `job_workers`.
///
/// # Safety
/// The title image of `size` bytes is mapped at `base` and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut crate::peng_cpu::patch::Arena,
) -> Result<(), &'static str> {
    use crate::peng_cpu::patch::retarget_call;

    // SAFETY: caller's promise.
    unsafe { verify(base, size)? };

    SIZE.store(ELEMENT_SIZE, Ordering::Release);
    LIST.store(base + LIST_RVA, Ordering::Release);

    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        retarget_call(
            base,
            size,
            arena,
            TAKE_RVA,
            TAKE_BYTES,
            take_block as *const () as usize,
        )?;
        retarget_call(
            base,
            size,
            arena,
            GIVE_RVA,
            GIVE_BYTES,
            give_block as *const () as usize,
        )?;
    }
    tracing::info!(
        block_bytes = ELEMENT_SIZE,
        "enginehook_cpu file_handles: native CPU block per buffered file handle"
    );
    Ok(())
}
