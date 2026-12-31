//! `policy/wide-clear` from `SavageCore/EngineHook` (`a0f91fcef`,
//! GPL-3.0-or-later).
//!
//! Skips the redundant clear of the effects visibility render target while it
//! still holds zero from an earlier clear, and skips the tile-sort/shade pass
//! immediately after it while the target contains only zero.

use std::sync::atomic::Ordering::{Acquire, Relaxed};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize};

/// Four redirected calls.
pub(crate) const BEGIN_RVA: usize = 0x335_5677;
pub(crate) const BEGIN_BYTES: [u8; 5] = [0xE8, 0x24, 0x01, 0xCC, 0xFE];
pub(crate) const BEGIN_TARGET_RVA: usize = 0x201_57A0;

pub(crate) const CLEAR_RVA: usize = 0x0CF_0350;
pub(crate) const CLEAR_BYTES: [u8; 5] = [0xE8, 0x9B, 0x00, 0x00, 0x00];
pub(crate) const CLEAR_TARGET_RVA: usize = 0x0CF_03F0;

pub(crate) const MAKE_RVA: usize = 0x577_A4DC;
pub(crate) const MAKE_BYTES: [u8; 5] = [0xE8, 0xDF, 0xA8, 0x03, 0xFB];
pub(crate) const MAKE_TARGET_RVA: usize = 0x07B_4DC0;

pub(crate) const READ_RVA: usize = 0x329_6527;
pub(crate) const READ_BYTES: [u8; 5] = [0xE8, 0x24, 0x88, 0x27, 0xFE];
pub(crate) const READ_TARGET_RVA: usize = 0x150_ED50;

/// Three read-only instructions referencing the effect-count globals.
pub(crate) const ENTRIES_RVA: usize = 0x044_5AA0;
pub(crate) const ENTRIES_BYTES: [u8; 6] = [0xFF, 0x05, 0x26, 0x31, 0xD4, 0x08];
pub(crate) const ENTRIES_GLOBAL_RVA: usize = 0x918_8BCC;

pub(crate) const DRAWN_MAIN_RVA: usize = 0x4F8_0411;
pub(crate) const DRAWN_MAIN_BYTES: [u8; 7] = [0x44, 0x8B, 0x35, 0xC4, 0x87, 0x20, 0x04];
pub(crate) const DRAWN_MAIN_GLOBAL_RVA: usize = 0x918_8BDC;

pub(crate) const DRAWN_OTHER_RVA: usize = 0x4F8_0520;
pub(crate) const DRAWN_OTHER_BYTES: [u8; 7] = [0x44, 0x8B, 0x35, 0xB9, 0x86, 0x20, 0x04];
pub(crate) const DRAWN_OTHER_GLOBAL_RVA: usize = 0x918_8BE0;

const TARGET_TEXTURE: usize = 0x8;

static BEGIN: AtomicUsize = AtomicUsize::new(0);
static CLEAR: AtomicUsize = AtomicUsize::new(0);
static MAKE: AtomicUsize = AtomicUsize::new(0);
static READ_CALL: AtomicUsize = AtomicUsize::new(0);
static ENTRIES: AtomicUsize = AtomicUsize::new(0);
static DRAWN: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

pub(crate) static CLEARED: AtomicU64 = AtomicU64::new(0);
pub(crate) static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
pub(crate) static READ: AtomicU64 = AtomicU64::new(0);
pub(crate) static READ_LEFT_OUT: AtomicU64 = AtomicU64::new(0);
pub(crate) static DRAWN_FROM_EMPTY: AtomicU64 = AtomicU64::new(0);

static ZERO: Zero = Zero::new();

/// Tracks whether the visibility target currently holds only zero.
pub(crate) struct Zero {
    texture: AtomicUsize,
    effects: AtomicU32,
}

impl Zero {
    pub const fn new() -> Self {
        Self {
            texture: AtomicUsize::new(0),
            effects: AtomicU32::new(0),
        }
    }

    pub fn begins(&self, drew: bool, effects: u32) -> u32 {
        let before = self.effects.swap(effects, Relaxed);
        if drew || before != 0 {
            self.texture.store(0, Relaxed);
        }
        before
    }

    pub fn clearing(&self, texture: usize) -> bool {
        self.texture.swap(texture, Relaxed) == texture && texture != 0
    }

    pub fn still(&self, drew: bool) -> bool {
        !drew && self.effects.load(Relaxed) == 0 && self.texture.load(Relaxed) != 0
    }

    pub fn forget(&self) {
        self.texture.store(0, Relaxed);
    }
}

/// RIP-relative target of an instruction whose last 4 bytes are a displacement.
pub(crate) fn global_target(rva: usize, bytes: &[u8]) -> Option<usize> {
    let disp = i32::from_le_bytes(*bytes.last_chunk()?);
    usize::try_from((rva + bytes.len()) as i64 + i64::from(disp)).ok()
}

fn global(slot: &AtomicUsize) -> u32 {
    // SAFETY: verified global address stored before hooks were patched.
    unsafe { (slot.load(Relaxed) as *const u32).read_volatile() }
}

fn drew() -> bool {
    DRAWN.iter().any(|count| global(count) != 0)
}

#[cfg(all(windows, target_arch = "x86_64"))]
type PassFn = extern "system" fn(usize, usize, usize, usize) -> usize;
#[cfg(all(windows, target_arch = "x86_64"))]
type ClearFn = extern "system" fn(usize, u32, *const usize, usize, u8, u8, u8) -> usize;

#[cfg(all(windows, target_arch = "x86_64"))]
extern "system" fn pass_begins(a1: usize, a2: usize, a3: usize, a4: usize) -> usize {
    let drew = drew();
    let before = ZERO.begins(drew, global(&ENTRIES));
    if before == 0 && drew {
        DRAWN_FROM_EMPTY.fetch_add(1, Relaxed);
    }
    // SAFETY: verified original target stored by `install`.
    let run: PassFn = unsafe { std::mem::transmute(BEGIN.load(Acquire)) };
    run(a1, a2, a3, a4)
}

#[cfg(all(windows, target_arch = "x86_64"))]
extern "system" fn bind_and_clear(
    list: usize,
    count: u32,
    targets: *const usize,
    depth: usize,
    colour: u8,
    clear_depth: u8,
    read_only: u8,
) -> usize {
    // SAFETY: title's array of one render target, or null.
    let texture = match unsafe { targets.read() } {
        0 => 0,
        // SAFETY: live render target object.
        target => unsafe { ((target + TARGET_TEXTURE) as *const usize).read() },
    };
    let leave_out = ZERO.clearing(texture);
    if leave_out {
        LEFT_OUT.fetch_add(1, Relaxed);
    } else {
        CLEARED.fetch_add(1, Relaxed);
    }
    // SAFETY: verified original target stored by `install`.
    let run: ClearFn = unsafe { std::mem::transmute(CLEAR.load(Acquire)) };
    run(
        list,
        count,
        targets,
        depth,
        if leave_out { 0 } else { colour },
        clear_depth,
        read_only,
    )
}

#[cfg(all(windows, target_arch = "x86_64"))]
extern "system" fn target_made(a1: usize, a2: usize, a3: usize, a4: usize) -> usize {
    ZERO.forget();
    // SAFETY: verified original target stored by `install`.
    let run: PassFn = unsafe { std::mem::transmute(MAKE.load(Acquire)) };
    run(a1, a2, a3, a4)
}

#[cfg(all(windows, target_arch = "x86_64"))]
extern "system" fn target_read(a1: usize, a2: usize, a3: usize, a4: usize) -> usize {
    if ZERO.still(drew()) {
        READ_LEFT_OUT.fetch_add(1, Relaxed);
        return 0;
    }
    READ.fetch_add(1, Relaxed);
    // SAFETY: verified original target stored by `install`.
    let run: PassFn = unsafe { std::mem::transmute(READ_CALL.load(Acquire)) };
    run(a1, a2, a3, a4)
}

/// Checks all 7 sites before redirecting the 4 calls.
///
/// # Safety
/// The title image of `size` bytes is mapped at `base` and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut crate::peng_cpu::patch::Arena,
) -> Result<(), &'static str> {
    use crate::peng_cpu::patch::{check_bytes, retarget_call};

    if super::call_target(BEGIN_RVA, &BEGIN_BYTES) != Some(BEGIN_TARGET_RVA)
        || super::call_target(CLEAR_RVA, &CLEAR_BYTES) != Some(CLEAR_TARGET_RVA)
        || super::call_target(MAKE_RVA, &MAKE_BYTES) != Some(MAKE_TARGET_RVA)
        || super::call_target(READ_RVA, &READ_BYTES) != Some(READ_TARGET_RVA)
        || global_target(ENTRIES_RVA, &ENTRIES_BYTES) != Some(ENTRIES_GLOBAL_RVA)
        || global_target(DRAWN_MAIN_RVA, &DRAWN_MAIN_BYTES) != Some(DRAWN_MAIN_GLOBAL_RVA)
        || global_target(DRAWN_OTHER_RVA, &DRAWN_OTHER_BYTES) != Some(DRAWN_OTHER_GLOBAL_RVA)
    {
        return Err("site target mismatch");
    }
    // Verify all 7 sites before writing any patch.
    // SAFETY: caller's promise.
    unsafe {
        check_bytes(base, size, BEGIN_RVA, &BEGIN_BYTES)?;
        check_bytes(base, size, CLEAR_RVA, &CLEAR_BYTES)?;
        check_bytes(base, size, MAKE_RVA, &MAKE_BYTES)?;
        check_bytes(base, size, READ_RVA, &READ_BYTES)?;
        check_bytes(base, size, ENTRIES_RVA, &ENTRIES_BYTES)?;
        check_bytes(base, size, DRAWN_MAIN_RVA, &DRAWN_MAIN_BYTES)?;
        check_bytes(base, size, DRAWN_OTHER_RVA, &DRAWN_OTHER_BYTES)?;
    }

    BEGIN.store(
        base + BEGIN_TARGET_RVA,
        std::sync::atomic::Ordering::Release,
    );
    CLEAR.store(
        base + CLEAR_TARGET_RVA,
        std::sync::atomic::Ordering::Release,
    );
    MAKE.store(base + MAKE_TARGET_RVA, std::sync::atomic::Ordering::Release);
    READ_CALL.store(base + READ_TARGET_RVA, std::sync::atomic::Ordering::Release);
    ENTRIES.store(
        base + ENTRIES_GLOBAL_RVA,
        std::sync::atomic::Ordering::Release,
    );
    DRAWN[0].store(
        base + DRAWN_MAIN_GLOBAL_RVA,
        std::sync::atomic::Ordering::Release,
    );
    DRAWN[1].store(
        base + DRAWN_OTHER_GLOBAL_RVA,
        std::sync::atomic::Ordering::Release,
    );

    // SAFETY: all 7 sites verified above; no title thread runs yet.
    unsafe {
        retarget_call(
            base,
            size,
            arena,
            BEGIN_RVA,
            BEGIN_BYTES,
            pass_begins as *const () as usize,
        )?;
        retarget_call(
            base,
            size,
            arena,
            CLEAR_RVA,
            CLEAR_BYTES,
            bind_and_clear as *const () as usize,
        )?;
        retarget_call(
            base,
            size,
            arena,
            MAKE_RVA,
            MAKE_BYTES,
            target_made as *const () as usize,
        )?;
        retarget_call(
            base,
            size,
            arena,
            READ_RVA,
            READ_BYTES,
            target_read as *const () as usize,
        )?;
    }
    Ok(())
}
