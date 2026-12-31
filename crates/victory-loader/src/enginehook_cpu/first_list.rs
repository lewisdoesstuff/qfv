//! `policy/first-list` from `SavageCore/EngineHook` (`a0f91fcef`,
//! GPL-3.0-or-later).
//!
//! Moves the ~4 ms ray-tracing BVH-build command list (`kind == 0x4e`) to the
//! front of the recording queue once per batch without changing submit order.
//!
//! **Conflict note:** QFV's `title_hooks::phase_order` hooks the exact same
//! `0x43C_42AC` (`POP_LOCK`) site with a general dynamic longest-first
//! scheduler. `enginehook_cpu::install_asked` automatically skips `first_list`
//! whenever `phase-order` is installed; `first_list` activates when
//! `VICTORY_TITLE_PHASE_ORDER=0` (or `VICTORY_TITLE_HOOKS=0`).

use std::cell::UnsafeCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// `lea rbx, [lock]; lea rbp, [places]`
pub(crate) const SET_UP_RVA: usize = 0x43C_4207;
pub(crate) const SET_UP_BYTES: [u8; 14] = [
    0x48, 0x8D, 0x1D, 0x22, 0x7C, 0x87, 0x05, 0x48, 0x8D, 0x2D, 0x1B, 0x78, 0x87, 0x05,
];
pub(crate) const PLACES_RVA: usize = 0x9C3_BA30;

/// `call take_lock` (the one patched call site).
pub(crate) const TAKE_RVA: usize = 0x43C_42AC;
pub(crate) const TAKE_BYTES: [u8; 5] = [0xE8, 0x8F, 0x73, 0xAD, 0x00];
pub(crate) const TAKE_TARGET_RVA: usize = 0x4E9_B640;
pub(crate) const RECORDERS_RVA: usize = 0x9C3_D660;
pub(crate) const ENTRY_KIND_AT: usize = 8;
pub(crate) const RT_BVH_KIND: u32 = 0x4E;

/// Body immediately following `TAKE_RVA` (full 48-byte `take_body` row).
pub(crate) const BODY_RVA: usize = 0x43C_42B1;
pub(crate) const BODY_BYTES_FULL: [u8; 48] = [
    0x8B, 0x05, 0x95, 0x7B, 0x87, 0x05, 0xFF, 0xC0, 0x89, 0x05, 0x8D, 0x7B, 0x87, 0x05, 0x3D, 0x80,
    0x00, 0x00, 0x00, 0x74, 0x5C, 0x8B, 0x05, 0x80, 0x7B, 0x87, 0x05, 0x48, 0x89, 0xD9, 0x48, 0x98,
    0x4C, 0x8B, 0x74, 0xC5, 0x00, 0xFF, 0x0D, 0x74, 0x7B, 0x87, 0x05, 0xE8, 0x4F, 0x73, 0xAD, 0x00,
];
pub(crate) const READ_RVA: usize = 0x9C3_BE4C;
pub(crate) const COUNT_RVA: usize = 0x9C3_BE50;
pub(crate) const PLACES_LEN: usize = 0x80;

/// `mov dword [read], 0; jmp back`
pub(crate) const WRAP_RVA: usize = 0x43C_4322;
pub(crate) const WRAP_BYTES: [u8; 12] = [
    0xC7, 0x05, 0x20, 0x7B, 0x87, 0x05, 0x00, 0x00, 0x00, 0x00, 0xEB, 0x98,
];

/// `jne -0x3d; mov rcx, rbx` right before `TAKE_RVA`.
pub(crate) const INPUTS_RVA: usize = 0x43C_42A7;
pub(crate) const INPUTS_BYTES: [u8; 5] = [0x75, 0xC3, 0x48, 0x89, 0xD9];

/// At least two recorders must exist so moving the BVH list forward cannot
/// starve the earliest list waiting for command-buffer parts.
const LEAST_RECORDERS: u32 = 2;

/// State of the current batch; accessed only while the queue lock is held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Batch {
    pub open: bool,
    pub found: bool,
    looked: u32,
    away: u32,
}

impl Batch {
    pub const NEW: Self = Self {
        open: false,
        found: false,
        looked: 0,
        away: 0,
    };
}

/// Outcome of one take step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    Nothing,
    Stays(u32),
    First(u32),
}

/// Advances the ring state on one worker take (pure logic, unit-tested).
pub(crate) fn step(
    places: &mut [usize],
    read: u32,
    count: u32,
    batch: &mut Batch,
    wanted: u32,
    kind: impl Fn(usize) -> u32,
    may_move: impl FnOnce() -> bool,
) -> Result<Step, &'static str> {
    let len = places.len() as u32;
    if read >= len || count == 0 || count > len {
        return Err("first-list-queue-shape");
    }
    let at = |k: u32| ((read + 1 + k) % len) as usize;
    let next = places[at(0)];
    if next == 0 {
        *batch = Batch::NEW;
        return Ok(Step::Nothing);
    }
    batch.open = true;
    if batch.found {
        let own = batch.away == 1;
        batch.away = batch.away.saturating_sub(1);
        return if kind(next) == wanted && !own {
            Err("first-list-twice-in-a-batch")
        } else {
            Ok(Step::Nothing)
        };
    }
    let mut found = None;
    let mut seen = batch.looked.min(count);
    while seen < count {
        let entry = places[at(seen)];
        if entry == 0 {
            break;
        }
        if kind(entry) == wanted {
            if found.is_some() {
                return Err("first-list-twice-in-a-batch");
            }
            found = Some(seen);
        }
        seen += 1;
    }
    batch.looked = seen.saturating_sub(1);
    let Some(behind) = found else {
        return Ok(Step::Nothing);
    };
    batch.found = true;
    if !may_move() {
        batch.away = behind;
        return Ok(Step::Stays(behind));
    }
    let entry = places[at(behind)];
    for k in (0..behind).rev() {
        places[at(k + 1)] = places[at(k)];
    }
    places[at(0)] = entry;
    Ok(Step::First(behind))
}

#[derive(Clone, Copy, Debug)]
struct Queue {
    lock: usize,
    places: usize,
    len: usize,
    read: usize,
    count: usize,
    recorders: usize,
    kind_at: usize,
    kind: u32,
}

static QUEUE: OnceLock<Queue> = OnceLock::new();

struct Shared(UnsafeCell<Batch>);
// SAFETY: accessed only inside `take` while holding the title's queue lock.
unsafe impl Sync for Shared {}
static BATCH: Shared = Shared(UnsafeCell::new(Batch::NEW));
static WARNED: AtomicBool = AtomicBool::new(false);

fn word(at: usize) -> u32 {
    // SAFETY: aligned word of the title's image at a verified RVA.
    unsafe { (at as *const u32).read_volatile() }
}

#[cfg(all(windows, target_arch = "x86_64"))]
extern "system" fn take(lock: usize) -> usize {
    let Some(queue) = QUEUE.get() else {
        return lock;
    };
    // SAFETY: verified target function `rax (rcx)`.
    let title: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(queue.lock) };
    let answer = title(lock);
    let (read, count) = (word(queue.read), word(queue.count));
    // SAFETY: queue lock is held until our caller releases it.
    let (places, batch) = unsafe {
        (
            std::slice::from_raw_parts_mut(queue.places as *mut usize, queue.len),
            &mut *BATCH.0.get(),
        )
    };
    // SAFETY: queue entries are initialized before insertion and valid until batch end.
    let kind = |entry: usize| unsafe { ((entry + queue.kind_at) as *const u32).read_volatile() };
    let may = || word(queue.recorders) >= LEAST_RECORDERS;
    if let Err(why) = step(places, read, count, batch, queue.kind, kind, may)
        && !WARNED.swap(true, Relaxed)
    {
        tracing::warn!(
            why,
            read,
            count,
            "enginehook_cpu first_list: left queue order unchanged"
        );
    }
    answer
}

/// Checks all queue sites and redirects `TAKE_RVA`.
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

    if super::call_target(TAKE_RVA, &TAKE_BYTES) != Some(TAKE_TARGET_RVA) {
        return Err("take call target mismatch");
    }
    // SAFETY: caller's promise.
    unsafe {
        check_bytes(base, size, SET_UP_RVA, &SET_UP_BYTES)?;
        check_bytes(base, size, INPUTS_RVA, &INPUTS_BYTES)?;
        check_bytes(base, size, TAKE_RVA, &TAKE_BYTES)?;
        check_bytes(base, size, BODY_RVA, &BODY_BYTES_FULL)?;
        check_bytes(base, size, WRAP_RVA, &WRAP_BYTES)?;
    }
    let queue = Queue {
        lock: base + TAKE_TARGET_RVA,
        places: base + PLACES_RVA,
        len: PLACES_LEN,
        read: base + READ_RVA,
        count: base + COUNT_RVA,
        recorders: base + RECORDERS_RVA,
        kind_at: ENTRY_KIND_AT,
        kind: RT_BVH_KIND,
    };
    let _ = QUEUE.set(queue);
    // SAFETY: all sites verified above; no title thread runs yet.
    unsafe {
        retarget_call(
            base,
            size,
            arena,
            TAKE_RVA,
            TAKE_BYTES,
            take as *const () as usize,
        )?;
    }
    Ok(())
}
