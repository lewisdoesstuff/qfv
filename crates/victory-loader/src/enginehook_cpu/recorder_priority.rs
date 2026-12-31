//! `policy/recorder-priority` from `SavageCore/EngineHook` (`a0f91fcef`,
//! GPL-3.0-or-later).
//!
//! Raises the title's 5 command-list recording workers and its render thread
//! to `THREAD_PRIORITY_HIGHEST` (2, the priority of its job workers) right when
//! the title creates them. Never lowers a thread that already runs higher (so
//! the title's audio threads stay above).
//!
//! Overlap note with `victory-gpu/src/record_priority.rs`:
//! - No RVA conflict: `record_priority.rs` runs in HLE `list::reset`, not as a
//!   binary patch on the title image.
//! - Raising at creation time avoids scheduling lag before a recording worker's
//!   first `list::reset` and also covers the render thread (which hands lists
//!   on rather than calling `list::reset`). When `record_priority.rs` later
//!   inspects a worker thread it sees priority `2` already and returns cleanly.

use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering::Relaxed};

/// Recorder workers creation call site (`call 0x1ad0fd0`).
pub(crate) const RECORDER_RVA: usize = 0x43C_397F;
pub(crate) const RECORDER_BYTES: [u8; 5] = [0xE8, 0x4C, 0xD6, 0x70, 0xFD];
pub(crate) const RECORDER_TARGET_RVA: usize = 0x1AD_0FD0;

/// Render thread creation call site (`call 0x1ad0ef0`).
pub(crate) const RENDER_RVA: usize = 0x23C_EF1A;
pub(crate) const RENDER_BYTES: [u8; 5] = [0xE8, 0xD1, 0x1F, 0x70, 0xFF];
pub(crate) const RENDER_TARGET_RVA: usize = 0x1AD_0EF0;

/// Target priority (`THREAD_PRIORITY_HIGHEST` = job workers' priority).
pub(crate) const PRIORITY: i32 = 2;

const KINDS: usize = 2;
const RECORDER: usize = 0;
const RENDER: usize = 1;

static CREATE: [AtomicUsize; KINDS] = [const { AtomicUsize::new(0) }; KINDS];
static TARGET_PRIORITY: [AtomicI32; KINDS] = [const { AtomicI32::new(PRIORITY) }; KINDS];

/// The priority to give a thread currently at `own`: `row` if higher.
/// `GetThreadPriority` returns `i32::MAX` on failure, which fails `row > own`.
pub(crate) fn given(own: i32, row: i32) -> Option<i32> {
    (row > own).then_some(row)
}

#[cfg(all(windows, target_arch = "x86_64"))]
type CreateFn = extern "system" fn(usize, usize, u32, i32, u32, u32, u32) -> isize;

#[cfg(all(windows, target_arch = "x86_64"))]
extern "system" fn create_hook<const KIND: usize>(
    function: usize,
    argument: usize,
    stack: u32,
    priority: i32,
    processors: u32,
    name: u32,
    last: u32,
) -> isize {
    // SAFETY: original target stored by `install` before patching the call site.
    let title: CreateFn = unsafe { std::mem::transmute(CREATE[KIND].load(Relaxed)) };
    let thread = title(function, argument, stack, priority, processors, name, last);
    if thread != -1 && thread != 0 {
        raise(KIND, thread);
    }
    thread
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn raise(kind: usize, thread: isize) {
    use windows_sys::Win32::System::Threading::{GetThreadPriority, SetThreadPriority};

    let who = if kind == RECORDER {
        "recording worker"
    } else {
        "render thread"
    };
    // SAFETY: valid handle just returned by the title's thread-creation helper.
    let own = unsafe { GetThreadPriority(thread as _) };
    let want = TARGET_PRIORITY[kind].load(Relaxed);
    let Some(give) = given(own, want) else {
        tracing::info!("enginehook_cpu recorder_priority: {who} already at priority {own}");
        return;
    };
    // SAFETY: as above.
    if unsafe { SetThreadPriority(thread as _, give) } == 0 {
        tracing::warn!(
            "enginehook_cpu recorder_priority: failed to raise {who} from {own} to {give}"
        );
    } else if kind == RECORDER {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                "enginehook_cpu recorder_priority: recording workers raised {own} -> {give}"
            );
        });
    } else {
        tracing::info!("enginehook_cpu recorder_priority: render thread raised {own} -> {give}");
    }
}

/// Checks both creation call sites and redirects them to raise priority to 2.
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

    if super::call_target(RECORDER_RVA, &RECORDER_BYTES) != Some(RECORDER_TARGET_RVA)
        || super::call_target(RENDER_RVA, &RENDER_BYTES) != Some(RENDER_TARGET_RVA)
    {
        return Err("call target mismatch");
    }
    // Verify both sites before patching either.
    // SAFETY: caller's promise.
    unsafe {
        check_bytes(base, size, RECORDER_RVA, &RECORDER_BYTES)?;
        check_bytes(base, size, RENDER_RVA, &RENDER_BYTES)?;
    }

    CREATE[RECORDER].store(base + RECORDER_TARGET_RVA, Relaxed);
    CREATE[RENDER].store(base + RENDER_TARGET_RVA, Relaxed);
    TARGET_PRIORITY[RECORDER].store(PRIORITY, Relaxed);
    TARGET_PRIORITY[RENDER].store(PRIORITY, Relaxed);

    // SAFETY: both sites verified above; no title thread runs yet.
    unsafe {
        retarget_call(
            base,
            size,
            arena,
            RECORDER_RVA,
            RECORDER_BYTES,
            create_hook::<RECORDER> as *const () as usize,
        )?;
        retarget_call(
            base,
            size,
            arena,
            RENDER_RVA,
            RENDER_BYTES,
            create_hook::<RENDER> as *const () as usize,
        )?;
    }
    Ok(())
}
