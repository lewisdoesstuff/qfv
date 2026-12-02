//! A title thread to call the title's own commands on (the bench's clock,
//! weather and, later, place holds): the routine that runs a script is
//! reached only through four function tables, whose entries are exchanged
//! for ours. No instruction of the title changes. Ours runs the title's,
//! and when the outermost run on a thread is over, calls what was given.
//!
//! From steenax (gitlab.com/Steenax6/victory, ef70b7147,
//! `crates/victory-loader/src/director.rs`, GPL-3.0), audited: it uses
//! VirtualProtect on the four table words and nothing else. Offsets are
//! for game_scarlett_master.exe 1.0.2.1 only (BLAKE3 b99f876b74d4a77f…);
//! all four entries were checked to hold the routine in our cached image.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

/// The build the offsets are for (the start of its BLAKE3, hexadecimal).
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// The routine that runs a script, and the table entries that hold it.
const RUN_SCRIPT: usize = 0x3de1f10;
const ENTRIES: [usize; 4] = [0x654fda8, 0x654fe68, 0x65604b8, 0x6560578];

/// Whether `hash` (the original's BLAKE3, hexadecimal) is that build.
pub fn is_for(hash: &str) -> bool {
    hash.starts_with(BUILD_1_0_2_1)
}

/// The title's routine reads six arguments.
type RunScript =
    unsafe extern "system-unwind" fn(usize, usize, usize, usize, usize, usize) -> usize;

static TITLES: AtomicUsize = AtomicUsize::new(0);
static AFTER: OnceLock<fn()> = OnceLock::new();

thread_local! {
    static DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// Counts the runs under way on this thread; counted back also when the
/// title's routine is left by unwinding.
struct Inside;

impl Inside {
    fn enter() -> Inside {
        DEPTH.set(DEPTH.get() + 1);
        Inside
    }
}

impl Drop for Inside {
    fn drop(&mut self) {
        DEPTH.set(DEPTH.get() - 1);
    }
}

/// Stands in the tables.
///
/// # Safety
/// Called by the title as it calls its own routine.
unsafe extern "system-unwind" fn run_script(
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    e: usize,
    f: usize,
) -> usize {
    let answer = {
        let _inside = Inside::enter();
        // SAFETY: the address the tables held, of the same type, set
        // before an entry was exchanged.
        let titles: RunScript = unsafe { std::mem::transmute(TITLES.load(Relaxed)) };
        // SAFETY: the title's own arguments.
        unsafe { titles(a, b, c, d, e, f) }
    };
    if DEPTH.get() == 0
        && let Some(after) = AFTER.get()
    {
        // Nothing the title calls from inside `after` starts it again.
        let _inside = Inside::enter();
        after();
    }
    answer
}

/// From here on, `after` is called on the title's threads each time an
/// outermost script run has ended there. Nothing is changed unless all
/// four entries hold what they should.
///
/// # Safety
/// `base` is the mapped image (`size` bytes) whose original BLAKE3 is
/// `hash`, and no title code runs yet.
pub unsafe fn install(base: usize, size: usize, hash: &str, after: fn()) -> Result<(), String> {
    if !is_for(hash) {
        return Err("not the build the addresses are for".into());
    }
    if ENTRIES
        .iter()
        .chain([&RUN_SCRIPT])
        .any(|&rva| rva + 8 > size)
    {
        return Err("an entry is outside the image".into());
    }
    let routine = base + RUN_SCRIPT;
    for rva in ENTRIES {
        // SAFETY: inside the mapped image of this build (checked above).
        let now = unsafe { ((base + rva) as *const usize).read_unaligned() };
        if now != routine {
            return Err(format!(
                "the table entry at {rva:#x} does not hold the routine"
            ));
        }
    }
    AFTER.set(after).map_err(|_| "already there".to_string())?;
    TITLES.store(routine, Relaxed);
    for rva in ENTRIES {
        let at = (base + rva) as *mut usize;
        let mut old = 0;
        // SAFETY: the entry was read above; its protection is put back.
        unsafe {
            if VirtualProtect(at.cast(), 8, PAGE_READWRITE, &mut old) == 0 {
                return Err(format!("the table entry at {rva:#x} cannot be written"));
            }
            at.write(run_script as RunScript as usize);
            VirtualProtect(at.cast(), 8, old, &mut old);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    static CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system-unwind" fn titles(
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        e: usize,
        f: usize,
    ) -> usize {
        if a > 0 {
            // A script that runs another one.
            // SAFETY: our own function.
            return unsafe { run_script(a - 1, b, c, d, e, f) } + 1;
        }
        b + c + d + e + f
    }

    /// Arguments and answer go through, and what is called after a script
    /// is called once for the outermost run.
    #[test]
    fn the_outermost_run_is_followed_once() {
        TITLES.store(titles as RunScript as usize, Relaxed);
        let _ = AFTER.set(|| {
            CALLS.fetch_add(1, Relaxed);
        });
        // SAFETY: the stand-in above.
        let answer = unsafe { run_script(3, 1, 2, 3, 4, 5) };
        assert_eq!(answer, 18);
        assert_eq!(CALLS.load(Relaxed), 1);
        assert_eq!(DEPTH.get(), 0);
    }

    #[test]
    fn another_build_is_left_alone() {
        // SAFETY: refused before anything is read.
        assert!(unsafe { install(0, 0, "0000000000000000", || {}) }.is_err());
    }
}
