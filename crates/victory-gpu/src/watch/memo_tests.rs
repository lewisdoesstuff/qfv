//! The refresh memo ([`Memo`], `VICTORY_REFRESH_FAST`) against a model of
//! a host copy that refreshes as `Shadow::update_free` does: per-page
//! stamps, stale pages copied, a memo kept and asked first.

use super::*;
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_WRITE, MEM_RESERVE, MapViewOfFile, PAGE_READWRITE, VirtualAlloc,
};

/// One test at a time: they share the journal, and an asking one test
/// stands (`ask_once`) is ended by another's (`ask_once` ends the last one
/// first). `our_writes_told_to_the_journal_end_the_memo` failed when the
/// join test ran beside it.
fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    super::journal_turn()
}

/// A pagefile section's view of `blocks` blocks: view memory.
fn view(blocks: usize) -> usize {
    // SAFETY: a fresh section; the view keeps it alive (kept for good).
    let at = unsafe {
        let section = CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (blocks * BLOCK) as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        let v = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, blocks * BLOCK);
        windows_sys::Win32::Foundation::CloseHandle(section);
        v.Value as usize
    };
    assert_ne!(at, 0);
    at
}

fn poke(at: usize, v: u8) {
    // SAFETY: title memory of the test (faults open guards).
    unsafe { (at as *mut u8).write_volatile(v) };
}

/// Memory with nothing mapped (blocks noted absent) is looked at again at
/// every refresh: no memo vouches for it.
#[test]
fn serial_unmapped_view_memory_gets_no_memo() {
    let _one = one_at_a_time();
    // SAFETY: a fresh reservation, nothing committed (kept for good).
    let r =
        unsafe { VirtualAlloc(std::ptr::null(), 2 * BLOCK, MEM_RESERVE, PAGE_READWRITE) } as usize;
    assert_ne!(r, 0);
    let (_, _, memo) = writes_memo(r, r + 2 * BLOCK, true).expect("taken for a view");
    assert_eq!(memo, None);
    let (_, _, memo) = writes_memo(r, r + 2 * BLOCK, true).expect("known absent");
    assert_eq!(memo, None);
}

/// Guarded view memory is not asked of the kernel's write watch: the
/// answer is the same as when it was.
#[test]
fn serial_guarded_views_skip_the_kernel_asking() {
    let _one = one_at_a_time();
    let v = view(2);
    let (_, first, _) = writes_memo(v, v + 2 * BLOCK, true).unwrap();
    assert!(known_view(v));
    poke(v + BLOCK + 1, 3);
    let (now, written, memo) = writes_memo(v, v + 2 * BLOCK, true).unwrap();
    assert_eq!(first.len(), 2);
    assert!(written.contains(&(v / PAGE + 1, now)));
    assert!(written.iter().any(|w| w.0 == v / PAGE && w.1 < now));
    assert!(memo.is_some());
    title_memory_remapped(v, 2 * BLOCK);
}
