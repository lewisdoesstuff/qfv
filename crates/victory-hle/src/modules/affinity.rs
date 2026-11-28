//! `VICTORY_TITLE_AFFINITY` (on by default since run 622; `=0` off): where
//! the title asks its threads to run is remembered and told back to it, and
//! never given to the host.
//!
//! A console title ties its threads to the console's processors, whose
//! numbers mean something else on the host: two of them may be the two
//! threads of one host core while other cores idle. With the switch the
//! system places the title's threads on any processor.
//!
//! With `VICTORY_TITLE_AFFINITY=0` this module is not registered, so these
//! imports go to the host as the title asked. Run 622 (in-run A/B, mission1):
//! every processor instead of the title's masks (4 threads on 0xf, 8 on 0xff)
//! was -5.7 +-0.7 ms of wall on 6/6 clean cycles (t=-17), -8.0 on all 10.
//!
//! Asks the host would refuse for their shape (no processors, another
//! processor group, a handle that is not a thread's) still go to the host,
//! for its own answer. What a thread asked for is kept by its id and not
//! forgotten when it exits.
//!
//! In-run A/B (diagnostics builds): when `VICTORY_AB` names
//! `VICTORY_TITLE_AFFINITY` and/or `VICTORY_TITLE_AFFINITY_REMAP`, the module
//! is registered and every ask is remembered *and* given to the host as the
//! switches say now; a thread polls them every 200 ms and, on a change, gives
//! every remembered thread its placement again:
//! - `VICTORY_TITLE_AFFINITY` on: every processor of the process (as `ignore`);
//! - else `VICTORY_TITLE_AFFINITY_REMAP` on: [`remap`] of what it asked;
//! - both off: what it asked (mask and ideal processor), as without the module.
//!
//! The ignore mode follows maren-halv/VIctory-Fast eb37550c (GPL-3.0).
//!
//! Ported from Marvisak/VIctory PR #3635 (TG0000, GPL-3.0-or-later, head
//! 5d0903b5000485cde227737bebc0242796f60bcb), `affinity.rs` only: its
//! `VICTORY_CCD_SPLIT` (`processors`, `processors/topology.rs`) is not ported
//! (one CCD on the 5600X). Audited: thread affinity calls only.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::{HleModule, hle_export};

/// Win32 `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupAffinity {
    pub mask: usize,
    pub group: u16,
    pub reserved: [u16; 3],
}

/// Win32 `PROCESSOR_NUMBER`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessorNumber {
    pub group: u16,
    pub number: u8,
    pub reserved: u8,
}

const _: () = assert!(size_of::<GroupAffinity>() == 16 && size_of::<ProcessorNumber>() == 4);

/// `SetThreadIdealProcessor`'s processor that only asks for the current one.
const MAXIMUM_PROCESSORS: u32 = 64;

/// What a thread asked for last (for what it is told back).
#[derive(Clone, Copy, Default)]
struct Asked {
    affinity: Option<GroupAffinity>,
    ideal: Option<u8>,
}

/// By thread id.
fn asked() -> MutexGuard<'static, HashMap<u32, Asked>> {
    static ASKED: OnceLock<Mutex<HashMap<u32, Asked>>> = OnceLock::new();
    ASKED
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Whether a `VICTORY_TITLE_AFFINITY` value has the asks ignored: unset,
/// empty, `ignore` or `1` (the default); `0` gives them to the host.
fn ignore_from(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        None | Some("") | Some("1") => true,
        Some(v) => v.eq_ignore_ascii_case("ignore"),
    }
}

/// Whether this module takes the title's placement calls
/// (`VICTORY_TITLE_AFFINITY=ignore`).
pub(crate) fn serving() -> bool {
    if flipping() {
        tracing::info!(
            "VICTORY_TITLE_AFFINITY(_REMAP) in VICTORY_AB: the title's thread placement follows the A/B phase"
        );
        start_poll();
        return true;
    }
    let value = std::env::var("VICTORY_TITLE_AFFINITY").ok();
    let ignore = ignore_from(value.as_deref());
    if ignore {
        tracing::info!(
            "VICTORY_TITLE_AFFINITY (on by default; =0 off): the title's thread placement is remembered, not given to the host"
        );
    } else if let Some(value) = value.filter(|v| v.trim() != "0") {
        tracing::warn!(
            value,
            "VICTORY_TITLE_AFFINITY: only `0` (off) and `ignore`/`1` (on, the default) are known; taken as off"
        );
    }
    ignore
}

/// The A/B switches.
const ALL: &str = "VICTORY_TITLE_AFFINITY";
const REMAP: &str = "VICTORY_TITLE_AFFINITY_REMAP";

/// Whether `VICTORY_AB` flips either switch (then asks go to the host as
/// the placement says, instead of being ignored).
fn flipping() -> bool {
    static FLIPPING: OnceLock<bool> = OnceLock::new();
    *FLIPPING.get_or_init(|| {
        victory_gpu::ab_switched(ALL).is_some() || victory_gpu::ab_switched(REMAP).is_some()
    })
}

/// The placement now: 0 the title's own, 1 remapped, 2 every processor.
fn placement() -> u8 {
    if victory_gpu::ab_switched(ALL) == Some(true) {
        2
    } else if victory_gpu::ab_switched(REMAP) == Some(true) {
        1
    } else {
        0
    }
}

/// The placement last given to the host.
static GIVEN: AtomicU8 = AtomicU8::new(0);

/// Keeps the title's grouping but spreads it over host cores (two logical
/// processors a core on the host, numbered in pairs): a mask of up to half
/// the process's processors gets the first processor of that many cores, so
/// 0xf (two host cores) becomes 0x55 (four); a wider mask gets every
/// processor of the process.
fn remap(mask: usize, process: usize) -> usize {
    if mask.count_ones() * 2 > process.count_ones() {
        return process;
    }
    let mut out = 0usize;
    let mut core = 0u32;
    for i in 0..usize::BITS {
        if mask >> i & 1 == 1 {
            out |= 1 << (core * 2);
            core += 1;
        }
    }
    out & process
}

/// The mask the host gets for an asked mask under `placement`.
fn mask_for(asked: usize, placement: u8, process: usize) -> usize {
    let mask = match placement {
        2 => process,
        1 => remap(asked, process),
        _ => asked & process,
    };
    if mask == 0 { process } else { mask }
}

/// Gives the host the thread's placement for `now` (A/B mode only).
fn give(thread: *mut c_void, now: GroupAffinity) {
    if !flipping() {
        return;
    }
    let wanted = GroupAffinity {
        mask: mask_for(now.mask, GIVEN.load(Ordering::Relaxed), sys::process_mask()),
        ..now
    };
    sys::set_group_affinity(thread, &wanted, std::ptr::null_mut());
}

/// Polls the switches; on a change, every remembered thread is placed again.
fn start_poll() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("victory-affinity-ab".into())
            .spawn(|| {
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(200));
                    let now = placement();
                    if GIVEN.swap(now, Ordering::Relaxed) != now {
                        let (moved, gone) = place_all(now);
                        tracing::info!(
                            placement = now,
                            moved,
                            gone,
                            "title affinity A/B: placed again"
                        );
                    }
                }
            });
    });
}

/// Every remembered thread to `placement`: (placed, gone).
fn place_all(placement: u8) -> (usize, usize) {
    let all: Vec<(u32, Asked)> = asked().iter().map(|(&id, &a)| (id, a)).collect();
    let process = sys::process_mask();
    let (mut moved, mut gone) = (0, 0);
    for (id, a) in all {
        let Some(thread) = sys::open_thread(id) else {
            gone += 1;
            continue;
        };
        if let Some(mine) = a.affinity {
            let wanted = GroupAffinity {
                mask: mask_for(mine.mask, placement, process),
                ..mine
            };
            sys::set_group_affinity(thread, &wanted, std::ptr::null_mut());
        }
        if let (0, Some(ideal)) = (placement, a.ideal) {
            sys::set_ideal(thread, u32::from(ideal));
        }
        sys::close(thread);
        moved += 1;
    }
    (moved, gone)
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "affinity",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-processthreads-*",
            "api-ms-win-core-processtopology-*",
        ],
        exports: vec![
            hle_export!(SetThreadAffinityMask),
            hle_export!(SetThreadGroupAffinity),
            hle_export!(GetThreadGroupAffinity),
            hle_export!(SetThreadIdealProcessor),
            hle_export!(SetThreadIdealProcessorEx),
        ],
    }
}

/// Remembers `now` as what thread `id` asked for; what it asked for before,
/// or else what the host had.
fn swap_affinity(id: u32, now: GroupAffinity, host: Option<GroupAffinity>) -> GroupAffinity {
    let before = asked().entry(id).or_default().affinity.replace(now);
    before.or(host).unwrap_or(GroupAffinity {
        mask: sys::process_mask(),
        ..Default::default()
    })
}

/// [`swap_affinity`] for the ideal processor.
fn swap_ideal(id: u32, now: u8, host: Option<u8>) -> u8 {
    let before = asked().entry(id).or_default().ideal.replace(now);
    before.or(host).unwrap_or(0)
}

pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    tracing::debug!(
        mask = format_args!("{mask:#x}"),
        "title SetThreadAffinityMask (ignored)"
    );
    let Some(id) = (mask != 0).then(|| sys::thread_id(thread)).flatten() else {
        return sys::set_affinity_mask(thread, mask);
    };
    let host = sys::group_affinity(thread);
    let now = GroupAffinity {
        mask,
        group: host.unwrap_or_default().group,
        reserved: [0; 3],
    };
    let before = swap_affinity(id, now, host).mask;
    give(thread, now);
    before
}

pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    wanted: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    // SAFETY: the title passes a `GROUP_AFFINITY` or nothing.
    let ours = unsafe { wanted.as_ref() }
        .copied()
        .filter(|w| w.mask != 0 && w.group == 0 && w.reserved == [0; 3]);
    let Some((now, id)) = ours.and_then(|w| Some((w, sys::thread_id(thread)?))) else {
        return sys::set_group_affinity(thread, wanted, previous);
    };
    tracing::debug!(
        mask = format_args!("{:#x}", now.mask),
        "title SetThreadGroupAffinity (ignored)"
    );
    let before = swap_affinity(id, now, sys::group_affinity(thread));
    give(thread, now);
    if !previous.is_null() {
        // SAFETY: the title's own output, checked.
        unsafe { previous.write(before) };
    }
    1
}

pub extern "system" fn GetThreadGroupAffinity(thread: *mut c_void, out: *mut GroupAffinity) -> i32 {
    let told = (!out.is_null())
        .then(|| sys::thread_id(thread))
        .flatten()
        .and_then(|id| asked().get(&id).and_then(|a| a.affinity));
    match told {
        Some(told) => {
            // SAFETY: the title's own output, checked.
            unsafe { out.write(told) };
            1
        }
        None => sys::get_group_affinity(thread, out),
    }
}

pub extern "system" fn SetThreadIdealProcessor(thread: *mut c_void, ideal: u32) -> u32 {
    let Some(id) = sys::thread_id(thread) else {
        return sys::set_ideal(thread, ideal);
    };
    if ideal >= MAXIMUM_PROCESSORS {
        // Only asks which it is (or is refused by the host).
        let told = asked().get(&id).and_then(|a| a.ideal);
        return told.map_or_else(|| sys::set_ideal(thread, ideal), u32::from);
    }
    tracing::debug!(ideal, "title SetThreadIdealProcessor (ignored)");
    let before = swap_ideal(id, ideal as u8, sys::ideal(thread));
    if flipping() && GIVEN.load(Ordering::Relaxed) == 0 {
        sys::set_ideal(thread, ideal);
    }
    u32::from(before)
}

pub extern "system" fn SetThreadIdealProcessorEx(
    thread: *mut c_void,
    ideal: *const ProcessorNumber,
    previous: *mut ProcessorNumber,
) -> i32 {
    // SAFETY: the title passes a `PROCESSOR_NUMBER` or nothing.
    let ours = unsafe { ideal.as_ref() }
        .copied()
        .filter(|w| w.group == 0 && u32::from(w.number) < MAXIMUM_PROCESSORS);
    let Some((now, id)) = ours.and_then(|w| Some((w, sys::thread_id(thread)?))) else {
        return sys::set_ideal_ex(thread, ideal, previous);
    };
    tracing::debug!(
        ideal = now.number,
        "title SetThreadIdealProcessorEx (ignored)"
    );
    let before = swap_ideal(id, now.number, sys::ideal(thread));
    if flipping() && GIVEN.load(Ordering::Relaxed) == 0 {
        sys::set_ideal(thread, u32::from(now.number));
    }
    if !previous.is_null() {
        // SAFETY: the title's own output, checked.
        unsafe {
            previous.write(ProcessorNumber {
                number: before,
                ..Default::default()
            })
        };
    }
    1
}

/// The host's own calls.
mod sys {
    use std::ffi::c_void;

    use super::{GroupAffinity, ProcessorNumber};

    mod raw {
        use std::ffi::c_void;

        use super::{GroupAffinity, ProcessorNumber};

        #[link(name = "kernel32")]
        unsafe extern "system" {
            pub(super) fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize;
            pub(super) fn SetThreadGroupAffinity(
                thread: *mut c_void,
                wanted: *const GroupAffinity,
                previous: *mut GroupAffinity,
            ) -> i32;
            pub(super) fn GetThreadGroupAffinity(
                thread: *mut c_void,
                out: *mut GroupAffinity,
            ) -> i32;
            pub(super) fn SetThreadIdealProcessor(thread: *mut c_void, ideal: u32) -> u32;
            pub(super) fn SetThreadIdealProcessorEx(
                thread: *mut c_void,
                ideal: *const ProcessorNumber,
                previous: *mut ProcessorNumber,
            ) -> i32;
            pub(super) fn GetThreadIdealProcessorEx(
                thread: *mut c_void,
                out: *mut ProcessorNumber,
            ) -> i32;
            pub(super) fn GetThreadId(thread: *mut c_void) -> u32;
            pub(super) fn OpenThread(access: u32, inherit: i32, id: u32) -> *mut c_void;
            pub(super) fn CloseHandle(handle: *mut c_void) -> i32;
            pub(super) fn GetCurrentProcess() -> *mut c_void;
            pub(super) fn GetProcessAffinityMask(
                process: *mut c_void,
                process_mask: *mut usize,
                system_mask: *mut usize,
            ) -> i32;
        }
    }

    // SAFETY (every function): forwarding the title's own arguments to the
    // host API of the same name, or asking it about a handle it checks.

    pub(super) fn set_affinity_mask(thread: *mut c_void, mask: usize) -> usize {
        // SAFETY: see above.
        unsafe { raw::SetThreadAffinityMask(thread, mask) }
    }

    pub(super) fn set_group_affinity(
        thread: *mut c_void,
        wanted: *const GroupAffinity,
        previous: *mut GroupAffinity,
    ) -> i32 {
        // SAFETY: see above.
        unsafe { raw::SetThreadGroupAffinity(thread, wanted, previous) }
    }

    pub(super) fn get_group_affinity(thread: *mut c_void, out: *mut GroupAffinity) -> i32 {
        // SAFETY: see above.
        unsafe { raw::GetThreadGroupAffinity(thread, out) }
    }

    /// The processors the host has the thread on, if it says.
    pub(super) fn group_affinity(thread: *mut c_void) -> Option<GroupAffinity> {
        let mut out = GroupAffinity::default();
        (get_group_affinity(thread, &mut out) != 0 && out.mask != 0).then_some(out)
    }

    pub(super) fn set_ideal(thread: *mut c_void, ideal: u32) -> u32 {
        // SAFETY: see above.
        unsafe { raw::SetThreadIdealProcessor(thread, ideal) }
    }

    pub(super) fn set_ideal_ex(
        thread: *mut c_void,
        ideal: *const ProcessorNumber,
        previous: *mut ProcessorNumber,
    ) -> i32 {
        // SAFETY: see above.
        unsafe { raw::SetThreadIdealProcessorEx(thread, ideal, previous) }
    }

    /// The host's ideal processor of the thread, if it says.
    pub(super) fn ideal(thread: *mut c_void) -> Option<u8> {
        let mut out = ProcessorNumber::default();
        // SAFETY: see above.
        (unsafe { raw::GetThreadIdealProcessorEx(thread, &mut out) } != 0).then_some(out.number)
    }

    /// The thread's id: none for a handle that is not a thread's (or may not
    /// be asked).
    pub(super) fn thread_id(thread: *mut c_void) -> Option<u32> {
        // SAFETY: see above.
        Some(unsafe { raw::GetThreadId(thread) }).filter(|&id| id != 0)
    }

    /// A handle to thread `id` that may place it, if it still runs.
    pub(super) fn open_thread(id: u32) -> Option<*mut c_void> {
        const THREAD_SET_INFORMATION: u32 = 0x0020;
        const THREAD_QUERY_INFORMATION: u32 = 0x0040;
        // SAFETY: a plain open by id; null when refused.
        let h =
            unsafe { raw::OpenThread(THREAD_SET_INFORMATION | THREAD_QUERY_INFORMATION, 0, id) };
        (!h.is_null()).then_some(h)
    }

    pub(super) fn close(handle: *mut c_void) {
        // SAFETY: a handle from `open_thread`, closed once.
        unsafe { raw::CloseHandle(handle) };
    }

    /// The processors this process may use (every one, if the host does not
    /// say).
    pub(super) fn process_mask() -> usize {
        let (mut process, mut system) = (0usize, 0usize);
        // SAFETY: our own process and two outputs.
        let ok = unsafe {
            raw::GetProcessAffinityMask(raw::GetCurrentProcess(), &mut process, &mut system)
        };
        if ok != 0 && process != 0 {
            process
        } else {
            usize::MAX
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// This thread's pseudo handle.
    fn me() -> *mut c_void {
        -2isize as *mut c_void
    }

    #[test]
    fn remap_spreads_the_grouping_over_cores() {
        let all = 0xfff;
        assert_eq!(remap(0xf, all), 0x55);
        assert_eq!(remap(0x3, all), 0x5);
        assert_eq!(remap(0xf0, all), 0x55);
        assert_eq!(remap(0xff, all), all);
        assert_eq!(mask_for(0xf, 0, all), 0xf);
        assert_eq!(mask_for(0xf, 2, all), all);
        assert_eq!(mask_for(0, 0, all), all);
    }

    #[test]
    fn the_calls_are_taken_unless_switched_off() {
        for on in [None, Some(""), Some("1"), Some("ignore"), Some(" Ignore ")] {
            assert!(ignore_from(on), "{on:?}");
        }
        for off in [Some("0"), Some(" 0 "), Some("passthrough")] {
            assert!(!ignore_from(off), "{off:?}");
        }
    }

    #[test]
    fn the_calls_are_served_for_every_dll_that_exports_them() {
        let module = module();
        for dll in [
            "kernel32.dll",
            "KernelBase.dll",
            "api-ms-win-core-processthreads-l1-1-3.dll",
            "api-ms-win-core-processtopology-l1-1-0.dll",
            "api-ms-win-core-processtopology-obsolete-l1-1-0.dll",
        ] {
            assert!(module.serves(dll), "{dll}");
        }
        assert_eq!(module.exports.len(), 5);
    }

    #[test]
    fn asks_are_told_back_and_leave_the_host_as_it_was() {
        std::thread::spawn(|| {
            // This id may have been another thread's.
            asked().remove(&sys::thread_id(me()).expect("this thread's id"));
            let host = sys::group_affinity(me()).expect("where this thread runs");
            let ideal = sys::ideal(me()).expect("this thread's ideal processor");

            // The first ask is told what the host had, the next what was asked.
            assert_eq!(SetThreadAffinityMask(me(), 0b1), host.mask);
            assert_eq!(SetThreadAffinityMask(me(), 0b10), 0b1);
            let mut told = GroupAffinity::default();
            assert_eq!(GetThreadGroupAffinity(me(), &mut told), 1);
            assert_eq!((told.mask, told.group), (0b10, host.group));
            let wanted = GroupAffinity {
                mask: 0x80,
                ..Default::default()
            };
            let mut before = GroupAffinity::default();
            assert_eq!(SetThreadGroupAffinity(me(), &wanted, &mut before), 1);
            assert_eq!(before.mask, 0b10);
            assert_eq!(sys::group_affinity(me()), Some(host), "never moved");

            assert_eq!(SetThreadIdealProcessor(me(), 3), u32::from(ideal));
            assert_eq!(SetThreadIdealProcessor(me(), MAXIMUM_PROCESSORS), 3);
            let wanted = ProcessorNumber {
                number: 5,
                ..Default::default()
            };
            let mut before = ProcessorNumber::default();
            assert_eq!(SetThreadIdealProcessorEx(me(), &wanted, &mut before), 1);
            assert_eq!(before.number, 3);
            assert_eq!(sys::ideal(me()), Some(ideal), "never moved");

            // What is not remembered gets the host's own answer: no processors
            // (some Windows versions accept an empty group mask), no pointer,
            // no thread.
            assert_eq!(SetThreadAffinityMask(me(), 0), 0);
            assert_eq!(SetThreadAffinityMask(std::ptr::null_mut(), 1), 0);
            for wanted in [&GroupAffinity::default() as *const _, std::ptr::null()] {
                assert_eq!(
                    SetThreadGroupAffinity(me(), wanted, std::ptr::null_mut()),
                    sys::set_group_affinity(me(), wanted, std::ptr::null_mut())
                );
            }
        })
        .join()
        .expect("the thread");
    }
}
