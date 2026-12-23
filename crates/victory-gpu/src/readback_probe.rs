//! Diagnostics: what touches the shader-visible descriptor heaps, and from
//! where (`VICTORY_READBACK_PROBE=2` or `3`).
//!
//! At each present [`HEAP_PER_PRESENT`] 4 KiB units of the heaps are given
//! `PAGE_GUARD` on top of their protection. The first access of any kind
//! raises a guard-page fault, the system takes the guard bit off by itself,
//! and the handler here notes what touched it and lets it run on:
//!
//! - a read or a write, by the instruction's access;
//! - ours or the title's, by the faulting instruction: ours if it is in our
//!   image (`sync_heaps`, the HLE), the title's if it is in no image the
//!   system loaded (the title's images are ours to load); inside a system
//!   library (`memcpy`), by the first frame above it.
//!
//! A unit not touched ends one of these ways:
//!
//! - a write through the kernel is announced there (`watch::writing`): its
//!   guard is taken off first and it counts as overwritten by the kernel;
//! - `EXPIRE` presents pass: untouched since;
//! - the runtime remaps it, or its guard is found gone with no fault seen
//!   (someone set its protection again): lost, not counted either way.
//!
//! What it gives up: a system call other than the announced ones that reads
//! or writes a guarded unit fails once. At most `MAX_UNITS` units are
//! guarded at once.
//!
//! (The switch's name is from the copy-back it first measured, level 1: the
//! bytes the D3D12 host copied back into title memory. That host is gone,
//! and level 1 with it.)

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, EXCEPTION_POINTERS, RtlLookupFunctionEntry, RtlVirtualUnwind, UNW_FLAG_NHANDLER,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualProtect, VirtualQuery,
};

const UNIT: usize = 4096;
/// Presents a unit stays guarded at most.
const EXPIRE: u64 = 8;
/// Presents an ended unit's racing fault is let through.
const RACE: u64 = 2;
/// Units guarded at once at most (64 MB).
const MAX_UNITS: usize = 16384;
/// Units of the heaps sampled at each present.
const HEAP_PER_PRESENT: u64 = 32;

/// Whether `VICTORY_READBACK_PROBE`'s value asks for the heaps.
fn asked(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("2" | "3"))
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = asked(std::env::var("VICTORY_READBACK_PROBE").ok().as_deref());
        if on {
            tracing::info!(
                "descriptor heap probe on (VICTORY_READBACK_PROBE): {HEAP_PER_PRESENT} units a present of the shader-visible heaps are guarded until something touches them"
            );
        }
        on
    })
}

/// How a sample ended.
#[derive(Clone, Copy)]
enum End {
    TitleRead,
    TitleWrite,
    OursRead,
    OursWrite,
    /// Written by an announced kernel write, untouched.
    Kernel,
    /// `EXPIRE` presents untouched.
    Expired,
    /// Remapped, or its guard gone with no fault seen.
    Lost,
}
const ENDS: usize = 7;
const END_NAMES: [&str; ENDS] = [
    "read by the title",
    "written first by the title",
    "read by us",
    "written first by us",
    "overwritten by the kernel untouched",
    "untouched for 8 presents",
    "lost",
];

#[derive(Default)]
struct Probe {
    /// The guarded units, and the present each was sampled at.
    pending: HashMap<usize, u64>,
    /// Units whose sample ended in the last `RACE` presents, and when: a
    /// fault racing the end (raised as another thread took the guard off)
    /// is let through. Not longer: the memory may be someone else's later.
    ended: HashMap<usize, u64>,
    /// Units by end, since the start.
    ends: [u64; ENDS],
    /// Units not sampled for a full table, since the start.
    full: u64,
    /// Our image's places that read (offsets in the image), since the start.
    our_sites: HashMap<usize, u64>,
    /// The title's instructions that wrote, since the start.
    title_writes: HashMap<usize, u64>,
    present: u64,
    last_line: Option<std::time::Instant>,
}

static PROBE: Mutex<Option<Probe>> = Mutex::new(None);
static FAULTS: AtomicU64 = AtomicU64::new(0);

fn probe() -> std::sync::MutexGuard<'static, Option<Probe>> {
    PROBE.lock().unwrap_or_else(|e| e.into_inner())
}

fn query(at: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    (n != 0).then_some(info)
}

fn protect(at: usize, to: u32) -> bool {
    let mut old = 0;
    // SAFETY: a heap's unit the probe holds; only its protection
    // changes, and only by the guard bit.
    unsafe { VirtualProtect(at as *const _, UNIT, to, &mut old) != 0 }
}

/// Gives `unit` the guard bit; false if it can't take it (not committed,
/// no access, guarded already, or refused: memory held in place).
fn guard(unit: usize) -> bool {
    match query(unit) {
        Some(i)
            if i.State == MEM_COMMIT
                && i.Protect & (PAGE_GUARD | PAGE_NOACCESS) == 0
                && i.Protect != 0 =>
        {
            protect(unit, i.Protect | PAGE_GUARD)
        }
        _ => false,
    }
}

/// Takes the guard bit off `unit`; whether it still had it.
fn unguard(unit: usize) -> bool {
    match query(unit) {
        Some(i) if i.State == MEM_COMMIT && i.Protect & PAGE_GUARD != 0 => {
            protect(unit, i.Protect & !PAGE_GUARD);
            true
        }
        _ => false,
    }
}

/// Ends the samples of the units of `[from, to)` that nothing touched:
/// `end` if their guard is still there, lost if not. Their guards come off.
fn end_untouched(p: &mut Probe, from: usize, to: usize, end: End) {
    let mut u = from & !(UNIT - 1);
    while u < to {
        if p.pending.remove(&u).is_some() {
            let end = if unguard(u) { end } else { End::Lost };
            p.ended.insert(u, p.present);
            p.ends[end as usize] += 1;
        }
        u += UNIT;
    }
}

/// A write through the kernel is announced at `[at, at + len)`: the units
/// sampled there lose their guard first (the write would fail on it).
pub(crate) fn kernel_writing(at: usize, len: usize) {
    if !on() {
        return;
    }
    let mut g = probe();
    if let Some(p) = g.as_mut()
        && !p.pending.is_empty()
    {
        end_untouched(p, at, at.saturating_add(len), End::Kernel);
    }
}

/// The runtime remapped `[at, at + len)`: samples there are lost (their
/// protection is the runtime's now).
pub(crate) fn remapped(at: usize, len: usize) {
    if !on() {
        return;
    }
    let mut g = probe();
    let Some(p) = g.as_mut() else {
        return;
    };
    let end = at.saturating_add(len);
    let gone: Vec<usize> = p
        .pending
        .keys()
        .copied()
        .filter(|&u| u < end && u + UNIT > at)
        .collect();
    for u in gone {
        p.pending.remove(&u);
        p.ended.insert(u, p.present);
        p.ends[End::Lost as usize] += 1;
    }
}

/// [`HEAP_PER_PRESENT`] units of the heaps, spread by a hash.
fn sample_heap() {
    let ranges = crate::descriptor::shader_heap_ranges();
    let units: u64 = ranges.iter().map(|r| (r.1 / UNIT) as u64).sum();
    if units == 0 {
        return;
    }
    install();
    let mut g = probe();
    let p = g.get_or_insert_with(Probe::default);
    for i in 0..HEAP_PER_PRESENT {
        let mut k = (p.present.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ i.wrapping_mul(0xbf58_476d_1ce4_e5b9))
        .wrapping_mul(0x94d0_49bb_1331_11eb)
            % units;
        for &(start, len) in &ranges {
            let n = (len / UNIT) as u64;
            if k < n {
                take(p, (start & !(UNIT - 1)) + k as usize * UNIT);
                break;
            }
            k -= n;
        }
    }
}

/// Guards unit `u` as a sample, unless it is one already or the table is
/// full.
fn take(p: &mut Probe, u: usize) {
    if p.pending.contains_key(&u) {
        return;
    }
    if p.pending.len() >= MAX_UNITS {
        p.full += 1;
    } else if guard(u) {
        p.pending.insert(u, p.present);
    }
}

/// The address range of the image loaded at `base`.
///
/// # Safety
/// `base` is a loaded image's base, mapped for the process's life.
unsafe fn image_range(base: usize) -> (usize, usize) {
    // SAFETY: the caller's; IMAGE_NT_HEADERS64: signature (4), file header
    // (20), then the optional header, whose SizeOfImage is at offset 56.
    unsafe {
        let nt = base + *((base + 0x3c) as *const u32) as usize;
        let size = *((nt + 4 + 20 + 56) as *const u32) as usize;
        (base, base + size)
    }
}

/// Our image's address range, and the system libraries' that copy for
/// callers (looked through to the frame above), taken once: the handler
/// asks the loader nothing.
fn images() -> &'static ((usize, usize), Vec<(usize, usize)>) {
    static IMAGES: std::sync::OnceLock<((usize, usize), Vec<(usize, usize)>)> =
        std::sync::OnceLock::new();
    IMAGES.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
        // SAFETY: module handles of loaded images are their bases.
        unsafe {
            let ours = GetModuleHandleW(std::ptr::null()) as usize;
            let ours = if ours == 0 { (0, 0) } else { image_range(ours) };
            let mut system = Vec::new();
            for name in [
                "ntdll.dll",
                "kernelbase.dll",
                "kernel32.dll",
                "vcruntime140.dll",
                "ucrtbase.dll",
                "msvcrt.dll",
            ] {
                let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
                let base = GetModuleHandleW(wide.as_ptr()) as usize;
                if base != 0 {
                    system.push(image_range(base));
                }
            }
            (ours, system)
        }
    })
}

/// Whose the faulting stack `frames` is: Some(offset in our image) if ours,
/// None if the title's.
fn whose(frames: &[usize]) -> Option<usize> {
    let ((lo, hi), system) = images();
    for &f in frames {
        if f == 0 {
            break;
        }
        if f >= *lo && f < *hi {
            return Some(f - lo);
        }
        if !system.iter().any(|&(a, e)| f >= a && f < e) {
            return None;
        }
    }
    None
}

/// Frames looked at: the instruction and five return addresses.
const DEPTH: usize = 6;

/// A `CONTEXT` at the alignment `RtlVirtualUnwind` stores with.
#[repr(C, align(16))]
struct Aligned16(CONTEXT);

/// The faulting instruction and up to `DEPTH - 1` return addresses above
/// it, by each image's unwind data (a frame without it is taken to have
/// its return address at `rsp`). Stops at the stack's bounds.
fn frames_of(context: &CONTEXT) -> [usize; DEPTH] {
    let mut out = [0usize; DEPTH];
    let (mut low, mut high) = (0usize, 0usize);
    // SAFETY: writes the current thread's stack bounds.
    unsafe {
        windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits(&mut low, &mut high)
    };
    let mut aligned = Aligned16(*context);
    let c = &mut aligned.0;
    out[0] = c.Rip as usize;
    for slot in out.iter_mut().skip(1) {
        let rsp = c.Rsp as usize;
        if rsp < low || rsp + 8 > high {
            break;
        }
        let mut image = 0u64;
        // SAFETY: looks up the function table entry covering `Rip`, if any.
        let entry = unsafe { RtlLookupFunctionEntry(c.Rip, &mut image, std::ptr::null_mut()) };
        if entry.is_null() {
            // SAFETY: `rsp` is inside this thread's stack.
            c.Rip = unsafe { (rsp as *const u64).read() };
            c.Rsp += 8;
        } else {
            let (mut data, mut frame) = (std::ptr::null_mut(), 0u64);
            // SAFETY: `entry` belongs to `image`; the context is our copy.
            unsafe {
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image,
                    c.Rip,
                    entry,
                    c,
                    &mut data,
                    &mut frame,
                    std::ptr::null_mut(),
                )
            };
        }
        if c.Rip == 0 {
            break;
        }
        *slot = c.Rip as usize;
    }
    out
}

/// The handler: a guard-page fault on a sampled unit is noted and let run
/// on (the system has taken the guard bit off).
unsafe extern "system" fn on_guard(info: *mut EXCEPTION_POINTERS) -> i32 {
    use windows_sys::Win32::Foundation::{NTSTATUS, STATUS_GUARD_PAGE_VIOLATION};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    };
    // SAFETY: the system passes the exception being dispatched.
    let r = unsafe { &*(*info).ExceptionRecord };
    if r.ExceptionCode != STATUS_GUARD_PAGE_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let unit = r.ExceptionInformation[1] & !(UNIT - 1);
    let write = r.ExceptionInformation[0] == 1;
    let mut g = probe();
    let Some(p) = g.as_mut() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    if p.pending.remove(&unit).is_none() {
        // Ended by another thread as this one faulted: its guard is gone.
        return if p.ended.contains_key(&unit) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        };
    }
    FAULTS.fetch_add(1, Relaxed);
    p.ended.insert(unit, p.present);
    // SAFETY: the caller's.
    let context = unsafe { &*(*info).ContextRecord };
    let end = match (whose(&frames_of(context)), write) {
        (None, false) => End::TitleRead,
        (None, true) => {
            *p.title_writes.entry(context.Rip as usize).or_default() += 1;
            End::TitleWrite
        }
        (Some(offset), false) => {
            *p.our_sites.entry(offset).or_default() += 1;
            End::OursRead
        }
        (Some(_), true) => End::OursWrite,
    };
    p.ends[end as usize] += 1;
    EXCEPTION_CONTINUE_EXECUTION
}

/// Registers the handler, ahead of every other (the copy routines' handlers
/// would take a guard-page fault inside them for a page that is not there).
fn install() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler touches only the probe's state and protections.
    images();
    ONCE.call_once(|| unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(
            1,
            Some(on_guard),
        );
    });
}

/// At each present: samples older than `EXPIRE` presents end untouched, new
/// ones are taken; every ~10 s a line.
pub(crate) fn frame() {
    if !on() {
        return;
    }
    let line = {
        let mut g = probe();
        let p = g.get_or_insert_with(Probe::default);
        p.present += 1;
        let present = p.present;
        let old: Vec<usize> = p
            .pending
            .iter()
            .filter(|&(_, &at)| present - at > EXPIRE)
            .map(|(&u, _)| u)
            .collect();
        for u in old {
            end_untouched(p, u, u + 1, End::Expired);
        }
        p.ended.retain(|_, e| present - *e <= RACE);
        let now = std::time::Instant::now();
        let since = *p.last_line.get_or_insert(now);
        (now.duration_since(since).as_secs() >= 10).then(|| {
            p.last_line = Some(now);
            report(p)
        })
    };
    sample_heap();
    if let Some(line) = line {
        tracing::info!("{line}");
    }
}

/// The most counted of `sites`, as text.
fn top(sites: &HashMap<usize, u64>, name: impl Fn(usize) -> String) -> String {
    let mut s: Vec<(usize, u64)> = sites.iter().map(|(&k, &n)| (k, n)).collect();
    s.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    let t: Vec<String> = s
        .iter()
        .take(8)
        .map(|&(k, n)| format!("{} {n}", name(k)))
        .collect();
    if t.is_empty() {
        "none".into()
    } else {
        t.join(", ")
    }
}

/// The line: all counts since the start (our places as offsets in the
/// image, for the debugger: `ln victory+0x...`).
fn report(p: &Probe) -> String {
    let ends: Vec<String> = (0..ENDS)
        .filter(|&e| p.ends[e] > 0)
        .map(|e| format!("{} {}", END_NAMES[e], p.ends[e]))
        .collect();
    format!(
        "descriptor heap probe (VICTORY_READBACK_PROBE, {HEAP_PER_PRESENT} units a present), units since the start: {}; {} not sampled for a full table; {} faults; our reads by place in our image: {}; the title's writes by instruction: {}",
        if ends.is_empty() {
            "none".into()
        } else {
            ends.join(", ")
        },
        p.full,
        FAULTS.load(Relaxed),
        top(&p.our_sites, |o| format!("+{o:#x}")),
        top(&p.title_writes, |a| format!("{a:#x}")),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    /// The tests that guard units share the probe's state: one at a time.
    fn probe_turn() -> std::sync::MutexGuard<'static, ()> {
        static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
        TURN.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn memory(units: usize, protect: u32) -> usize {
        // SAFETY: fresh private memory of ours, released by the test.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                units * UNIT,
                MEM_COMMIT | MEM_RESERVE,
                protect,
            )
        } as usize;
        assert_ne!(at, 0);
        at
    }

    /// Samples `units`, and the counts before.
    fn sample(units: &[usize]) -> [u64; ENDS] {
        install();
        let mut g = probe();
        let p = g.get_or_insert_with(Probe::default);
        for &u in units {
            take(p, u);
            assert_ne!(query(u).unwrap().Protect & PAGE_GUARD, 0, "{u:#x}");
        }
        p.ends
    }

    fn ends() -> [u64; ENDS] {
        probe().as_ref().unwrap().ends
    }

    /// Takes a test's units out of the probe before their memory goes (other
    /// tests may be given the same addresses and guard them themselves).
    fn forget(units: &[usize]) {
        let mut g = probe();
        let p = g.as_mut().unwrap();
        for u in units {
            p.pending.remove(u);
            p.ended.remove(u);
        }
    }

    /// Levels 2 and 3 sample the heaps; level 1's bytes were the D3D12
    /// host's.
    #[test]
    fn levels_two_and_three_turn_the_probe_on() {
        for (value, on) in [
            (None, false),
            (Some("0"), false),
            (Some("1"), false),
            (Some("2"), true),
            (Some(" 2 "), true),
            (Some("3"), true),
        ] {
            assert_eq!(asked(value), on, "{value:?}");
        }
    }

    /// A guarded unit ends as read or written by us on an access of ours,
    /// and as overwritten or lost when nothing touched it; its guard is gone
    /// either way.
    #[test]
    fn a_guarded_unit_ends_by_what_touched_it() {
        let _turn = probe_turn();
        let base = memory(4, PAGE_READWRITE);
        let units = [0, 1, 2, 3].map(|i| base + i * UNIT);
        let before = sample(&units);
        // A read and a write by our code.
        // SAFETY: our committed memory.
        unsafe {
            assert_eq!(std::ptr::read_volatile(units[0] as *const u8), 0);
            std::ptr::write_volatile((units[1] + 8) as *mut u8, 7);
        }
        {
            let mut g = probe();
            let p = g.as_mut().unwrap();
            end_untouched(p, units[2] + 100, units[2] + 101, End::Kernel);
            // Its guard is gone with no fault seen.
            assert!(unguard(units[3]));
            end_untouched(p, units[3], units[3] + UNIT, End::Expired);
        }
        let after = ends();
        for end in [End::OursRead, End::OursWrite, End::Kernel, End::Lost] {
            assert_eq!(after[end as usize] - before[end as usize], 1);
        }
        for u in units {
            assert_eq!(query(u).unwrap().Protect & PAGE_GUARD, 0, "{u:#x}");
        }
        forget(&units);
        // SAFETY: ours, released once.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// Code in no image (as the title's is) reading a guarded unit counts as
    /// the title's read.
    #[test]
    fn a_read_by_code_outside_our_image_is_the_titles() {
        let _turn = probe_turn();
        let (data, code) = (memory(1, PAGE_READWRITE), memory(1, PAGE_EXECUTE_READWRITE));
        // movzx eax, byte ptr [rcx]; ret
        let bytes = [0x0fu8, 0xb6, 0x01, 0xc3];
        // SAFETY: our executable page, written before it runs.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), code as *mut u8, bytes.len()) };
        let before = sample(&[data]);
        // SAFETY: the four bytes above, a function of one pointer argument.
        let read: extern "C" fn(*const u8) -> u32 = unsafe { std::mem::transmute(code) };
        assert_eq!(read(data as *const u8), 0);
        let after = ends();
        assert_eq!(
            after[End::TitleRead as usize] - before[End::TitleRead as usize],
            1
        );
        forget(&[data]);
        // SAFETY: ours, released once each.
        unsafe {
            VirtualFree(data as *mut _, 0, MEM_RELEASE);
            VirtualFree(code as *mut _, 0, MEM_RELEASE);
        }
    }
}
