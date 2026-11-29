//! Diagnostics: how much of what shaders wrote, once copied back into
//! title memory, any processor code reads before the next copy-back
//! overwrites it (`VICTORY_READBACK_PROBE=1`; the review's proposal #3,
//! phase A).
//!
//! The copy-back puts some 56 MB a frame into title memory (run 207). The
//! claim to test: most of it is buffers only shaders read (culling lists,
//! indirect arguments, light grids, skinning outputs), so copying a page
//! back only when the processor touches it would save most of the relay's
//! and the helper threads' time.
//!
//! How: after a copy-back writes title memory (`Shadow::write_back`,
//! `Shadow::put_back_own`), one 4 KiB unit in every
//! `VICTORY_READBACK_PROBE_EVERY` (16) it wrote is given `PAGE_GUARD` on top
//! of its protection, at its address and at every other view of the same
//! page (`watch::views_of_page`). The first access of any kind raises a
//! guard-page fault, the system takes the guard bit off by itself, and the
//! handler here notes what touched it and lets it run on:
//!
//! - a read or a write, by the instruction's access;
//! - ours or the title's, by the faulting instruction: ours if it is in our
//!   image (Fill, Copy, `sync_heaps`, the HLE), the title's if it is in no
//!   image the system loaded (the title's images are ours to load); inside a
//!   system library (`memcpy`), by the first frame above it.
//!
//! A unit not touched ends one of these ways:
//!
//! - our copy-back writes it again (the next flight's bytes): overwritten
//!   untouched, the case lazy copy-back saves;
//! - a write through the kernel is announced there (`watch::writing`,
//!   DirectStorage and our kernel copies): its guard is taken off first and
//!   it counts as overwritten by the kernel;
//! - `EXPIRE` presents pass: untouched since;
//! - the runtime remaps it, or its guard is found gone with no fault seen
//!   (someone set its protection again): lost, not counted either way.
//!
//! Each unit stands for the bytes the copy-back wrote into it; the totals
//! are scaled by the sampling rate, by the size of the buffer copy the
//! bytes came back into.
//!
//! What it gives up: a system call other than the announced ones that
//! reads or writes a guarded unit fails once (none is known to touch the
//! buffers shaders write). At most `MAX_UNITS` units are guarded at once.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualProtect, VirtualQuery,
};

const UNIT: usize = 4096;
/// Presents a unit stays guarded at most.
const EXPIRE: u64 = 8;
/// Presents an ended unit's racing fault is let through.
const RACE: u64 = 2;
/// Units guarded at once at most (32 MB).
const MAX_UNITS: usize = 16384;

/// The probe's level from `VICTORY_READBACK_PROBE`: 0 off, 1 copied-back
/// bytes sampled, 2 refreshed bytes and the shader-visible descriptor heaps
/// sampled too, 3 the heaps alone (run 695 died at level 2: an unhandled
/// write fault on a refresh-sampled range).
fn level_of(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        Some("3") => 3,
        _ => 0,
    }
}

fn level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = level_of(std::env::var("VICTORY_READBACK_PROBE").ok().as_deref());
        if level > 0 {
            tracing::info!(
                "copy-back read probe on (VICTORY_READBACK_PROBE={level}): {}",
                match level {
                    3 => format!("only the shader-visible descriptor heaps, {HEAP_PER_PRESENT} units a present, are guarded until something touches them"),
                    _ => format!(
                        "one 4 KiB unit in {} copied back{} is guarded until something touches it",
                        every(),
                        if level == 2 { " or refreshed (and the descriptor heaps)" } else { "" }
                    ),
                }
            );
        }
        level
    })
}

pub(crate) fn on() -> bool {
    level() > 0
}

fn every() -> u64 {
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("VICTORY_READBACK_PROBE_EVERY")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(16u64)
            .max(1)
    })
}

/// How a sample ended.
#[derive(Clone, Copy)]
enum End {
    TitleRead,
    TitleWrite,
    OursRead,
    OursWrite,
    /// Written again by our copy-back, untouched.
    CopyBack,
    /// Written by an announced kernel write, untouched.
    Kernel,
    /// `EXPIRE` presents untouched.
    Expired,
    /// Remapped, or its guard gone with no fault seen.
    Lost,
}
const ENDS: usize = 8;
const END_NAMES: [&str; ENDS] = [
    "read by the title",
    "written first by the title",
    "read by us",
    "written first by us",
    "overwritten by the copy-back untouched",
    "overwritten by the kernel untouched",
    "untouched for 8 presents",
    "lost",
];

/// Size classes of the buffer copy the bytes came back into.
const CLASSES: usize = 4;
const CLASS_NAMES: [&str; CLASSES] = ["< 256 KiB", "256 KiB-4 MiB", "4-64 MiB", ">= 64 MiB"];

fn class(copy_len: u64) -> usize {
    match copy_len {
        n if n < 256 << 10 => 0,
        n if n < 4 << 20 => 1,
        n if n < 64 << 20 => 2,
        _ => 3,
    }
}

struct Pending {
    /// The unit's address, and where the sample came from: 0 our
    /// copy-back, 1 a refresh of ours (CPU-written bytes we took), 2 the
    /// shader-visible descriptor heap (J2, at level 2).
    unit: usize,
    source: u8,
    present: u64,
    /// Bytes the copy-back wrote into the unit.
    bytes: u32,
    class: u8,
    /// The unit at the other views of its page.
    aliases: Vec<usize>,
}

#[derive(Default)]
struct Probe {
    pending: HashMap<usize, Pending>,
    /// Alias unit -> the unit it stands for.
    alias_of: HashMap<usize, usize>,
    /// Units whose sample ended in the last `RACE` presents, and when: a
    /// fault racing the end (raised as another thread took the guard off)
    /// is let through. Not longer: the memory may be someone else's later.
    ended: HashMap<usize, u64>,
    /// Since the last line / the start: bytes by end and class, units.
    window: Counts,
    total: Counts,
    /// Our image's frames that read (offsets in the image), since the start.
    our_sites: HashMap<usize, u64>,
    /// Descriptor heap samples (source 2), since the start: units by end;
    /// of the title's writes, the census pattern a register of the writing
    /// instruction pointed into (J2 (d): where the descriptor bytes come
    /// from; `usize::MAX`: none did), and the title's instructions.
    heap: [u64; ENDS],
    heap_from: HashMap<usize, u64>,
    heap_sites: HashMap<usize, u64>,
    /// Ended samples (unit, source, end, bytes) to count by the title's
    /// hint at the next present (`crate::hints` takes locks of its own,
    /// which the fault handler must not).
    /// (`None`: sampled.)
    by_hint: Vec<(usize, u8, Option<End>, u32)>,
    present: u64,
    last_line: Option<std::time::Instant>,
    presents_at_line: u64,
}

#[derive(Default, Clone, Copy)]
struct Counts {
    bytes: [[u64; CLASSES]; ENDS],
    units: [u64; ENDS],
    /// All bytes copied back (not only the sampled), and the sampled.
    copied: u64,
    sampled: u64,
    refused: u64,
    full: u64,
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
    // SAFETY: a title memory unit the probe holds; only its protection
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

fn add(p: &mut Probe, end: End, pend: &Pending) {
    p.by_hint
        .push((pend.unit, pend.source, Some(end), pend.bytes));
    if pend.source == 2 {
        // Not the copy-back's bytes: counted apart.
        p.heap[end as usize] += 1;
        return;
    }
    for c in [&mut p.window, &mut p.total] {
        c.bytes[end as usize][usize::from(pend.class)] += u64::from(pend.bytes);
        c.units[end as usize] += 1;
    }
}

/// Ends the samples of the units of `[from, to)` that nothing touched:
/// `end` if their guard is still there, lost if not. Their guards come off.
fn end_untouched(p: &mut Probe, from: usize, to: usize, end: End) {
    let mut u = from & !(UNIT - 1);
    while u < to {
        let key = p.alias_of.get(&u).copied().unwrap_or(u);
        if let Some(pend) = p.pending.remove(&key) {
            let mut had = unguard(key);
            p.ended.insert(key, p.present);
            for &a in &pend.aliases {
                p.alias_of.remove(&a);
                p.ended.insert(a, p.present);
                had &= unguard(a);
            }
            add(p, if had { end } else { End::Lost }, &pend);
        }
        u += UNIT;
    }
}

/// Before our copy-back writes title memory `[at, at + len)` again: the
/// units sampled there that nothing touched end as overwritten.
pub(crate) fn overwriting(at: usize, len: usize) {
    if !on() {
        return;
    }
    crate::watch::guards_held(|| {
        let mut g = probe();
        if let Some(p) = g.as_mut()
            && !p.pending.is_empty()
        {
            end_untouched(p, at, at + len, End::CopyBack);
        }
    });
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
        .iter()
        .filter(|&(&u, pend)| {
            (u < end && u + UNIT > at) || pend.aliases.iter().any(|&a| a < end && a + UNIT > at)
        })
        .map(|(&u, _)| u)
        .collect();
    for u in gone {
        if let Some(pend) = p.pending.remove(&u) {
            p.ended.insert(u, p.present);
            for a in &pend.aliases {
                p.alias_of.remove(a);
                p.ended.insert(*a, p.present);
            }
            add(p, End::Lost, &pend);
        }
    }
}

/// The write watch changed the protection of `[at, at + len)` (a block it
/// guards or opens), which takes the guard bit off sampled units there:
/// they get it back, so a later touch is still seen (run 226 lost 46% of
/// its samples so). Called with the guards' lock held (the probe's lock
/// is taken inside it, as everywhere).
pub(crate) fn reprotected(at: usize, len: usize) {
    if on() {
        guard_again(at, len);
    }
}

/// [`reprotected`]'s work, switch or not.
fn guard_again(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let mut g = probe();
    let Some(p) = g.as_mut() else {
        return;
    };
    if p.pending.is_empty() {
        return;
    }
    let mut u = at & !(UNIT - 1);
    while u < at + len {
        if (p.pending.contains_key(&u) || p.alias_of.contains_key(&u)) && guard(u) {
            REGUARDED.fetch_add(1, Relaxed);
        }
        u += UNIT;
    }
}

/// Sampled units given their guard back after the write watch changed
/// their protection ([`reprotected`]).
static REGUARDED: AtomicU64 = AtomicU64::new(0);

/// Whether to sample `unit` (one in `every()`, spread over addresses and
/// time).
fn picked(unit: usize, present: u64) -> bool {
    let h = ((unit / UNIT) as u64 ^ present.wrapping_mul(0x9e37_79b9))
        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (h >> 40) % every() == 0
}

/// Our copy-back wrote title memory `[at, at + len)`, into a buffer copy of
/// `copy_len` bytes: samples some of its units.
pub(crate) fn copied_back(at: usize, len: usize, copy_len: u64) {
    if level() == 3 {
        return;
    }
    sample(at, len, copy_len, 0);
}

/// A refresh of ours took title memory `[at, at + len)` (CPU-written
/// bytes) into a copy of `copy_len` bytes: samples some of its units, to
/// see whether the title reads such memory (`VICTORY_READBACK_PROBE=2`;
/// at 1 only copied-back bytes are sampled).
pub(crate) fn refreshed(at: usize, len: usize, copy_len: u64) {
    if refresh_too() {
        sample(at, len, copy_len, 1);
    }
}

/// Whether refreshes are sampled too (`VICTORY_READBACK_PROBE=2`).
fn refresh_too() -> bool {
    level() == 2
}

fn sample(at: usize, len: usize, copy_len: u64, source: u8) {
    if !on() || len == 0 {
        return;
    }
    install();
    crate::watch::guards_held(|| {
        let mut g = probe();
        let p = g.get_or_insert_with(Probe::default);
        if source == 0 {
            for c in [&mut p.window, &mut p.total] {
                c.copied += len as u64;
            }
        }
        let end = at + len;
        let mut u = at & !(UNIT - 1);
        while u < end {
            let bytes = (end.min(u + UNIT) - at.max(u)) as u32;
            if picked(u, p.present) {
                take(p, u, bytes, source, class(copy_len) as u8);
            }
            u += UNIT;
        }
    });
}

/// Units of the shader-visible descriptor heaps sampled at each present.
const HEAP_PER_PRESENT: u64 = 32;

/// At level 2, each present: [`HEAP_PER_PRESENT`] units of the heaps,
/// spread by a hash (J2 (b), (d)).
fn sample_heap() {
    let ranges = crate::descriptor::shader_heap_ranges();
    let units: u64 = ranges.iter().map(|r| (r.1 / UNIT) as u64).sum();
    if units == 0 {
        return;
    }
    install();
    crate::watch::guards_held(|| {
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
                    take(
                        p,
                        (start & !(UNIT - 1)) + k as usize * UNIT,
                        UNIT as u32,
                        2,
                        0,
                    );
                    break;
                }
                k -= n;
            }
        }
    });
}

/// Guards unit `u` as a sample of `bytes` from `source`, unless it is one
/// already or the table is full.
fn take(p: &mut Probe, u: usize, bytes: u32, source: u8, class: u8) {
    if !p.pending.contains_key(&u) && !p.alias_of.contains_key(&u) {
        if p.pending.len() >= MAX_UNITS {
            p.window.full += 1;
            p.total.full += 1;
        } else if guard(u) {
            // The same bytes at the page's other views.
            let mut aliases = Vec::new();
            if let Some(views) = crate::watch::views_of_page(u) {
                let page = u / crate::watch::PAGE * crate::watch::PAGE;
                for v in views {
                    let a = v + (u - page);
                    if a != u
                        && !p.pending.contains_key(&a)
                        && !p.alias_of.contains_key(&a)
                        && guard(a)
                    {
                        aliases.push(a);
                    }
                }
            }
            for &a in &aliases {
                p.alias_of.insert(a, u);
            }
            p.by_hint.push((u, source, None, bytes));
            p.pending.insert(
                u,
                Pending {
                    unit: u,
                    source,
                    present: p.present,
                    bytes,
                    class,
                    aliases,
                },
            );
            if source != 2 {
                for c in [&mut p.window, &mut p.total] {
                    c.sampled += u64::from(bytes);
                }
            }
        } else if source != 2 {
            p.window.refused += 1;
            p.total.refused += 1;
        }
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
    let at = r.ExceptionInformation[1];
    let unit = at & !(UNIT - 1);
    let write = r.ExceptionInformation[0] == 1;
    let mut g = probe();
    let Some(p) = g.as_mut() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    let key = p.alias_of.get(&unit).copied().unwrap_or(unit);
    let Some(pend) = p.pending.remove(&key) else {
        // Ended by another thread as this one faulted: its guard is gone.
        return if p.ended.contains_key(&unit) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        };
    };
    FAULTS.fetch_add(1, Relaxed);
    // The other places of the unit lose their guard (the one faulted has).
    let present = p.present;
    for &a in pend.aliases.iter().chain(std::iter::once(&key)) {
        p.alias_of.remove(&a);
        p.ended.insert(a, present);
        if a != unit {
            unguard(a);
        }
    }
    // SAFETY: the caller's.
    let frames = crate::write_sites::frames_of(unsafe { &*(*info).ContextRecord });
    let ours = whose(&frames);
    let end = match (ours.is_some(), write) {
        (false, false) => End::TitleRead,
        (false, true) => End::TitleWrite,
        (true, false) => End::OursRead,
        (true, true) => End::OursWrite,
    };
    if let (Some(offset), false) = (ours, write) {
        *p.our_sites.entry(offset).or_default() += 1;
    }
    if pend.source == 2 && ours.is_none() && write {
        // SAFETY: the caller's.
        let c = unsafe { &*(*info).ContextRecord };
        let near = |v: u64| (v as usize).abs_diff(at) < 1 << 20;
        let from = [
            c.Rsi, c.Rdx, c.R8, c.Rcx, c.R9, c.Rax, c.Rbx, c.R10, c.R11, c.Rdi,
        ]
        .into_iter()
        .find(|&v| v > 0xffff && !near(v) && crate::hints::pattern_of(v as usize) != 0)
        .map_or(usize::MAX, |v| crate::hints::pattern_of(v as usize));
        *p.heap_from.entry(from).or_default() += 1;
        *p.heap_sites.entry(c.Rip as usize).or_default() += 1;
    }
    add(p, end, &pend);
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

/// At each present: samples older than `EXPIRE` presents end untouched;
/// every ~10 s a line.
pub(crate) fn frame() {
    if !on() {
        return;
    }
    let mut ended = Vec::new();
    let mut heap = false;
    let line = crate::watch::guards_held(|| {
        let mut g = probe();
        // Made here too: at level 3 nothing else makes it (no copy-back is
        // sampled), and the heaps are sampled only after a present counted.
        let p = g.get_or_insert_with(Probe::default);
        p.present += 1;
        let old: Vec<usize> = p
            .pending
            .iter()
            .filter(|(_, pend)| p.present - pend.present > EXPIRE)
            .map(|(&u, _)| u)
            .collect();
        for u in old {
            end_untouched(p, u, u + 1, End::Expired);
        }
        let present = p.present;
        p.ended.retain(|_, e| present - *e <= RACE);
        ended = std::mem::take(&mut p.by_hint);
        heap = level() >= 2;
        let now = std::time::Instant::now();
        let since = *p.last_line.get_or_insert(now);
        if now.duration_since(since).as_secs() < 10 {
            return None;
        }
        let frames = (p.present - p.presents_at_line).max(1);
        p.last_line = Some(now);
        p.presents_at_line = p.present;
        let w = std::mem::take(&mut p.window);
        Some((
            report(&w, frames, "per frame"),
            report(&p.total, p.present.max(1), "since the start, per frame"),
            sites(p),
        ))
    });
    if heap {
        sample_heap();
    }
    // By the title's hint (`crate::hints`' census), outside the probe's and
    // the guards' locks.
    for (unit, source, end, bytes) in ended {
        let kind = match end {
            None => 0,
            Some(End::TitleRead) => 1,
            Some(End::TitleWrite) => 2,
            Some(End::OursRead) => 3,
            Some(_) => 4,
        };
        crate::hints::probed(unit, source, kind, u64::from(bytes));
    }
    if let Some((window, total, sites)) = line {
        tracing::info!("{window}");
        tracing::info!("{total}");
        tracing::info!("{sites}");
    }
}

/// Bytes, scaled by the sampling, in MB a frame.
fn mb(bytes: u64, frames: u64) -> f64 {
    (bytes * every()) as f64 / f64::from(1u32 << 20) / frames as f64
}

fn report(c: &Counts, frames: u64, what: &str) -> String {
    let by_end: Vec<String> = (0..ENDS)
        .filter(|&e| c.units[e] > 0)
        .map(|e| {
            let all: u64 = c.bytes[e].iter().sum();
            let classes: Vec<String> = (0..CLASSES)
                .filter(|&k| c.bytes[e][k] > 0)
                .map(|k| format!("{} {:.2}", CLASS_NAMES[k], mb(c.bytes[e][k], frames)))
                .collect();
            format!(
                "{} {:.2} MB ({} units; {})",
                END_NAMES[e],
                mb(all, frames),
                c.units[e],
                classes.join(", ")
            )
        })
        .collect();
    let read: u64 = [End::TitleRead, End::OursRead]
        .iter()
        .map(|&e| c.bytes[e as usize].iter().sum::<u64>())
        .sum();
    let ended: u64 = (0..ENDS)
        .filter(|&e| e != End::Lost as usize)
        .map(|e| c.bytes[e].iter().sum::<u64>())
        .sum();
    format!(
        "copy-back read probe (VICTORY_READBACK_PROBE), {what} (guards given back after the watch's: {}): {:.1} MB copied back, {:.2} MB of it sampled (1 unit in {}); of the samples ended, {:.1}% read ({:.1}% by the title); {}; {} units refused the guard, {} not sampled for a full table; {} faults since the start",
        REGUARDED.load(Relaxed),
        c.copied as f64 / f64::from(1u32 << 20) / frames as f64,
        c.sampled as f64 / f64::from(1u32 << 20) / frames as f64,
        every(),
        if ended > 0 {
            100.0 * read as f64 / ended as f64
        } else {
            0.0
        },
        if ended > 0 {
            100.0 * c.bytes[End::TitleRead as usize].iter().sum::<u64>() as f64 / ended as f64
        } else {
            0.0
        },
        if by_end.is_empty() {
            "nothing ended".to_string()
        } else {
            by_end.join("; ")
        },
        c.refused,
        c.full,
        FAULTS.load(Relaxed),
    )
}

/// Our image's places that read sampled units most, as offsets in the image
/// (for the debugger: `ln victory+0x...`).
fn sites(p: &Probe) -> String {
    let mut s: Vec<(&usize, &u64)> = p.our_sites.iter().collect();
    s.sort_by(|a, b| b.1.cmp(a.1));
    let top: Vec<String> = s
        .iter()
        .take(8)
        .map(|(o, n)| format!("+{:#x} {n}", o))
        .collect();
    let top_of = |m: &HashMap<usize, u64>, f: &dyn Fn(usize) -> String| -> String {
        let mut s: Vec<(&usize, &u64)> = m.iter().collect();
        s.sort_by(|a, b| b.1.cmp(a.1));
        let t: Vec<String> = s
            .iter()
            .take(8)
            .map(|(k, n)| format!("{} {n}", f(**k)))
            .collect();
        if t.is_empty() {
            "none".into()
        } else {
            t.join(", ")
        }
    };
    let heap: Vec<String> = (0..ENDS)
        .filter(|&e| p.heap[e] > 0)
        .map(|e| format!("{} {}", END_NAMES[e], p.heap[e]))
        .collect();
    format!(
        "copy-back read probe: our reads of sampled units by place in our image, since the start: {}; shader-visible descriptor heap samples ({HEAP_PER_PRESENT} units a present), units since the start: {}; of the title's writes there, the census pattern a register of the writing instruction pointed into: {}; by the title's instruction: {}",
        if top.is_empty() {
            "none".into()
        } else {
            top.join(", ")
        },
        if heap.is_empty() {
            "none".into()
        } else {
            heap.join(", ")
        },
        top_of(&p.heap_from, &|k| if k == usize::MAX {
            "none".into()
        } else {
            format!("[{k}]")
        }),
        top_of(&p.heap_sites, &|k| format!("{k:#x}")),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests that guard units share the probe's state: one at a time.
    fn probe_turn() -> std::sync::MutexGuard<'static, ()> {
        static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
        TURN.lock().unwrap_or_else(|e| e.into_inner())
    }
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    /// Level 2 turns the probe on as level 1 does, and adds refreshes
    /// (run 240 ran with the probe off: only "1" turned it on).
    #[test]
    fn level_two_turns_the_probe_on() {
        assert_eq!(level_of(None), 0);
        assert_eq!(level_of(Some("0")), 0);
        assert_eq!(level_of(Some("1")), 1);
        assert_eq!(level_of(Some("2")), 2);
        assert_eq!(level_of(Some(" 2 ")), 2);
        assert_eq!(level_of(Some("3")), 3);
    }

    /// The write watch changing a sampled unit's protection takes its
    /// guard bit; `reprotected` gives it back (run 226's "lost" samples).
    #[test]
    fn a_unit_the_watch_reprotects_is_guarded_again() {
        let _turn = probe_turn();
        use windows_sys::Win32::System::Memory::PAGE_READONLY;
        // SAFETY: fresh private memory of ours.
        let data = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                UNIT,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            ) as usize
        };
        assert_ne!(data, 0);
        install();
        {
            let mut g = probe();
            let p = g.get_or_insert_with(Probe::default);
            assert!(guard(data));
            p.pending.insert(
                data,
                Pending {
                    unit: data,
                    source: 0,
                    present: p.present,
                    bytes: 64,
                    class: 0,
                    aliases: Vec::new(),
                },
            );
        }
        // As the watch does: read-only, the guard bit gone with it.
        assert!(protect(data, PAGE_READONLY));
        assert_eq!(query(data).unwrap().Protect & PAGE_GUARD, 0);
        guard_again(data, UNIT);
        let now = query(data).unwrap().Protect;
        assert_ne!(now & PAGE_GUARD, 0, "guarded again");
        assert_eq!(
            now & !PAGE_GUARD,
            PAGE_READONLY,
            "with the watch's protection"
        );
        // A read ends the sample as ours (this test's).
        let before = probe().as_ref().unwrap().total;
        // SAFETY: our committed unit.
        let _ = unsafe { (data as *const u8).read_volatile() };
        let after = probe().as_ref().unwrap().total;
        assert_eq!(
            after.units[End::OursRead as usize] - before.units[End::OursRead as usize],
            1
        );
        forget(&[data]);
        // SAFETY: ours, released once.
        unsafe { VirtualFree(data as *mut _, 0, MEM_RELEASE) };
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

    /// A unit guarded by hand ends as read by us on a read, as overwritten
    /// when our copy-back comes first, and its guard is gone either way.
    #[test]
    fn a_guarded_unit_ends_by_what_touched_it() {
        let _turn = probe_turn();
        // SAFETY: fresh private memory of ours.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * UNIT,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(base, 0);
        install();
        let pend = |present| Pending {
            unit: 0,
            source: 0,
            present,
            bytes: 4096,
            class: 0,
            aliases: Vec::new(),
        };
        {
            let mut g = probe();
            let p = g.get_or_insert_with(Probe::default);
            for u in [base, base + UNIT, base + 2 * UNIT] {
                assert!(guard(u));
                p.pending.insert(u, pend(p.present));
            }
        }
        let before = probe().as_ref().unwrap().total;
        // A read by our code.
        // SAFETY: our committed memory.
        let v = unsafe { std::ptr::read_volatile(base as *const u8) };
        assert_eq!(v, 0);
        // A write by our code.
        // SAFETY: as above.
        unsafe { std::ptr::write_volatile((base + UNIT + 8) as *mut u8, 7) };
        // The copy-back writes the third again, untouched.
        crate::watch::guards_held(|| {
            let mut g = probe();
            end_untouched(
                g.as_mut().unwrap(),
                base + 2 * UNIT,
                base + 3 * UNIT,
                End::CopyBack,
            );
        });
        let after = probe().as_ref().unwrap().total;
        assert_eq!(
            after.units[End::OursRead as usize] - before.units[End::OursRead as usize],
            1
        );
        assert_eq!(
            after.units[End::OursWrite as usize] - before.units[End::OursWrite as usize],
            1
        );
        assert_eq!(
            after.units[End::CopyBack as usize] - before.units[End::CopyBack as usize],
            1
        );
        for u in [base, base + UNIT, base + 2 * UNIT] {
            assert_eq!(query(u).unwrap().Protect & PAGE_GUARD, 0, "{u:#x}");
        }
        forget(&[base, base + UNIT, base + 2 * UNIT]);
        // SAFETY: ours, released once.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// Code in no image (as the title's is) reading a guarded unit counts as
    /// the title's read.
    #[test]
    fn a_read_by_code_outside_our_image_is_the_titles() {
        let _turn = probe_turn();
        use windows_sys::Win32::System::Memory::PAGE_EXECUTE_READWRITE;
        // SAFETY: fresh private memory of ours.
        let (data, code) = unsafe {
            (
                VirtualAlloc(
                    std::ptr::null(),
                    UNIT,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                ) as usize,
                VirtualAlloc(
                    std::ptr::null(),
                    UNIT,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_EXECUTE_READWRITE,
                ) as usize,
            )
        };
        assert!(data != 0 && code != 0);
        // movzx eax, byte ptr [rcx]; ret
        let bytes = [0x0fu8, 0xb6, 0x01, 0xc3];
        // SAFETY: our executable page, written before it runs.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), code as *mut u8, bytes.len()) };
        install();
        {
            let mut g = probe();
            let p = g.get_or_insert_with(Probe::default);
            assert!(guard(data));
            p.pending.insert(
                data,
                Pending {
                    unit: data,
                    source: 0,
                    present: p.present,
                    bytes: 100,
                    class: 2,
                    aliases: Vec::new(),
                },
            );
        }
        let before = probe().as_ref().unwrap().total;
        // SAFETY: the four bytes above, a function of one pointer argument.
        let read: extern "C" fn(*const u8) -> u32 = unsafe { std::mem::transmute(code) };
        assert_eq!(read(data as *const u8), 0);
        let after = probe().as_ref().unwrap().total;
        assert_eq!(
            after.units[End::TitleRead as usize] - before.units[End::TitleRead as usize],
            1
        );
        assert_eq!(
            after.bytes[End::TitleRead as usize][2] - before.bytes[End::TitleRead as usize][2],
            100
        );
        forget(&[data]);
        // SAFETY: ours, released once each.
        unsafe {
            VirtualFree(data as *mut _, 0, MEM_RELEASE);
            VirtualFree(code as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn classes_split_where_named() {
        assert_eq!(class(0), 0);
        assert_eq!(class((256 << 10) - 1), 0);
        assert_eq!(class(256 << 10), 1);
        assert_eq!(class(4 << 20), 2);
        assert_eq!(class(64 << 20), 3);
    }
}
