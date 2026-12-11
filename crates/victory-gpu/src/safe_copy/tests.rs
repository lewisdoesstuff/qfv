use super::*;
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_WRITE, GetWriteWatch, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE,
    MEM_RESERVE, MapViewOfFile, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
    UnmapViewOfFile, VirtualAlloc, VirtualFree, VirtualProtect,
};

const K4: usize = 4096;
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// `pages` pages reserved, the first `committed` of them committed and
/// filled with a pattern. Released on drop.
struct Region {
    at: usize,
}

impl Region {
    fn new(pages: usize, committed: usize, flags: u32) -> Region {
        // SAFETY: a fresh reservation of our own.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                pages * K4,
                MEM_RESERVE | flags,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(at, 0);
        if committed > 0 {
            // SAFETY: inside the reservation.
            let p =
                unsafe { VirtualAlloc(at as *const _, committed * K4, MEM_COMMIT, PAGE_READWRITE) };
            assert!(!p.is_null());
            for i in 0..committed * K4 {
                // SAFETY: committed pages of ours.
                unsafe { ((at + i) as *mut u8).write(pattern(i)) };
            }
        }
        Region { at }
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        // SAFETY: our reservation.
        unsafe { VirtualFree(self.at as *mut _, 0, MEM_RELEASE) };
    }
}

fn pattern(i: usize) -> u8 {
    (i * 7 + i / 251) as u8
}

fn protect(at: usize, len: usize, how: u32) {
    let mut old = 0;
    // SAFETY: pages of ours.
    assert_ne!(
        unsafe { VirtualProtect(at as *const _, len, how, &mut old) },
        0
    );
}

/// Every length from 0 to 300 and around page sizes, at odd offsets, equals
/// a plain copy, and nothing outside the destination changes.
#[test]
fn copies_like_memcpy() {
    assert!(on());
    let src: Vec<u8> = (0..70_000).map(pattern).collect();
    let lens = (0..=300).chain([4095, 4096, 4097, 65_535, 65_536, 65_537, 69_000]);
    for len in lens {
        for (from, to) in [(0, 0), (1, 7), (13, 31), (31, 1)] {
            if from + len > src.len() {
                continue;
            }
            let mut dst = vec![0xeeu8; len + 64];
            // SAFETY: both in our vectors, not overlapping.
            let ok = unsafe { copy(dst.as_mut_ptr().add(to), src.as_ptr().add(from), len) };
            assert!(ok, "len {len}");
            assert_eq!(&dst[to..to + len], &src[from..from + len], "len {len}");
            assert!(dst[..to].iter().all(|&b| b == 0xee));
            assert!(dst[to + len..].iter().all(|&b| b == 0xee));
        }
    }
}

/// A source that runs from committed memory into a reserved page fails; it
/// does not crash, and what it wrote is a prefix of the source (the step
/// that faulted stores nothing). Likewise for a destination that runs off
/// its committed pages.
#[test]
fn a_range_running_past_the_committed_edge_fails() {
    assert!(on());
    let r = Region::new(3, 2, 0);
    let edge = r.at + 2 * K4;
    for (before, after) in [(1, 1), (100, 200), (K4, 1), (1, K4)] {
        let want = |i: usize| pattern(2 * K4 - before + i);
        // Each byte starts as what the source's byte is not.
        let mut dst: Vec<u8> = (0..before + after).map(|i| !want(i)).collect();
        // SAFETY: the source's missing page faults into our handler.
        let ok = unsafe {
            copy(
                dst.as_mut_ptr(),
                (edge - before) as *const u8,
                before + after,
            )
        };
        assert!(!ok);
        let copied = (0..dst.len())
            .position(|i| dst[i] != want(i))
            .unwrap_or(dst.len());
        assert!(
            copied <= before && before - copied < 64,
            "{copied} of {before}"
        );
        assert!((copied..dst.len()).all(|i| dst[i] == !want(i)));
    }
    // Exactly up to the edge is fine.
    let mut dst = vec![0u8; 64];
    // SAFETY: committed pages.
    assert!(unsafe { copy(dst.as_mut_ptr(), (edge - 64) as *const u8, 64) });
    // A destination over the edge.
    let src = vec![1u8; 256];
    // SAFETY: the destination's missing page faults into our handler.
    assert!(!unsafe { copy((edge - 128) as *mut u8, src.as_ptr(), 256) });
    // SAFETY: committed.
    assert_eq!(unsafe { ((edge - 1) as *const u8).read() }, 1);
}

/// No-access and guard pages fail; a read-only page reads, and refuses a
/// write (which is not one of our guards).
#[test]
fn protected_pages_fail() {
    assert!(on());
    let r = Region::new(4, 4, 0);
    protect(r.at + K4, K4, PAGE_NOACCESS);
    protect(r.at + 2 * K4, K4, PAGE_READWRITE | PAGE_GUARD);
    protect(r.at + 3 * K4, K4, PAGE_READONLY);
    let mut dst = vec![0u8; K4];
    // SAFETY: faults come back as failures.
    unsafe {
        assert!(!copy(dst.as_mut_ptr(), (r.at + K4 + 8) as *const u8, 16));
        assert!(!copy(
            dst.as_mut_ptr(),
            (r.at + 2 * K4 + 8) as *const u8,
            16
        ));
        assert!(copy(dst.as_mut_ptr(), (r.at + 3 * K4) as *const u8, K4));
        assert!(!copy((r.at + 3 * K4 + 4) as *mut u8, dst.as_ptr(), 4));
    }
    assert_eq!(dst[5], pattern(3 * K4 + 5));
}

/// The title unmaps a page while we copy across it, over and over: every
/// copy either succeeds or reports the fault; none crashes. A successful
/// copy holds the pattern or (after a decommit and commit) zeros, page by
/// page.
#[test]
fn a_page_decommitted_during_copies_is_reported() {
    assert!(on());
    let r = Region::new(16, 16, 0);
    let at = r.at;
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flipper = {
        let stop = stop.clone();
        std::thread::spawn(move || {
            let page = at + 7 * K4;
            let mut n = 0u32;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                // SAFETY: a page of our reservation.
                unsafe {
                    VirtualFree(page as *mut _, K4, MEM_DECOMMIT);
                    std::thread::yield_now();
                    VirtualAlloc(page as *const _, K4, MEM_COMMIT, PAGE_READWRITE);
                }
                n += 1;
            }
            n
        })
    };
    let (mut ok, mut failed) = (0, 0);
    let mut dst = vec![0u8; 16 * K4];
    let started = std::time::Instant::now();
    while started.elapsed() < std::time::Duration::from_millis(500) {
        // SAFETY: a missing page faults into our handler.
        if unsafe { copy(dst.as_mut_ptr(), at as *const u8, 16 * K4) } {
            ok += 1;
            let page = &dst[7 * K4..8 * K4];
            assert!(page.iter().all(|&b| b == 0) || page[1] == pattern(7 * K4 + 1));
            assert_eq!(dst[6 * K4 + 3], pattern(6 * K4 + 3));
        } else {
            failed += 1;
        }
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let flips = flipper.join().unwrap();
    assert!(
        ok + failed > 0 && flips > 0,
        "{ok} ok, {failed} failed, {flips} flips"
    );
}

/// The written bits of write-watched memory: set by our copy into it, and
/// by the kernel's copy into it (`ReadProcessMemory`, the path before), so
/// the journal sees the same pages either way.
#[test]
fn the_kernel_copy_sets_write_watch_bits_too() {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let r = Region::new(4, 4, MEM_WRITE_WATCH);
    let written = |reset: bool| -> Vec<usize> {
        let mut found = [0usize; 4];
        let (mut count, mut granularity) = (found.len(), 0u32);
        // SAFETY: our write-watched reservation, an answer buffer of 4.
        let failed = unsafe {
            GetWriteWatch(
                reset as u32,
                r.at as *const _,
                4 * K4,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        };
        assert_eq!(failed, 0);
        found[..count].iter().map(|&p| (p - r.at) / K4).collect()
    };
    written(true);
    assert!(written(false).is_empty());
    let src = [9u8; 64];
    let mut done = 0;
    // SAFETY: our own memory, both ways.
    unsafe {
        assert!(copy((r.at + K4 + 8) as *mut u8, src.as_ptr(), 64));
        assert_ne!(
            ReadProcessMemory(
                GetCurrentProcess(),
                src.as_ptr().cast(),
                (r.at + 3 * K4 + 8) as *mut _,
                64,
                &mut done,
            ),
            0
        );
    }
    assert_eq!(written(true), [1, 3]);
}

/// A pagefile section's view: view memory, which `crate::watch` guards.
struct View {
    at: usize,
}

impl View {
    fn new(len: usize) -> View {
        // SAFETY: a fresh pagefile section; the view keeps it alive.
        let at = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                len as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len);
            windows_sys::Win32::Foundation::CloseHandle(section);
            view.Value as usize
        };
        assert_ne!(at, 0);
        View { at }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        crate::watch::title_memory_remapped(self.at, 2 * crate::watch::PAGE);
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.at as *mut _,
                },
            )
        };
    }
}

/// A copy into a block we guard (view memory, after a host copy took it)
/// opens it through the guard handler and notes it written, as a title
/// write does; while a title thread writes the same block, both writes
/// land and the block is found written at the next look.
#[test]
fn a_copy_into_a_guarded_block_opens_it_like_a_title_write() {
    assert!(on());
    let block = crate::watch::PAGE;
    let v = View::new(2 * block);
    let (start, end) = (v.at, v.at + 2 * block);
    // The first look guards both blocks.
    crate::watch::writes(start, end, true).expect("a view");
    let (asked, written) = crate::watch::writes(start, end, true).expect("a view");
    assert!(
        written.iter().all(|w| w.1 < asked),
        "clean after the first look"
    );
    let src = vec![0x77u8; 300];
    let title = std::thread::spawn(move || {
        for i in 0..1000 {
            // SAFETY: the title's view (faults open the guard).
            unsafe { ((start + block + 4096 + (i % 64)) as *mut u8).write_volatile(0x11) };
        }
    });
    for i in 0..200 {
        // SAFETY: inside the view; a guard fault is taken by the handlers.
        assert!(unsafe { copy((start + block - 150 + i % 7) as *mut u8, src.as_ptr(), 300) });
    }
    title.join().unwrap();
    // SAFETY: inside the view.
    unsafe {
        assert_eq!(((start + block - 1) as *const u8).read(), 0x77);
        assert_eq!(((start + block + 100) as *const u8).read(), 0x77);
        assert_eq!(((start + block + 4096) as *const u8).read(), 0x11);
    }
    let (now, written) = crate::watch::writes(start, end, true).expect("a view");
    let pages: Vec<usize> = written.iter().filter(|w| w.1 == now).map(|w| w.0).collect();
    assert_eq!(
        pages,
        [start / block, start / block + 1],
        "both blocks written"
    );
}

/// Through `copy_mapped` (the title copies' path): a source with a missing
/// page in the middle reads as zeros there and as the title's bytes around
/// it, as with the kernel's copy.
#[test]
fn title_copies_read_around_a_missing_page() {
    assert!(on());
    let r = Region::new(3, 3, 0);
    // SAFETY: the middle page of our reservation.
    unsafe { VirtualFree((r.at + K4) as *mut _, K4, MEM_DECOMMIT) };
    let mut dst = vec![0xeeu8; 3 * K4];
    crate::title_mem::copy_mapped(dst.as_mut_ptr(), r.at as *const u8, 3 * K4, false);
    assert_eq!(dst[5], pattern(5));
    assert!(dst[K4..2 * K4].iter().all(|&b| b == 0));
    assert_eq!(dst[2 * K4 + 5], pattern(2 * K4 + 5));
}

/// Per-call cost against the kernel's copy, at the title copies' mean size
/// and at 4 and 64 KiB (`cargo test --release -p victory-gpu -- --ignored
/// --nocapture safe_copy_bench`).
#[test]
#[ignore]
fn safe_copy_bench() {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    assert!(on());
    for len in [480usize, 4096, 65_536] {
        let src: Vec<u8> = (0..len).map(pattern).collect();
        let mut dst = vec![0u8; len];
        let n = (20_000_000 / len).clamp(2_000, 200_000);
        let started = std::time::Instant::now();
        for _ in 0..n {
            // SAFETY: our vectors.
            assert!(unsafe { copy(dst.as_mut_ptr(), src.as_ptr(), len) });
        }
        let user = started.elapsed().as_secs_f64() * 1e6 / n as f64;
        let started = std::time::Instant::now();
        for _ in 0..n {
            let mut done = 0;
            // SAFETY: our vectors.
            unsafe {
                ReadProcessMemory(
                    GetCurrentProcess(),
                    src.as_ptr().cast(),
                    dst.as_mut_ptr().cast(),
                    len,
                    &mut done,
                )
            };
        }
        let kernel = started.elapsed().as_secs_f64() * 1e6 / n as f64;
        println!("{len} bytes: user mode {user:.3} µs/call, ReadProcessMemory {kernel:.3} µs/call");
    }
}

/// Where `rep movsb` (the fork's `VICTORY_COPY_PLAIN`) stops beating this
/// routine and the kernel's copy: per size, from a source in cache (the
/// same bytes each time) and from a cold one (consecutive pieces of 256 MiB)
/// (`cargo test --release -p victory-gpu -- --ignored --nocapture
/// rep_movsb_crossover_bench`).
///
/// On this machine (2026-11-25), cold µs per call, rep movsb / this
/// routine / the kernel: 480 B 0.04/0.03/0.65; 4 KiB 0.20/0.24/1.7; 64 KiB
/// 3.8/3.8/7.5; 256 KiB 15/20/26; 1 MiB 74/62/99; 4 MiB 339/239/432. So
/// `rep movsb` is level with this routine up to 256 KiB, slower above it,
/// and faster than the kernel everywhere (the 35 µs at 64 KiB in the
/// module's notes does not come back).
#[test]
#[ignore]
fn rep_movsb_crossover_bench() {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    assert!(on());
    fn rep_movsb(to: *mut u8, from: *const u8, len: usize) {
        // SAFETY: the caller's vectors, `len` bytes each.
        unsafe {
            core::arch::asm!(
                "rep movsb",
                inout("rcx") len => _,
                inout("rsi") from => _,
                inout("rdi") to => _,
                options(nostack, preserves_flags)
            );
        }
    }
    fn kernel(to: *mut u8, from: *const u8, len: usize) {
        let mut done = 0;
        // SAFETY: the caller's vectors.
        unsafe { ReadProcessMemory(GetCurrentProcess(), from.cast(), to.cast(), len, &mut done) };
    }
    fn user(to: *mut u8, from: *const u8, len: usize) {
        // SAFETY: the caller's vectors.
        assert!(unsafe { copy(to, from, len) });
    }
    const COLD: usize = 256 << 20;
    let big: Vec<u8> = (0..COLD).map(|i| i as u8).collect();
    let ways: [(&str, fn(*mut u8, *const u8, usize)); 3] = [
        ("rep movsb", rep_movsb),
        ("safe_copy", user),
        ("kernel", kernel),
    ];
    for len in [
        480usize,
        4 << 10,
        16 << 10,
        64 << 10,
        256 << 10,
        1 << 20,
        4 << 20,
    ] {
        let mut dst = vec![0u8; len];
        let n = ((64 << 20) / len).clamp(64, 100_000);
        let mut line = format!("{len:>8} bytes:");
        for (name, way) in ways {
            // Warm.
            way(dst.as_mut_ptr(), big.as_ptr(), len);
            let started = std::time::Instant::now();
            for _ in 0..n {
                way(dst.as_mut_ptr(), big.as_ptr(), len);
            }
            let hot = started.elapsed().as_secs_f64() * 1e6 / n as f64;
            let started = std::time::Instant::now();
            let mut at = 0;
            for _ in 0..n {
                if at + len > COLD {
                    at = 0;
                }
                way(dst.as_mut_ptr(), big[at..].as_ptr(), len);
                at += len;
            }
            let cold = started.elapsed().as_secs_f64() * 1e6 / n as f64;
            line += &format!("  {name} {hot:.3}/{cold:.3} µs");
        }
        println!("{line}  (hot/cold)");
    }
}

/// Above the user-mode size (`most`) the kernel copies, and a hole reads as
/// zeros there too; below it, a read into a hole fails at once (the
/// caller's fallback reads around it), without the kernel asked again.
#[test]
fn long_reads_and_reads_into_holes_take_the_kernel_s_way() {
    assert!(on());
    let pages = 3 * most() / K4;
    let r = Region::new(pages, pages, 0);
    let hole = r.at + most();
    // SAFETY: a page of our reservation.
    unsafe { VirtualFree(hole as *mut _, K4, MEM_DECOMMIT) };
    let mut dst = vec![0xeeu8; pages * K4];
    crate::title_mem::copy_mapped(dst.as_mut_ptr(), r.at as *const u8, pages * K4, false);
    assert_eq!(dst[17], pattern(17));
    assert!(dst[most()..most() + K4].iter().all(|&b| b == 0));
    assert_eq!(dst[most() + K4 + 5], pattern(most() + K4 + 5));
    assert_eq!(dst[pages * K4 - 1], pattern(pages * K4 - 1));
    let mut small = vec![0u8; 2 * K4];
    assert!(!crate::title_mem::read_into(
        (hole - K4) as *const u8,
        &mut small
    ));
    assert!(crate::title_mem::read_into(
        (hole - 2 * K4) as *const u8,
        &mut small
    ));
}

/// [`merge`]: chunks equal to the destination are left as they are and
/// flagged 0; chunks that differ anywhere are copied whole and flagged 1; a
/// source running into a reserved page fails, with the chunks before it
/// done as flagged.
#[test]
fn merge_stores_only_the_chunks_that_differ() {
    assert!(on());
    const C: usize = MERGE_CHUNK;
    let src: Vec<u8> = (0..16 * C).map(pattern).collect();
    for at in [0usize, 3] {
        let mut dst = vec![0u8; 16 * C + at];
        dst[at..].copy_from_slice(&src);
        // Change one byte in chunks 1, 5 (its last) and 15 of the source's copy.
        let mut changed = src.clone();
        changed[C + 7] ^= 0xff;
        changed[6 * C - 1] ^= 0x01;
        changed[15 * C] ^= 0x80;
        // A chunk of dst that marks "left alone": equal to the source already.
        let mut flags = vec![9u8; 16];
        // SAFETY: both in our vectors.
        let ok = unsafe {
            merge(
                dst.as_mut_ptr().add(at),
                changed.as_ptr(),
                16 * C,
                &mut flags,
            )
        };
        assert!(ok);
        assert_eq!(&dst[at..], &changed[..]);
        let want: Vec<u8> = (0..16).map(|i| u8::from([1, 5, 15].contains(&i))).collect();
        assert_eq!(flags, want, "offset {at}");
    }
    // A source over the committed edge: fails, chunks before it flagged.
    let r = Region::new(3, 2, 0);
    let edge = r.at + 2 * K4;
    let mut dst = vec![0u8; 8 * C];
    let mut flags = vec![9u8; 8];
    // SAFETY: the source's missing page faults into our handler.
    let ok = unsafe {
        merge(
            dst.as_mut_ptr(),
            (edge - 4 * C) as *const u8,
            8 * C,
            &mut flags,
        )
    };
    assert!(!ok);
    assert_eq!(
        &flags[..4],
        &[1, 1, 1, 1],
        "the chunks before the edge differed from zeros"
    );
    for i in 0..4 * C {
        assert_eq!(dst[i], pattern(2 * K4 - 4 * C + i));
    }
}
