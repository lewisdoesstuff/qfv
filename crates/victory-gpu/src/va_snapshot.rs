//! `VICTORY_MEM_SNAPSHOT=<from>-<to>[/<step>]` (off by default; diagnostics,
//! Wave 5): the process's address space, walked with `VirtualQuery` every
//! `step` seconds (default 5) between `from` and `to` seconds after the
//! bench's world (`BENCH_WORLD`), each walk compared with the one before.
//!
//! **Why.** 4K `dock-walk` (runs 2420-2424): 15-30 s into lap 2's seg1 the
//! process commits +1.2 GB and its working set grows +2 GB for ~15 s, page
//! faults reach 22-46 k/s and the card idles twice as long. The per-second
//! counters say how much, not whose. A walk names it: every allocation
//! (grouped by `AllocationBase`) with its committed bytes, its resident bytes
//! (sampled, one page in [`WS_SAMPLE`] through `QueryWorkingSetEx`), its type
//! (private, mapped, image) and protection, and a tag: `title-image`, a
//! mapped file's name, `section` (a pagefile-backed mapping: the title's
//! memory under xmem, the card's host heaps) or `private`. A private
//! reservation a whole number of 32 MiB long next to 1 GiB ones is most
//! likely our Rust heap (mimalloc's segments and arenas).
//!
//! Each walk logs one `vk va snap` line (totals by type, the process's
//! counters) and `vk va grow` lines for the allocations whose commit or
//! resident bytes changed most since the walk before. The walk runs on its
//! own thread, at below-normal priority, but is not free: ~135 k
//! allocations took 0.6-6 s a walk in run 2421 (diagnostic runs only).
//!
//! Run 2421 named the lap-2 spike with it: one 1,248 MB private allocation,
//! the driver's pipeline cache blob of the periodic save
//! (`victory_vk::shader::pipeline`, W5).

use std::collections::HashMap;
use std::ffi::c_void;
use std::time::{Duration, Instant};

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_FREE, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION,
    VirtualQuery,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetMappedFileNameW, K32GetProcessMemoryInfo, K32QueryWorkingSetEx,
    PROCESS_MEMORY_COUNTERS_EX, PSAPI_WORKING_SET_EX_INFORMATION,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// One page in this many is asked whether it is resident.
const WS_SAMPLE: usize = 32;
const PAGE: usize = 4096;
/// Allocations logged per walk, by commit change and by resident change.
const TOP: usize = 12;

/// `(from, to, step)` seconds after the world, or `None` (off).
fn window() -> Option<(f64, f64, f64)> {
    let v = std::env::var("VICTORY_MEM_SNAPSHOT").ok()?;
    parse_window(&v)
}

fn parse_window(v: &str) -> Option<(f64, f64, f64)> {
    let (range, step) = match v.trim().split_once('/') {
        Some((r, s)) => (r, s.trim().parse::<f64>().ok()?),
        None => (v.trim(), 5.0),
    };
    let (a, b) = range.split_once('-')?;
    let (a, b) = (a.trim().parse::<f64>().ok()?, b.trim().parse::<f64>().ok()?);
    (a >= 0.0 && b > a && step >= 0.5).then_some((a, b, step))
}

/// Starts the walker once (the bench calls it at its world mark).
pub(crate) fn start(world: Instant) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    let Some((from, to, step)) = window() else {
        return;
    };
    STARTED.call_once(|| {
        tracing::info!(from, to, step, "vk va snap: on (VICTORY_MEM_SNAPSHOT)");
        let _ = std::thread::Builder::new()
            .name("vk-va-snap".into())
            .spawn(move || run(world, from, to, step));
    });
}

fn run(world: Instant, from: f64, to: f64, step: f64) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
    };
    // SAFETY: this thread.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    let mut prev: Option<(f64, Snapshot)> = None;
    let mut at = from;
    while at <= to {
        let due = world + Duration::from_secs_f64(at);
        if let Some(wait) = due.checked_duration_since(Instant::now()) {
            std::thread::sleep(wait);
        }
        let t0 = Instant::now();
        let snap = Snapshot::take();
        let took_ms = t0.elapsed().as_secs_f64() * 1e3;
        let now_s = (Instant::now() - world).as_secs_f64();
        report(now_s, took_ms, &snap, prev.as_ref());
        prev = Some((now_s, snap));
        at += step;
    }
    tracing::info!("vk va snap: done");
}

/// One allocation (all regions with one `AllocationBase`).
#[derive(Clone, Copy, Default)]
struct Alloc {
    reserve: usize,
    commit: usize,
    /// Resident bytes, estimated from the sampled pages.
    ws: usize,
    ty: u32,
    /// The protection of the allocation's biggest committed region.
    prot: u32,
    prot_size: usize,
}

struct Snapshot {
    allocs: HashMap<usize, Alloc>,
    private_usage: usize,
    working_set: usize,
    faults: u32,
}

impl Snapshot {
    fn take() -> Snapshot {
        let mut allocs: HashMap<usize, Alloc> = HashMap::with_capacity(1 << 14);
        // Sampled pages to ask, with the allocation each belongs to.
        let mut ask: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = Vec::with_capacity(1 << 18);
        let mut owner: Vec<usize> = Vec::with_capacity(1 << 18);
        let mut at: usize = 0x1_0000;
        loop {
            // SAFETY: a query of our own process into a local.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let got = unsafe {
                VirtualQuery(
                    at as *const c_void,
                    &mut info,
                    size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            };
            if got == 0 || info.RegionSize == 0 {
                break;
            }
            let base = info.BaseAddress as usize;
            let size = info.RegionSize;
            if info.State != MEM_FREE {
                let a = allocs.entry(info.AllocationBase as usize).or_default();
                a.reserve += size;
                a.ty = info.Type;
                if info.State == MEM_COMMIT {
                    a.commit += size;
                    if size > a.prot_size {
                        a.prot = info.Protect;
                        a.prot_size = size;
                    }
                    let mut p = base;
                    while p < base + size {
                        // SAFETY: plain data; the call fills `Attributes`.
                        let mut e: PSAPI_WORKING_SET_EX_INFORMATION = unsafe { std::mem::zeroed() };
                        e.VirtualAddress = p as *mut c_void;
                        ask.push(e);
                        owner.push(info.AllocationBase as usize);
                        p += PAGE * WS_SAMPLE;
                    }
                }
            }
            let Some(next) = base.checked_add(size) else {
                break;
            };
            at = next;
        }
        if !ask.is_empty() {
            // SAFETY: our own process; the buffer's length in bytes is the one passed.
            let ok = unsafe {
                K32QueryWorkingSetEx(
                    GetCurrentProcess(),
                    ask.as_mut_ptr().cast(),
                    (ask.len() * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
                )
            };
            if ok != 0 {
                for (e, base) in ask.iter().zip(&owner) {
                    // SAFETY: a union of plain integers.
                    if unsafe { e.VirtualAttributes.Flags } & 1 != 0
                        && let Some(a) = allocs.get_mut(base)
                    {
                        a.ws += PAGE * WS_SAMPLE;
                    }
                }
            }
        }
        let mut c = PROCESS_MEMORY_COUNTERS_EX {
            cb: size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
            ..Default::default()
        };
        // SAFETY: our own process and a sized structure.
        unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) };
        Snapshot {
            allocs,
            private_usage: c.PrivateUsage,
            working_set: c.WorkingSetSize,
            faults: c.PageFaultCount,
        }
    }
}

fn tag(base: usize, a: &Alloc) -> String {
    let (img, img_size) = crate::bench::title_image_range();
    if img != 0 && base >= img && base < img + img_size {
        return "title-image".into();
    }
    match a.ty {
        MEM_IMAGE | MEM_MAPPED => {
            let mut name = [0u16; 260];
            // SAFETY: our own process; the buffer's length is the one passed.
            let n = unsafe {
                K32GetMappedFileNameW(
                    GetCurrentProcess(),
                    base as *const c_void,
                    name.as_mut_ptr(),
                    name.len() as u32,
                )
            } as usize;
            if n == 0 {
                return if a.ty == MEM_IMAGE {
                    "image"
                } else {
                    "section"
                }
                .into();
            }
            let s = String::from_utf16_lossy(&name[..n]);
            s.rsplit('\\').next().unwrap_or(&s).to_string()
        }
        _ => "private".into(),
    }
}

fn ty_name(ty: u32) -> &'static str {
    match ty {
        MEM_PRIVATE => "private",
        MEM_MAPPED => "mapped",
        MEM_IMAGE => "image",
        _ => "?",
    }
}

const MB: f64 = 1048576.0;

fn report(now_s: f64, took_ms: f64, s: &Snapshot, prev: Option<&(f64, Snapshot)>) {
    // Totals by type: [private, mapped, image] x (commit, ws, allocations).
    let mut by = [(0usize, 0usize, 0usize); 3];
    for a in s.allocs.values() {
        let k = match a.ty {
            MEM_PRIVATE => 0,
            MEM_MAPPED => 1,
            _ => 2,
        };
        by[k].0 += a.commit;
        by[k].1 += a.ws;
        by[k].2 += 1;
    }
    let dt = prev.map_or(0.0, |(t, _)| now_s - t);
    let dfaults = prev.map_or(0, |(_, p)| s.faults.wrapping_sub(p.faults));
    let line = format!(
        "vk va snap: t=+{now_s:.1} s dt={dt:.1} took_ms={took_ms:.0} private_usage_mb={:.0} ws_mb={:.0} faults_per_s={:.0} commit_mb=[private={:.0} mapped={:.0} image={:.0}] ws_mb=[private={:.0} mapped={:.0} image={:.0}] allocs=[private={} mapped={} image={}]",
        s.private_usage as f64 / MB,
        s.working_set as f64 / MB,
        if dt > 0.0 {
            f64::from(dfaults) / dt
        } else {
            0.0
        },
        by[0].0 as f64 / MB,
        by[1].0 as f64 / MB,
        by[2].0 as f64 / MB,
        by[0].1 as f64 / MB,
        by[1].1 as f64 / MB,
        by[2].1 as f64 / MB,
        by[0].2,
        by[1].2,
        by[2].2,
    );
    eprintln!("{line}");
    tracing::info!("{line}");
    let Some((_, p)) = prev else { return };
    // (base, d_commit, d_ws, now, was)
    let mut d: Vec<(usize, i64, i64, Alloc, Alloc)> = Vec::new();
    for (&base, a) in &s.allocs {
        let was = p.allocs.get(&base).copied().unwrap_or_default();
        let dc = a.commit as i64 - was.commit as i64;
        let dw = a.ws as i64 - was.ws as i64;
        if dc != 0 || dw != 0 {
            d.push((base, dc, dw, *a, was));
        }
    }
    for (&base, was) in &p.allocs {
        if !s.allocs.contains_key(&base) && (was.commit != 0 || was.ws != 0) {
            d.push((
                base,
                -(was.commit as i64),
                -(was.ws as i64),
                Alloc::default(),
                *was,
            ));
        }
    }
    let mut said = std::collections::HashSet::new();
    let mut say = |what: &str, e: &(usize, i64, i64, Alloc, Alloc)| {
        if !said.insert(e.0) {
            return;
        }
        let (base, dc, dw, a, was) = *e;
        let a = if a.reserve == 0 { was } else { a };
        let line = format!(
            "vk va grow ({what}): base={base:#x} reserve_mb={:.1} commit_mb={:+.1} (now {:.1}) ws_mb={:+.1} (now {:.1}) type={} prot={:#x} tag={}",
            a.reserve as f64 / MB,
            dc as f64 / MB,
            (was.commit as i64 + dc) as f64 / MB,
            dw as f64 / MB,
            (was.ws as i64 + dw) as f64 / MB,
            ty_name(a.ty),
            a.prot,
            tag(base, &a),
        );
        eprintln!("{line}");
        tracing::info!("{line}");
    };
    d.sort_by_key(|e| std::cmp::Reverse(e.1.abs()));
    for e in d.iter().take(TOP).filter(|e| e.1.unsigned_abs() >= 1 << 20) {
        say("commit", e);
    }
    d.sort_by_key(|e| std::cmp::Reverse(e.2.abs()));
    for e in d.iter().take(TOP).filter(|e| e.2.unsigned_abs() >= 4 << 20) {
        say("ws", e);
    }
    // Many small allocations can add up where no single one stands out:
    // the commit change by tag.
    let mut by_tag: HashMap<String, (i64, i64, usize)> = HashMap::new();
    for e in &d {
        let a = if e.3.reserve == 0 { e.4 } else { e.3 };
        let t = tag(e.0, &a);
        let t = if t.ends_with(".dll") || t.ends_with(".DLL") || t.ends_with(".exe") {
            "files".to_string()
        } else {
            t
        };
        let x = by_tag.entry(t).or_default();
        x.0 += e.1;
        x.1 += e.2;
        x.2 += 1;
    }
    let mut tags: Vec<_> = by_tag.into_iter().collect();
    tags.sort_by_key(|(_, v)| std::cmp::Reverse(v.0.abs().max(v.1.abs())));
    let mut line = String::from("vk va grow by tag:");
    for (t, (dc, dw, n)) in tags.iter().take(10) {
        line.push_str(&format!(
            " {t}=[commit_mb={:+.1} ws_mb={:+.1} n={n}]",
            *dc as f64 / MB,
            *dw as f64 / MB
        ));
    }
    eprintln!("{line}");
    tracing::info!("{line}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_parses() {
        assert_eq!(parse_window("200-290"), Some((200.0, 290.0, 5.0)));
        assert_eq!(parse_window(" 215-260/2.5 "), Some((215.0, 260.0, 2.5)));
        assert_eq!(parse_window("260-215"), None);
        assert_eq!(parse_window("1"), None);
        assert_eq!(parse_window("10-20/0.1"), None);
    }

    #[test]
    fn a_walk_sees_a_new_commit() {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const LEN: usize = 64 << 20;
        let before = Snapshot::take();
        // SAFETY: private test allocation, freed before return.
        let ptr = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                LEN,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!ptr.is_null());
        let base = ptr as usize;
        // SAFETY: `LEN` committed writable bytes at `ptr`.
        unsafe { std::ptr::write_bytes(ptr as *mut u8, 1, LEN) };
        let after = Snapshot::take();
        // (The walk's own buffers may have lain there, freed since.)
        assert!(before.allocs.get(&base).is_none_or(|a| a.commit < LEN));
        assert!(
            after.allocs.get(&base).is_some_and(|a| a.commit >= LEN),
            "walk missed new 64 MiB commit at {base:#x}"
        );
        // SAFETY: frees the allocation from `VirtualAlloc` above.
        unsafe { VirtualFree(ptr, 0, MEM_RELEASE) };
    }
}
