//! Host-memory line of the Vulkan backend (WP-M21, vk-mem): once a minute,
//! from `vk_tex::title_entry`, what the process holds and what the vk memory
//! side holds of it. Run 1133 (`VICTORY_BACKEND=vk`, ~38k class B textures)
//! ran the PC out of RAM (537-778 MB free at frame 1153, one frame with
//! 565k page faults); the audit is `victory-notes/vk/mem-M21-host-ram.md`.
//!
//! Every figure is read lock-free or from a counter the owner keeps anyway
//! (`victory_vk::mem::hostmem`, the glue's and the heap's counters, one
//! `K32GetProcessMemoryInfo`, one `GlobalMemoryStatusEx`, one
//! `VK_EXT_memory_budget` query). `VICTORY_VK_HOSTMEM_SECS` (default 15)
//! sets the period.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use victory_vk::mem::hostmem::Snapshot;

const MB: u64 = 1 << 20;

/// The period of the line in seconds (`VICTORY_VK_HOSTMEM_SECS`): short, so a
/// crash hunt sees the last seconds before a loss (the line is a few atomic
/// loads and two OS calls).
const DEFAULT_SECS: u64 = 15;

/// Everything the line says, so the formatting runs on plain numbers.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Inputs {
    /// The process: working set now and at peak, private commit, page faults.
    pub working_set: u64,
    pub peak_working_set: u64,
    pub private: u64,
    pub faults: u64,
    /// The PC: free physical bytes and the memory load in percent.
    pub free_phys: u64,
    pub load_pct: u32,
    /// The staging ring's counters, and what one direction may hold.
    pub host: Snapshot,
    pub staging_cap: u64,
    /// Class A host imports held (count, bytes).
    pub imports: u64,
    pub import_bytes: u64,
    /// The vk heap's committed slabs and dedicated blocks, and the live bytes in them.
    pub heap_slab_bytes: u64,
    pub heap_dedicated_bytes: u64,
    pub heap_live_bytes: u64,
    /// `VK_EXT_memory_budget`: device-local and other heaps (0: no figure).
    pub device_usage: u64,
    pub device_budget: u64,
    pub host_usage: u64,
    pub host_budget: u64,
}

/// The largest of `items` (the first of equals); `("none", 0)` for no item.
pub(crate) fn largest(items: &[(&'static str, u64)]) -> (&'static str, u64) {
    items.iter().copied().fold(
        ("none", 0),
        |best, it| if it.1 > best.1 { it } else { best },
    )
}

/// Live mapped buffers that are not the staging slabs (the live figure
/// counts the slabs too: they are mapped `Buf`s).
fn other_mapped(i: &Inputs) -> u64 {
    i.host
        .host_buf_live
        .saturating_sub(i.host.slab_bytes[0] + i.host.slab_bytes[1])
}

/// The pieces of the vk memory side that hold host memory, in bytes, for the
/// "largest" field.
pub(crate) fn holders(i: &Inputs) -> [(&'static str, u64); 7] {
    [
        ("staging up slabs", i.host.slab_bytes[0]),
        ("staging down slabs", i.host.slab_bytes[1]),
        ("scratch kept", i.host.scratch_held),
        ("class A host imports", i.import_bytes),
        (
            "vk heap committed",
            i.heap_slab_bytes + i.heap_dedicated_bytes,
        ),
        ("other mapped host buffers", other_mapped(i)),
        ("largest overflow buffer", i.host.overflow_largest),
    ]
}

/// The log line.
pub(crate) fn format_line(i: &Inputs) -> String {
    let h = &i.host;
    let (name, bytes) = largest(&holders(i));
    let vk_sum: u64 = holders(i)
        .iter()
        .filter(|(n, _)| *n != "largest overflow buffer")
        .map(|(_, b)| *b)
        .sum();
    format!(
        "vk host memory (periodic):process working set {} MB (peak {} MB), private commit {} MB, page faults {} | PC free {} MB, load {}% | \
         staging up: slabs {} MB of {} MB, in use {} MB (high {} MB), refused {}; down: slabs {} MB of {} MB, in use {} MB (high {} MB), refused {} | \
         scratch kept {} MB (high {} MB) | mapped host buffers live {} MB, of which not staging {} MB (high {} MB, made {} MB in all) | \
         release overflow: {} buffers, {} MB in all, largest {} MB | class A imports {} ({} MB) | \
         vk heap committed {} MB (slabs {} MB, dedicated {} MB, live {} MB) | \
         card heaps: device {} of {} MB, other {} of {} MB | held by the vk side {} MB, largest: {} ({} MB)",
        i.working_set / MB,
        i.peak_working_set / MB,
        i.private / MB,
        i.faults,
        i.free_phys / MB,
        i.load_pct,
        h.slab_bytes[0] / MB,
        i.staging_cap / MB,
        h.in_use[0] / MB,
        h.in_use_peak[0] / MB,
        h.refused[0],
        h.slab_bytes[1] / MB,
        i.staging_cap / MB,
        h.in_use[1] / MB,
        h.in_use_peak[1] / MB,
        h.refused[1],
        h.scratch_held / MB,
        h.scratch_peak / MB,
        h.host_buf_live / MB,
        other_mapped(i) / MB,
        h.host_buf_peak / MB,
        h.host_buf_total / MB,
        h.overflow_made,
        h.overflow_bytes / MB,
        h.overflow_largest / MB,
        i.imports,
        i.import_bytes / MB,
        (i.heap_slab_bytes + i.heap_dedicated_bytes) / MB,
        i.heap_slab_bytes / MB,
        i.heap_dedicated_bytes / MB,
        i.heap_live_bytes / MB,
        i.device_usage / MB,
        i.device_budget / MB,
        i.host_usage / MB,
        i.host_budget / MB,
        vk_sum / MB,
        name,
        bytes / MB,
    )
}

/// Process and PC figures: `(working set, peak working set, private commit,
/// page faults, free physical, load percent)`.
fn os_figures() -> (u64, u64, u64, u64, u64, u32) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: plain data the calls fill in.
    let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    c.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    // SAFETY: our own process; `_EX` starts with the plain structure and `cb`
    // says how much the call may write.
    unsafe {
        K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            (&mut c as *mut PROCESS_MEMORY_COUNTERS_EX).cast::<PROCESS_MEMORY_COUNTERS>(),
            c.cb,
        )
    };
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    (
        c.WorkingSetSize as u64,
        c.PeakWorkingSetSize as u64,
        c.PrivateUsage as u64,
        u64::from(c.PageFaultCount),
        m.ullAvailPhys,
        m.dwMemoryLoad,
    )
}

/// The inputs, read now.
fn read() -> Inputs {
    let (working_set, peak_working_set, private, faults, free_phys, load_pct) = os_figures();
    let glue = crate::vk_arenas::counters();
    let heap = crate::vk_heap::counters_now();
    let backend = crate::backend::vk();
    let budget = backend
        .map(|b| victory_vk::mem::budget(&b.dev))
        .unwrap_or_default();
    Inputs {
        working_set,
        peak_working_set,
        private,
        faults,
        free_phys,
        load_pct,
        host: victory_vk::mem::hostmem::snapshot(),
        staging_cap: backend.map_or(0, |b| b.staging.capacity_per_direction()),
        imports: glue.host_imports,
        import_bytes: glue.host_import_bytes,
        heap_slab_bytes: heap.slab_bytes,
        heap_dedicated_bytes: heap.dedicated_bytes,
        heap_live_bytes: heap.live_bytes,
        device_usage: budget.device_usage,
        device_budget: budget.device_budget,
        host_usage: budget.host_usage,
        host_budget: budget.host_budget,
    }
}

/// Once a period (15 s, `VICTORY_VK_HOSTMEM_SECS`), from the title thread's
/// entry points: logs the line. Costs one clock read and one load otherwise.
pub(crate) fn tick() {
    static START: OnceLock<Instant> = OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(0);
    static EVERY: OnceLock<u64> = OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("VICTORY_VK_HOSTMEM_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&s| s > 0)
            .unwrap_or(DEFAULT_SECS)
    });
    let now = START.get_or_init(Instant::now).elapsed().as_secs();
    let last = LAST.load(Relaxed);
    if now < last + every || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    tracing::info!("{}", format_line(&read()));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Inputs {
        let mut i = Inputs {
            working_set: 20_000 * MB,
            peak_working_set: 22_000 * MB,
            private: 26_000 * MB,
            faults: 1_234_567,
            free_phys: 600 * MB,
            load_pct: 96,
            staging_cap: 512 * MB,
            imports: 3,
            import_bytes: 3371 * MB,
            heap_slab_bytes: 32 * MB,
            heap_dedicated_bytes: 64 * MB,
            heap_live_bytes: 66 * MB,
            device_usage: 15_800 * MB,
            device_budget: 15_000 * MB,
            host_usage: 900 * MB,
            host_budget: 16_000 * MB,
            ..Inputs::default()
        };
        i.host.slab_bytes = [512 * MB, 128 * MB];
        i.host.in_use = [300 * MB, 0];
        i.host.in_use_peak = [512 * MB, 64 * MB];
        i.host.refused = [7, 0];
        i.host.scratch_held = 96 * MB;
        i.host.scratch_peak = 128 * MB;
        // The live figure counts the slabs (512 + 128) and 40 MB besides.
        i.host.host_buf_live = 680 * MB;
        i.host.host_buf_peak = 900 * MB;
        i.host.host_buf_total = 4000 * MB;
        i.host.overflow_made = 5;
        i.host.overflow_bytes = 2100 * MB;
        i.host.overflow_largest = 1500 * MB;
        i
    }

    #[test]
    fn largest_picks_the_biggest_and_the_first_of_equals() {
        assert_eq!(largest(&[]), ("none", 0));
        assert_eq!(largest(&[("a", 0), ("b", 0)]), ("none", 0));
        assert_eq!(largest(&[("a", 3), ("b", 9), ("c", 9)]), ("b", 9));
    }

    #[test]
    fn the_largest_holder_is_named_in_the_line() {
        let i = sample();
        let (name, bytes) = largest(&holders(&i));
        assert_eq!(name, "class A host imports");
        assert_eq!(bytes, 3371 * MB);
        let line = format_line(&i);
        assert!(
            line.ends_with("largest: class A host imports (3371 MB)"),
            "{line}"
        );
    }

    #[test]
    fn the_line_carries_every_figure_in_megabytes() {
        let line = format_line(&sample());
        for want in [
            "process working set 20000 MB (peak 22000 MB)",
            "private commit 26000 MB",
            "page faults 1234567",
            "PC free 600 MB, load 96%",
            "staging up: slabs 512 MB of 512 MB, in use 300 MB (high 512 MB), refused 7",
            "down: slabs 128 MB of 512 MB, in use 0 MB (high 64 MB), refused 0",
            "scratch kept 96 MB (high 128 MB)",
            "mapped host buffers live 680 MB, of which not staging 40 MB (high 900 MB, made 4000 MB in all)",
            "release overflow: 5 buffers, 2100 MB in all, largest 1500 MB",
            "class A imports 3 (3371 MB)",
            "vk heap committed 96 MB (slabs 32 MB, dedicated 64 MB, live 66 MB)",
            "card heaps: device 15800 of 15000 MB, other 900 of 16000 MB",
        ] {
            assert!(line.contains(want), "missing {want:?} in {line}");
        }
    }

    #[test]
    fn the_sum_leaves_out_the_overflow_maximum() {
        // 512 + 128 + 96 + 3371 + 96 + 40 = 4243 (the largest overflow buffer
        // is a part of the mapped buffers, not another holder).
        assert!(format_line(&sample()).contains("held by the vk side 4243 MB"));
    }

    #[test]
    fn slabs_are_not_counted_twice_and_a_short_live_figure_stops_at_zero() {
        let mut i = Inputs::default();
        i.host.slab_bytes = [512 * MB, 512 * MB];
        i.host.host_buf_live = 1024 * MB;
        assert_eq!(other_mapped(&i), 0);
        // A live figure that fell behind the slabs (a missed add) never wraps.
        i.host.host_buf_live = 10 * MB;
        assert_eq!(other_mapped(&i), 0);
    }

    #[test]
    fn an_empty_start_prints_zeros_and_no_holder() {
        let line = format_line(&Inputs::default());
        assert!(line.contains("held by the vk side 0 MB, largest: none (0 MB)"));
    }
}
