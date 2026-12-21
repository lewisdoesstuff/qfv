//! Wave D (`VICTORY_DRIVER_CACHE_TRIM`, off; `1` / `on`: trim; `report`:
//! look only): the NVIDIA driver's mapped shader-cache files leave our
//! working set.
//!
//! Off by default since run 2422 (vk, 12-19): the scan found no driver-cache
//! views at all (`driver_cache_mb=0` of 12-20 GB mapped, nearly all
//! anonymous sections), so there is nothing to trim under Vulkan on this
//! driver, and a scan costs 0.3-0.9 s of a background thread.
//!
//! From recompdev/tequila 1faec8bace6c1acd36f92706372b0341df77208c
//! (`crates/larp-gpu/src/drivercache.rs`, GPL-3.0-or-later; there adapted
//! from NEAT v0.2.0): NVIDIA's driver maps its shader-cache files
//! (`%LOCALAPPDATA%\NVIDIA\DXCache\*.nvph` for D3D12) into the process, and
//! the pages it touched while warming stay in the working set. Their fix
//! is one `VirtualUnlock` per mapped view after warming: on pages that are
//! not locked it takes them out of the working set (it "fails" with
//! `ERROR_NOT_LOCKED`, by design) without unmapping anything; they are
//! file-backed, so a later touch faults them back from the standby list
//! or the file.
//!
//! **Here.** We run Vulkan, whose NVIDIA cache is `NVIDIA\GLCache` (and
//! `NVIDIA\DXCache` once a D3D12 device was made, the old
//! `NV_Cache` too); whether it maps them is what the scan says: once a
//! minute after the first, then every 5 minutes, a background thread walks
//! the address space (`VirtualQuery`), names every mapped view
//! (`K32GetMappedFileNameW`) and logs the mapped bytes by file
//! (`driver cache: ...`), and with the switch on trims the views of files in
//! those folders. Nothing else is touched: title views, our own caches and
//! sections are only counted.

#[cfg(windows)]
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What the switch asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Report,
    Trim,
}

pub(crate) fn mode_from(v: Option<&str>) -> Mode {
    match v.map(|s| s.trim().to_ascii_lowercase()) {
        None => Mode::Off,
        Some(s) if s == "report" => Mode::Report,
        Some(s) if ["0", "off", "false", "no"].contains(&s.as_str()) => Mode::Off,
        Some(_) => Mode::Trim,
    }
}

fn mode() -> Mode {
    static M: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *M.get_or_init(|| mode_from(std::env::var("VICTORY_DRIVER_CACHE_TRIM").ok().as_deref()))
}

/// Whether a mapped file's (lowercased, `\`-separated) path is one of the
/// NVIDIA driver's shader caches.
pub(crate) fn is_driver_cache(path: &str) -> bool {
    ["\\nvidia\\dxcache\\", "\\nvidia\\glcache\\", "\\nv_cache\\"]
        .iter()
        .any(|d| path.contains(d))
}

/// The first scan's time after start, and the period after it (seconds).
const FIRST_S: u64 = 60;
const PERIOD_S: u64 = 300;

#[cfg(windows)]
static LAST_S: AtomicU64 = AtomicU64::new(0);

/// From the periodic host-memory tick (`now_s`: seconds since start): starts
/// a scan on a thread of its own when one is due.
#[cfg(windows)]
pub(crate) fn tick(now_s: u64) {
    if mode() == Mode::Off || now_s < FIRST_S {
        return;
    }
    let last = LAST_S.load(Relaxed);
    if last != 0 && now_s.saturating_sub(last) < PERIOD_S {
        return;
    }
    if LAST_S
        .compare_exchange(last, now_s, Relaxed, Relaxed)
        .is_err()
    {
        return;
    }
    let trim = mode() == Mode::Trim;
    let _ = std::thread::Builder::new()
        .name("victory-drvcache".into())
        .spawn(move || scan(trim));
}

#[cfg(windows)]
fn working_set() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: this process's pseudo handle and a sized output.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } == 0 {
        return 0;
    }
    c.WorkingSetSize as u64
}

/// One walk of the address space (see the module notes).
#[cfg(windows)]
fn scan(trim: bool) {
    use std::collections::HashMap;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery, VirtualUnlock,
    };
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let t0 = std::time::Instant::now();
    let before = working_set();
    // SAFETY: this process's pseudo handle.
    let process = unsafe { GetCurrentProcess() };
    let mut by_file: HashMap<String, (u64, u32)> = HashMap::new();
    let (mut mapped, mut cache, mut trimmed, mut regions) = (0u64, 0u64, 0u64, 0u64);
    let mut at = 0usize;
    // The user-mode address space ends below 128 TiB.
    while at < (1usize << 47) {
        // SAFETY: zeroed plain data.
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a metadata query into a sized output.
        if unsafe { VirtualQuery(at as *const _, &mut mbi, size_of_val(&mbi)) } == 0 {
            break;
        }
        regions += 1;
        let base = mbi.BaseAddress as usize;
        let len = mbi.RegionSize;
        let next = base.saturating_add(len);
        if next <= at {
            break;
        }
        if mbi.State == MEM_COMMIT && mbi.Type == MEM_MAPPED {
            mapped += len as u64;
            let mut buf = [0u16; 1024];
            // SAFETY: a sized output; `base` is a mapped view of ours.
            let n = unsafe {
                K32GetMappedFileNameW(
                    process,
                    base as *const _,
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                )
            } as usize;
            let name = if n > 0 && n < buf.len() {
                String::from_utf16_lossy(&buf[..n]).to_ascii_lowercase()
            } else {
                "(section)".to_owned()
            };
            if is_driver_cache(&name) {
                cache += len as u64;
                if trim {
                    // SAFETY: a committed mapped view of a driver cache file:
                    // unlocking pages that are not locked only takes them
                    // out of the working set (`ERROR_NOT_LOCKED`).
                    unsafe { VirtualUnlock(base as *const _, len) };
                    trimmed += len as u64;
                }
            }
            let e = by_file.entry(name).or_default();
            e.0 += len as u64;
            e.1 += 1;
        }
        at = next;
    }
    let after = working_set();
    let mut top: Vec<_> = by_file.into_iter().collect();
    top.sort_by_key(|b| std::cmp::Reverse(b.1.0));
    let top: Vec<String> = top
        .iter()
        .take(6)
        .map(|(f, (b, n))| {
            // The last two parts of the path are enough to know it.
            let short: Vec<&str> = f.rsplit('\\').take(2).collect();
            format!(
                "{}\\{}={}MB/{n}",
                short.get(1).unwrap_or(&""),
                short.first().unwrap_or(&""),
                b >> 20
            )
        })
        .collect();
    tracing::info!(
        trim,
        regions,
        mapped_mb = mapped >> 20,
        driver_cache_mb = cache >> 20,
        trimmed_mb = trimmed >> 20,
        ws_before_mb = before >> 20,
        ws_after_mb = after >> 20,
        ms = t0.elapsed().as_millis() as u64,
        top = %top.join(" "),
        "driver cache (Wave D, tequila 1faec8b): mapped views by file"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_cache_switch_and_folders() {
        assert_eq!(mode_from(None), Mode::Off);
        assert_eq!(mode_from(Some("report")), Mode::Report);
        assert_eq!(mode_from(Some(" OFF ")), Mode::Off);
        assert_eq!(mode_from(Some("0")), Mode::Off);
        assert_eq!(mode_from(Some("1")), Mode::Trim);
        assert!(is_driver_cache(
            "\\device\\harddiskvolume3\\users\\x\\appdata\\local\\nvidia\\glcache\\abc\\def.bin"
        ));
        assert!(is_driver_cache(
            "\\device\\h\\users\\x\\appdata\\local\\nvidia\\dxcache\\a.nvph"
        ));
        assert!(!is_driver_cache(
            "\\device\\h\\victory-cache\\vk-launcher\\pipelines.bin"
        ));
        assert!(!is_driver_cache(
            "\\device\\h\\games\\title\\game_scarlett_master.exe"
        ));
    }
}
