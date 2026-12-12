//! `victory warm`: compiles the Vulkan pipelines the last runs recorded
//! (`vk/vk-warm.txt`, or `--list`) into the driver's pipeline blob, with the
//! title not running (`victory_gpu::pipeline::warm_vk`).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use victory_gpu::pipeline::cache_dir::container_hash;

pub struct Options {
    /// The pipeline folder to fill instead of the configured one.
    pub out: Option<PathBuf>,
    /// The shader archive containers the list names are looked for in
    /// (default: `shaders.rpf` in the game folder); `None` with `no_rpf`.
    pub rpf: Option<PathBuf>,
    pub no_rpf: bool,
    pub jobs: Option<usize>,
    pub dry_run: bool,
    /// Skip the running-game refusal (the caller checked).
    pub force: bool,
    /// The pipeline list to compile (a preset, `.txt` or `.txt.gz`)
    /// instead of the runs' record.
    pub list: Option<PathBuf>,
    /// A file whose appearance asks the warm to stop where it is: what is
    /// made is saved, and the command ends normally (`victory-launcher`'s
    /// "Stop Warm & Play Now").
    pub stop_file: Option<PathBuf>,
    /// The number of records at the list's start that are its core (default:
    /// the list's `# core <n>` header, else half the list).
    pub core: Option<usize>,
}

/// Prints one line and flushes it: a launcher reading our piped stdout
/// must see each progress line as it is written. Rust's stdout is line
/// buffered today even into a pipe, but that is not promised (rust-lang
/// issue 60673 proposes block buffering off a console), so say it.
macro_rules! say {
    ($($t:tt)*) => {{
        use std::io::Write as _;
        let mut out = std::io::stdout().lock();
        let _ = writeln!(out, $($t)*);
        let _ = out.flush();
    }};
}

pub fn run(o: Options) -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let configured = cfg.cache_subdir("pipelines")?;
    let dir = o.out.clone().unwrap_or_else(|| configured.clone());
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;

    // A running game saves its own pipeline records and blob beside ours.
    let games = running_games();
    if !games.is_empty() {
        if same_dir(&dir, &configured) && !o.force {
            bail!(
                "a game seems to be running ({}): it saves its own pipeline caches in {} beside ours. \
                 Stop it first, or warm another folder with --out",
                games.join(", "),
                dir.display()
            );
        }
        println!(
            "note         a game is running ({}); warming {} only",
            games.join(", "),
            dir.display()
        );
    }

    victory_gpu::shader_cache::use_shader_cache(cfg.cache_subdir("shaders")?);
    victory_gpu::pipeline::use_pipeline_cache(dir.clone());
    println!("pipelines    {}", dir.display());
    println!("translator   {}", victory_shader::TRANSLATOR_FINGERPRINT);

    run_vk(&o, &cfg, &dir)
}

/// `victory warm --vk`: the list (`--list`, or the runs' record), any
/// containers it names that the cache lacks taken from the shader archive,
/// then every pipeline compiled into the driver's blob.
fn run_vk(o: &Options, cfg: &victory_core::Config, dir: &Path) -> Result<()> {
    use victory_gpu::pipeline::vk_list;
    let list = o
        .list
        .clone()
        .unwrap_or_else(|| dir.join("vk").join(vk_list::RECORD_FILE));
    let text = vk_list::read(&list).with_context(|| format!("reading {}", list.display()))?;
    let containers = dir.join(vk_list::CONTAINERS);
    std::fs::create_dir_all(&containers)
        .with_context(|| format!("creating {}", containers.display()))?;
    let wanted = vk_list::missing(&text, &containers);
    say!(
        "vk list      {}: {} records, {} shaders, {} not in {}",
        list.display(),
        vk_list::records(&text).count(),
        vk_list::hashes(&text).len(),
        wanted.len(),
        containers.display()
    );
    if !wanted.is_empty() {
        let sources = shader_sources(o, cfg);
        if sources.is_empty() {
            say!(
                "vk archive   none found (set the game folder, or --rpf): {} shaders stay missing",
                wanted.len()
            );
        }
        let jobs = o.jobs.unwrap_or_else(cores);
        let mut wanted = wanted;
        for file in sources {
            if wanted.is_empty() {
                break;
            }
            say!("vk archive   reading {}", file.display());
            let started = std::time::Instant::now();
            let found = fill_containers(&file, &wanted, &containers, jobs)?;
            say!(
                "vk archive   {} of {} shaders found in {} and saved to {} ({:.1} s)",
                found.len(),
                wanted.len(),
                file.display(),
                containers.display(),
                started.elapsed().as_secs_f64()
            );
            wanted.retain(|h| !found.contains(h));
        }
        if !wanted.is_empty() {
            say!(
                "vk archive   {} shaders found nowhere: their pipelines are skipped",
                wanted.len()
            );
        }
    }
    let check = vk_list::check(&text, &containers);
    say!(
        "vk check     {} records: {} compute, {} graphics; {} unreadable, {} without a shader",
        check.records,
        check.compute,
        check.graphics,
        check.unreadable,
        check.without_container
    );
    if o.dry_run {
        return Ok(());
    }
    // SAFETY: set before any thread of ours reads the environment (the
    // backend is chosen on its first use, below).
    unsafe { std::env::set_var("VICTORY_BACKEND", "vk") };
    if std::env::var_os("VICTORY_VK_MONOLITHIC").is_none() {
        // SAFETY: as above; monolithic warm avoids GPL library retention
        // in VRAM and makes all warmed graphics pipelines LRU-evictable.
        unsafe { std::env::set_var("VICTORY_VK_MONOLITHIC", "1") };
    }
    if let Some(j) = o.jobs {
        // SAFETY: as above.
        unsafe { std::env::set_var("VICTORY_VK_COMPILE_THREADS", j.to_string()) };
    } else if std::env::var_os("VICTORY_VK_COMPILE_THREADS").is_none() {
        // SAFETY: as above.
        unsafe { std::env::set_var("VICTORY_VK_COMPILE_THREADS", cores().to_string()) };
    }
    let started = std::time::Instant::now();
    let total = vk_list::records(&text).count();
    let core = core_records(o.core, vk_list::core_marker(&text), total);
    if core > 0 {
        say!(
            "vk core      the first {core} of {total} pipelines are the core: when they are made, the game can start"
        );
    }
    // The caller makes the file when it wants the warm to stop (and clears
    // any older one before it starts us).
    let stop_file = o.stop_file.clone();
    let stop = || stop_file.as_ref().is_some_and(|f| f.exists());
    let ctl = victory_gpu::pipeline::WarmControl {
        stop: &stop,
        core,
        made: &|m| {
            say!("{}", made_line(&m));
            if m.core_ready && m.saved_blob.is_some() {
                say!(
                    "vk core      ready: the first {} pipelines are made and saved ({:.1} s)",
                    m.core,
                    started.elapsed().as_secs_f64()
                );
            }
        },
    };
    let said = victory_gpu::pipeline::warm_vk(
        &text,
        &|done, total, busy| {
            let elapsed = started.elapsed().as_secs_f64();
            let rate = done as f64 / elapsed.max(0.001);
            let left = total.saturating_sub(done) as f64 / rate.max(1e-9);
            say!(
                "vk warm      {done}/{total} asked or made, pool busy {busy} ({elapsed:.1} s, {rate:.1}/s, ~{left:.0} s left)"
            );
        },
        &ctl,
    )
    .context("victory warm --vk")?;
    say!("vk warm      {said}");
    Ok(())
}

/// The line the launcher reads the warm's real progress from: records made
/// (or refused) in the order of the list, and how many of the core.
pub fn made_line(m: &victory_gpu::pipeline::WarmMade) -> String {
    format!(
        "vk made      {}/{} made, core {}/{}",
        m.made, m.total, m.core_made, m.core
    )
}

/// The core's size: the flag, else the list's header, else half the list;
/// never more than the list.
pub fn core_records(flag: Option<usize>, header: Option<usize>, total: usize) -> usize {
    flag.or(header).unwrap_or(total / 2).min(total)
}

/// Where `victory warm --vk` looks for shaders its list names and the cache
/// lacks, in order: `--rpf` (default `shaders.rpf` in the game folder),
/// then the game folder's own programs (`*.exe`, `*.dll`: the title and
/// its libraries carry a few shaders of their own, e.g. the BVH builder's
/// compute shaders), small next to the archive. None with `--no-rpf`.
fn shader_sources(o: &Options, cfg: &victory_core::Config) -> Vec<PathBuf> {
    if o.no_rpf {
        return Vec::new();
    }
    let game = cfg.game_dir.as_deref();
    let mut out: Vec<PathBuf> = o
        .rpf
        .clone()
        .or_else(|| game.map(|d| d.join("shaders.rpf")))
        .into_iter()
        .collect();
    if let Some(dir) = game
        && let Ok(entries) = std::fs::read_dir(dir)
    {
        let mut programs: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("exe") || e.eq_ignore_ascii_case("dll"))
            })
            .filter(|p| {
                p.metadata()
                    .is_ok_and(|m| m.len() <= crate::shader::MAX_FILE)
            })
            .collect();
        programs.sort();
        out.extend(programs);
    }
    out.retain(|p| p.is_file());
    out
}

/// Saves into `dir` (as `<hash>.cdxil`) every container of `rpf` whose hash
/// is in `wanted`; their hashes.
fn fill_containers(
    rpf: &Path,
    wanted: &std::collections::BTreeSet<String>,
    dir: &Path,
    jobs: usize,
) -> Result<std::collections::BTreeSet<String>> {
    let mut saved = std::collections::BTreeSet::new();
    let mut failed = None;
    scan_rpf(rpf, jobs, &mut |bytes| {
        let hash = container_hash(bytes);
        if wanted.contains(&hash) && !saved.contains(&hash) {
            match save_atomically(&dir.join(format!("{hash}.cdxil")), bytes) {
                Ok(()) => {
                    saved.insert(hash);
                }
                Err(e) => failed = Some(e),
            }
        }
    })?;
    if let Some(e) = failed {
        return Err(e).with_context(|| format!("saving shaders into {}", dir.display()));
    }
    Ok(saved)
}

/// Writes `bytes` to `path` through a temporary file beside it, so a
/// cancelled warm never leaves half a container.
fn save_atomically(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// Calls `each` with every whole shader container in `rpf` (unpacked on
/// `jobs` threads, handed over on this one).
fn scan_rpf(rpf: &Path, jobs: usize, each: &mut dyn FnMut(&[u8])) -> Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let data = std::fs::read(rpf).with_context(|| format!("reading {}", rpf.display()))?;
    let sources = crate::shader::sources(&data);
    let next = AtomicUsize::new(0);
    let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(256);
    std::thread::scope(|s| {
        for _ in 0..jobs.clamp(1, sources.len().max(1)) {
            let tx = tx.clone();
            let (sources, next) = (&sources, &next);
            s.spawn(move || {
                while let Some(source) = sources.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let Some(bytes) = source.bytes() else {
                        continue;
                    };
                    if tx.send(whole_container(&bytes).to_vec()).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        for bytes in rx {
            each(&bytes);
        }
    });
    Ok(())
}

fn cores() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

/// A container found as is in a file runs to the file's end
/// (`shader::Source::Raw`): cut to the size its header gives.
fn whole_container(bytes: &[u8]) -> &[u8] {
    let size = bytes
        .get(24..28)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
        .unwrap_or(bytes.len());
    &bytes[..size.clamp(1, bytes.len())]
}

pub fn same_dir(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// Processes that look like a running game: `*-diag.exe` builds and
/// `victory*.exe`, other than this one.
pub fn running_games() -> Vec<String> {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW,
        TH32CS_SNAPPROCESS,
    };
    let me = std::process::id();
    let mut out = Vec::new();
    // SAFETY: a snapshot we close, read with an entry of the right size.
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snap == INVALID_HANDLE_VALUE {
            return out;
        }
        let mut entry: PROCESSENTRY32W = std::mem::zeroed();
        entry.dwSize = size_of::<PROCESSENTRY32W>() as u32;
        let mut more = Process32FirstW(snap, &mut entry) != 0;
        while more {
            let len = entry
                .szExeFile
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(entry.szExeFile.len());
            let name = String::from_utf16_lossy(&entry.szExeFile[..len]);
            let lower = name.to_ascii_lowercase();
            if entry.th32ProcessID != me
                && (lower.ends_with("-diag.exe") || lower.starts_with("victory"))
                && !lower.starts_with("victory-launcher")
            {
                out.push(format!("{name} ({})", entry.th32ProcessID));
            }
            more = Process32NextW(snap, &mut entry) != 0;
        }
        CloseHandle(snap);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_gpu::pipeline::WarmMade;

    #[test]
    fn the_core_is_the_flag_then_the_header_then_half() {
        assert_eq!(core_records(Some(10), Some(20), 100), 10);
        assert_eq!(core_records(None, Some(20), 100), 20);
        assert_eq!(core_records(None, None, 101), 50);
        // Never past the list.
        assert_eq!(core_records(Some(500), None, 100), 100);
        assert_eq!(core_records(None, Some(500), 100), 100);
        assert_eq!(core_records(None, None, 0), 0);
    }

    #[test]
    fn the_made_line_is_what_the_launcher_reads() {
        let m = WarmMade {
            made: 2840,
            total: 5585,
            core_made: 2793,
            core: 2793,
            core_ready: true,
            saved_blob: None,
        };
        assert_eq!(
            made_line(&m),
            "vk made      2840/5585 made, core 2793/2793"
        );
    }
}
