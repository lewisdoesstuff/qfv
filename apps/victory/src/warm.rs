//! `victory warm`: compiles the host pipelines the last runs used into the
//! pipeline library, with the title not running (`victory_gpu::pipeline::warm`).

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use victory_gpu::pipeline::warm::{self, Outcome};

pub struct Options {
    /// The pipeline folder to fill instead of the configured one.
    pub out: Option<PathBuf>,
    /// The shader archive compute pipelines with no record are looked for
    /// in (default: `shaders.rpf` in the game folder); `None` with `no_rpf`.
    pub rpf: Option<PathBuf>,
    pub no_rpf: bool,
    pub jobs: Option<usize>,
    pub limit: Option<usize>,
    pub compute_only: bool,
    pub dry_run: bool,
    /// Translate the plan's shaders and count each pipeline's root dwords
    /// (`--check-roots`); compile nothing.
    pub check_roots: bool,
    pub save_minutes: u64,
    /// Skip the running-game refusal (the caller checked).
    pub force: bool,
    /// Only move pipelines from the old single library file into shards;
    /// compile nothing (`victory library split`).
    pub promote_only: bool,
    /// Compile the recorded vk pipelines instead (`--vk`).
    pub vk: bool,
}

pub fn run(o: Options) -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let configured = cfg.cache_subdir("pipelines")?;
    let dir = o.out.clone().unwrap_or_else(|| configured.clone());
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;

    // A running game has the library's files mapped and saves its own
    // shards beside ours.
    let games = running_games();
    if !games.is_empty() {
        if same_dir(&dir, &configured) && !o.force {
            bail!(
                "a game seems to be running ({}): it has the pipeline library in {} mapped and saves its own                  shards beside ours. Stop it first, or warm another folder with --out",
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
    // Whatever the names say: a library file another process has open.
    for file in victory_gpu::pipeline::library_files(&dir) {
        open_alone(&file)?;
    }

    victory_gpu::shader_cache::use_shader_cache(cfg.cache_subdir("shaders")?);
    victory_gpu::pipeline::use_pipeline_cache(dir.clone());
    println!("pipelines    {}", dir.display());
    println!("translator   {}", victory_shader::TRANSLATOR_FINGERPRINT);

    if o.vk {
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
            let n = std::thread::available_parallelism().map_or(8, |n| n.get());
            // SAFETY: as above.
            unsafe { std::env::set_var("VICTORY_VK_COMPILE_THREADS", n.to_string()) };
        }
        let started = std::time::Instant::now();
        let said = victory_gpu::pipeline::warm_vk(&|done, total, busy| {
            let elapsed = started.elapsed().as_secs_f64();
            let rate = done as f64 / elapsed.max(0.001);
            let left = total.saturating_sub(done) as f64 / rate.max(1e-9);
            println!(
                "vk warm      {done}/{total} asked or made, pool busy {busy} ({elapsed:.1} s, {rate:.1}/s, ~{left:.0} s left)"
            );
        })
        .context("victory warm --vk")?;
        println!("vk warm      {said}");
        return Ok(());
    }

    let mut plan = warm::plan().context("reading the early list and records")?;
    let (compute, graphics) = plan.counts();
    println!(
        "early list   {} pipelines: {} recorded ({compute} compute, {graphics} graphics), {} without a record, {} records unusable",
        plan.listed,
        compute + graphics,
        plan.unrecorded.len(),
        plan.broken.len()
    );
    if !plan.unrecorded.is_empty() && !o.no_rpf {
        let rpf = match &o.rpf {
            Some(p) => Some(p.clone()),
            None => cfg.game_dir.as_ref().map(|d| d.join("shaders.rpf")),
        };
        match rpf.filter(|p| p.is_file()) {
            Some(rpf) => {
                let before = plan.unrecorded.len();
                let started = std::time::Instant::now();
                let jobs = o.jobs.unwrap_or_else(cores);
                let found = find_compute(&rpf, &mut plan, jobs)?;
                println!(
                    "archive      {found} of {before} unrecorded pipelines are compute pipelines found in {} ({:.1} s); \
                     the other {} need a record (a run of this build)",
                    rpf.display(),
                    started.elapsed().as_secs_f64(),
                    plan.unrecorded.len()
                );
            }
            None => println!("archive      none found: unrecorded pipelines are skipped"),
        }
    }
    if o.compute_only {
        plan.compute_only();
    }
    if let Some(n) = o.limit {
        plan.limit(n);
    }
    let (compute, graphics) = plan.counts();
    let jobs = o.jobs.unwrap_or_else(cores);
    println!("to make      {compute} compute, {graphics} graphics on {jobs} threads");
    if o.check_roots {
        let started = std::time::Instant::now();
        let c = plan.check_roots(jobs);
        println!(
            "root dwords  {} pipelines checked in {:.1} s ({} with a shader that does not translate): the most {}, {} past {}",
            c.checked,
            started.elapsed().as_secs_f64(),
            c.untranslated,
            c.most,
            c.over.len(),
            victory_shader::emit::ROOT_SIGNATURE_DWORDS
        );
        for (shaders, d) in &c.over {
            println!("  over       {d} dwords: {shaders}");
        }
        if !c.over.is_empty() {
            bail!(
                "{} pipelines past the root signature's 64 dwords",
                c.over.len()
            );
        }
        return Ok(());
    }
    if o.dry_run || compute + graphics == 0 {
        return Ok(());
    }
    // Before anything opens a shard or the index (`library_rotate`).
    if !o.promote_only {
        match victory_gpu::pipeline::library_rotate(&dir) {
            Ok(Some(line)) => println!("rotated      {line}"),
            Ok(None) => {}
            Err(e) => println!("rotated      not: {e}"),
        }
    }
    victory_gpu::pipeline::library_compile(!o.promote_only);
    // A pipeline the library's index knows to be there is not loaded: a
    // new build's first loads cost the driver ~60 ms of CPU each (30-100 s
    // for a warm-up that compiled nothing), and the run loads them itself.
    // `VICTORY_WARM_LOAD_ALL=1`: every pipeline is loaded, as before.
    let load_all = std::env::var_os("VICTORY_WARM_LOAD_ALL").is_some_and(|v| v == "1");
    victory_gpu::pipeline::library_skip_known(!load_all);
    if load_all {
        println!("index        not used (VICTORY_WARM_LOAD_ALL=1): every pipeline is loaded");
    }
    let before = victory_gpu::pipeline::library_describe(&dir);

    let made = warm::run(
        plan,
        jobs,
        Duration::from_secs(o.save_minutes.max(1) * 60),
        &|p| {
            let rate = p.done as f64 / p.elapsed.as_secs_f64().max(0.001);
            let left = (p.total - p.done) as f64 / rate.max(1e-9);
            println!(
                "  {:>5}/{} in {:>6.1} s: {} compiled, {} already in the library ({} loaded, {} known from its index), {} not made ({:.1}/s, ~{:.0} s left)",
                p.done,
                p.total,
                p.elapsed.as_secs_f64(),
                p.made,
                p.loaded + p.known,
                p.loaded,
                p.known,
                p.failed,
                rate,
                left
            );
        },
    );
    report(&made);
    println!(
        "old library  {} pipelines moved from the old single file into shards",
        victory_gpu::pipeline::library_promoted()
    );
    println!("library before:");
    for line in before {
        println!("  {line}");
    }
    println!("library now:");
    for line in victory_gpu::pipeline::library_describe(&dir) {
        println!("  {line}");
    }
    Ok(())
}

fn cores() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

/// Totals by outcome and kind, the time spent, and the slowest compiles.
fn report(made: &[warm::Made]) {
    for (outcome, what) in [
        (Outcome::Compiled, "compiled"),
        (Outcome::Loaded, "already in the library"),
        (Outcome::Failed, "not made (see the log)"),
        (Outcome::Missing, "in no library (not compiled)"),
        (
            Outcome::Known,
            "known to be in the library (its index), not loaded",
        ),
    ] {
        for compute in [true, false] {
            let mut times: Vec<f64> = made
                .iter()
                .filter(|m| m.outcome == outcome && m.compute == compute)
                .map(|m| m.time.as_secs_f64())
                .collect();
            if times.is_empty() {
                continue;
            }
            times.sort_by(f64::total_cmp);
            let sum: f64 = times.iter().sum();
            println!(
                "{:<9} {:>5} {what}: {:.1} s in all, median {:.2} s, max {:.2} s",
                if compute { "compute" } else { "graphics" },
                times.len(),
                sum,
                times[times.len() / 2],
                times[times.len() - 1]
            );
        }
    }
    let mut slow: Vec<&warm::Made> = made
        .iter()
        .filter(|m| m.outcome == Outcome::Compiled)
        .collect();
    slow.sort_by_key(|m| std::cmp::Reverse(m.time));
    for m in slow.iter().take(15) {
        println!("  slowest  {:>7.2} s  {}", m.time.as_secs_f64(), m.name);
    }
}

/// Adds to `plan` the compute pipelines of `rpf`'s containers whose keys
/// it lists without a record; how many.
fn find_compute(rpf: &Path, plan: &mut warm::Plan, jobs: usize) -> Result<usize> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let data = std::fs::read(rpf).with_context(|| format!("reading {}", rpf.display()))?;
    let sources = crate::shader::sources(&data);
    let wanted = plan.unrecorded.clone();
    let next = AtomicUsize::new(0);
    let found = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..jobs.clamp(1, sources.len().max(1)) {
            s.spawn(|| {
                while let Some(source) = sources.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let Some(bytes) = source.bytes() else {
                        continue;
                    };
                    let bytes = whole_container(&bytes);
                    let key = warm::compute_key(&warm::container_hash(bytes));
                    if wanted.contains(&key) {
                        found
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(bytes.to_vec());
                    }
                }
            });
        }
    });
    let mut n = 0;
    for container in found.into_inner().unwrap_or_else(|e| e.into_inner()) {
        n += usize::from(plan.add_compute(&container));
    }
    Ok(n)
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

/// Opens `path` with no sharing, to tell whether another process has it
/// open (a game with the library mapped). Fine if it does not exist.
pub fn open_alone(path: &Path) -> Result<()> {
    use std::os::windows::fs::OpenOptionsExt;
    if !path.exists() {
        return Ok(());
    }
    match std::fs::OpenOptions::new()
        .read(true)
        .share_mode(0)
        .open(path)
    {
        Ok(_) => Ok(()),
        // ERROR_SHARING_VIOLATION
        Err(e) if e.raw_os_error() == Some(32) => {
            bail!(
                "{} is open in another process (a running game has it mapped): stop it first",
                path.display()
            )
        }
        Err(e) => Err(e).with_context(|| format!("opening {}", path.display())),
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
            {
                out.push(format!("{name} ({})", entry.th32ProcessID));
            }
            more = Process32NextW(snap, &mut entry) != 0;
        }
        CloseHandle(snap);
    }
    out
}
