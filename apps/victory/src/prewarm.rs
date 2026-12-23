//! `victory run`'s pre-warm gate: before the title boots, when the pipeline
//! blob is not warm for this exe, environment and card (`victory warm
//! --status`), a child `victory warm --all-compute` (and the shipped
//! preset's list when there is one) runs first, its progress on the splash
//! (`victory_gpu::splash`): what is made of how many, and about how long is
//! left. Enter or Esc skips (the child stops and saves what it made; the
//! rest compiles while playing); closing the window ends it all.
//!
//! The compute pipelines are what a cold start cannot wait for: the title
//! asks for hundreds at once at the world load, the big ones take 2-3.5 s
//! each in the driver, and past the wait budget dispatches are skipped
//! (main 12-03, runs 1236-1239). Warming them first is the whole fix for a
//! first start. Once a run has said which of them the game dispatches
//! (`vk/vk-used.txt`), those alone are the core (`warm::queue::build`).
//!
//! `VICTORY_PREWARM`:
//! - `compute` (default): the compute pipelines the game uses (every one until
//!   a run has said which), and the core of the preset beside the exe
//!   (`presets/shaders/`) or of the runs' record; the game starts when that
//!   core is made.
//! - `full`: the preset whole and the runs' own record too; the game starts
//!   when all of it is made (or on Enter).
//! - `all`: `full`, and every graphics PSO the game has created (the PSO
//!   book, `--all-graphics`: their shader libraries); the game starts when
//!   all of it is made (or on Enter).
//! - `0`: no gate.
//!
//! Off under `VICTORY_BENCH`, and unless set explicitly in a scripted run
//! (`VICTORY_KEYS`, `VICTORY_AB`, `VICTORY_RUN_SAVES`: the run queue warms
//! with its own step). Off under the D3D12 backend.

use std::io::BufRead as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// How much a gate warms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Compute,
    Full,
    /// `full` and the PSO book (`--all-graphics`).
    All,
}

impl Mode {
    /// The `VICTORY_PREWARM` value that asks for it.
    pub fn name(self) -> &'static str {
        match self {
            Mode::Off => "0",
            Mode::Compute => "compute",
            Mode::Full => "full",
            Mode::All => "all",
        }
    }
}

/// The gate's mode from the switches (`get`: the environment).
pub fn mode(get: &dyn Fn(&str) -> Option<String>) -> Mode {
    let set = |k: &str| get(k).is_some_and(|v| !v.trim().is_empty());
    if set("VICTORY_BENCH") {
        return Mode::Off;
    }
    if get("VICTORY_BACKEND").is_some_and(|b| !b.trim().eq_ignore_ascii_case("vk")) {
        return Mode::Off;
    }
    match get("VICTORY_PREWARM").map(|v| v.trim().to_ascii_lowercase()) {
        Some(v) if ["0", "off", "false", "no"].contains(&v.as_str()) => Mode::Off,
        Some(v) if v == "full" => Mode::Full,
        Some(v) if v == "all" => Mode::All,
        Some(v) if !v.is_empty() => Mode::Compute,
        _ if ["VICTORY_KEYS", "VICTORY_AB", "VICTORY_RUN_SAVES"]
            .iter()
            .any(|k| set(k)) =>
        {
            Mode::Off
        }
        _ => Mode::Compute,
    }
}

/// The shipped presets, newest first (the launcher's names).
const PRESETS: [&str; 2] = [
    "prologue-early-openworld-vk.txt.gz",
    "intro-canal-vk.txt.gz",
];

/// The preset beside the exe (`presets/shaders/`, packed or not), or
/// `VICTORY_PREWARM_LIST`.
pub fn preset(exe_dir: &Path, get: &dyn Fn(&str) -> Option<String>) -> Option<PathBuf> {
    if let Some(p) = get("VICTORY_PREWARM_LIST").filter(|p| !p.trim().is_empty()) {
        let p = PathBuf::from(p.trim());
        return p.is_file().then_some(p);
    }
    let dir = exe_dir.join("presets").join("shaders");
    PRESETS
        .iter()
        .flat_map(|n| [dir.join(n), dir.join(n.trim_end_matches(".gz"))])
        .find(|p| p.is_file())
}

/// The child warm's arguments.
pub fn warm_args(
    mode: Mode,
    preset: Option<&Path>,
    record: Option<&Path>,
    stop: &Path,
) -> Vec<String> {
    let mut a: Vec<String> = vec!["warm".into(), "--force".into(), "--all-compute".into()];
    if mode == Mode::All {
        a.push("--all-graphics".into());
    }
    if let Some(p) = preset {
        a.push("--list".into());
        a.push(p.to_string_lossy().into_owned());
    }
    if matches!(mode, Mode::Full | Mode::All)
        && let Some(r) = record
    {
        a.push("--list".into());
        a.push(r.to_string_lossy().into_owned());
    }
    a.push("--stop-file".into());
    a.push(stop.to_string_lossy().into_owned());
    a
}

/// What `warm --status` must find: the preset's core too when there is one;
/// in `all` mode an `--all-graphics` warm that ended.
pub fn require(mode: Mode, preset: bool) -> &'static str {
    if mode == Mode::All {
        "all"
    } else if preset {
        "full"
    } else {
        "compute"
    }
}

/// The child warm's progress as its lines tell it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Progress {
    pub made: usize,
    pub total: usize,
    pub core: usize,
    pub eta_s: Option<f64>,
    pub reading: bool,
    pub core_ready: bool,
    pub ended: bool,
    pub checked: bool,
    pub compute: usize,
    pub graphics: usize,
    pub created: usize,
    pub no_book: bool,
}

impl Progress {
    pub fn feed(&mut self, line: &str) {
        let line = line.trim_end();
        if let Some(rest) = line.strip_prefix("vk made") {
            // `40/400 made, core 40/120`
            let rest = rest.trim_start();
            if let Some((counts, core)) = rest.split_once(" made, core ")
                && let Some((m, t)) = counts.split_once('/')
                && let Some((_, c)) = core.split_once('/')
            {
                let new_total = t.trim().parse().unwrap_or(self.total);
                let new_made = m.trim().parse().unwrap_or(self.made);
                self.made = if new_total == self.total {
                    new_made.max(self.made)
                } else {
                    new_made
                };
                self.total = new_total;
                self.core = c.trim().parse().unwrap_or(self.core);
                self.reading = false;
            }
        } else if let Some(rest) = line.strip_prefix("vk check") {
            if let Some((_, rest)) = rest.trim_start().split_once(" records: ")
                && let Some((compute, rest)) = rest.split_once(" compute, ")
                && let Some((graphics, after_g)) = rest.split_once(" graphics")
                && let (Ok(c), Ok(g)) = (
                    compute.trim().parse::<usize>(),
                    graphics.trim().parse::<usize>(),
                )
            {
                let created = after_g
                    .strip_prefix(", ")
                    .and_then(|s| s.split_once(" created PSOs"))
                    .and_then(|(n, _)| n.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                self.checked = true;
                self.compute = c;
                self.graphics = g;
                self.created = created;
            }
        } else if let Some(rest) = line.strip_prefix("vk book") {
            if rest.contains("no created PSOs recorded yet") {
                self.no_book = true;
            }
        } else if let Some(rest) = line.strip_prefix("vk warm") {
            let rest = rest.trim_start();
            if rest.starts_with("records ") {
                self.ended = true;
            } else if let Some(eta) = rest
                .rsplit_once('~')
                .and_then(|(_, e)| e.strip_suffix(" s left)"))
            {
                self.eta_s = eta.trim().parse().ok();
            }
        } else if line.starts_with("vk core") && line.contains("ready:") {
            self.core_ready = true;
        } else if line.starts_with("vk archive   reading") {
            self.reading = true;
        }
    }

    /// True when the warm compiled only compute pipelines (no graphics list
    /// records and no saved graphics PSO book entries).
    pub fn compute_only_no_psos(&self) -> bool {
        (self.checked && self.compute > 0 && self.graphics == 0 && self.created == 0)
            || (self.no_book && self.graphics == 0 && self.created == 0)
    }

    /// The pipelines this gate waits for: the core in compute mode (when
    /// there is one), else all.
    pub fn target(&self, mode: Mode) -> usize {
        if mode == Mode::Compute && self.core > 0 {
            self.core
        } else {
            self.total
        }
    }

    /// The splash's lines and bar for it.
    pub fn shown(&self, mode: Mode) -> (String, Option<f32>) {
        if self.reading && self.total == 0 {
            return ("Reading the game's shaders...".into(), None);
        }
        let target = self.target(mode);
        if target == 0 {
            return ("Getting ready...".into(), None);
        }
        let made = self.made.min(target);
        let f = made as f32 / target as f32;
        let left = self
            .eta_s
            .filter(|_| made < target)
            .map(|s| {
                // The ETA is for the whole queue: scaled to the target.
                let share = if self.total > 0 {
                    (target.saturating_sub(made)) as f64
                        / (self.total.saturating_sub(self.made)).max(1) as f64
                } else {
                    1.0
                };
                format!(", about {} left", eta(s * share.min(1.0)))
            })
            .unwrap_or_default();
        (
            format!(
                "{} / {} pipelines ({:.0}%){left}",
                group(made),
                group(target),
                f * 100.0
            ),
            Some(f),
        )
    }
}

fn group(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn eta(s: f64) -> String {
    let s = s.max(0.0).round() as u64;
    match s {
        0..60 => format!("{s} s"),
        60..3600 => format!("{} min", s.div_ceil(60)),
        _ => format!("{} h {} min", s / 3600, (s % 3600) / 60),
    }
}

/// How long a skipped warm gets to save what it made before it is ended.
const STOP_GRACE: Duration = Duration::from_secs(120);

/// The gate: returns when the game may start. Never fails the run: any
/// trouble is said and the title starts as it would have.
pub fn gate() {
    let get = |k: &str| std::env::var(k).ok();
    let mode = mode(&get);
    if mode == Mode::Off {
        return;
    }
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let exe_dir = exe.parent().map(Path::to_path_buf).unwrap_or_default();
    let preset = preset(&exe_dir, &get);
    victory_gpu::splash::set("Checking the shader cache...", "", None);
    let started = Instant::now();
    let status = Command::new(&exe)
        .args([
            "warm",
            "--status",
            "--require",
            require(mode, preset.is_some()),
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output();
    let out = match status {
        Ok(o) => o,
        Err(e) => {
            println!("prewarm      no status check ({e}); starting as is");
            return;
        }
    };
    let text = String::from_utf8_lossy(&out.stdout);
    match out.status.code() {
        Some(0) => {
            println!(
                "prewarm      shader cache fresh ({:.1} s)",
                started.elapsed().as_secs_f64()
            );
            return;
        }
        Some(2) => {}
        _ => {
            println!(
                "prewarm      status check failed ({}); starting as is",
                out.status
            );
            return;
        }
    }
    let reasons: Vec<&str> = text
        .lines()
        .filter_map(|l| l.strip_prefix("reason"))
        .map(str::trim)
        .collect();
    for r in &reasons {
        println!("prewarm      stale: {r}");
    }
    let Ok(cfg) = victory_core::Config::load() else {
        return;
    };
    let Ok(dir) = cfg.cache_subdir("pipelines") else {
        return;
    };
    let record = dir.join("vk").join("vk-warm.txt");
    let book = dir.join("vk").join("vk-created.txt");
    let has_book = std::fs::metadata(&book).is_ok_and(|m| m.is_file() && m.len() > 0)
        || crate::warm::shipped_book(&exe_dir).is_some();
    let has_saved_graphics = preset.is_some()
        || (matches!(mode, Mode::Full | Mode::All) && record.is_file())
        || (mode == Mode::All && has_book);
    let stop = dir
        .join("vk")
        .join(format!("prewarm-{}.stop", std::process::id()));
    let _ = std::fs::remove_file(&stop);
    let args = warm_args(
        mode,
        preset.as_deref(),
        record.is_file().then_some(&*record),
        &stop,
    );
    println!(
        "prewarm      {} (VICTORY_PREWARM={}; Enter or Esc on the window skips)",
        args.join(" "),
        mode.name()
    );
    run_warm(
        &exe,
        &args,
        mode,
        !has_saved_graphics,
        &stop,
        reasons.first().copied().unwrap_or(""),
    );
    let _ = std::fs::remove_file(&stop);
}

fn run_warm(exe: &Path, args: &[String], mode: Mode, compute_only: bool, stop: &Path, why: &str) {
    use victory_gpu::splash;
    let title = if compute_only {
        "Preparing compute shaders (no saved graphics PSOs yet)"
    } else {
        "Preparing shaders: once after an update, a new driver or new settings"
    };
    let hint = if compute_only {
        "Graphics compile as you play; run Precompile Everything after booting once to precompile them  ·  Enter or Esc: skip"
    } else {
        "Enter or Esc: skip and start now (the rest compiles while you play)"
    };
    splash::set(title, why, None);
    splash::hint(hint);
    splash::gate(true);
    let mut child = match Command::new(exe)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            println!("prewarm      could not start the warm ({e}); starting as is");
            splash::gate(false);
            splash::hint("");
            return;
        }
    };
    let Some(stdout) = child.stdout.take() else {
        let _ = child.kill();
        splash::gate(false);
        return;
    };
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    let reader = std::thread::spawn(move || {
        for line in std::io::BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let started = Instant::now();
    let mut p = Progress::default();
    let mut stopping: Option<Instant> = None;
    let mut said = Instant::now();
    loop {
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(line) => {
                p.feed(&line);
                if line.starts_with("vk bad")
                    || line.starts_with("vk resume")
                    || line.starts_with("vk compute")
                    || line.starts_with("vk core      ready")
                {
                    println!("prewarm      {line}");
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
        if splash::close_asked() {
            println!("prewarm      the window was closed: ending");
            let _ = child.kill();
            let _ = child.wait();
            let _ = std::fs::remove_file(stop);
            std::process::exit(0);
        }
        let skip = splash::skip_asked();
        let core_done = mode == Mode::Compute && p.core_ready;
        if stopping.is_none() && (skip || core_done) {
            stopping = Some(Instant::now());
            let _ = std::fs::write(stop, b"stop");
            let note = if skip {
                "Skipped: saving what is made, then starting..."
            } else {
                "Core shaders ready: saving, then starting..."
            };
            println!("prewarm      {}", note.to_lowercase());
            splash::hint("");
            splash::set(note, "", Some(1.0));
        }
        if stopping.is_some_and(|t| t.elapsed() > STOP_GRACE) {
            println!("prewarm      the warm did not stop in time: ended");
            let _ = child.kill();
            break;
        }
        if stopping.is_none() {
            let (detail, f) = p.shown(mode);
            splash::set(title, &detail, f);
            if said.elapsed() >= Duration::from_secs(10) {
                said = Instant::now();
                println!("prewarm      {detail}");
            }
        }
    }
    let status = child.wait();
    let _ = reader.join();
    splash::gate(false);
    splash::hint("");
    println!(
        "prewarm      warm ended ({}) after {:.0} s: {}/{} made",
        status.map_or_else(|e| e.to_string(), |s| s.to_string()),
        started.elapsed().as_secs_f64(),
        p.made,
        p.total
    );
    if p.compute_only_no_psos() {
        println!(
            "prewarm      compute shaders only (no saved graphics PSOs yet): launch to the main menu once to record vk-created.txt, then re-warm for graphics"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let v: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        move |k: &str| v.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
    }

    #[test]
    fn the_mode_follows_the_switches() {
        assert_eq!(mode(&env(&[])), Mode::Compute);
        assert_eq!(mode(&env(&[("VICTORY_BACKEND", "vk")])), Mode::Compute);
        assert_eq!(mode(&env(&[("VICTORY_PREWARM", "0")])), Mode::Off);
        assert_eq!(mode(&env(&[("VICTORY_PREWARM", "off")])), Mode::Off);
        assert_eq!(mode(&env(&[("VICTORY_PREWARM", "full")])), Mode::Full);
        assert_eq!(mode(&env(&[("VICTORY_PREWARM", "compute")])), Mode::Compute);
        // The bench never; D3D12 never.
        assert_eq!(
            mode(&env(&[
                ("VICTORY_PREWARM", "full"),
                ("VICTORY_BENCH", "canal-fast")
            ])),
            Mode::Off
        );
        assert_eq!(mode(&env(&[("VICTORY_BACKEND", "d3d12")])), Mode::Off);
        // A scripted run: off unless asked.
        assert_eq!(mode(&env(&[("VICTORY_KEYS", "6:Enter")])), Mode::Off);
        assert_eq!(
            mode(&env(&[
                ("VICTORY_KEYS", "6:Enter"),
                ("VICTORY_PREWARM", "compute")
            ])),
            Mode::Compute
        );
        assert_eq!(mode(&env(&[("VICTORY_RUN_SAVES", "m1-save1")])), Mode::Off);
    }

    #[test]
    fn the_warm_is_asked_for_what_the_mode_needs() {
        let stop = Path::new("s.stop");
        let preset = Path::new("p.txt.gz");
        let record = Path::new("vk-warm.txt");
        assert_eq!(
            warm_args(Mode::Compute, Some(preset), Some(record), stop),
            [
                "warm",
                "--force",
                "--all-compute",
                "--list",
                "p.txt.gz",
                "--stop-file",
                "s.stop"
            ]
        );
        assert_eq!(
            warm_args(Mode::Full, Some(preset), Some(record), stop),
            [
                "warm",
                "--force",
                "--all-compute",
                "--list",
                "p.txt.gz",
                "--list",
                "vk-warm.txt",
                "--stop-file",
                "s.stop"
            ]
        );
        assert_eq!(
            warm_args(Mode::Compute, None, None, stop),
            ["warm", "--force", "--all-compute", "--stop-file", "s.stop"]
        );
        assert_eq!(
            warm_args(Mode::All, Some(preset), Some(record), stop),
            [
                "warm",
                "--force",
                "--all-compute",
                "--all-graphics",
                "--list",
                "p.txt.gz",
                "--list",
                "vk-warm.txt",
                "--stop-file",
                "s.stop"
            ]
        );
        assert_eq!(require(Mode::Compute, true), "full");
        assert_eq!(require(Mode::Full, true), "full");
        assert_eq!(require(Mode::Compute, false), "compute");
        assert_eq!(require(Mode::All, false), "all");
        assert_eq!(require(Mode::All, true), "all");
    }

    #[test]
    fn all_mode_waits_for_everything() {
        assert_eq!(mode(&env(&[("VICTORY_PREWARM", "all")])), Mode::All);
        assert_eq!(mode(&env(&[("VICTORY_PREWARM", " ALL ")])), Mode::All);
        assert_eq!(Mode::All.name(), "all");
        let mut p = Progress::default();
        p.feed("vk made      100/4000 made, core 100/1000");
        assert_eq!(p.target(Mode::All), 4000);
    }

    #[test]
    fn progress_reads_the_warms_lines() {
        let mut p = Progress::default();
        p.feed("vk archive   reading D:\\Games\\shaders.rpf");
        assert_eq!(p.shown(Mode::Compute).0, "Reading the game's shaders...");
        p.feed("vk warm      100/4000 asked or made, pool busy 0 (10.0 s, 10.0/s, ~390 s left)");
        p.feed("vk made      100/4000 made, core 100/1000");
        assert_eq!((p.made, p.total, p.core), (100, 4000, 1000));
        assert_eq!(p.eta_s, Some(390.0));
        assert_eq!(p.target(Mode::Compute), 1000);
        assert_eq!(p.target(Mode::Full), 4000);
        let (text, f) = p.shown(Mode::Compute);
        assert_eq!(f, Some(0.1));
        assert!(
            text.starts_with("100 / 1,000 pipelines (10%), about "),
            "{text}"
        );
        assert!(!p.core_ready);
        p.feed("vk core      ready: the first 1000 pipelines are made and saved (99.0 s)");
        assert!(p.core_ready);
        p.feed("vk warm      records 4000 (broken 0), batches 8 of up to 512, bad 0; 400.0 s");
        assert!(p.ended);
    }

    #[test]
    fn numbers_read_well() {
        assert_eq!(group(1234567), "1,234,567");
        assert_eq!(group(12), "12");
        assert_eq!(eta(42.0), "42 s");
        assert_eq!(eta(61.0), "2 min");
        assert_eq!(eta(3700.0), "1 h 1 min");
    }

    #[test]
    fn a_preset_is_found_beside_the_exe() {
        let dir = crate::warm::test_dir("preset");
        let get = |_: &str| None;
        assert_eq!(preset(dir.path(), &get), None);
        let shaders = dir.path().join("presets").join("shaders");
        std::fs::create_dir_all(&shaders).unwrap();
        std::fs::write(shaders.join("intro-canal-vk.txt"), "c\tcompute:0\n").unwrap();
        assert_eq!(
            preset(dir.path(), &get),
            Some(shaders.join("intro-canal-vk.txt"))
        );
        std::fs::write(shaders.join(PRESETS[0]), b"x").unwrap();
        assert_eq!(preset(dir.path(), &get), Some(shaders.join(PRESETS[0])));
        // The switch wins, if it names a file.
        let mine = dir.path().join("mine.txt");
        std::fs::write(&mine, "x").unwrap();
        let named =
            |k: &str| (k == "VICTORY_PREWARM_LIST").then(|| mine.to_string_lossy().into_owned());
        assert_eq!(preset(dir.path(), &named), Some(mine.clone()));
    }

    #[test]
    fn progress_detects_compute_only_warm_without_saved_psos() {
        let mut p = Progress::default();
        assert!(!p.compute_only_no_psos());
        p.feed(
            "vk check     2400 records: 2400 compute, 0 graphics, 0 created PSOs; 0 unreadable, 0 without a shader",
        );
        assert!(p.compute_only_no_psos());

        let mut with_book = Progress::default();
        with_book.feed(
            "vk check     52400 records: 2400 compute, 0 graphics, 50000 created PSOs; 0 unreadable, 0 without a shader",
        );
        assert!(!with_book.compute_only_no_psos());
    }
}
