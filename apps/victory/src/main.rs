//! `victory`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod census;
mod dxilq;
mod inspect;
#[cfg(windows)]
mod prewarm;
#[cfg(windows)]
mod replay;
mod run;
mod settings_ini;
mod shader;
mod shader_rank;
mod translate;
mod vk_env;
#[cfg(windows)]
mod warm;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "victory",
    version,
    about = "Run an Xbox Series title natively on Windows"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the configured
    /// game and test-title directories.
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`VICTORY_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
        /// Translate for a host whose waves are MIN-MAX lanes (32-32 for
        /// NVIDIA): as `VICTORY_HOST_WAVE=MAX`, for the census tools.
        #[arg(long, value_name = "MIN-MAX")]
        host_lanes: Option<String>,
        /// Translate only the containers a file lists, one `file@0xOFFSET`
        /// per line as `--list` prints them (the file is matched by name;
        /// anything after the first space is ignored), or `#hash` with the
        /// 16 hex digits a run's log names a container by.
        #[arg(long, value_name = "FILE")]
        only: Option<PathBuf>,
        /// Warm the run's shader cache: a file of shader hashes (the 16
        /// hex digits a run's log names a shader by, anywhere in a line);
        /// the containers with those hashes are translated into the
        /// cache and nothing else is done. Set `VICTORY_HOST_WAVE` and
        /// `VICTORY_VIEW_LIMIT` to what the run's log says of the host (and
        /// `VICTORY_MEMORY_VIEW_LIMIT` under vk: its `memory-limit=`).
        #[arg(long)]
        warm: Option<PathBuf>,
        /// With --warm: translate the shaders every area uses first (those
        /// on a pipeline list, then compute programs, then the systems
        /// every area draws: characters, vehicles, terrain, water, sky,
        /// ...; studio and cutscene programs last), so a run stopped early
        /// has done the part that matters most. On by default;
        /// `--prioritize=false` takes the archive's order. The run's own
        /// record (`vk/vk-warm.txt`) counts as a list when it exists.
        #[arg(
            long,
            default_value_t = true,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_name = "BOOL"
        )]
        prioritize: bool,
        /// With --warm: a pipeline list (a preset, `.txt` or `.txt.gz`, or a
        /// run's `vk-warm.txt`) whose shaders go first, in its order.
        /// May be repeated.
        #[arg(long, value_name = "FILE")]
        priority_list: Vec<PathBuf>,
        /// With --warm: stop where it is (what is translated is in the
        /// cache, the command ends normally) when this file appears.
        #[arg(long, value_name = "FILE")]
        stop_file: Option<PathBuf>,
        /// With --warm: key the translations as a vk run's are (opens the
        /// vk backend first: the card's wave size is part of the key).
        #[arg(long)]
        vk: bool,
    },
    /// Pre-translate every shader into the Vulkan shader cache (alias for
    /// `translate --warm all --vk`, using `shaders.rpf` inside a folder).
    Shaders {
        paths: Vec<PathBuf>,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
        /// Pipeline list whose shaders go first (may be repeated).
        #[arg(long, value_name = "FILE")]
        priority_list: Vec<PathBuf>,
        /// Stop once this file appears (translated shaders stay cached).
        #[arg(long, value_name = "FILE")]
        stop_file: Option<PathBuf>,
    },
    /// DXIL quality of a sample: size, module shape and (with
    /// --time-pipelines) the host driver's pipeline compile time per program.
    Dxilq {
        paths: Vec<PathBuf>,
        /// Containers by the hash run logs name them with (`hash=`), one per
        /// line; anything after the hash is kept as a note.
        #[arg(long, value_name = "FILE")]
        hashes: Option<PathBuf>,
        /// Containers as `translate --list` names them (`file@0xOFFSET`).
        #[arg(long, value_name = "FILE")]
        only: Option<PathBuf>,
        /// Create a pipeline from each program on the real device, one at a
        /// time, and time it (salted so the driver's cache cannot answer).
        #[arg(long)]
        time_pipelines: bool,
        /// Timed creations per program.
        #[arg(long, default_value_t = 1)]
        repeat: u32,
        /// Check each program with dxil.dll's validator.
        #[arg(long)]
        validate: bool,
        /// Write each program's console container (`.console`), translated
        /// container (`.dxil`) and disassembly (`.ll`) here.
        #[arg(long, value_name = "DIR")]
        dump: Option<PathBuf>,
        /// Write the table here instead of to stdout.
        #[arg(long, value_name = "FILE")]
        tsv: Option<PathBuf>,
        /// Worker threads for scanning and translating (default 4).
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory).
        #[arg(long, value_enum, default_value_t = Console::SeriesX)]
        console: Console,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Compile the Vulkan pipelines the last runs recorded
    /// (`vk/vk-warm.txt`) into the driver's pipeline cache, with the game
    /// not running: the next run loads them instead of compiling them in
    /// the world. Refuses while a game is running, unless --out names
    /// another folder.
    Warm {
        /// Fill this pipeline folder instead of the configured one (it
        /// needs a record of its own).
        #[arg(long, value_name = "DIR")]
        out: Option<PathBuf>,
        /// The shader archive to look in for shaders the list names and the
        /// cache lacks (default: shaders.rpf in the game folder).
        #[arg(long, value_name = "FILE")]
        rpf: Option<PathBuf>,
        /// Do not look in the shader archive.
        #[arg(long)]
        no_rpf: bool,
        /// Threads compiling (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
        /// Show what would be made, and stop.
        #[arg(long)]
        dry_run: bool,
        /// Warm the configured folder even though a process named like a
        /// game is running: for when the caller has checked that none of
        /// them is a game (e.g. a `victory translate`, which never opens the
        /// folder).
        #[arg(long)]
        force: bool,
        /// Accepted for the launcher and old scripts: warming is always for
        /// Vulkan.
        #[arg(long)]
        vk: bool,
        /// A pipeline list to compile instead of the runs' record
        /// (vk/vk-warm.txt), e.g. a preset (`.txt` or `.txt.gz`). May be
        /// repeated: the lists are warmed in order, each record once.
        /// Shader containers they name that the cache lacks are taken from
        /// the shader archive (--rpf, default shaders.rpf in the game
        /// folder), then from the game folder's own .exe and .dll files.
        #[arg(long, value_name = "FILE")]
        list: Vec<PathBuf>,
        /// Stop where it is (what is made is saved, the command ends
        /// normally) when this file appears.
        #[arg(long, value_name = "FILE")]
        stop_file: Option<PathBuf>,
        /// How many records at the queue's start are its core: when they are
        /// made the warm says so (`vk core ... ready`) and saves the blob.
        /// Default: the first list's `# core <n>` header (else half that
        /// list), and with --all-compute the compute the game uses.
        #[arg(long, value_name = "N")]
        core: Option<usize>,
        /// Where the further parts of the queue end, each started after the
        /// one before (a child warm: its parent orders the queue).
        #[arg(long, value_name = "N,N", value_delimiter = ',', hide = true)]
        parts: Vec<usize>,
        /// Also every compute shader of the game's archive (shaders.rpf and
        /// the game folder's .exe and .dll files), no list needed: the
        /// compute pipelines are the ones a cold start cannot wait for. The
        /// runs' record (vk/vk-warm.txt) is a list too when it exists. The
        /// compute the game has dispatched (vk/vk-used.txt; else the lists')
        /// comes first and is the core; the rest comes after the recorded
        /// graphics.
        /// With --dry-run, only counts them (saving any the cache lacks).
        #[arg(long)]
        all_compute: bool,
        /// Also every graphics PSO the game has created (the PSO book,
        /// vk/vk-created.txt, which runs fill): their format-free shader
        /// libraries are compiled into the driver's cache, so a pipeline first
        /// drawn in play links from them instead of compiling.
        #[arg(long)]
        all_graphics: bool,
        /// Records a child process warms at most. The pipelines are made in
        /// a child: a driver crash or hang costs that child, the record at
        /// fault is found and goes into vk/warm-bad.txt, and the warm goes on
        /// (and makes only what is left when run again). 0: everything in
        /// this process. Default: the whole queue in one child with
        /// --all-compute or --all-graphics, else 0.
        #[arg(long, value_name = "N")]
        batch: Option<usize>,
        /// Seconds one pipeline may take before the child is ended as hung
        /// (four times the slowest one so far, where that is more).
        #[arg(long, value_name = "S", default_value_t = 180)]
        hang_s: u64,
        /// Write no stamp (a child warm; its parent does).
        #[arg(long, hide = true)]
        no_stamp: bool,
        /// Say what every thread is on (a child warm; its parent reads it).
        #[arg(long, hide = true)]
        journal: bool,
        /// Only say whether the pipeline cache is warm for this exe, its
        /// environment and the card (vk/warm-stamp.txt): `status fresh` (exit
        /// 0) or `status stale` with a `reason` line each (exit 2). Opens no
        /// device.
        #[arg(long)]
        status: bool,
        /// With --status: what must have been warmed: `any` (only the stamp's
        /// exe, translation and card), `compute` (and every compute
        /// pipeline: the default), `full` (and a list's core) or `all` (and
        /// an --all-graphics warm that ended).
        #[arg(long, value_name = "WHAT", default_value = "compute")]
        require: String,
    },
    /// Show the resolved configuration and check it.
    Config,
    /// Run a capture's frames again in a loop on the vk backend, without
    /// the game (`VICTORY_TRACE_OUT` makes one in a game run). Set
    /// `VICTORY_BACKEND=vk`, the run's `VICTORY_CACHE_DIR` and any
    /// `VICTORY_VK_*` switch to compare.
    Replay {
        /// The `.vtrace` file.
        trace: PathBuf,
        /// Passes over the captured frames (a later pass starts again
        /// from the window's start; one pass of a longer capture is the
        /// plain way).
        #[arg(long, default_value_t = 1)]
        loops: u32,
        /// Frames (presents) not measured, from the first: pipelines,
        /// textures and the staging rings warm up there.
        #[arg(long, default_value_t = 10)]
        warm: u32,
        /// Flip into a window never shown.
        #[arg(long)]
        headless: bool,
    },
    /// Whether DLSS (NVIDIA Streamline 2.14.16) can start on Vulkan here:
    /// the library found and its signatures checked, `slInit` for Vulkan,
    /// DLSS's support and the instance and device extensions it needs.
    /// `VICTORY_STREAMLINE_DIR` names the folder to load from first.
    UpscalerCheck {
        /// Also make a Vulkan device with those, hand it to Streamline, ask
        /// the optimal render sizes and run three evaluations on stand-in
        /// images (uses the card: never while a game runs).
        #[arg(long)]
        device: bool,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

fn main() -> Result<()> {
    victory_core::logging::init("info");
    // The audio recorder `run` starts for `VICTORY_AUDIO_CAPTURE`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if victory_hle::modules::audio::capture::child() {
        return Ok(());
    }
    let cli = Cli::parse();
    // The commands that run the title (and `warm`, which warms what a run
    // asks for) take the Vulkan backend by default, see `vk_env`.
    if matches!(
        cli.command,
        Command::Run { .. } | Command::Replay { .. } | Command::Warm { .. }
    ) {
        let series_s = matches!(
            cli.command,
            Command::Run {
                console: Console::SeriesS,
                ..
            }
        );
        vk_env::export_defaults(series_s);
    }
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
            host_lanes,
            only,
            warm,
            prioritize,
            priority_list,
            stop_file,
            vk,
        } => {
            if vk && warm.is_some() {
                // The same defaults a run has (the backend, hardware RT),
                // before anything reads them: they are part of the key.
                vk_env::export_defaults(false);
            }
            // `--host-lanes MIN-MAX`: the most lanes a host wave has
            if let Some(max) = host_lanes
                .as_deref()
                .and_then(|l| l.rsplit('-').next())
                .and_then(|m| m.parse().ok())
            {
                victory_shader::emit::set_host_max_wave(max);
            }
            // `VICTORY_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            if let Some(n) = std::env::var("VICTORY_VIEW_LIMIT")
                .ok()
                .and_then(|v| v.parse().ok())
            {
                victory_shader::emit::set_view_heap_limit(n);
            }
            // `VICTORY_MEMORY_VIEW_LIMIT=<slot>`: the memory path's views clamp to it (vk: the
            // run's last slot, the log's `memory-limit=` in the translation settings)
            if let Some(n) = std::env::var("VICTORY_MEMORY_VIEW_LIMIT")
                .ok()
                .and_then(|v| v.parse().ok())
            {
                victory_shader::emit::set_memory_view_limit(n);
            }
            // `VICTORY_HOST_WAVE=32`: translate as for a GPU whose waves are at most 32 lanes
            if let Some(n) = std::env::var("VICTORY_HOST_WAVE")
                .ok()
                .and_then(|v| v.parse().ok())
            {
                victory_shader::emit::set_host_max_wave(n);
            }
            if let Some(file) = warm {
                return translate::warm(translate::WarmOptions {
                    paths,
                    file,
                    jobs,
                    prioritize,
                    priority_lists: priority_list,
                    stop_file,
                    vk,
                });
            }
            translate::run(paths, validate, pipelines, list, jobs, only)
        }
        Command::Shaders {
            paths,
            jobs,
            priority_list,
            stop_file,
        } => {
            vk_env::export_defaults(false);
            let paths = resolve_shader_paths(default_paths(paths)?);
            let jobs = jobs.or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()));
            translate::warm(translate::WarmOptions {
                paths,
                file: PathBuf::from("all"),
                jobs,
                prioritize: true,
                priority_lists: priority_list,
                stop_file,
                vk: true,
            })
        }
        Command::Dxilq {
            paths,
            hashes,
            only,
            time_pipelines,
            repeat,
            validate,
            dump,
            tsv,
            jobs,
        } => {
            if let Some(n) = std::env::var("VICTORY_VIEW_LIMIT")
                .ok()
                .and_then(|v| v.parse().ok())
            {
                victory_shader::emit::set_view_heap_limit(n);
            }
            // `VICTORY_MEMORY_VIEW_LIMIT=<slot>`: the memory path's views clamp to it (vk: the
            // run's last slot, the log's `memory-limit=` in the translation settings)
            if let Some(n) = std::env::var("VICTORY_MEMORY_VIEW_LIMIT")
                .ok()
                .and_then(|v| v.parse().ok())
            {
                victory_shader::emit::set_memory_view_limit(n);
            }
            if let Some(n) = std::env::var("VICTORY_HOST_WAVE")
                .ok()
                .and_then(|v| v.parse().ok())
            {
                victory_shader::emit::set_host_max_wave(n);
            }
            dxilq::run(dxilq::Options {
                paths,
                hashes,
                only,
                time_pipelines,
                repeat,
                validate,
                dump,
                tsv,
                jobs,
            })
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            title_args: _,
        } => run::run(&exe, unimplemented, strict, execute, console),
        #[cfg(windows)]
        Command::Warm {
            out,
            rpf,
            no_rpf,
            jobs,
            dry_run,
            force,
            vk: _,
            list,
            stop_file,
            core,
            parts,
            all_compute,
            all_graphics,
            batch,
            hang_s,
            no_stamp,
            journal,
            status,
            require,
        } => {
            let Some(require) = victory_gpu::pipeline::warm_stamp::Require::parse(&require) else {
                anyhow::bail!("--require {require}: expected any, compute, full or all");
            };
            let o = warm::Options {
                out,
                rpf,
                no_rpf,
                jobs,
                dry_run,
                force,
                lists: list,
                stop_file,
                core,
                parts,
                all_compute,
                all_graphics,
                batch,
                hang: std::time::Duration::from_secs(hang_s.max(1)),
                no_stamp,
                journal,
                status,
                require,
            };
            if o.status {
                // Exit 2 when stale, for scripts and the launcher.
                let fresh = warm::status(&o)?;
                std::process::exit(if fresh { 0 } else { 2 });
            }
            warm::run(o)
        }
        #[cfg(not(windows))]
        Command::Warm { .. } => anyhow::bail!("victory warm needs Windows"),
        Command::Config => show_config(),
        Command::Replay {
            trace,
            loops,
            warm,
            headless,
        } => replay::run(&trace, loops, warm, headless),
        #[cfg(windows)]
        Command::UpscalerCheck { device } => victory_gpu::streamline::check::run(device)
            .map_err(|why| anyhow::anyhow!("upscaler-check: {why}")),
        #[cfg(not(windows))]
        Command::UpscalerCheck { .. } => anyhow::bail!("victory upscaler-check needs Windows"),
    }
}

fn show_config() -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let status = |p: &Option<PathBuf>| match p {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!(
        "config file : {}",
        cfg.source
            .as_ref()
            .map_or("(none)".into(), |p| p.display().to_string())
    );
    println!("game_dir    : {}", status(&cfg.game_dir));
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for t in &cfg.test_titles {
        println!("test_title  : {}", status(&Some(t.clone())));
    }
    for p in cfg
        .game_dir
        .iter()
        .chain(&cfg.test_titles)
        .chain([&cfg.cache_dir, &cfg.data_dir])
    {
        if let Err(e) = victory_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Paths given on the command line, or the configured game + test titles.
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let cfg = victory_core::Config::load()?;
    let all: Vec<PathBuf> = cfg.game_dir.into_iter().chain(cfg.test_titles).collect();
    anyhow::ensure!(
        !all.is_empty(),
        "no paths given and none configured (see victory.example.toml)"
    );
    Ok(all)
}

/// For `victory shaders <dir>`: when a path is a directory holding
/// `shaders.rpf`, point straight at it instead of scanning every multi-GB
/// archive under `<dir>`.
fn resolve_shader_paths(paths: Vec<PathBuf>) -> Vec<PathBuf> {
    paths
        .into_iter()
        .map(|p| {
            let rpf = p.join("shaders.rpf");
            if p.is_dir() && rpf.is_file() { rpf } else { p }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn shaders_subcommand_parses_and_appears_in_help() {
        let cli = Cli::try_parse_from(["victory", "shaders", r"D:\Games\Title"]).unwrap();
        assert!(matches!(
            cli.command,
            Command::Shaders { ref paths, jobs: None, .. }
                if paths == &[PathBuf::from(r"D:\Games\Title")]
        ));
        let help = Cli::command().render_help().to_string();
        assert!(
            help.lines().any(|l| l.starts_with("  shaders ")),
            "expected top-level `  shaders ` in --help:\n{help}"
        );
    }

    #[test]
    fn resolve_shader_paths_prefers_shaders_rpf_in_directory() {
        let root = std::env::temp_dir().join(format!(
            "victory-shaders-resolve-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let with_rpf = root.join("with");
        let without_rpf = root.join("without");
        std::fs::create_dir_all(&with_rpf).unwrap();
        std::fs::create_dir_all(&without_rpf).unwrap();
        let rpf = with_rpf.join("shaders.rpf");
        std::fs::write(&rpf, b"").unwrap();
        let explicit = root.join("custom.sgd5");
        std::fs::write(&explicit, b"").unwrap();

        let got = resolve_shader_paths(vec![with_rpf, without_rpf.clone(), explicit.clone()]);
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(got, vec![rpf, without_rpf, explicit]);
    }
}
