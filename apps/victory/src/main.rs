//! `victory`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod census;
mod dxilq;
mod inspect;
#[cfg(windows)]
mod library;
mod replay;
mod run;
mod shader;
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
    /// Compile the host pipelines the last runs used into the pipeline
    /// library, with the game not running: the next run loads them
    /// instead of compiling them in the world. Reads the early list and
    /// the records runs of this build write beside it (compute pipelines
    /// without a record are looked for in the game's shader archive), and
    /// skips pipelines already in the library. Refuses while a game is
    /// running, unless --out names another folder.
    Warm {
        /// Fill this pipeline folder instead of the configured one (it
        /// needs an early list and records of its own).
        #[arg(long, value_name = "DIR")]
        out: Option<PathBuf>,
        /// The shader archive to look in for compute pipelines with no
        /// record (default: shaders.rpf in the game folder).
        #[arg(long, value_name = "FILE")]
        rpf: Option<PathBuf>,
        /// Do not look in the shader archive.
        #[arg(long)]
        no_rpf: bool,
        /// Threads compiling (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
        /// Make at most this many pipelines (compute first).
        #[arg(long)]
        limit: Option<usize>,
        /// Make only compute pipelines.
        #[arg(long)]
        compute_only: bool,
        /// Show what would be made, and stop.
        #[arg(long)]
        dry_run: bool,
        /// Translate what would be made and check each pipeline's root
        /// signature fits D3D12's 64 dwords (fails if one does not); compile
        /// nothing.
        #[arg(long)]
        check_roots: bool,
        /// Save the library this often while compiling, in minutes (and
        /// at the end).
        #[arg(long, default_value_t = 5)]
        save_minutes: u64,
        /// Warm the configured library even though a process named like a
        /// game is running: for when the caller has checked that none of
        /// them is a game (e.g. a `victory translate`, which never opens the
        /// library).
        #[arg(long)]
        force: bool,
        /// Compile the vk pipelines the last vk runs recorded (vk/vk-warm.txt)
        /// into the vk driver's blob instead of the D3D12 library.
        #[arg(long)]
        vk: bool,
        /// With --vk: the pipeline list to compile instead of the runs'
        /// record (vk/vk-warm.txt), e.g. a preset (`.txt` or `.txt.gz`).
        /// Shader containers it names that the cache lacks are taken from
        /// the shader archive (--rpf, default shaders.rpf in the game
        /// folder), then from the game folder's own .exe and .dll files.
        #[arg(long, value_name = "FILE", requires = "vk")]
        list: Option<PathBuf>,
    },
    /// The host pipeline library on disk: its files, moving the old
    /// single file into shards, and timing saves.
    Library {
        #[command(subcommand)]
        what: LibraryCommand,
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
}

#[derive(Subcommand)]
enum LibraryCommand {
    /// List the library's files (shards by generation, the old single
    /// file) and their sizes.
    Info {
        /// Another pipeline folder than the configured one.
        #[arg(long, value_name = "DIR")]
        out: Option<PathBuf>,
    },
    /// Move every recorded pipeline from the old single library file
    /// (host-pipelines.bin) into the shards, compiling nothing: as `victory
    /// warm`, which also moves what it finds there, without the compiling.
    /// Refuses while a game is running, unless --out names another folder.
    Split {
        /// Another pipeline folder than the configured one.
        #[arg(long, value_name = "DIR")]
        out: Option<PathBuf>,
        /// The shader archive to look in for compute pipelines with no
        /// record (default: shaders.rpf in the game folder).
        #[arg(long, value_name = "FILE")]
        rpf: Option<PathBuf>,
        /// Do not look in the shader archive.
        #[arg(long)]
        no_rpf: bool,
        /// Threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
        /// As `victory warm --force`.
        #[arg(long)]
        force: bool,
    },
    /// Rename the old single library file to *.retired, so that runs of
    /// this build no longer read it (after `split`). Pipelines it holds
    /// with no record are then compiled again when a run needs them, and
    /// builds from before the shards start without it. Refuses while a game
    /// is running or any process has the file open.
    Retire {
        /// Another pipeline folder than the configured one.
        #[arg(long, value_name = "DIR")]
        out: Option<PathBuf>,
    },
    /// Time a save of the old single file and of each shard, in a copy of
    /// the pipeline folder (--out, required: files are written there).
    Bench {
        #[arg(long, value_name = "DIR")]
        out: PathBuf,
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
        vk_env::export_defaults();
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
        } => {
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
                return translate::warm(paths, &file, jobs);
            }
            translate::run(paths, validate, pipelines, list, jobs, only)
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
            limit,
            compute_only,
            dry_run,
            check_roots,
            save_minutes,
            force,
            vk,
            list,
        } => warm::run(warm::Options {
            out,
            rpf,
            no_rpf,
            jobs,
            limit,
            compute_only,
            dry_run,
            check_roots,
            save_minutes,
            force,
            promote_only: false,
            vk,
            list,
        }),
        #[cfg(not(windows))]
        Command::Warm { .. } => anyhow::bail!("victory warm needs Windows (host D3D12)"),
        #[cfg(windows)]
        Command::Library { what } => library::run(what),
        #[cfg(not(windows))]
        Command::Library { .. } => anyhow::bail!("victory library needs Windows (host D3D12)"),
        Command::Config => show_config(),
        Command::Replay {
            trace,
            loops,
            warm,
            headless,
        } => replay::run(&trace, loops, warm, headless),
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
