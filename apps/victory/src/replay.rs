//! `victory replay <file.vtrace>`: runs a capture's frames again in a loop
//! on the vk backend, without the game (`victory_gpu::trace`).

use std::path::Path;

use anyhow::Result;

#[cfg(windows)]
pub fn run(trace: &Path, loops: u32, warm: u32, headless: bool) -> Result<()> {
    use victory_hle::modules::xmem::trace as xt;
    if std::env::var_os("VICTORY_TRACE_OUT").is_some() {
        anyhow::bail!("unset VICTORY_TRACE_OUT: a replay does not capture");
    }
    if std::env::var("VICTORY_BACKEND").as_deref() != Ok("vk") {
        anyhow::bail!(
            "set VICTORY_BACKEND=vk (traces are captured and replayed on the vk backend)"
        );
    }
    // The caches, as `victory run` sets them (shaders, pipelines, and the
    // shader containers the trace names by hash).
    let cfg = victory_core::Config::load()?;
    victory_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    if headless {
        // SAFETY: before any other thread runs.
        unsafe { std::env::set_var("VICTORY_WINDOW_HIDDEN", "1") };
    }
    // `VICTORY_REPLAY_MAX_S` (default 600): the replay ends itself after
    // this long. A shell's `timeout` stops only the Git Bash wrapper, not a
    // native exe (12-08: a replay outlived its timeout and ran beside a
    // measured queue run).
    let max_s = std::env::var("VICTORY_REPLAY_MAX_S")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(600);
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(max_s));
        eprintln!("replay: VICTORY_REPLAY_MAX_S={max_s} reached; exiting");
        std::process::exit(5);
    });
    let opts = victory_gpu::trace::Options {
        loops: loops.max(1),
        warm,
        headless,
    };
    let hooks = victory_gpu::trace::Hooks {
        init: xt::replay_init,
        reserve_guards: xt::reserve_guards,
        release_guard: xt::release_guard,
        xmem_event: xt::replay_event,
        views: xt::replay_views,
        restore_views: xt::restore_views,
        page_mapper: victory_hle::modules::xmem::map_alias,
    };
    let summary = victory_gpu::trace::run_replay(trace, opts, hooks)?;
    if summary.device_lost {
        anyhow::bail!("the device was lost during the replay");
    }
    // The backend's threads and the card's work in flight end with the
    // process (a teardown with them running is not what is measured).
    std::process::exit(0);
}

#[cfg(not(windows))]
pub fn run(_trace: &Path, _loops: u32, _warm: u32, _headless: bool) -> Result<()> {
    anyhow::bail!("replay runs on Windows only")
}
