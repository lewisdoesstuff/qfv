//! Title binary CPU/GPU hooks ported from `SavageCore/EngineHook` v3.3.0
//! (commit `a0f91fcef682c720306c84bc52eaa7717309973a`, GPL-3.0-or-later).
//!
//! Zero shader changes (no pipeline cache rewarm). Every site compares its exact
//! bytes (and BLAKE3 digest for larger spans) against retail `1.0.2.1` before
//! writing anything, and leaves the title's code untouched if anything differs.
//!
//! **Switches (all default ON; `=0` / `off` / `false` / `no` disables):**
//! - `VICTORY_ENGINEHOOK_CPU=0` turns all 7 hooks off.
//! - `VICTORY_EH_RECORDER_PRIORITY=0` skips raising the 5 recording workers
//!   and the render thread to `THREAD_PRIORITY_HIGHEST` (2) at creation time.
//! - `VICTORY_EH_FIRST_LIST=0` skips moving the ~4 ms RT BVH-build command
//!   list (`kind == 0x4e`) to the front of the recording queue. Note: skipped
//!   automatically when `title_hooks::phase_order` is already installed on
//!   `0x43C_42AC`.
//! - `VICTORY_EH_BATCH_LIST_FILL=0` skips replacing the title's 84-byte masked
//!   8-lane SIMD store loop filling GPU culling batch lists with plain
//!   `vmovdqu`/`vmovd` stores.
//! - `VICTORY_EH_WIDE_CLEAR=0` skips eliding the redundant clear and
//!   tile-sort/shade pass of the effects visibility target when the effect set
//!   is empty.
//! - `VICTORY_EH_RT_GATHER=0` skips replacing the ray-tracing scene
//!   entity→instance walk (`0x3261fd0`, called from `0x16efab6`) with the
//!   64-record block look-ahead walk (with helper thread when >= 12 logical
//!   CPUs and runtime AVX2+FMA / AVX-512 dispatch).
//! - `VICTORY_EH_SOUND_COMMANDS=0` skips expanding the game update's sound
//!   command ring from 2 to 4 buffers.
//! - `VICTORY_EH_JOB_WORKERS=0` skips raising job queue 1 (graphics PSO jobs)
//!   worker count from 5 to `clamp(logical - 2, 5, 8)` (requires `file_handles`
//!   to be installed first so >5 concurrent loading workers do not exhaust the
//!   title's fixed 16-block buffered file-handle pool).

pub mod batch_list_fill;
pub mod file_handles;
pub mod first_list;
pub mod job_workers;
pub mod recorder_priority;
pub mod rt_gather;
pub mod sound_commands;
pub mod wide_clear;

#[cfg(test)]
mod tests;

/// The retail `1.0.2.1` executable BLAKE3 prefix (same as `title_hooks::BUILD`).
pub const BUILD: &str = "b99f876b74d4a77f";

fn is_off(v: &str) -> bool {
    ["0", "off", "false", "no"]
        .iter()
        .any(|o| v.trim().eq_ignore_ascii_case(o))
}

/// Which EngineHook CPU/GPU hooks are enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Enabled {
    pub recorder_priority: bool,
    pub first_list: bool,
    pub batch_list_fill: bool,
    pub wide_clear: bool,
    pub rt_gather: bool,
    pub sound_commands: bool,
    pub job_workers: bool,
}

impl Enabled {
    /// Read from environment variables.
    ///
    /// All seven hooks default ON unless `VICTORY_ENGINEHOOK_CPU=0`, and each
    /// can be disabled individually with `=0`.
    pub fn from_env() -> Option<Self> {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    pub(crate) fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Option<Self> {
        let on = |name: &str| match get(name) {
            Some(v) => {
                let v = v.trim();
                v.is_empty() || !is_off(v)
            }
            None => true,
        };
        if !on("VICTORY_ENGINEHOOK_CPU") {
            return None;
        }
        Some(Self {
            recorder_priority: on("VICTORY_EH_RECORDER_PRIORITY"),
            first_list: on("VICTORY_EH_FIRST_LIST"),
            batch_list_fill: on("VICTORY_EH_BATCH_LIST_FILL"),
            wide_clear: on("VICTORY_EH_WIDE_CLEAR"),
            rt_gather: on("VICTORY_EH_RT_GATHER"),
            sound_commands: on("VICTORY_EH_SOUND_COMMANDS"),
            job_workers: on("VICTORY_EH_JOB_WORKERS"),
        })
    }
}

/// Checks whether the title's `call rel32` instruction at `rva` targets
/// `expected_target`.
pub(crate) fn call_target(rva: usize, bytes: &[u8]) -> Option<usize> {
    if bytes.len() != 5 || bytes[0] != 0xE8 {
        return None;
    }
    let disp = i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]);
    usize::try_from((rva + 5) as i64 + i64::from(disp)).ok()
}

/// Installs the enabled EngineHook CPU/GPU hooks into the mapped title image
/// at `base` (`size` bytes).
///
/// Must be called after `title_hooks::install_asked` so `first_list` can see
/// whether `phase-order` already owns `0x43C_42AC`.
///
/// # Safety
/// The title's image of `size` bytes is mapped at `base`, its imports are bound,
/// and no title thread runs its code yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install_asked(base: usize, size: usize, hash: &str) {
    let Some(enabled) = Enabled::from_env() else {
        tracing::info!("enginehook_cpu: all off (VICTORY_ENGINEHOOK_CPU=0)");
        return;
    };
    if !hash.starts_with(BUILD) {
        tracing::info!("enginehook_cpu: skipped (build mismatch)");
        return;
    }
    let Some(mut arena) = crate::peng_cpu::patch::Arena::near(base, size) else {
        tracing::warn!("enginehook_cpu: no executable memory within rel32 reach; skipped");
        return;
    };

    let mut installed = Vec::new();
    let mut skipped = Vec::new();

    // SAFETY: caller guarantees mapped image and no title threads running yet.
    unsafe {
        if enabled.recorder_priority {
            match recorder_priority::install(base, size, &mut arena) {
                Ok(()) => installed.push("recorder_priority"),
                Err(why) => {
                    tracing::warn!(why, "enginehook_cpu recorder_priority: skipped");
                    skipped.push("recorder_priority");
                }
            }
        }
        if enabled.first_list {
            if crate::title_hooks::installed().contains(&"phase-order") {
                tracing::info!(
                    "enginehook_cpu first_list: skipped (title_hooks phase-order already hooks 0x43c42ac)"
                );
                skipped.push("first_list");
            } else {
                match first_list::install(base, size, &mut arena) {
                    Ok(()) => installed.push("first_list"),
                    Err(why) => {
                        tracing::warn!(why, "enginehook_cpu first_list: skipped");
                        skipped.push("first_list");
                    }
                }
            }
        }
        if enabled.batch_list_fill {
            match batch_list_fill::install(base, size) {
                Ok(()) => installed.push("batch_list_fill"),
                Err(why) => {
                    tracing::warn!(why, "enginehook_cpu batch_list_fill: skipped");
                    skipped.push("batch_list_fill");
                }
            }
        }
        if enabled.wide_clear {
            match wide_clear::install(base, size, &mut arena) {
                Ok(()) => installed.push("wide_clear"),
                Err(why) => {
                    tracing::warn!(why, "enginehook_cpu wide_clear: skipped");
                    skipped.push("wide_clear");
                }
            }
        }
        if enabled.rt_gather {
            match rt_gather::install(base, size, &mut arena) {
                Ok(()) => installed.push("rt_gather"),
                Err(why) => {
                    tracing::warn!(why, "enginehook_cpu rt_gather: skipped");
                    skipped.push("rt_gather");
                }
            }
        }
        if enabled.sound_commands {
            match sound_commands::install(base, size, &mut arena) {
                Ok(()) => installed.push("sound_commands"),
                Err(why) => {
                    tracing::warn!(why, "enginehook_cpu sound_commands: skipped");
                    skipped.push("sound_commands");
                }
            }
        }
        if enabled.job_workers {
            // `file_handles` MUST install before `job_workers` so >5 queue-1
            // workers do not exhaust the title's 16-block buffered file-handle
            // pool (which triggers `int3` at +0x15dbf6a during boot loading).
            match file_handles::install(base, size, &mut arena) {
                Ok(()) => {
                    installed.push("file_handles");
                    match job_workers::install(base, size) {
                        Ok(()) => installed.push("job_workers"),
                        Err(why) => {
                            tracing::warn!(why, "enginehook_cpu job_workers: skipped");
                            skipped.push("job_workers");
                        }
                    }
                }
                Err(why) => {
                    tracing::warn!(
                        why,
                        "enginehook_cpu file_handles: skipped (skipping job_workers too)"
                    );
                    skipped.push("file_handles");
                    skipped.push("job_workers");
                }
            }
        }
    }

    if let Err(why) = arena.seal() {
        tracing::error!(why, "enginehook_cpu: failed to seal trampoline arena");
    }
    tracing::info!(
        ?installed,
        ?skipped,
        ?enabled,
        "enginehook_cpu: installed (SavageCore/EngineHook a0f91fcef, GPL-3.0-or-later)"
    );
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
pub unsafe fn install_asked(_base: usize, _size: usize, _hash: &str) {}
