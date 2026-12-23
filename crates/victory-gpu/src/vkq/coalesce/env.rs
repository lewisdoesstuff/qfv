//! The switches of the coalescing, read once.

use super::*;

pub(super) struct Env {
    pub(super) cfg: CoalesceConfig,
    pub(super) stall_ns: u64,
    pub(super) idle: bool,
    /// The age of the oldest parked call past which a spinning poll of
    /// a fence with a parked signal flushes.
    pub(super) sig_poll_ns: u64,
}

pub(super) fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

pub(super) fn env() -> &'static Env {
    static ENV: OnceLock<Env> = OnceLock::new();
    ENV.get_or_init(|| {
        let stall_ms = env_u64("VICTORY_VK_ECL_COALESCE_STALL_MS", 20);
        // Without the stall breaker nothing bounds a spin on a parked
        // write: writes flush at their call then, whatever was asked.
        let hold_writes = stall_ms > 0
            && std::env::var("VICTORY_VK_ECL_COALESCE_WRITES").as_deref() != Ok("flush");
        // B1.2: the cap counts calls (1599: ~10 lists a call tripped a
        // cap of 6 lists at every call); lists are a backstop.
        let cfg = CoalesceConfig {
            max_calls: env_u64("VICTORY_VK_ECL_COALESCE_MAX", 8) as usize,
            max_lists: env_u64("VICTORY_VK_ECL_COALESCE_MAX_LISTS", 128) as usize,
            max_age_ns: env_u64("VICTORY_VK_ECL_COALESCE_AGE_US", 2000) * 1000,
            hold_writes,
            park_signals: std::env::var("VICTORY_VK_ECL_COALESCE_SIGNALS").as_deref() != Ok("0"),
            // T1.5: one batch per queue (no `diff_q` flushes).
            per_queue: true,
        };
        let idle = std::env::var("VICTORY_VK_ECL_COALESCE_IDLE").as_deref() == Ok("1");
        let sig_poll_ns = env_u64("VICTORY_VK_ECL_COALESCE_SIG_POLL_US", 0) * 1000;
        tracing::info!(
            max_calls = cfg.max_calls,
            max_lists = cfg.max_lists,
            max_age_us = cfg.max_age_ns / 1000,
            hold_writes,
            park_signals = cfg.park_signals,
            per_queue = cfg.per_queue,
            sig_poll_us = sig_poll_ns / 1000,
            stall_ms,
            idle,
            "vk: ExecuteCommandLists coalescing on"
        );
        Env {
            cfg,
            stall_ns: stall_ms * 1_000_000,
            idle,
            sig_poll_ns,
        }
    })
}

pub(in crate::vkq) fn on() -> bool {
    true
}

/// T2.3 v2 phase B is on (see `pipe::present_on`).
pub(in crate::vkq) fn pipe_present_on() -> bool {
    pipe::present_on()
}

/// The pipe's running totals (`None` with it off).
pub(in crate::vkq) fn pipe_stats() -> Option<victory_vk::pipe::PipeStats> {
    pipe::stats()
}
