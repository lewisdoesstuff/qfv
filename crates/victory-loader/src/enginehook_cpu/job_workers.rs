//! `policy/pso-queue-workers` from `SavageCore/EngineHook` v3.3.0 (`a0f91fcef`,
//! GPL-3.0-or-later).
//!
//! Adjusts the worker count of job queue 1 (graphics PSO jobs) in its `.rdata`
//! configuration row from the title's 5:
//! - `logical <= 12` (<= 6 cores): keeps the title's native 5 workers (expanding
//!   to 8 on 6c/12t CPUs causes ~20–25 thread-ms/f of SMT contention, #3243).
//! - `logical == 13..=15`: 6 workers.
//! - `logical >= 16` (8c/16t+): `clamp(logical - 2, 5, 8)` (i.e. 8 workers).
//!
//! `VICTORY_EH_JOB_WORKERS=0` (or `off`/`false`/`no`) disables the hook;
//! `VICTORY_EH_JOB_WORKERS=<n>` (`n >= 2`) overrides the target count (clamped
//! to `5..=8`, the build's table bound for worker indices).

/// 24-byte queue-1 configuration row in `.rdata`:
/// `{priorities, workers, thread priority, pad, affinity list}`.
pub(crate) const ROW_RVA: usize = 0x618_8D40;
pub(crate) const ROW_BYTES: [u8; 24] = [
    0x06, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];
pub(crate) const ROW_BLAKE3: &str =
    "6ae47e971113eab6fd92816cc8d7a0b7e816dbde3def375cfe966520259b82b1";

/// The title's `lea rdx, [rip+rel32]` instruction that passes `ROW_RVA` to
/// queue-1 construction.
pub(crate) const READER_RVA: usize = 0x221_EE85;
pub(crate) const WORKERS_OFFSET: usize = 4;
pub(crate) const TITLE_WORKERS: u32 = 5;
pub(crate) const MAX_WORKERS: u32 = 8;

/// Logical processors kept off queue 1 (draw-list and submit threads).
const KEPT_FREE: usize = 2;

/// `lea rdx, [rip+rel32]` opcode prefix.
const LEA_RDX: [u8; 3] = [0x48, 0x8D, 0x15];

/// Queue-1 worker count for a host with `logical` processors.
///
/// - `<= 12` LPs (<= 6 cores): keeps the title's native count (`title`, 5) to
///   avoid SMT oversubscription (`#3243`).
/// - `13..=15` LPs: 6 workers (clamped to `title..=max`).
/// - `>= 16` LPs (8c/16t+): `(logical - 2).clamp(title, max)`.
pub fn worker_count(logical: usize, title: u32, max: u32) -> u32 {
    let hi = max.max(title);
    let wanted = match logical {
        0..=12 => title,
        13..=15 => 6,
        _ => u32::try_from(logical.saturating_sub(KEPT_FREE)).unwrap_or(u32::MAX),
    };
    wanted.clamp(title, hi)
}

/// Resolves the target queue-1 worker count given host `logical` processors
/// and the optional `VICTORY_EH_JOB_WORKERS` environment value.
///
/// Returns `None` when disabled (`0`/`off`/`false`/`no`), the auto count when
/// unset/empty/boolean-on (`1`/`on`/`true`/`yes`), or the explicit numeric
/// override clamped to `title..=max`.
pub fn resolve_worker_count(
    logical: usize,
    env: Option<&str>,
    title: u32,
    max: u32,
) -> Option<u32> {
    let hi = max.max(title);
    let Some(raw) = env else {
        return Some(worker_count(logical, title, hi));
    };
    let v = raw.trim();
    if v.is_empty()
        || ["1", "on", "true", "yes"]
            .iter()
            .any(|o| v.eq_ignore_ascii_case(o))
    {
        return Some(worker_count(logical, title, hi));
    }
    if ["0", "off", "false", "no"]
        .iter()
        .any(|o| v.eq_ignore_ascii_case(o))
    {
        return None;
    }
    if let Ok(n) = v.parse::<u32>() {
        return Some(n.clamp(title, hi));
    }
    Some(worker_count(logical, title, hi))
}

/// Computes the RVA targeted by a 7-byte `lea rdx, [rip+rel32]` at `rva`.
pub fn lea_target(rva: usize, bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 7 {
        return None;
    }
    let (op, rel) = bytes[..7].split_at(3);
    if op != LEA_RDX {
        return None;
    }
    let rel: [u8; 4] = rel.try_into().ok()?;
    usize::try_from(rva as i64 + 7 + i64::from(i32::from_le_bytes(rel))).ok()
}

/// Verifies both the `.rdata` row (bytes + BLAKE3) and its `lea rdx` reader.
///
/// # Safety
/// `base..base + size` is mapped and readable.
pub unsafe fn verify(base: usize, size: usize) -> Result<(), &'static str> {
    use crate::peng_cpu::patch::{check_blake3, check_bytes};

    // SAFETY: caller guarantees mapped image.
    unsafe {
        check_bytes(base, size, ROW_RVA, &ROW_BYTES)?;
        check_blake3(base, size, ROW_RVA, ROW_RVA + ROW_BYTES.len(), ROW_BLAKE3)?;
    }
    let reader_end = READER_RVA.checked_add(7).ok_or("reader RVA overflow")?;
    if reader_end > size {
        return Err("reader outside image");
    }
    // SAFETY: bounds checked above.
    let reader = unsafe { std::slice::from_raw_parts((base + READER_RVA) as *const u8, 7) };
    if lea_target(READER_RVA, reader) != Some(ROW_RVA) {
        return Err("reader target mismatch");
    }
    Ok(())
}

/// Patches the queue-1 worker count dword in `.rdata` after full verification.
///
/// # Safety
/// The title image of `size` bytes is mapped at `base` and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(base: usize, size: usize) -> Result<(), &'static str> {
    use crate::peng_cpu::patch::write_in_place;

    // SAFETY: caller's promise.
    unsafe { verify(base, size)? };

    let logical = std::thread::available_parallelism()
        .map_err(|_| "failed to query logical processors")?
        .get();
    let env = std::env::var("VICTORY_EH_JOB_WORKERS").ok();
    let Some(workers) = resolve_worker_count(logical, env.as_deref(), TITLE_WORKERS, MAX_WORKERS)
    else {
        tracing::info!(
            title = TITLE_WORKERS,
            logical,
            "enginehook_cpu job_workers: disabled by VICTORY_EH_JOB_WORKERS"
        );
        return Ok(());
    };
    if workers == TITLE_WORKERS {
        tracing::info!(
            title = TITLE_WORKERS,
            logical,
            max = MAX_WORKERS,
            "enginehook_cpu job_workers: kept at title count"
        );
        return Ok(());
    }

    let old = &ROW_BYTES[WORKERS_OFFSET..WORKERS_OFFSET + 4];
    let new = workers.to_le_bytes();
    // SAFETY: verified above; no title thread runs yet.
    unsafe { write_in_place(base, size, ROW_RVA + WORKERS_OFFSET, old, &new)? };
    tracing::info!(
        title = TITLE_WORKERS,
        host = workers,
        logical,
        max = MAX_WORKERS,
        "enginehook_cpu job_workers: queue-1 PSO worker count raised"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_count_caps_six_core_hosts_to_title_native() {
        for lps in [1usize, 4, 6, 7, 8, 10, 12] {
            assert_eq!(
                worker_count(lps, TITLE_WORKERS, MAX_WORKERS),
                5,
                "lps={lps}"
            );
        }
        for lps in [13usize, 14, 15] {
            assert_eq!(
                worker_count(lps, TITLE_WORKERS, MAX_WORKERS),
                6,
                "lps={lps}"
            );
        }
        for lps in [16usize, 24, 32, 64] {
            assert_eq!(
                worker_count(lps, TITLE_WORKERS, MAX_WORKERS),
                8,
                "lps={lps}"
            );
        }
    }

    #[test]
    fn resolve_worker_count_honors_off_and_explicit_overrides() {
        // Auto mode (unset, empty, boolean on).
        assert_eq!(resolve_worker_count(8, None, 5, 8), Some(5));
        assert_eq!(resolve_worker_count(12, None, 5, 8), Some(5));
        assert_eq!(resolve_worker_count(12, Some(""), 5, 8), Some(5));
        assert_eq!(resolve_worker_count(12, Some("1"), 5, 8), Some(5));
        assert_eq!(resolve_worker_count(12, Some("on"), 5, 8), Some(5));
        assert_eq!(resolve_worker_count(16, None, 5, 8), Some(8));
        assert_eq!(resolve_worker_count(16, Some("1"), 5, 8), Some(8));

        // Explicit off.
        for off in ["0", "off", "false", "no", " OFF "] {
            assert_eq!(resolve_worker_count(16, Some(off), 5, 8), None, "{off:?}");
            assert_eq!(resolve_worker_count(12, Some(off), 5, 8), None, "{off:?}");
        }

        // Explicit numeric override works even on <= 12 LPs, clamped to title..=max.
        assert_eq!(resolve_worker_count(12, Some("6"), 5, 8), Some(6));
        assert_eq!(resolve_worker_count(12, Some(" 8 "), 5, 8), Some(8));
        assert_eq!(resolve_worker_count(16, Some("5"), 5, 8), Some(5));
        assert_eq!(resolve_worker_count(12, Some("16"), 5, 8), Some(8));
        assert_eq!(resolve_worker_count(12, Some("3"), 5, 8), Some(5));
    }
}
