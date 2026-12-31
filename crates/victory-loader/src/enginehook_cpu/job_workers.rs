//! `policy/pso-queue-workers` from `SavageCore/EngineHook` v3.3.0 (`a0f91fcef`,
//! GPL-3.0-or-later).
//!
//! Raises the worker count of job queue 1 (graphics PSO jobs) in its `.rdata`
//! configuration row from the title's 5 to `clamp(logical - 2, 5, 8)`.
//! Two logical processors are kept off the queue for the draw-list and submit
//! threads; `8` is the build's table bound for worker indices.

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
pub fn worker_count(logical: usize, title: u32, max: u32) -> u32 {
    let wanted = u32::try_from(logical.saturating_sub(KEPT_FREE)).unwrap_or(u32::MAX);
    wanted.clamp(title, max.max(title))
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
    let workers = worker_count(logical, TITLE_WORKERS, MAX_WORKERS);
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
