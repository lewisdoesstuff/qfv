//! Work a host list asks for again with nothing changed in between, done
//! once (after Belobug's romainhedouin PRs #25, #28, #29 and #33/#24, ported
//! as ideas: our lists, steps and preludes differ from theirs).
//!
//! - `VICTORY_GPU_WRITE_ONCE` (on; `=0` off): a range shaders write is
//!   declared to the list once until the title next writes memory in the
//!   list's steps (Belobug dd799aad). A repeat changed nothing but the time
//!   of a flush: `Shadow::writing` already returns early on a range it holds,
//!   and the flush it would have done runs at the next one of all, before
//!   the list runs. The submission's walks over the declared ranges find
//!   unique ones with a set, not a scan.
//! - `VICTORY_FILL_ONCE` (on; `=0` off): a constant buffer the host cannot
//!   read in place (not 256-byte aligned) is copied into the list's upload
//!   memory once per source and length until a step writes title memory;
//!   later asks get the same upload memory, which holds the same bytes
//!   (Belobug 84ea9c12, which does it for root constant buffers; here for
//!   table constant buffers too, 12,000 a frame in run 207).
//! - `VICTORY_PIPELINE_KEEP_ONCE` (on; `=0` off): a pipeline the list binds
//!   again is not queried and kept again (Belobug 92d353f8).
//! - `VICTORY_CLAMP_BIND_ONCE` (on; `=0` off): the hoisted clamps of one
//!   prelude bind their root signature, pipeline and budget once: only they
//!   record compute state in the prelude (Belobug ab5ece8f).
//! - `VICTORY_TABLE_HASH_QUICK` (on; `=0` off): a table made afresh is found
//!   by an XXH3 of its records, which are then compared word for word,
//!   instead of by a SipHash over them alone (Belobug b41f3f3f).

use std::sync::OnceLock;

fn on_unless_zero(name: &str, cell: &'static OnceLock<bool>) -> bool {
    *cell.get_or_init(|| {
        let on = std::env::var_os(name).is_none_or(|v| v != "0");
        tracing::info!("{name}: {}", if on { "on" } else { "off" });
        on
    })
}

/// `VICTORY_GPU_WRITE_ONCE`.
pub(crate) fn gpu_write() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    on_unless_zero("VICTORY_GPU_WRITE_ONCE", &ON)
}

/// `VICTORY_FILL_ONCE`.
pub(crate) fn fill() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    on_unless_zero("VICTORY_FILL_ONCE", &ON)
}

/// `VICTORY_PIPELINE_KEEP_ONCE`.
pub(crate) fn pipeline() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    on_unless_zero("VICTORY_PIPELINE_KEEP_ONCE", &ON)
}

/// `VICTORY_CLAMP_BIND_ONCE`.
pub(crate) fn clamp_bind() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    on_unless_zero("VICTORY_CLAMP_BIND_ONCE", &ON)
}

/// `VICTORY_TABLE_HASH_QUICK`.
pub(crate) fn table_hash() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    on_unless_zero("VICTORY_TABLE_HASH_QUICK", &ON)
}
