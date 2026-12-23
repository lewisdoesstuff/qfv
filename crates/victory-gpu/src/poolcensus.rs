//! Diagnostics: the switch and the classes of xmem's census of the title's
//! page mappings (`VICTORY_POOL_CENSUS=1`): how often it maps and unmaps
//! pages, and how many show at more than one address, by the protection the
//! title asked for its reservation.

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_CENSUS").is_some_and(|v| v == "1"))
}

/// The class of a reservation's protection as the title asked it: 0x801
/// (the page pool), 0x8404 (the ring), 0x2404 (64 KiB pages: views), 0x4,
/// anything else (xmem's line names them in this order).
pub(crate) fn class_of(protect: u32) -> usize {
    match protect {
        0x801 => 0,
        0x8404 => 1,
        0x2404 => 2,
        0x4 => 3,
        _ => 4,
    }
}
