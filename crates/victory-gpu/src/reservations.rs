//! Diagnostics: the protection the title asked for each reservation of its
//! memory (console bits included), for the lines that name memory by it
//! (`crate::limiter`'s, and xmem's census of the title's page mappings).

use std::collections::BTreeMap;
use std::sync::RwLock;

/// Start → (end, protection).
struct Reservations(BTreeMap<usize, (usize, u32)>);

static NOTED: RwLock<Reservations> = RwLock::new(Reservations(BTreeMap::new()));

impl Reservations {
    /// A reservation of `[at, at + len)`. The title frees reservations with
    /// the host's own call, unseen: what began inside the new one is gone.
    fn note(&mut self, at: usize, len: usize, protect: u32) {
        let end = at.saturating_add(len);
        let gone: Vec<usize> = self.0.range(at..end).map(|(&s, _)| s).collect();
        for start in gone {
            self.0.remove(&start);
        }
        self.0.insert(at, (end, protect));
    }

    /// The protection asked for the reservation that holds `at` (0: none).
    fn protection_of(&self, at: usize) -> u32 {
        self.0
            .range(..=at)
            .next_back()
            .filter(|(_, (end, _))| at < *end)
            .map_or(0, |(_, (_, protect))| *protect)
    }
}

/// The title reserved `[at, at + len)` with `protect`
/// (`watch::title_memory_reserved`).
pub(crate) fn note(at: usize, len: usize, protect: u32) {
    NOTED
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .note(at, len, protect);
}

/// The protection the title asked for the reservation that holds `at` (0:
/// none is known).
pub(crate) fn protection_of(at: usize) -> u32 {
    NOTED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .protection_of(at)
}

/// Whether xmem's census of the title's page mappings is on
/// (`VICTORY_POOL_CENSUS=1`): how often the title maps and unmaps pages, and
/// how many show at more than one address, by [`class_of`].
pub(crate) fn census_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_CENSUS").is_some_and(|v| v == "1"))
}

/// The census's class of the reservation that holds `at`: 0x801 (the page
/// pool), 0x8404 (the ring), 0x2404 (64 KiB pages: views), 0x4, anything
/// else (xmem's line names them in this order).
pub(crate) fn class_of(at: usize) -> usize {
    match protection_of(at) {
        0x801 => 0,
        0x8404 => 1,
        0x2404 => 2,
        0x4 => 3,
        _ => 4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_has_the_protection_of_the_newest_reservation_there() {
        let mut r = Reservations(BTreeMap::new());
        r.note(0x1000, 0x1000, 0x2004);
        r.note(0x3000, 0x1000, 0x8404);
        assert_eq!(r.protection_of(0xfff), 0);
        assert_eq!(r.protection_of(0x1000), 0x2004);
        assert_eq!(r.protection_of(0x1fff), 0x2004);
        assert_eq!(r.protection_of(0x2000), 0, "between them");
        assert_eq!(r.protection_of(0x3800), 0x8404);
        // A larger one where both were: neither is left inside it.
        r.note(0x0, 0x8000, 0x4);
        assert_eq!(r.protection_of(0x1000), 0x4);
        assert_eq!(r.protection_of(0x3800), 0x4);
        r.note(0x7000, usize::MAX, 0x801);
        assert_eq!(r.protection_of(usize::MAX - 1), 0x801);
    }
}
