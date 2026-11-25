//! Large descriptor tables made once for every length shaders read them to
//! (Belobug df71546, `VICTORY_LARGE_TABLES=1`; off by default).
//!
//! A table a draw needs made afresh in the dynamic slots is made for the
//! entries its shader reads. Shaders read the same large table (a material
//! table of hundreds of entries) to many lengths, and each length was a
//! table of its own: on Belobug's AMD host a heavy frame ran 2^19 slots out
//! and the draws whose tables were not made were dropped. Here a table of
//! [`LARGE`] entries or more is made to the longest length seen for it, and
//! a shader that reads fewer entries of the same records takes the same
//! slots.
//!
//! shortcut: a shader that indexes past the entries it names (descriptor
//! arrays) may find another draw's records past them in a shared table.
//! No run of ours has refused a table yet (runs 121-135: 0 refused), so
//! this stays off until one does.

/// Tables of this many entries or more are shared.
pub(crate) const LARGE: u32 = 64;

/// Whether large tables are shared (`VICTORY_LARGE_TABLES=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LARGE_TABLES").is_some_and(|v| v == "1"))
}

/// The length to make `table` to, now asked for `n` entries: the longest
/// asked for so far, if `fits` says a table that long can be made, else `n`.
pub(crate) fn longest(table: u64, n: u32, fits: impl Fn(u32) -> bool) -> u32 {
    static LONGEST: std::sync::Mutex<Option<std::collections::HashMap<u64, u32>>> =
        std::sync::Mutex::new(None);
    let mut all = LONGEST.lock().unwrap_or_else(|e| e.into_inner());
    let most = all.get_or_insert_default().entry(table).or_insert(n);
    *most = (*most).max(n);
    if fits(*most) { *most } else { n }
}

/// Of the tables `made` from a table (records, first slot), the first slot
/// of one whose records begin with `read`.
pub(crate) fn shared(made: &[(Vec<[u32; 3]>, u32)], read: &[[u32; 3]]) -> Option<u32> {
    made.iter()
        .find(|(records, _)| records.len() >= read.len() && records[..read.len()] == *read)
        .map(|&(_, first)| first)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table is made to the longest length asked for, once it is known,
    /// unless that length does not fit.
    #[test]
    fn a_table_is_made_to_its_longest_length() {
        let table = 0x7777_0000_0000;
        assert_eq!(longest(table, 100, |_| true), 100);
        assert_eq!(longest(table, 300, |_| true), 300);
        assert_eq!(longest(table, 80, |_| true), 300);
        assert_eq!(longest(table, 80, |most| most < 200), 80);
        assert_eq!(longest(table + 32, 70, |_| true), 70);
    }

    /// A shorter read of the same records shares a made table; one whose
    /// records differ in what it reads, or that reads past it, does not.
    #[test]
    fn shorter_reads_of_the_same_records_share_a_table() {
        let records: Vec<[u32; 3]> = (0..200).map(|k| [1, k, k * 7]).collect();
        let made = vec![(records.clone(), 4096)];
        assert_eq!(shared(&made, &records[..64]), Some(4096));
        assert_eq!(shared(&made, &records), Some(4096));
        let mut other = records[..100].to_vec();
        other[99][2] ^= 1;
        assert_eq!(shared(&made, &other), None);
        // A difference past what a shader reads does not matter.
        assert_eq!(shared(&made, &other[..99]), Some(4096));
        let longer: Vec<[u32; 3]> = (0..201).map(|k| [1, k, k * 7]).collect();
        assert_eq!(shared(&made, &longer), None);
    }
}
