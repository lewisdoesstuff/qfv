//! Indirect dispatches wider than the host runs. A console dispatch may ask
//! for more than 65,535 groups in x (the title's indirect lighting asks for
//! about 77,500, a few per screen tile); a host dispatch runs at most that
//! many per dimension. So the host runs such a dispatch in parts
//! (`victory-gpu`'s `indirect_split`), each part a dispatch of at most
//! 65,535 groups whose first group in x is a user-data dword the host sets
//! with the part ([`super::USER_GROUP_BASE`], 0 for a direct dispatch): a
//! translated compute program adds that dword to its group id x, so every
//! part's groups see the ids they have on the console.
//!
//! `VICTORY_INDIRECT_SPLIT=0` leaves it out: group ids are the host's, and
//! the groups past 65,535 do not run (the argument clamp cuts them).

/// Whether translated compute programs take their first group in x from the
/// host (`VICTORY_INDIRECT_SPLIT`, on unless `0`). Part of the translation:
/// the shader cache keys on it.
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_INDIRECT_SPLIT").map_or(true, |v| v.trim() != "0"))
}
