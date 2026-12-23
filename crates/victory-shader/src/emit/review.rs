//! On/off switches for the translator-review items (`victory-notes/translator-review/REPORT.md`,
//! `victory-notes/xlate/REPORT.md`). Each is part of the translation (`TRANSLATION_SWITCHES`):
//!
//! - `VICTORY_GUARD_FAULTS` (#8): a lookup of title memory by address writes the page it found
//!   without a copy to the fault list behind a branch on that, instead of every lane writing the
//!   list's sink dword (`lower/memory.rs`).
//! - `VICTORY_PRUNE_ROOTS` (#5): root views whose every use the clean-up removed are not
//!   declared, so the host binds nothing for them (`shader.rs`; the stride table `t255`).
//! - `VICTORY_WIDE_SCALAR_LOADS` (#2a): `s_buffer_load_dwordx{2,4,8,16}` from a raw view as
//!   loads of up to four dwords instead of one load per dword (`lower/wide_loads.rs`).
//! - `VICTORY_MESH_COUNTS` (#1): mesh programs pass the counts of their own allocation request
//!   to `SetMeshOutputCounts` instead of the declared maxima (`lower/mesh_counts.rs`).
//!
//! `0`, `off` or `false` turns one off; any other value turns it on; unset is its default.

/// One review item's switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::emit) enum Item {
    GuardFaults = 0,
    PruneRoots = 1,
    WideScalarLoads = 2,
    MeshCounts = 3,
}

const ITEMS: usize = 4;

/// Each item's environment variable and its value when that is unset.
const SWITCHES: [(&str, bool); ITEMS] = [
    ("VICTORY_GUARD_FAULTS", true),
    ("VICTORY_PRUNE_ROOTS", true),
    ("VICTORY_WIDE_SCALAR_LOADS", true),
    ("VICTORY_MESH_COUNTS", true),
];

#[cfg(test)]
thread_local! {
    /// Tests: these values whatever the environment says.
    static TEST: std::cell::Cell<[Option<bool>; ITEMS]> =
        const { std::cell::Cell::new([None; ITEMS]) };
}

/// Tests: `item` set to `on` (or the environment's, `None`) on this thread until the guard
/// drops.
#[cfg(all(test, windows))]
pub(in crate::emit) fn test_set(item: Item, on: Option<bool>) -> TestGuard {
    let was = TEST.get();
    let mut now = was;
    now[item as usize] = on;
    TEST.set(now);
    TestGuard(was)
}

#[cfg(all(test, windows))]
pub(in crate::emit) struct TestGuard([Option<bool>; ITEMS]);

#[cfg(all(test, windows))]
impl Drop for TestGuard {
    fn drop(&mut self) {
        TEST.set(self.0);
    }
}

/// Whether `item` is on in this process.
pub(in crate::emit) fn on(item: Item) -> bool {
    #[cfg(test)]
    if let Some(v) = TEST.get()[item as usize] {
        return v;
    }
    static READ: std::sync::OnceLock<[bool; ITEMS]> = std::sync::OnceLock::new();
    READ.get_or_init(|| {
        SWITCHES.map(|(name, default)| parse(std::env::var(name).ok().as_deref(), default))
    })[item as usize]
}

/// A switch's value. Pure, for testing.
fn parse(value: Option<&str>, default: bool) -> bool {
    match value.map(str::trim) {
        None | Some("") => default,
        Some(v) => !matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false"),
    }
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn the_review_switches_read_their_values() {
        for default in [false, true] {
            assert_eq!(parse(None, default), default);
            assert_eq!(parse(Some(" "), default), default);
            assert!(!parse(Some("0"), default));
            assert!(!parse(Some("off"), default));
            assert!(!parse(Some("False"), default));
            assert!(parse(Some("1"), default));
            assert!(parse(Some("on"), default));
        }
    }
}
