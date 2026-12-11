//! How the switches that are on by default read their variable, in one
//! place to test (base29: `VICTORY_ASYNC_SUBMIT`, `VICTORY_ASYNC_PRESENT`,
//! `VICTORY_QUEUE2`, `VICTORY_CARD_REHASH_RUNS`, `VICTORY_LEVELS_ON_DEMAND`;
//! run 215 against 207/208: 128.5 ms a usual frame against 162 and 154.5).
//! Each is turned off with `0`.

/// An on/off switch that is on by default: on unless its value is `0`.
pub(crate) fn on_unless_0(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v != "0")
}
