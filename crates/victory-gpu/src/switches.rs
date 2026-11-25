//! How the switches that are on by default read their variable, in one
//! place to test (base29: `VICTORY_ASYNC_SUBMIT`, `VICTORY_ASYNC_PRESENT`,
//! `VICTORY_QUEUE2`, `VICTORY_CARD_REHASH_RUNS`, `VICTORY_LEVELS_ON_DEMAND`;
//! run 215 against 207/208: 128.5 ms a usual frame against 162 and 154.5).
//! Each is turned off with `0`.

/// An on/off switch that is on by default: on unless its value is `0`.
pub(crate) fn on_unless_0(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v != "0")
}

/// A switch that is on by default and has a mode taking turns: 0 for `0`,
/// 2 for `alt` (twenty seconds with, twenty without), else 1.
pub(crate) fn mode_unless_0(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some("0") => 0,
        Some("alt") => 2,
        _ => 1,
    }
}

/// `VICTORY_QUEUE2`'s bits: fetches (1) by default, `0` off, else the sum
/// given (an unreadable value keeps the default).
pub(crate) fn queue2_bits(value: Option<&str>) -> u32 {
    value.map_or(1, |v| v.trim().parse::<u32>().map_or(1, |n| n & 3))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    /// Every default-on switch reads as on when unset or set to anything
    /// but `0`, and off with `0`.
    #[test]
    fn the_switches_read_as_on_unless_0() {
        assert!(on_unless_0(None));
        assert!(on_unless_0(Some(OsStr::new("1"))));
        assert!(on_unless_0(Some(OsStr::new("yes"))));
        assert!(!on_unless_0(Some(OsStr::new("0"))));

        assert_eq!(mode_unless_0(None), 1);
        assert_eq!(mode_unless_0(Some("1")), 1);
        assert_eq!(mode_unless_0(Some("alt")), 2);
        assert_eq!(mode_unless_0(Some("0")), 0);
        assert_eq!(mode_unless_0(Some(" 0 ")), 0);

        assert_eq!(queue2_bits(None), 1);
        assert_eq!(queue2_bits(Some("0")), 0);
        assert_eq!(queue2_bits(Some("1")), 1);
        assert_eq!(queue2_bits(Some("3")), 3);
        assert_eq!(queue2_bits(Some("7")), 3);
        assert_eq!(queue2_bits(Some("x")), 1);
    }
}
