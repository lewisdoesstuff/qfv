//! Faults of the title's own, mended.
//!
//! The first six crash or hang it. Each is a race or an unchecked answer that a
//! console seldom meets and a PC, with its other timing, meets more often. The
//! change is the smallest that ends the fault, mostly along a way that the title
//! already has. None changes the picture or the game.
//!
//! [`highlight_masks`] is a fault of a pairing that no console has (a Series
//! S with the title's own upscaler); it changes the picture too.
//!
//! The last four are faults of its weather, on a console too. They do change
//! the picture: that is what they are for. A benchmark compares pictures and
//! frame times with those of other builds, so [`NOT_IN_A_BENCH`] names those
//! that change which weather there is; `VICTORY_BENCH` leaves them out unless
//! their own switch asks for them.
//!
//! | Switch | Fault |
//! |---|---|
//! | `VICTORY_FIX_MIXER_LOCK` | [`mixer_lock`]: the audio mixer keeps a lock for ever |
//! | `VICTORY_FIX_COMP_NULL` | [`comp_null`]: a missing component is read |
//! | `VICTORY_FIX_FRAME_POOL_INIT` | [`frame_pool`]: a frame pool is used before it is there |
//! | `VICTORY_FIX_REFLECT_DOUBLE_FREE` | [`reflect_free`]: reflection buffers are freed twice |
//! | `VICTORY_FIX_RANGE_LOCK` | [`range_lock`]: two threads resize the same range |
//! | `VICTORY_FIX_ELEMENT_POOL` | [`element_pool`]: a full pool traps |
//! | `VICTORY_FIX_HIGHLIGHT_MASKS` | [`highlight_masks`]: a Series S's highlight masks are never filled under the own upscaler |
//! | `VICTORY_FIX_WEATHER` | [`weather`]: a forced weather does not let go |
//! | `VICTORY_FIX_RAIN` | [`rain`]: rain types of the seasons without rain |
//! | `VICTORY_FIX_SEASON_SYNC` | [`season`]: a season that stays behind the story |
//! | `VICTORY_FIX_RAIN_RANGE` | [`rain_range`]: a height map read with the next frame's range |
//! | `VICTORY_FIX_CULL_AREA` | [`cull_area`]: the cull area's far corners computed in double precision |
//!
//! All are on ([`ON`]). A fix's own switch (`=0`) leaves it out, and
//! [`GROUP`]`=0` leaves out all that have no switch of their own set.

pub mod comp_null;
pub mod cull_area;
pub mod element_pool;
pub mod frame_pool;
pub mod highlight_masks;
pub mod mixer_lock;
pub mod rain;
pub mod rain_range;
pub mod range_lock;
pub mod reflect_free;
pub mod season;
pub mod weather;
mod weather_update;

use super::{Class, Hook, is_off};

/// The switch for all fixes.
const GROUP: &str = "VICTORY_TITLE_FIXES";

/// The names of hooks that are on without a switch: the fixes, and the
/// streaming budget, which does nothing until card memory stays spilled.
const ON: &[&str] = &[
    "vram-budget",
    "mixer-lock",
    "comp-null",
    "frame-pool-init",
    "reflect-double-free",
    "range-lock",
    "element-pool",
    "highlight-masks",
    "weather",
    "rain",
    "rain-range",
    "season-sync",
    "cull-area",
];

/// Set to a route's file, it runs a benchmark.
const BENCH: &str = "VICTORY_BENCH";

/// The fixes that a benchmark goes without unless their own switch is set.
const NOT_IN_A_BENCH: &[&str] = &["weather", "rain", "season-sync"];

/// Whether `hook` is on though its own switch is not set.
pub(super) fn by_default(hook: &Hook, env: &dyn Fn(&str) -> Option<String>) -> bool {
    if NOT_IN_A_BENCH.contains(&hook.name) && env(BENCH).is_some() {
        return false;
    }
    match env(GROUP) {
        Some(v) if hook.class == Class::Fix => !is_off(&v),
        _ => ON.contains(&hook.name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heap_feed_hook::KIND_EXIT;
    use crate::title_hooks::{HOOKS, asked};

    #[test]
    fn the_group_asks_for_every_fix_and_for_nothing_else() {
        let ask = |hook: &Hook, env: &[(&str, &str)]| {
            asked(hook, &|n| {
                let v = env.iter().find(|(k, _)| *k == n)?;
                Some(v.1.to_owned())
            })
            .is_some()
        };
        let fixes = HOOKS.iter().filter(|h| h.class == Class::Fix);
        assert_eq!(fixes.clone().count(), 12);
        // The speed hooks have a switch of their own: out of the way.
        let speed_off = ("VICTORY_TITLE_HOOKS", "0");
        for h in HOOKS {
            let (fix, on) = (h.class == Class::Fix, ON.contains(&h.name));
            let asked = |env: &[(&str, &str)]| ask(h, &[env, &[speed_off]].concat());
            assert_eq!(asked(&[(GROUP, "1")]), fix || on, "{}", h.name);
            assert_eq!(asked(&[(GROUP, "0")]), !fix && on, "{}", h.name);
            assert_eq!(asked(&[]), on, "{}", h.name);
            assert!(!asked(&[(h.switch, "0")]), "{}", h.name);
            // One mends a race but goes with the parity hooks' group.
            let named_fix = fix || h.name == "shared-table-race";
            assert_eq!(
                h.switch.starts_with("VICTORY_FIX_"),
                named_fix,
                "{}",
                h.name
            );
            // The speed hooks' switch says nothing of a fix.
            assert!(!fix || ask(h, &[("VICTORY_TITLE_HOOKS", "1")]) == on);
        }
        for h in fixes {
            assert!(!ask(h, &[(GROUP, "1"), (h.switch, "0")]), "{}", h.name);
        }
    }

    #[test]
    fn every_default_names_a_hook() {
        let mut names = ON.iter().chain(NOT_IN_A_BENCH);
        assert!(names.all(|n| HOOKS.iter().any(|h| h.name == *n)));
    }

    #[test]
    fn a_benchmark_keeps_its_weather_unless_told_otherwise() {
        let ask = |name: &str, env: &[(&str, &str)]| {
            let hook = HOOKS.iter().find(|h| h.name == name).unwrap();
            let read = |n: &str| Some(env.iter().find(|(k, _)| *k == n)?.1.to_owned());
            asked(hook, &read).is_some()
        };
        let bench = (BENCH, "routes/house.txt");
        for (name, switch) in [
            ("weather", "VICTORY_FIX_WEATHER"),
            ("rain", "VICTORY_FIX_RAIN"),
            ("season-sync", "VICTORY_FIX_SEASON_SYNC"),
        ] {
            assert!(ask(name, &[]));
            assert!(!ask(name, &[bench]));
            // The group is not the fix's own switch.
            assert!(!ask(name, &[bench, (GROUP, "1")]));
            assert!(ask(name, &[bench, (switch, "1")]));
            assert!(ask(name, &[bench, (switch, "1"), (GROUP, "0")]));
            assert!(!ask(name, &[bench, (switch, "0")]));
            assert!(!ask(name, &[(switch, "0")]));
        }
        // Each by its own switch only.
        assert!(!ask("rain", &[bench, ("VICTORY_FIX_WEATHER", "1")]));
        assert!(!ask("weather", &[bench, ("VICTORY_FIX_RAIN", "1")]));
        // The others are as without a benchmark.
        for name in ON.iter().filter(|n| !NOT_IN_A_BENCH.contains(n)) {
            assert!(ask(name, &[bench]), "{name}");
        }
        assert!(!ask("rain-range", &[("VICTORY_FIX_RAIN_RANGE", "0")]));
    }

    /// The heap feed writes over the end of the same function.
    #[test]
    fn the_frame_pool_fix_and_the_heap_feed_share_no_byte() {
        let feed = KIND_EXIT.at..KIND_EXIT.at + KIND_EXIT.bytes.len();
        for (at, len) in frame_pool::places() {
            assert!(at + len <= feed.start || at >= feed.end, "+{at:#x}");
        }
    }
}
