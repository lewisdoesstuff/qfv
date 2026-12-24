//! Faults of the title's own that crash or hang it, mended.
//!
//! Each is a race or an unchecked answer that a console seldom meets and a PC,
//! with its other timing, meets more often. The change is the smallest that
//! ends the fault, mostly along a way that the title already has. None changes
//! the picture or the game.
//!
//! | Switch | Fault |
//! |---|---|
//! | `VICTORY_FIX_MIXER_LOCK` | [`mixer_lock`]: the audio mixer keeps a lock for ever |
//! | `VICTORY_FIX_COMP_NULL` | [`comp_null`]: a missing component is read |
//! | `VICTORY_FIX_FRAME_POOL_INIT` | [`frame_pool`]: a frame pool is used before it is there |
//! | `VICTORY_FIX_REFLECT_DOUBLE_FREE` | [`reflect_free`]: reflection buffers are freed twice |
//! | `VICTORY_FIX_RANGE_LOCK` | [`range_lock`]: two threads resize the same range |
//! | `VICTORY_FIX_ELEMENT_POOL` | [`element_pool`]: a full pool traps |
//!
//! All are on ([`ON`]). A fix's own switch (`=0`) leaves it out, and
//! [`GROUP`]`=0` leaves out all that have no switch of their own set.

pub mod comp_null;
pub mod element_pool;
pub mod frame_pool;
pub mod mixer_lock;
pub mod range_lock;
pub mod reflect_free;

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
];

/// Whether `hook` is on though its own switch is not set.
pub(super) fn by_default(hook: &Hook, env: &dyn Fn(&str) -> Option<String>) -> bool {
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
        assert_eq!(fixes.clone().count(), 6);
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
        assert!(ON.iter().all(|n| HOOKS.iter().any(|h| h.name == *n)));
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
