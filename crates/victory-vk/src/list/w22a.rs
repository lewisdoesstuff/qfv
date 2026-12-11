//! Wave 22A (`VICTORY_VK_W22A_OPT`, a bitmask; default [`DEFAULT`], `=0` the
//! behaviour before it):
//!
//! - [`ARENA`]: a reused command arena's pool is reset without
//!   `RELEASE_RESOURCES` (the production `release` mode), except after a
//!   large recording and on every [`ARENA_RELEASE_EVERY`]th reuse, so what a
//!   pool holds stays bounded by its recent recordings. Run 2098 (house-pan,
//!   by lap): `vk-arena-reset` 4.45 -> 2.85 ms a frame, release resets
//!   ~58k -> ~8-14k per 10 s, VRAM and commit maxima unchanged, picture
//!   clean.
//!
//! Measured and dropped in the same run (not in this build): eliding title
//! barriers implied by an earlier emitted one (0 elisions in the game: no
//! mid-pass title barrier was implied), and keeping queued value writes
//! past indirect calls that don't read them (the flushes only moved to the
//! next title barrier or segment end: value flushes and `ALL_COMMANDS`
//! barriers unchanged, value pass breaks doubled).
//!
//! The arena reset reads the mask per reset; the bench A/B flips it per lap
//! ([`set_on`]).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

/// Arena resets keep the pool's memory (bounded release). The value is
/// the bit run 2098 measured.
pub const ARENA: u32 = 4;
/// Every bit this build knows.
pub const ALL: u32 = ARENA;
/// The bits on when `VICTORY_VK_W22A_OPT` is unset.
pub const DEFAULT: u32 = ALL;

/// An arena's pool gives its memory back on this reuse count (and after a
/// big recording); the resets between keep it.
pub const ARENA_RELEASE_EVERY: u32 = 8;

/// Not read yet.
const UNREAD: u32 = u32::MAX;
static MASK: AtomicU32 = AtomicU32::new(UNREAD);

/// The mask the environment asks for (`VICTORY_VK_W22A_OPT`: decimal or
/// `0x` hex; unset or unparsable: [`DEFAULT`]).
fn env_mask() -> u32 {
    static M: OnceLock<u32> = OnceLock::new();
    *M.get_or_init(|| {
        let m = std::env::var("VICTORY_VK_W22A_OPT")
            .ok()
            .and_then(|v| parse(&v))
            .unwrap_or(DEFAULT);
        tracing::info!(mask = m, "vk VICTORY_VK_W22A_OPT (Wave 22A arena resets)");
        m
    })
}

fn parse(v: &str) -> Option<u32> {
    let v = v.trim();
    let n = match v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        Some(h) => u32::from_str_radix(h, 16).ok()?,
        None => v.parse::<u32>().ok()?,
    };
    Some(n & ALL)
}

/// The bits on now.
#[inline]
pub fn opt() -> u32 {
    match MASK.load(Ordering::Relaxed) {
        UNREAD => {
            let m = env_mask();
            let _ = MASK.compare_exchange(UNREAD, m, Ordering::Relaxed, Ordering::Relaxed);
            MASK.load(Ordering::Relaxed)
        }
        m => m,
    }
}

/// The bench A/B (`VICTORY_BENCH_AB=VICTORY_VK_W22A_OPT`): on is the
/// environment's mask ([`DEFAULT`] if it asks for none), off is 0.
pub fn set_on(on: bool) {
    let m = if on {
        match env_mask() {
            0 => DEFAULT,
            m => m,
        }
    } else {
        0
    };
    MASK.store(m, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_w22a_mask_parses() {
        assert_eq!(parse("0"), Some(0));
        assert_eq!(parse("4"), Some(ARENA));
        assert_eq!(parse("7"), Some(ARENA), "dropped bits are ignored");
        assert_eq!(parse("0x4"), Some(ARENA));
        assert_eq!(parse(" 3 "), Some(0));
        assert_eq!(parse("on"), None);
    }
}
