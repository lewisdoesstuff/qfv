//! The frame's internal render resolution, for the stats overlay's `RES`
//! line (the title scales its resolution dynamically and the presented
//! surface is fixed: 4 K reported, ~1080p to 1440p drawn).
//!
//! Under vk each list's side counts the draws it records under the viewport
//! and depth target in force (a plain `u32` bump a draw) and gives the
//! count to the table here when the viewport or the targets change and when
//! the list closes: a few atomic adds a pass, none a draw, no lock. The
//! present takes the frame's winner (`presented`): the widescreen viewport
//! of at least [`MIN_WIDTH`] pixels with a depth target that took the most
//! draws, so shadow maps (square), cube faces and small passes do not win.
//! The table is shared by every recording thread; a thread that adds while
//! the present clears may put a few draws under the wrong size, which at
//! one frame in many is noise, not a fault.

// (Only the vk lists and the flip feed it; a build without vk reads zeros.)
#![cfg_attr(not(feature = "vk"), allow(dead_code))]

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Sizes told apart in one frame (the rest of a frame's sizes are dropped).
const SLOTS: usize = 8;
/// Narrowest viewport that can be the scene's.
pub(crate) const MIN_WIDTH: u32 = 640;

static KEYS: [AtomicU32; SLOTS] = [const { AtomicU32::new(0) }; SLOTS];
static DRAWS: [AtomicU32; SLOTS] = [const { AtomicU32::new(0) }; SLOTS];
/// The last frame's winner and the presented size, each `width << 16 |
/// height` (0: none).
static INTERNAL: AtomicU32 = AtomicU32::new(0);
static OUTPUT: AtomicU32 = AtomicU32::new(0);

/// A viewport's table key, if it can be the scene's: wider than high, at
/// least [`MIN_WIDTH`] wide, and both under 65536.
pub(crate) fn key(width: u32, height: u32) -> Option<u32> {
    (width > height && width >= MIN_WIDTH && width < 0x1_0000).then_some(width << 16 | height)
}

/// `draws` draws were recorded under the viewport `key`.
pub(crate) fn add(key: u32, draws: u32) {
    for i in 0..SLOTS {
        let mut k = KEYS[i].load(Relaxed);
        if k == 0 {
            k = match KEYS[i].compare_exchange(0, key, Relaxed, Relaxed) {
                Ok(_) => key,
                Err(taken) => taken,
            };
        }
        if k == key {
            DRAWS[i].fetch_add(draws, Relaxed);
            return;
        }
    }
}

/// A frame is presented at `width` by `height`: the size with the most draws
/// since the last present becomes the frame's internal resolution (none
/// recorded: the last one stays), and the table starts again.
pub(crate) fn presented(width: u32, height: u32) {
    let mut best = (0u32, 0u32);
    for i in 0..SLOTS {
        let draws = DRAWS[i].swap(0, Relaxed);
        let key = KEYS[i].swap(0, Relaxed);
        if key != 0 && draws > best.0 {
            best = (draws, key);
        }
    }
    // A frame that recorded nothing eligible (a stutter's present, a
    // loading frame) keeps the last size: the title's resolution did not
    // change for it.
    if best.1 != 0 {
        INTERNAL.store(best.1, Relaxed);
    }
    OUTPUT.store(
        if width < 0x1_0000 && height < 0x1_0000 {
            width << 16 | height
        } else {
            0
        },
        Relaxed,
    );
}

/// The last frame's internal resolution and the presented one, as
/// `(width, height)` each (zeros: not known).
pub(crate) fn last() -> [(u32, u32); 2] {
    [&INTERNAL, &OUTPUT].map(|a| {
        let v = a.load(Relaxed);
        (v >> 16, v & 0xffff)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table is the process's: one test at a time.
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn the_scene_is_the_widescreen_viewport_with_most_draws() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(key(1024, 1024), None, "a shadow map is square");
        assert_eq!(key(512, 288), None, "too small");
        assert_eq!(key(1920, 1080), Some(1920 << 16 | 1080));
        // A frame: a shadow pass, the scene in pieces, a full-size UI pass.
        add(key(1920, 1080).unwrap(), 300);
        add(key(3840, 2160).unwrap(), 40);
        add(key(1920, 1080).unwrap(), 500);
        presented(3840, 2160);
        assert_eq!(last(), [(1920, 1080), (3840, 2160)]);
        // The table started again; a frame with no eligible draws keeps the
        // last size.
        presented(3840, 2160);
        assert_eq!(last(), [(1920, 1080), (3840, 2160)]);
    }

    #[test]
    fn more_sizes_than_slots_are_dropped_not_mixed() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        presented(1, 1);
        for i in 0..SLOTS as u32 + 3 {
            add(key(1000 + i, 500).unwrap(), 1);
        }
        add(key(1000, 500).unwrap(), 5);
        presented(1920, 1080);
        assert_eq!(last()[0], (1000, 500));
        presented(1, 1);
    }
}
