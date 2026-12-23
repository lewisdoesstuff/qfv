//! How long the title waits for the memory of a save
//! (`VICTORY_PATCH_SAVE_WAIT`, on; `=0` leaves the title's limit).
//!
//! The title asks its streaming for a buffer before it builds a save, and for
//! another before it packs it. It counts the wait in **frames**: when a buffer
//! has not come after 100 of them, it gives the save up and says that it could
//! not save, and the world stands still until the player has answered.
//!
//! On a console 100 frames are 3.3 s. On a PC they are 2.4 s at 42 fps and
//! 1.7 s at 60, and the request waits its turn behind all that the title
//! streams in just then. In a drive at 1080p on a 5600X (12-23, run 2546) a
//! buffer took 30 to 81 frames, up to 2.1 s, and one of eight had not come
//! after 100, so that autosave failed.
//!
//! With this patch the title waits for 15 s at the frame rate that was asked
//! for ([`frames`]). Of 64 saves in such drives 15 needed more than 100
//! frames, up to 391, and the slowest since took 11.7 s in all (run 2558). A
//! buffer that comes sooner is used at once, as before. The four places that
//! ask with this limit (title 1.0.2.1) are changed together, or none of them
//! if one has other bytes (another build).

use crate::resolution::{Patched, Site};

/// The new limit: 15 s, in frames of the highest rate that the title may
/// reach. `rate` is [`crate::frame_rate::asked_rate`]'s: `None` for the
/// title's own, 0 for unlimited. Never less than at 60 fps.
fn frames(rate: Option<u32>) -> u32 {
    15 * match rate {
        None => 60,
        Some(0) => 240,
        Some(rate) => rate.clamp(60, 240),
    }
}

/// `mov r9w, 29h ; mov dword ptr [rsp+20h], 100`: the last two arguments of
/// the request, the limit being the fifth.
const ASK: [u8; 13] = [
    0x66, 0x41, 0xb9, 0x29, 0x00, 0xc7, 0x44, 0x24, 0x20, 0x64, 0x00, 0x00, 0x00,
];
/// Where the limit lies in [`ASK`].
const LIMIT_AT: usize = 9;

/// The four requests: a saved picture's, and three of the save module's.
pub const SITES: [usize; 4] = [0x262_7d98, 0x289_9573, 0x289_b60d, 0x289_cb39];

fn site(at: usize) -> Site {
    Site {
        at,
        what: "the frames that a save waits for its memory",
        bytes: &ASK,
    }
}

/// [`ASK`] with a limit of `frames`.
fn asking(frames: u32) -> [u8; 13] {
    let mut code = ASK;
    code[LIMIT_AT..].copy_from_slice(&frames.to_le_bytes());
    code
}

/// Whether the patch is wanted: `VICTORY_PATCH_SAVE_WAIT`, on unless `0` or
/// `off`.
fn wanted() -> bool {
    std::env::var("VICTORY_PATCH_SAVE_WAIT").map_or(true, |v| {
        let v = v.trim();
        v != "0" && !v.eq_ignore_ascii_case("off")
    })
}

/// Sets the limit at all of `sites`, or changes nothing.
///
/// # Safety
/// The image of `size` bytes stays mapped at `base`, and no thread runs its
/// code yet.
#[cfg(windows)]
unsafe fn install(base: usize, size: usize, sites: &[usize], frames: u32) -> Result<(), String> {
    for &at in sites {
        // SAFETY: the caller's promise.
        let found = unsafe { crate::resolution::matches(base, size, &site(at)) };
        if found != Patched::Done {
            return Err(format!("+{at:#x}: {found:?}"));
        }
    }
    for &at in sites {
        // SAFETY: the caller's promise.
        let done = unsafe { crate::resolution::write(base, size, &site(at), &asking(frames)) };
        if done != Patched::Done {
            return Err(format!("+{at:#x}: {done:?}"));
        }
    }
    Ok(())
}

/// The patch, if it is wanted, and a line that says so.
///
/// # Safety
/// The title's image of `size` bytes stays mapped at `base`, and no thread
/// runs its code yet.
#[cfg(windows)]
pub unsafe fn install_asked(base: usize, size: usize) {
    if !wanted() {
        tracing::info!("saves: the title's limit on the wait for memory (100 frames) stays");
        return;
    }
    let frames = frames(crate::frame_rate::asked_rate());
    // SAFETY: the caller's promise.
    match unsafe { install(base, size, &SITES, frames) } {
        Ok(()) => tracing::info!(frames, "saves: the title waits longer for their memory"),
        Err(why) => tracing::warn!(%why, "saves: the wait for their memory was not changed"),
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn only_the_limit_changes_and_only_if_every_place_is_as_expected() {
        let mut image = vec![0xccu8; 0x100];
        for at in [0x10, 0x80] {
            image[at..at + ASK.len()].copy_from_slice(&ASK);
        }
        let before = image.clone();
        let (base, size) = (image.as_ptr() as usize, image.len());
        // A place with other bytes, or outside the image: nothing is written.
        for sites in [[0x10, 0x81], [0x80, 0xf8]] {
            // SAFETY: `image` is mapped, and nothing runs it.
            assert!(unsafe { install(base, size, &sites, 900) }.is_err());
            assert_eq!(image, before);
        }
        // SAFETY: as above.
        unsafe { install(base, size, &[0x10, 0x80], 900) }.unwrap();
        for (i, (&now, &then)) in image.iter().zip(&before).enumerate() {
            let limit = [0x10, 0x80]
                .iter()
                .any(|at| (at + LIMIT_AT..at + ASK.len()).contains(&i));
            assert!(now == then || limit, "byte {i:#x}");
        }
        for at in [0x10, 0x80] {
            let limit = &image[at + LIMIT_AT..at + ASK.len()];
            assert_eq!(limit, 900u32.to_le_bytes());
        }
    }

    #[test]
    fn the_limit_is_15_s_at_the_rate_asked_for() {
        assert_eq!([None, Some(30), Some(60)].map(frames), [900; 3]);
        assert_eq!(frames(Some(120)), 1800);
        // Unlimited, and a rate that no scene of the title reaches.
        assert_eq!([Some(0), Some(1000)].map(frames), [3600; 2]);
    }
}
