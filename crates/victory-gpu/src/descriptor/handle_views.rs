//! Views at texture handles go with the handle.
//!
//! The title's streamed textures lie at handles of ours (`crate::vk_tex::mips`)
//! instead of addresses, and a texture that gets other levels moves to a new
//! handle. A record has no room for a handle, so a view at one is an entry of
//! the view table, and nothing freed those: a drive through the city made 2,500
//! to 4,000 a second (1.1 million after seven minutes, some 400 MB, each made
//! under the table's write lock). The card has room for the first 196,608, so
//! after the first minute every new texture's view was the CPU's.
//!
//! A handle's entries are freed as a resource object's are with the object
//! ([`super::forget`]), but [`KEEP_FRAMES`] later. The title writes a texture's
//! new view only as it gives the old handle back, and the lists it recorded
//! before still name the old one: their slots show the new handle's image
//! meanwhile (`vkdesc::forget_key_to`), and must not turn null. An entry that
//! records in the title's ring still name then waits once more.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};

/// Frames a released handle's views stay: far more than are in flight.
const KEEP_FRAMES: u64 = 240;

/// The most handles one release takes out: more than one, so that the list
/// does not grow, and few, as it is the title's thread that does it.
const TAKEN: usize = 4;

/// Released handles, oldest first, with the frame each was released in.
#[derive(Default)]
struct Released(VecDeque<(u64, u64)>);

impl Released {
    fn add(&mut self, handle: u64, frame: u64) {
        self.0.push_back((handle, frame));
    }

    /// The handles whose time is up in `frame`, at most [`TAKEN`].
    fn due(&mut self, frame: u64) -> Vec<u64> {
        let due = |&&(_, at): &&(u64, u64)| frame.saturating_sub(at) >= KEEP_FRAMES;
        let n = self.0.iter().take(TAKEN).take_while(due).count();
        self.0.drain(..n).map(|(handle, _)| handle).collect()
    }
}

static RELEASED: Mutex<Released> = Mutex::new(Released(VecDeque::new()));
/// Handles whose views were named still when their time was up (10 s line).
static WAITED: AtomicU64 = AtomicU64::new(0);

fn released() -> MutexGuard<'static, Released> {
    RELEASED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Texture handle `handle` is no more: its views go in [`KEEP_FRAMES`] frames,
/// and those of handles released that long ago now.
pub(crate) fn handle_gone(handle: u64) {
    let now = crate::frame::current();
    let due = {
        let mut released = released();
        released.add(handle, now);
        released.due(now)
    };
    for handle in due {
        if !super::forget_unless(handle as usize, crate::vkdesc::arch_a::entry_met_lately) {
            WAITED.fetch_add(1, Relaxed);
            released().add(handle, now);
        }
    }
}

/// How often a released handle's views waited once more, since the last call.
pub(crate) fn handles_waited() -> u64 {
    WAITED.swap(0, Relaxed)
}

/// The handle a view of placed memory with description `desc` is at (0: none,
/// it is at an address).
pub(super) fn handle_of(desc: &[u32; 16]) -> usize {
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    if crate::vk_tex::mips::is_handle(address) {
        address as usize
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;

    /// A released handle is due after its frames, the oldest first, a few at
    /// a time.
    #[test]
    fn released_handles_are_due_in_order() {
        let mut r = Released::default();
        for k in 0..6 {
            r.add(k, 10);
        }
        r.add(6, 11);
        assert!(r.due(10 + KEEP_FRAMES - 1).is_empty());
        assert_eq!(r.due(10 + KEEP_FRAMES), [0, 1, 2, 3]);
        assert_eq!(r.due(10 + KEEP_FRAMES), [4, 5]);
        assert!(r.due(10 + KEEP_FRAMES).is_empty());
        assert_eq!(r.due(11 + KEEP_FRAMES), [6]);
        // (A frame counter read before another thread's release.)
        r.add(7, 50);
        assert!(r.due(49).is_empty());
    }

    /// A texture's views at its handle are entries that go with the handle;
    /// the next ones take their place under a new generation, and the old
    /// records name nothing.
    #[test]
    fn views_at_a_texture_handle_go_with_it() {
        let mut slots = [[0u32; 8]; 4];
        let at = |k: usize, s: &mut [[u32; 8]; 4]| s[k].as_mut_ptr() as u64;
        let null: This = std::ptr::null();
        let mut texture = [0u32; 14];
        (texture[0], texture[4], texture[6]) = (3, 256, 256);
        let desc = |handle: u64, format: u32| {
            let mut d = [0u32; 16];
            (d[0], d[1], d[2], d[5]) = (format, 4, 0x1688, 1);
            (d[10], d[11], d[15]) = (handle as u32, (handle >> 32) as u32, 3);
            d
        };
        // (Handles no other test makes.)
        let (old, new) = (
            crate::vk_tex::mips::HANDLE | 0x7e57 << 24 | 0xab_cdef,
            crate::vk_tex::mips::HANDLE | 0x7e58 << 24 | 0xab_cdef,
        );
        create_placed_srv(null, &texture, &desc(old, 71), at(0, &mut slots));
        create_placed_srv(null, &texture, &desc(old, 72), at(1, &mut slots));
        create_placed_srv(null, &texture, &desc(new, 71), at(2, &mut slots));
        let words = |s: &[u32; 8]| [s[0], s[1], s[2]];
        let [a, b, c] = [0, 1, 2].map(|k| words(&slots[k]));
        assert!([a, b, c].iter().all(|w| w[2] >> KIND_SHIFT == 0), "entries");
        // Met lately: nothing goes.
        assert!(!forget_unless(old as usize, |i| i == b[1]));
        assert_eq!(
            view_of_words(a),
            Some(View::Placed(false, texture, desc(old, 71)))
        );
        assert!(forget_unless(old as usize, |i| i == c[1]));
        assert_eq!((view_of_words(a), view_of_words(b)), (None, None));
        assert!(!record_still_names(a));
        assert_eq!(
            view_of_words(c),
            Some(View::Placed(false, texture, desc(new, 71)))
        );
        // A handle with no view, or gone already: nothing to keep it for.
        assert!(forget_unless(old as usize, |_| true));
        // Made again at the same handle: another record than before.
        create_placed_srv(null, &texture, &desc(old, 71), at(3, &mut slots));
        assert_ne!(words(&slots[3]), a);
        assert!(forget_unless(old as usize, |_| false));
        assert!(forget_unless(new as usize, |_| false));
        assert_eq!(view_of_words(c), None);
    }

    /// A view at an address stays named whole by its record: no handle's.
    #[test]
    fn a_view_at_an_address_is_at_no_handle() {
        let mut desc = [0u32; 16];
        assert_eq!(handle_of(&desc), 0);
        (desc[10], desc[11]) = (0x1000, 0x20);
        assert_eq!(handle_of(&desc), 0);
        desc[11] |= 1 << 30;
        assert_eq!(handle_of(&desc), 0x4000_0020_0000_1000);
    }
}
