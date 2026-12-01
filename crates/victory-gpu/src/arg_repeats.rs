//! `VICTORY_ARG_REPEATS=1` (launch time, off; counters only): how often a
//! bind hands the host list an argument the list already has
//! (`victory-notes/cpath/per-draw-floor-2026-12-01.md` 4.2).
//!
//! `State::bind` and `prepare_for` make every root-argument, vertex-buffer
//! and index-buffer call again on every bind; only the heaps, the root
//! signature and the pipeline are compared with the list's last. Run 961:
//! about 15 thread-ms a frame of the pool are the driver under those calls.
//! Whether a per-argument "same as the list has" skip is worth building
//! depends on how often each kind repeats, which this counts: per class,
//! the calls made and those whose value equals the last one this list was
//! given for the same parameter (a root signature change forgets the root
//! arguments, as the host does).
//!
//! A value here is what a skip could compare: the host address or handle
//! the call passes (for constants a hash of the dwords). A repeat therefore
//! says the host call would have been redundant; it says nothing about the
//! refresh the bind does beside it.
//!
//! One pool thread replays one list in order, so the last values are kept
//! per thread with the list they belong to.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What a counted call sets.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Class {
    /// A stage's root constants (user data, the tables' offsets in it).
    Constants,
    /// A root view of ours: the memory directory, the strides, records.
    HostView,
    /// A root constant buffer or shader resource view of the title's.
    RootView,
    /// A title root view bound as a one-slot table.
    RootTable,
    /// A vertex buffer slot.
    Vertex,
    /// The index buffer.
    Index,
}

const CLASSES: usize = 6;
const NAMES: [&str; CLASSES] = [
    "root constants",
    "our root views",
    "title root views",
    "title root views as tables",
    "vertex buffer slots",
    "index buffer",
];

/// Per class: calls, and those that repeated the list's last value.
static COUNTS: [[AtomicU64; 2]; CLASSES] = [const { [const { AtomicU64::new(0) }; 2] }; CLASSES];

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ARG_REPEATS").is_some_and(|v| v != "0"))
}

/// The last values one list was given: (class, compute, parameter or slot)
/// and the value.
#[derive(Default)]
struct Last {
    list: usize,
    values: Vec<((usize, bool, u32), u64)>,
}

thread_local! {
    static LAST: RefCell<Last> = RefCell::new(Last::default());
}

/// The list `list` is given `value` for parameter (or slot) `at` of
/// `class`.
#[inline]
pub(crate) fn note(list: usize, class: Class, compute: bool, at: u32, value: u64) {
    if !on() {
        return;
    }
    let key = (class as usize, compute, at);
    COUNTS[class as usize][0].fetch_add(1, Relaxed);
    LAST.with_borrow_mut(|last| {
        if last.list != list {
            last.list = list;
            last.values.clear();
        }
        match last.values.iter_mut().find(|v| v.0 == key) {
            Some(v) if v.1 == value => {
                COUNTS[class as usize][1].fetch_add(1, Relaxed);
            }
            Some(v) => v.1 = value,
            None => last.values.push((key, value)),
        }
    });
}

/// A value for [`note`] from several words.
#[inline]
pub(crate) fn mix(words: &[u64]) -> u64 {
    words.iter().fold(0x9e37_79b9_7f4a_7c15, |h, &w| {
        (h ^ w).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(23)
    })
}

/// The list's root signature for `compute` changed: its root arguments are
/// forgotten.
pub(crate) fn roots_changed(list: usize, compute: bool) {
    if !on() {
        return;
    }
    LAST.with_borrow_mut(|last| {
        if last.list == list {
            last.values
                .retain(|v| v.0.1 != compute || v.0.0 >= Class::Vertex as usize);
        }
    });
}

/// The frame line.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let parts: Vec<String> = (0..CLASSES)
        .map(|c| {
            let (calls, same) = (COUNTS[c][0].swap(0, Relaxed), COUNTS[c][1].swap(0, Relaxed));
            format!(
                "{} {:.0} ({:.0} as the list had, {:.0}%)",
                NAMES[c],
                calls as f64 / frames,
                same as f64 / frames,
                100.0 * same as f64 / calls.max(1) as f64
            )
        })
        .collect();
    tracing::info!(
        "bind arguments per frame (VICTORY_ARG_REPEATS): {}",
        parts.join("; ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_values_differ_by_any_word() {
        let a = mix(&[1, 2, 3]);
        assert_ne!(a, mix(&[1, 2, 4]));
        assert_ne!(a, mix(&[2, 1, 3]));
        assert_eq!(a, mix(&[1, 2, 3]));
    }
}
