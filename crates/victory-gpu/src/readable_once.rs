//! Buffer views a list has already made readable (on by default since
//! base30k; `VICTORY_READABLE_ONCE=0`: each binding does it all again, as
//! before): the same view bound again in the same list is passed over while
//! nothing it found could have changed.
//!
//! What a buffer view needs before a draw or dispatch reads it
//! (`crate::draw::readable`): the host copy of the title memory it reads,
//! found through the copy tables ([`crate::descriptor::host::buffer_copy`],
//! `crate::shadow::lookup`), that range noted for a refresh at submission
//! (`HostList::defer_refresh`), and, for unordered access a shader stores
//! through, the range noted written (`HostList::defer_gpu_write`). A list
//! binds the same views draw after draw (run 283's profile: `readable`
//! 7.5 ms a frame per recording thread, more than half of it this buffer
//! part, 42 % of it the tables' lookup).
//!
//! When it is passed over, nothing changes:
//! - the copy found depends only on the view and the copy tables, and the
//!   tables count every change that could change an answer
//!   (`crate::shadow::tables_count`; a buffer registered or released is one);
//! - the refresh is noted once per range until a title copy or a step of
//!   ours intervenes (`Deferred::refreshed`), and the write once likewise
//!   (`Deferred::gpu_written`, with `VICTORY_GPU_WRITE_ONCE`, on by
//!   default): a second call notes nothing. This memo is emptied where
//!   those are, and when the tables' count moves;
//! - an unordered view is kept only once its write was noted, so a shader
//!   that stores through it after one that did not still notes it.

use std::collections::HashSet;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::descriptor::View;

/// Unless `VICTORY_READABLE_ONCE=0`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_READABLE_ONCE").is_none_or(|v| v != "0"))
}

/// A hasher for views (words and pointers): a multiply and a rotate per
/// word. The default one costs as much as the lookup saved.
#[derive(Default)]
pub(crate) struct Quick(u64);

impl Hasher for Quick {
    fn write(&mut self, bytes: &[u8]) {
        let mut words = bytes.chunks_exact(8);
        for word in &mut words {
            let mut w = [0u8; 8];
            w.copy_from_slice(word);
            self.write_u64(u64::from_le_bytes(w));
        }
        for &b in words.remainder() {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u8(&mut self, i: u8) {
        self.write_u64(u64::from(i));
    }
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

/// The views (whether unordered, the view) a list made readable since its
/// refreshes were last forgotten, under one count of the copy tables.
#[derive(Default)]
pub(crate) struct Seen {
    /// Shader views, then unordered access views.
    views: [HashSet<View, BuildHasherDefault<Quick>>; 2],
    tables: u64,
}

/// Whether `view` is of a buffer by its own words (what the memo is for):
/// anything else goes the whole way at every bind.
pub(crate) fn buffer_view(view: &View) -> bool {
    const BUFFER: u32 = 1;
    match view {
        View::Shader(_, Some(desc)) | View::Unordered(_, _, Some(desc)) => desc[1] == BUFFER,
        View::Placed(_, resource, _) => resource[0] == BUFFER,
        _ => false,
    }
}

impl Seen {
    /// Whether `view` was made readable as `unordered` under `tables` (the
    /// tables' count now). A count that moved forgets everything.
    pub(crate) fn seen(&mut self, unordered: bool, view: &View, tables: u64) -> bool {
        if self.tables != tables {
            if self.views.iter().any(|v| !v.is_empty()) {
                COUNTS[2].fetch_add(1, Ordering::Relaxed);
            }
            self.forget();
            self.tables = tables;
            return false;
        }
        let found = self.views[usize::from(unordered)].contains(view);
        if found {
            COUNTS[0].fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    /// `view` was made readable as `unordered`, its copy found under
    /// `tables` (the count before the asking).
    pub(crate) fn note(&mut self, unordered: bool, view: &View, tables: u64) {
        if self.tables != tables {
            self.forget();
            self.tables = tables;
        }
        if self.views[usize::from(unordered)].insert(view.clone()) {
            COUNTS[1].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The list's refreshes and writes were forgotten (a title copy, a
    /// step of ours): so is this.
    pub(crate) fn forget(&mut self) {
        for views in &mut self.views {
            views.clear();
        }
    }
}

/// Since the last line: views passed over, views noted, memos forgotten
/// because the tables' count moved.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The line, per frame.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let [passed, noted, moved] = COUNTS
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "buffer views made readable once a list (VICTORY_READABLE_ONCE, on by default), per frame: {passed:.0} passed over as done already in their list, {noted:.0} done and noted; \
         {moved:.1} lists' notes forgotten as the copy tables changed"
    );
}

#[cfg(test)]
mod tests {
    use super::{Seen, buffer_view};
    use crate::descriptor::View;

    /// Buffer views by their own words; textures and the rest are not.
    #[test]
    fn buffer_views_by_their_words() {
        let mut desc = [0u32; 10];
        desc[1] = 1;
        assert!(buffer_view(&View::Shader(1, Some(desc))));
        assert!(buffer_view(&View::Unordered(1, 0, Some(desc))));
        let mut placed = [0u32; 14];
        placed[0] = 1;
        assert!(buffer_view(&View::Placed(false, placed, [0; 16])));
        desc[1] = 4;
        assert!(!buffer_view(&View::Shader(1, Some(desc))), "a 2D texture");
        assert!(!buffer_view(&View::Shader(1, None)), "no description");
        placed[0] = 3;
        assert!(!buffer_view(&View::Placed(false, placed, [0; 16])));
        assert!(!buffer_view(&View::Constant(0x1000, 256)));
    }

    /// A view is passed over only in the same kind, under the same count
    /// of the tables, and until the list forgets.
    #[test]
    fn a_view_is_passed_over_until_the_tables_or_the_list_forget() {
        let mut seen = Seen::default();
        let view = View::Shader(0x1000, Some([28, 1, 3, 4, 5, 6, 7, 8, 9, 10]));
        let other = View::Shader(0x1000, Some([28, 1, 3, 4, 5, 6, 7, 8, 9, 11]));
        assert!(!seen.seen(false, &view, 7), "never noted");
        seen.note(false, &view, 7);
        assert!(seen.seen(false, &view, 7));
        assert!(!seen.seen(true, &view, 7), "as unordered access: not noted");
        assert!(!seen.seen(false, &other, 7), "another view");
        assert!(!seen.seen(false, &view, 8), "the tables changed");
        assert!(!seen.seen(false, &view, 8), "and the note is gone");
        seen.note(false, &view, 7);
        assert!(
            !seen.seen(false, &view, 8),
            "noted under a count that has moved since"
        );
        seen.note(false, &view, 8);
        seen.forget();
        assert!(!seen.seen(false, &view, 8), "the list forgot");
    }
}
