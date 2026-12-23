//! A thread's memo of the entries it named views by.

use super::*;

/// Whether [`words_for`] finds a table entry's words in this thread's
/// [`ENTRY_MEMO`] (`VICTORY_ENTRY_MEMO`, toggled!, on by default; `=0`:
/// under [`VIEWS`]' read lock each time, as before).
///
/// Entry `i` holds one view under one generation from [`Views::entry`] until
/// [`forget`] frees it and moves its generation on (and [`LIVE`] to 0), so
/// words once found for a view are still its words while [`LIVE`] says
/// entry `i` holds that generation; the memo keeps the view itself and
/// compares it whole.
pub(super) fn entry_memo() -> bool {
    crate::toggled!("VICTORY_ENTRY_MEMO", on)
}

/// Ways of each thread's [`ENTRY_MEMO`] (direct mapped).
const ENTRY_WAYS: usize = 256;

/// A thread's memo of table entries: per way the view's hash (0: none),
/// and the view with its entry and generation.
#[derive(Default)]
pub(super) struct EntryMemo {
    tags: Vec<u64>,
    ways: Vec<(View, u32, u32)>,
}

std::thread_local! {
    static ENTRY_MEMO: std::cell::RefCell<EntryMemo> = std::cell::RefCell::new(EntryMemo::default());
}

/// A view's hash for [`ENTRY_MEMO`] (never 0).
pub(super) fn view_hash(view: &View) -> u64 {
    use std::hash::{Hash, Hasher};
    /// Multiply-rotate, a word at a time (FxHash's).
    struct Fx(u64);
    impl Hasher for Fx {
        fn finish(&self) -> u64 {
            self.0
        }
        fn write(&mut self, bytes: &[u8]) {
            for &b in bytes {
                self.write_u64(u64::from(b));
            }
        }
        fn write_u8(&mut self, i: u8) {
            self.write_u64(u64::from(i));
        }
        fn write_u32(&mut self, i: u32) {
            self.write_u64(u64::from(i));
        }
        fn write_usize(&mut self, i: usize) {
            self.write_u64(i as u64);
        }
        fn write_isize(&mut self, i: isize) {
            self.write_u64(i as u64);
        }
        fn write_u64(&mut self, i: u64) {
            self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
    }
    let mut h = Fx(0);
    view.hash(&mut h);
    // Spread the low bits (the way) over the whole product.
    (h.0 ^ h.0 >> 29) | 1
}

/// The record words of `view` as a table entry, from this thread's memo
/// while its entry still holds it.
pub(super) fn entry_memo_get(view: &View, h: u64) -> Option<[u32; 2]> {
    let way = h as usize % ENTRY_WAYS;
    let found = ENTRY_MEMO
        .try_with(|m| {
            let m = m.try_borrow().ok()?;
            if *m.tags.get(way)? != h {
                return None;
            }
            let (v, i, generation) = &m.ways[way];
            (v == view).then_some([*i, *generation])
        })
        .ok()
        .flatten();
    let hit = found.filter(|&[i, generation]| live(i) == Some(generation));
    crate::front_cache::count(if hit.is_some() {
        crate::front_cache::ENTRY_HIT
    } else {
        crate::front_cache::ENTRY_MISS
    });
    hit
}

/// `view` is entry `words` (kept only where [`LIVE`] can tell it went).
pub(super) fn entry_memo_put(view: &View, h: u64, words: [u32; 2]) {
    let [i, generation] = words;
    if live(i).is_none() {
        return;
    }
    let way = h as usize % ENTRY_WAYS;
    let _ = ENTRY_MEMO.try_with(|m| {
        if let Ok(mut m) = m.try_borrow_mut() {
            if m.tags.is_empty() {
                m.tags = vec![0; ENTRY_WAYS];
                m.ways = vec![(View::Constant(0, 0), 0, 0); ENTRY_WAYS];
            }
            m.tags[way] = h;
            m.ways[way] = (view.clone(), i, generation);
        }
    });
}
