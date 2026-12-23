//! The table of distinct views, and the words that name a view in a record.
//!
//! Invariant: an entry's generation changes when its view goes, so a record
//! that names a released view names nothing.

use super::*;

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), views at texture handles
/// (placed ones, which a record has no room for; freed after the handle:
/// `handle_views`), samplers (as many as there are sampler states), and the
/// shapes of placed views (their descriptions without the address: as many as
/// the title has kinds of textures and buffers, however often it moves them).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
pub(super) struct Views {
    /// Each entry's view and generation.
    pub(super) list: Vec<(View, u32)>,
    pub(super) index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    pub(super) by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    pub(super) free: Vec<u32>,
    /// The shapes of views of placed memory, and where each is.
    pub(super) shapes: Vec<Shape>,
    pub(super) shape_index: std::collections::BTreeMap<Shape, u32>,
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape) and a released resource take it alone.
pub(super) static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    list: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    shapes: Vec::new(),
    shape_index: std::collections::BTreeMap::new(),
});

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    pub(super) fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        // Under the write lock, before any record names the number.
        publish_shape(at, shape);
        // After it: a find in the table checks the published shape. Put
        // whatever the switch, so the table is whole if it flips on.
        shape_index_put(&shape, at);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    pub(super) fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let n = payload(i, generation) >> PLACED_ADDRESS_BITS;
        let &shape = self.shapes.get(n as usize)?;
        Some(placed_view(&shape, i, generation))
    }

    /// The record words of `view` as a table entry, if it has one.
    pub(super) fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    pub(super) fn entry(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in owners(&view).into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                set_live(i, self.list[i as usize].1);
                // T3.1: noted only (under this lock nothing is translated);
                // `record` or the next sync makes the view table's entry.
                bindless::made(i, self.list[i as usize].1);
                i
            }
        };
        [i, self.list[i as usize].1]
    }
}

/// What `view`'s entry goes with ([`forget`]; 0: nothing): the resource
/// objects it names, or the texture handle a placed view is at.
pub(super) fn owners(view: &View) -> [usize; 2] {
    match view {
        #[cfg(windows)]
        View::Placed(_, _, desc) => [handle_views::handle_of(desc), 0],
        _ => view.resources(),
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
pub(super) fn words_for(view: View) -> [u32; 2] {
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    named_whole(0);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    let table = shape_table();
                    // `VICTORY_FRONT_CACHE` (P1): this thread's memo of shape
                    // numbers (shapes are never removed); with the shared
                    // table, that instead.
                    let memo = !table && crate::front_cache::on();
                    let found = if table {
                        let found = shape_find(&shape, crate::front_cache::shape_hash(&shape));
                        crate::front_cache::count(if found.is_some() {
                            crate::front_cache::SHAPE_HIT
                        } else {
                            crate::front_cache::SHAPE_MISS
                        });
                        found
                    } else if memo {
                        crate::front_cache::shape_get(&shape)
                    } else {
                        None
                    };
                    let is_tex = resource[0] != 1;
                    if let Some(number) = found {
                        named_whole(1);
                        return placed_words(number, address, is_tex);
                    }
                    // Nearly every placed view has a shape seen before.
                    let known = views_read().shape_index.get(&shape).copied();
                    let number = known.or_else(|| views_write().shape(shape));
                    if let Some(number) = number {
                        if memo {
                            crate::front_cache::shape_put(&shape, number);
                        }
                        named_whole(1);
                        return placed_words(number, address, is_tex);
                    }
                }
            }
            _ => {}
        }
    }
    // A view written before keeps its entry and generation.
    let memo = entry_memo().then(|| view_hash(&view));
    if let Some(h) = memo
        && let Some(words) = entry_memo_get(&view, h)
    {
        return words;
    }
    let words = views_read().entry_of(&view);
    let words = match words {
        Some(words) => words,
        None => views_write().entry(view.clone()),
    };
    if let Some(h) = memo {
        entry_memo_put(&view, h, words);
    }
    words
}

pub(super) fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

/// The view table's size: its entries in use, those it has room for (its
/// highest index), and the shapes of placed views.
#[cfg(windows)]
pub(crate) fn view_table_sizes() -> (usize, usize, usize) {
    let views = views_read();
    (views.index.len(), views.list.len(), views.shapes.len())
}

pub(super) fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}
