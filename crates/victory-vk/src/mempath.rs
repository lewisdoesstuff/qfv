//! Title memory by address under vk (vk-lead 12-03; design note
//! `vk/mem-path-design-2026-12-03.md`): what the translated shaders of the
//! memory-directory path (`victory_shader::emit::SLOT_MEMORY`) need, built
//! from the address table instead of the D3D12 host's copies.
//!
//! - **Copies are arena windows.** Copy `n` (1-based) is a storage-buffer view
//!   of one window of one arena: `[start, start + len)` of the arena's buffer,
//!   `start` a multiple of the window stride and `len` the stride plus one
//!   directory page (clipped to the arena), so every 64 KiB page whose arena
//!   offset is in `[start, start + stride)` lies whole in it. Windows are
//!   numbered as pages need them and kept for the run.
//! - **The directory** has [`MEMORY_PAGES`] entries of two dwords per 64 KiB of
//!   title address space: the copy number (0: none) and the page's byte offset
//!   in that copy. [`fill`] writes the entries of every page a home of the
//!   range table holds whole.
//!
//! Pure (CPU) part; the backend's glue (`victory-gpu/src/vk_mempath.rs`)
//! owns the card buffers and the heap slots.

use std::collections::HashMap;

use victory_mem::{ArenaId, Range};

/// Directory entries: title addresses below 128 GiB (victory-shader's
/// `emit::MEMORY_PAGES`; victory-gpu checks they agree).
pub const MEMORY_PAGES: u32 = 1 << 21;
/// Dwords of the faults buffer (victory-shader's `emit::MEMORY_FAULTS`).
pub const MEMORY_FAULTS: u32 = 4096;

/// A directory page.
pub const PAGE: u64 = 1 << 16;

/// Heap slots of the run of copy views, from `NULL_VIEW_SLOT` (the run's
/// slot 0, the null view a page without a copy reads) on: copies 1 to
/// `RUN - 1`.
pub const RUN: u32 = 4096;

/// One numbered copy: a window of an arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub arena: ArenaId,
    /// Byte offset in the arena's buffer.
    pub start: u64,
    pub len: u64,
}

/// The numbered windows.
#[derive(Debug)]
pub struct Windows {
    stride: u64,
    list: Vec<Window>,
    by: HashMap<(ArenaId, u64), u32>,
}

impl Windows {
    /// Windows no longer than `max_range` bytes (the card's
    /// `maxStorageBufferRange`): a stride of `max_range - PAGE` rounded down
    /// to whole pages, at least one page.
    pub fn new(max_range: u64) -> Windows {
        let stride = (max_range.saturating_sub(PAGE) / PAGE * PAGE).max(PAGE);
        Windows {
            stride,
            list: Vec::new(),
            by: HashMap::new(),
        }
    }

    pub fn stride(&self) -> u64 {
        self.stride
    }

    /// Copies numbered so far (copy `n` is `get(n)`).
    pub fn len(&self) -> u32 {
        self.list.len() as u32
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// Copy `n` (1-based).
    pub fn get(&self, n: u32) -> Option<Window> {
        self.list.get((n as usize).checked_sub(1)?).copied()
    }

    /// The copy number and byte offset in it of the page at `offset` of
    /// `arena` (whose buffer has `arena_size` bytes); numbers a new window if
    /// needed. `None` when the page is not whole in the arena or every
    /// number is taken.
    pub fn place(&mut self, arena: ArenaId, arena_size: u64, offset: u64) -> Option<(u32, u64)> {
        if offset.checked_add(PAGE)? > arena_size {
            return None;
        }
        let k = offset / self.stride;
        let start = k * self.stride;
        let n = match self.by.get(&(arena, k)) {
            Some(&n) => n,
            None => {
                if self.list.len() as u32 >= RUN - 1 {
                    return None;
                }
                let len = (self.stride + PAGE).min(arena_size - start);
                self.list.push(Window { arena, start, len });
                let n = self.list.len() as u32;
                self.by.insert((arena, k), n);
                n
            }
        };
        Some((n, offset - start))
    }
}

/// What a [`fill`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FillStats {
    /// Directory entries written.
    pub pages: u64,
    /// Homes whose arena has no Vulkan object (yet): their pages stay empty.
    pub unbound: u64,
    /// Pages a home holds only in part (at its ends): left empty.
    pub partial: u64,
    /// Pages past the directory (title addresses at or above 128 GiB).
    pub past: u64,
    /// Pages not whole in their arena's buffer, or with no number left.
    pub refused: u64,
}

/// Writes into `dir` (2 dwords per page, [`MEMORY_PAGES`] pages, all zero on
/// entry) the entry of every page a home holds whole: `homes` are the range
/// table's (title range, arena, offset of the range's start in the arena),
/// `arena_size` the size of an arena's buffer (`None`: not bound). The
/// directory's last entry stays empty (addresses past it read it).
pub fn fill(
    dir: &mut [u32],
    homes: &[(Range, ArenaId, u64)],
    arena_size: impl Fn(ArenaId) -> Option<u64>,
    windows: &mut Windows,
) -> FillStats {
    let mut st = FillStats::default();
    let last = u64::from(MEMORY_PAGES) - 1;
    for &(r, arena, offset) in homes {
        let Some(size) = arena_size(arena) else {
            st.unbound += 1;
            continue;
        };
        let first = r.start.next_multiple_of(PAGE);
        if first != r.start {
            st.partial += 1;
        }
        if r.end % PAGE != 0 && r.end > first {
            st.partial += 1;
        }
        let mut at = first;
        while at.saturating_add(PAGE) <= r.end {
            let page = at / PAGE;
            if page >= last {
                st.past += (r.end - at) / PAGE;
                break;
            }
            match windows.place(arena, size, offset + (at - r.start)) {
                Some((n, within)) => {
                    let i = page as usize * 2;
                    if let Some(e) = dir.get_mut(i..i + 2) {
                        e[1] = within as u32;
                        e[0] = n;
                        st.pages += 1;
                    }
                }
                None => st.refused += 1,
            }
            at += PAGE;
        }
    }
    st
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: ArenaId = ArenaId(3);
    const B: ArenaId = ArenaId(7);

    fn entry(dir: &[u32], address: u64) -> (u32, u32) {
        let i = (address / PAGE) as usize * 2;
        (dir[i], dir[i + 1])
    }

    // vk-lead 12-03 (the memory path under vk): windows are a stride apart and
    // one page longer, so a page at any offset below the next window's start
    // lies whole in its window; the arena's end clips the last window; a page
    // that runs past the arena gets none.
    #[test]
    fn vk_cpu_arena_windows_hold_every_page_whole() {
        let mut w = Windows::new(4 * PAGE + 123);
        assert_eq!(w.stride(), 3 * PAGE);
        let size = 10 * PAGE;
        assert_eq!(w.place(A, size, 0), Some((1, 0)));
        assert_eq!(w.place(A, size, 2 * PAGE + 16), Some((1, 2 * PAGE + 16)));
        // Past the stride: the next window, at 3 pages.
        assert_eq!(w.place(A, size, 3 * PAGE), Some((2, 0)));
        assert_eq!(
            w.get(1),
            Some(Window {
                arena: A,
                start: 0,
                len: 4 * PAGE
            })
        );
        // The last window is clipped to the arena: 9 pages, a stride of 3.
        assert_eq!(w.place(A, size, 9 * PAGE), Some((3, 0)));
        assert_eq!(
            w.get(3),
            Some(Window {
                arena: A,
                start: 9 * PAGE,
                len: PAGE
            })
        );
        // Not whole in the arena.
        assert_eq!(w.place(A, size, 9 * PAGE + 1), None);
        // Another arena, its own windows.
        assert_eq!(w.place(B, size, 0), Some((4, 0)));
        assert_eq!(w.len(), 4);
    }

    // The directory: every page a home holds whole names its window and its
    // offset there; the partial pages at a home's ends, homes of unbound
    // arenas and pages past the directory stay empty, and are counted.
    #[test]
    fn vk_cpu_the_directory_names_each_whole_page_of_each_home() {
        let mut dir = vec![0u32; MEMORY_PAGES as usize * 2];
        let mut w = Windows::new(1 << 32);
        let homes = [
            // Pages 16..20 of A at arena offset 0x5000 (not page aligned).
            (
                Range {
                    start: 16 * PAGE,
                    end: 20 * PAGE,
                },
                A,
                0x5000,
            ),
            // Starts inside a page: pages 31 and 32 are whole, 30 is not.
            (
                Range {
                    start: 30 * PAGE + 8,
                    end: 33 * PAGE,
                },
                B,
                0,
            ),
            (
                Range {
                    start: 40 * PAGE,
                    end: 41 * PAGE,
                },
                ArenaId(99),
                0,
            ),
            (
                Range {
                    start: (u64::from(MEMORY_PAGES) - 1) * PAGE,
                    end: u64::from(MEMORY_PAGES) * PAGE,
                },
                A,
                0,
            ),
        ];
        let st = fill(
            &mut dir,
            &homes,
            |a| (a == A || a == B).then_some(1 << 30),
            &mut w,
        );
        assert_eq!(entry(&dir, 16 * PAGE), (1, 0x5000));
        assert_eq!(
            entry(&dir, 19 * PAGE + 0x1234),
            (1, 0x5000 + 3 * PAGE as u32)
        );
        assert_eq!(entry(&dir, 20 * PAGE), (0, 0));
        assert_eq!(entry(&dir, 30 * PAGE), (0, 0), "partial");
        assert_eq!(entry(&dir, 31 * PAGE), (2, (PAGE - 8) as u32));
        assert_eq!(entry(&dir, 32 * PAGE), (2, (2 * PAGE - 8) as u32));
        assert_eq!(entry(&dir, 40 * PAGE), (0, 0), "unbound");
        assert_eq!(
            st,
            FillStats {
                pages: 6,
                unbound: 1,
                partial: 1,
                past: 1,
                refused: 0
            }
        );
        let lastp = (u64::from(MEMORY_PAGES) - 1) * PAGE;
        assert_eq!(entry(&dir, lastp), (0, 0), "the last entry stays empty");
    }
}
