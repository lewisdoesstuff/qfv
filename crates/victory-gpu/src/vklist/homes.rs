//! Title addresses to card addresses for what a recording binds itself: root
//! views, vertex and index buffers.
//!
//! Each took a binary search of every home there is and a look at the arena's
//! object, though they lie in a few homes. A thread keeps the last four
//! (`VICTORY_VK_ROOT_HOMES`, on; `=0` off), as the descriptor sync does.
//!
//! Invariant: a kept home is used only for the address table it was found in, by
//! the table's sequence number, which is new for every change of the mapping and
//! never used again. Whatever it does not cover goes to the table.

use std::cell::Cell;
use std::sync::Arc;

use victory_vk::addr::{AddrTable, Miss, Resolved};
use victory_vk::backend::Backend;

pub(super) fn on() -> bool {
    #[cfg(test)]
    if tests::OFF.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    crate::toggled!("VICTORY_VK_ROOT_HOMES", on)
}

/// Title addresses `[lo, hi)`, which lie one behind the other in one arena.
#[derive(Clone, Copy)]
struct Kept {
    /// The table's sequence number (0, which none has: empty).
    seq: u64,
    lo: u64,
    hi: u64,
    /// What `lo` resolves to; its `room` is all of them.
    first: Resolved,
}

const KEPT: usize = 4;

std::thread_local! {
    /// Each in a cell of its own: a look reads the bounds of all and copies the
    /// one that holds the address. The bounds: `(seq, lo, hi)`, 0 when empty.
    static BOUNDS: [Cell<(u64, u64, u64)>; KEPT] = const { [const { Cell::new((0, 0, 0)) }; KEPT] };
    static HOMES: [Cell<Option<Kept>>; KEPT] = const { [const { Cell::new(None) }; KEPT] };
    static NEXT: Cell<usize> = const { Cell::new(0) };
}

impl Kept {
    fn of(t: &AddrTable, addr: u64) -> Option<Kept> {
        let (r, lo, hi, _) = t.resolve_with_bounds(addr, 1).ok()?;
        let before = addr - lo;
        Some(Kept {
            seq: t.seq(),
            lo,
            hi,
            first: Resolved {
                offset: r.offset - before,
                address: r.address - before,
                room: hi - lo,
                ..r
            },
        })
    }

    /// `[addr, addr + len)` (`None`: open, as a root view) if it lies here.
    #[inline]
    fn get(&self, seq: u64, addr: u64, len: Option<u64>) -> Option<Resolved> {
        if self.seq != seq || addr < self.lo || addr >= self.hi {
            return None;
        }
        let into = addr - self.lo;
        let room = self.first.room - into;
        (len.unwrap_or(0) <= room).then(|| Resolved {
            offset: self.first.offset + into,
            address: self.first.address + into,
            room,
            ..self.first
        })
    }
}

/// `Backend::resolve`, by the thread's kept homes first.
#[inline]
pub(super) fn resolve(
    b: &Backend,
    snap: &mut Arc<AddrTable>,
    addr: u64,
    len: Option<u64>,
) -> Result<Resolved, Miss> {
    if !on() {
        return b.resolve(snap, addr, len);
    }
    if let Some(r) = kept(snap, addr, len) {
        return Ok(r);
    }
    if let Some(r) = keep(snap, addr, len) {
        return Ok(r);
    }
    // Not there as it is: the resolver binds a missing arena, or counts a miss.
    b.resolve(snap, addr, len)
}

fn kept(t: &AddrTable, addr: u64, len: Option<u64>) -> Option<Resolved> {
    let seq = t.seq();
    let at = BOUNDS
        .try_with(|b| {
            b.iter().position(|b| {
                let (s, lo, hi) = b.get();
                s == seq && addr >= lo && addr < hi
            })
        })
        .ok()
        .flatten()?;
    // (No two kept homes of one table hold one address, unless they are equal.)
    HOMES
        .try_with(|h| h[at].get())
        .ok()
        .flatten()?
        .get(seq, addr, len)
}

/// The home of `addr`, kept now, and what it gives.
fn keep(t: &AddrTable, addr: u64, len: Option<u64>) -> Option<Resolved> {
    let k = Kept::of(t, addr)?;
    let _ = HOMES.try_with(|h| {
        let at = NEXT.get();
        NEXT.set((at + 1) % KEPT);
        h[at].set(Some(k));
        let _ = BOUNDS.try_with(|b| b[at].set((k.seq, k.lo, k.hi)));
    });
    k.get(t.seq(), addr, len)
}

#[cfg(test)]
pub(super) mod tests {
    use ash::vk::{self, Handle};
    use std::sync::atomic::AtomicBool;
    use victory_mem::{ArenaId, Class, Home, Kind, Range, RangeTable};
    use victory_vk::addr::ArenaVk;

    use super::*;

    /// The switch off (a test's A/B).
    pub(crate) static OFF: AtomicBool = AtomicBool::new(false);

    const BASE: u64 = 0x10_0000_0000;
    const HOME: u64 = 0x10_0000;

    /// `n` homes of 1 MiB with a hole of 1 MiB behind each, three to an arena;
    /// the last one's arena ends inside it.
    pub(crate) fn table(n: u64) -> Arc<AddrTable> {
        let mut ranges = RangeTable::new();
        for i in 0..n {
            let start = BASE + i * 2 * HOME;
            let home = Home {
                class: Class::Section,
                kind: Kind::CardOnly,
                arena: ArenaId((i / 3) as u32 + 1),
                offset: i % 3 * HOME,
            };
            ranges.insert(Range::new(start, HOME), home).unwrap();
        }
        let mut t = AddrTable::new(Arc::new(ranges));
        for a in 0..n.div_ceil(3) {
            let last = a == (n - 1) / 3;
            let short = if last {
                (2 - (n - 1) % 3) * HOME + HOME / 2
            } else {
                0
            };
            let vk = ArenaVk {
                buffer: vk::Buffer::from_raw(a + 1),
                address: 0x7000_0000_0000 + a * 16 * HOME,
                size: 3 * HOME - short,
            };
            t.add_arena(ArenaId(a as u32 + 1), vk);
        }
        Arc::new(t)
    }

    /// `n` addresses in the homes of [`table`], now and then in a hole.
    pub(crate) fn addresses(homes: u64, n: usize) -> Vec<u64> {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                BASE + x % (homes * 2 * HOME)
            })
            .collect()
    }

    // A kept home gives what the table gives, open or of a length, for every
    // address in it, and nothing for one that it does not hold; and none of it is
    // used for another table.
    #[test]
    fn vk_cpu_a_kept_home_answers_as_its_table() {
        let t = table(8);
        let other = table(8);
        assert_ne!(t.seq(), other.seq());
        let all = addresses(8, 4000);
        let mut held = 0;
        for &a in &all {
            assert_eq!(keep(&t, a, None), t.resolve_open(a).ok());
            assert!(kept(&other, a, None).is_none(), "another table's");
            for &b in all.iter().take(200).chain([&a]) {
                if let Some(r) = kept(&t, b, None) {
                    assert_eq!(Ok(r), t.resolve_open(b), "{b:#x}");
                    held += 1;
                }
                for len in [1, 256, HOME / 2, HOME] {
                    if let Some(r) = kept(&t, b, Some(len)) {
                        assert_eq!(Ok(r), t.resolve(b, len), "{b:#x} {len:#x}");
                    }
                }
            }
            // The one just kept is there, if the table has it.
            assert_eq!(kept(&t, a, None).is_some(), t.resolve_open(a).is_ok());
        }
        assert!(held > 100_000 / 2, "{held}");
    }
}
