//! The address table: title GPU address → the Vulkan object that is its
//! home (buffer + offset + device address), built on victory-mem's
//! [`RangeTable`](victory_mem::RangeTable) (which owns "one home per
//! address" and the counters) plus what Vulkan needs per arena.
//!
//! Every title address the card reads by record (root views, index and
//! vertex buffers, descriptors naming buffers, copy sources) is translated
//! here, once, at record time. A translation never straddles two arenas
//! (victory-mem rule 1): a range that would is refused and reported.
//!
//! Recording threads read an immutable snapshot (`Arc<AddrTable>`,
//! republished only when an arena or placeholder is made or goes); no lock
//! and no shared counter per lookup (review G1). Class B pages are
//! translated by virtual offset in the pool buffer, stable across page maps.
//!
//! The range table is the engine's (S1): `engine.ranges()` gives the
//! current `Arc<RangeTable>`, and edits go through `engine.edit_ranges`.
//! An `AddrTable` is cheap to clone (two `Arc`s); the backend makes a new
//! one with [`AddrTable::set_ranges`] when the engine's snapshot changes.
//!
//! **Bounds** past a home's end: open item D3 (WORK-PACKAGES "Carried
//! items"). [`Resolved::room`] reports the bytes to the home's end; no
//! guard is assumed past it.
//!
//! Package: WP-02 (CPU only, t3-OK).

use std::sync::Arc;

use ash::vk;
use victory_mem::fxhash::FxHashMap;
use victory_mem::{ArenaId, Range, RangeTable};

use crate::error::Result;

/// The Vulkan side of one arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaVk {
    pub buffer: vk::Buffer,
    /// The buffer's device address (BDA) at arena offset 0.
    pub address: vk::DeviceAddress,
    pub size: u64,
}

/// A translated range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resolved {
    pub arena: ArenaId,
    pub class: victory_mem::Class,
    pub buffer: vk::Buffer,
    /// Offset of the title address inside `buffer`.
    pub offset: u64,
    /// The device address of the title address.
    pub address: vk::DeviceAddress,
    /// Bytes from the title address to the end of its home.
    pub room: u64,
}

/// Why a translation failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Miss {
    /// No home at this address.
    Homeless(u64),
    /// The range runs past its home into another arena (or none).
    Straddles(Range),
    /// A home exists but its arena has no Vulkan object yet (class A is
    /// imported lazily, main 12-02: [`crate::backend::Backend::resolve`]
    /// asks the arena glue's hook, then retries).
    Unbound(ArenaId, u64),
}

#[derive(Clone)]
pub struct AddrTable {
    /// The engine's range snapshot (shared, never edited here).
    ranges: Arc<RangeTable>,
    /// Vulkan objects by arena; copied on write when an arena is added or
    /// removed, so clones stay cheap and lookups never allocate (Wave 11:
    /// FxHashMap instead of SipHash on the 4M+/10s descriptor sync path).
    arenas: Arc<FxHashMap<ArenaId, ArenaVk>>,
}

impl AddrTable {
    /// A table over the engine's range snapshot, with no arenas yet.
    pub fn new(ranges: std::sync::Arc<victory_mem::RangeTable>) -> AddrTable {
        AddrTable {
            ranges,
            arenas: Arc::new(FxHashMap::default()),
        }
    }

    /// Registers an arena's Vulkan object.
    pub fn add_arena(&mut self, id: ArenaId, vk: ArenaVk) {
        Arc::make_mut(&mut self.arenas).insert(id, vk);
    }

    /// The Vulkan object of `id`, if it has one.
    pub fn arena_vk(&self, id: ArenaId) -> Option<ArenaVk> {
        self.arenas.get(&id).copied()
    }

    /// Forgets an arena (its homes must already be gone from the ranges).
    pub fn remove_arena(&mut self, id: ArenaId) -> Result<()> {
        if Arc::make_mut(&mut self.arenas).remove(&id).is_some() {
            Ok(())
        } else {
            Err(crate::error::Error::Other(format!(
                "remove_arena: no Vulkan object for arena {}",
                id.0
            )))
        }
    }

    /// The title address range → home table (the engine's snapshot).
    /// Every home of the range table, as (title range, arena, offset of the
    /// range's start in the arena): the memory path's directory
    /// (`mempath::fill`).
    pub fn homes(&self) -> Vec<(Range, ArenaId, u64)> {
        self.ranges
            .overlapping(Range {
                start: 0,
                end: u64::MAX,
            })
            .into_iter()
            .map(|(r, h)| (r, h.arena, h.offset))
            .collect()
    }

    /// The size of `arena`'s buffer, if it has its Vulkan object.
    pub fn arena_size(&self, arena: ArenaId) -> Option<u64> {
        self.arenas.get(&arena).map(|a| a.size)
    }

    pub fn ranges(&self) -> &victory_mem::RangeTable {
        self.ranges.as_ref()
    }

    /// Takes the engine's newer range snapshot.
    pub fn set_ranges(&mut self, ranges: std::sync::Arc<victory_mem::RangeTable>) {
        self.ranges = ranges;
    }

    /// Translates `[addr, addr + len)`: one arena, or a [`Miss`]. Never
    /// called under the submitter's lock (`Resolver::resolve` may run the
    /// arena glue's hook, which imports memory: tens of ms).
    pub fn resolve(&self, addr: u64, len: u64) -> std::result::Result<Resolved, Miss> {
        let (r, home) = self.ranges.lookup(addr).ok_or(Miss::Homeless(addr))?;
        let end = addr.saturating_add(len);
        if end > r.end {
            return Err(Miss::Straddles(Range { start: addr, end }));
        }
        // No Vulkan object for the home's arena yet: a miss, not a panic.
        let arena = self
            .arenas
            .get(&home.arena)
            .ok_or(Miss::Unbound(home.arena, addr))?;
        let offset = home
            .offset
            .checked_add(addr - r.start)
            .ok_or(Miss::Homeless(addr))?;
        // The arena's object may cover less than its homes (lazy class A
        // imports only the committed run, vk-mem 12-02): past its end is a
        // straddle, never an address outside the buffer.
        if offset.saturating_add(len) > arena.size {
            return Err(Miss::Straddles(Range { start: addr, end }));
        }
        let address = arena
            .address
            .checked_add(offset)
            .ok_or(Miss::Homeless(addr))?;
        Ok(Resolved {
            arena: home.arena,
            class: home.class,
            buffer: arena.buffer,
            offset,
            address,
            room: (r.end - addr).min(arena.size - offset),
        })
    }

    /// Wave 32: like [`resolve`](Self::resolve), also returning
    /// `(valid_lo, valid_hi, base_card_addr)` for the entire contiguous
    /// home+arena run so callers can cache hits in 2 integer compares.
    pub fn resolve_with_bounds(
        &self,
        addr: u64,
        len: u64,
    ) -> std::result::Result<(Resolved, u64, u64, u64), Miss> {
        let (r, home) = self.ranges.lookup(addr).ok_or(Miss::Homeless(addr))?;
        let end = addr.saturating_add(len);
        if end > r.end {
            return Err(Miss::Straddles(Range { start: addr, end }));
        }
        let arena = self
            .arenas
            .get(&home.arena)
            .ok_or(Miss::Unbound(home.arena, addr))?;
        let offset = home
            .offset
            .checked_add(addr - r.start)
            .ok_or(Miss::Homeless(addr))?;
        if offset.saturating_add(len) > arena.size {
            return Err(Miss::Straddles(Range { start: addr, end }));
        }
        let address = arena
            .address
            .checked_add(offset)
            .ok_or(Miss::Homeless(addr))?;
        let base_card = arena
            .address
            .checked_add(home.offset)
            .ok_or(Miss::Homeless(addr))?;
        let valid_hi = r
            .end
            .min(r.start.saturating_add(arena.size.saturating_sub(home.offset)));
        let res = Resolved {
            arena: home.arena,
            class: home.class,
            buffer: arena.buffer,
            offset,
            address,
            room: (r.end - addr).min(arena.size - offset),
        };
        Ok((res, r.start, valid_hi, base_card))
    }

    /// Stage 4A Phase 2 (`bda`): the card address the first byte of the
    /// 64 KiB title page at `page_start` would have (wrapping where the page
    /// starts before its home: only bytes inside the home are ever read), and
    /// the home's class. The home is the one of the page's first byte, else
    /// of its last; `None` if neither has a home with a Vulkan object that
    /// covers the byte.
    pub fn page_card(&self, page_start: u64) -> Option<(u64, victory_mem::Class)> {
        for probe in [page_start, page_start.checked_add(0xFFFF)?] {
            let Some((r, home)) = self.ranges.lookup(probe) else {
                continue;
            };
            let arena = self.arenas.get(&home.arena)?;
            let offset = home.offset.checked_add(probe - r.start)?;
            if offset >= arena.size {
                return None;
            }
            let at = arena.address.checked_add(offset)?;
            return Some((at.wrapping_sub(probe - page_start), home.class));
        }
        None
    }

    /// Translates a root view / descriptor address whose length the title
    /// did not give (D3D12 root views have none): the room to the end of
    /// its home or of the arena's object, whichever comes first, is the
    /// length (D3's bound).
    pub fn resolve_open(&self, addr: u64) -> std::result::Result<Resolved, Miss> {
        let (r, home) = self.ranges.lookup(addr).ok_or(Miss::Homeless(addr))?;
        let mut len = r.end - addr;
        if let Some(arena) = self.arenas.get(&home.arena)
            && let Some(offset) = home.offset.checked_add(addr - r.start)
        {
            len = len.min(arena.size.saturating_sub(offset));
            if len == 0 {
                return Err(Miss::Straddles(Range {
                    start: addr,
                    end: addr + 1,
                }));
            }
        }
        self.resolve(addr, len)
    }
}

/// The arena glue's hook for [`Miss::Unbound`] (vk-mem, WP-M10): makes the
/// arena's Vulkan object (class A's lazy host import), publishes it with
/// `Backend::add_arena`, and returns it; `None` if it can't. Called on the
/// recording thread; must be idempotent (two threads can miss one arena at
/// once: the second gets the first's object).
pub type UnboundHook = Box<dyn Fn(ArenaId) -> Option<ArenaVk> + Send + Sync>;

/// Card-handed addresses that resolved to nothing (Q5, rung 2: zero, or
/// every one explained).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResolveStats {
    /// No home at the address.
    pub homeless: u64,
    /// The range ran out of its home.
    pub straddles: u64,
    /// A home whose arena the hook couldn't bind (or no hook).
    pub unbound: u64,
    /// Arenas the hook bound.
    pub bound: u64,
}

impl ResolveStats {
    /// Misses of every kind (what rung 2 checks).
    pub fn missed(&self) -> u64 {
        self.homeless + self.straddles + self.unbound
    }
}

/// Logged misses, at most (then counted only).
const LOGGED_MISSES: u64 = 16;

/// The resolve path every card-handed address takes (descriptors, root
/// views, indirect arguments): [`AddrTable::resolve`] on the caller's
/// snapshot, the unbound hook and one retry, and the miss counters.
#[derive(Default)]
pub struct Resolver {
    hook: std::sync::OnceLock<UnboundHook>,
    homeless: std::sync::atomic::AtomicU64,
    straddles: std::sync::atomic::AtomicU64,
    unbound: std::sync::atomic::AtomicU64,
    bound: std::sync::atomic::AtomicU64,
}

impl Resolver {
    /// Installs the arena glue's hook (once; `false` if one was already set).
    pub fn set_hook(&self, hook: UnboundHook) -> bool {
        self.hook.set(hook).is_ok()
    }

    /// `[addr, addr + len)` in `snap` (`len` `None`: open, as a root view).
    /// On [`Miss::Unbound`] the hook binds the arena, which is put into
    /// `snap` (copy on write) before one retry. Misses are counted, and the
    /// first [`LOGGED_MISSES`] logged with the address's 4 GiB band.
    pub fn resolve(
        &self,
        snap: &mut Arc<AddrTable>,
        addr: u64,
        len: Option<u64>,
    ) -> std::result::Result<Resolved, Miss> {
        use std::sync::atomic::Ordering::Relaxed;
        let look = |t: &AddrTable| match len {
            Some(n) => t.resolve(addr, n),
            None => t.resolve_open(addr),
        };
        let mut got = look(snap);
        if let Err(Miss::Unbound(id, _)) = got
            && let Some(vk) = self.hook.get().and_then(|h| h(id))
        {
            self.bound.fetch_add(1, Relaxed);
            Arc::make_mut(snap).add_arena(id, vk);
            got = look(snap);
        }
        if let Err(m) = got {
            let n = match m {
                Miss::Homeless(_) => &self.homeless,
                Miss::Straddles(_) => &self.straddles,
                Miss::Unbound(..) => &self.unbound,
            };
            n.fetch_add(1, Relaxed);
            let s = self.stats();
            if s.missed() <= LOGGED_MISSES {
                eprintln!(
                    "victory-vk: card address {addr:#x} (band {:#x}) resolved to nothing: {m:?}",
                    addr >> 32
                );
            }
        }
        got
    }

    pub fn stats(&self) -> ResolveStats {
        use std::sync::atomic::Ordering::Relaxed;
        ResolveStats {
            homeless: self.homeless.load(Relaxed),
            straddles: self.straddles.load(Relaxed),
            unbound: self.unbound.load(Relaxed),
            bound: self.bound.load(Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn vk_cpu_the_resolver_binds_unbound_arenas_once_and_counts_misses() {
        // vk-mem's lazy class A (main 12-02) and the homeless counter (Q5).
        let mut ranges = victory_mem::RangeTable::new();
        let home = |id| Home {
            class: Class::Section,
            kind: Kind::CardOnly,
            arena: ArenaId(id),
            offset: 0,
        };
        ranges
            .insert(Range::new(0x1_0000_0000, 0x1000), home(7))
            .unwrap();
        ranges
            .insert(Range::new(0x2_0000_0000, 0x1000), home(8))
            .unwrap();
        let mut snap = Arc::new(AddrTable::new(Arc::new(ranges)));
        let r = Resolver::default();
        // No hook: unbound counts as a miss.
        assert_eq!(
            r.resolve(&mut snap, 0x1_0000_0010, Some(4)),
            Err(Miss::Unbound(ArenaId(7), 0x1_0000_0010))
        );
        let calls = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let c = calls.clone();
        assert!(r.set_hook(Box::new(move |id| {
            c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            (id == ArenaId(7)).then_some(ArenaVk {
                buffer: vk::Buffer::from_raw(7),
                address: 0x70_0000,
                size: 0x1000,
            })
        })));
        assert!(!r.set_hook(Box::new(|_| None)), "one hook");
        let before = snap.clone();
        let got = r.resolve(&mut snap, 0x1_0000_0010, None).unwrap();
        assert_eq!((got.address, got.room), (0x70_0010, 0x1000 - 0x10));
        // The caller's snapshot took the arena; other snapshots didn't.
        assert!(r.resolve(&mut snap, 0x1_0000_0020, Some(4)).is_ok());
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert!(before.resolve(0x1_0000_0010, 4).is_err());
        // The hook can't bind 8; nothing at 3; 7's range runs out.
        assert!(r.resolve(&mut snap, 0x2_0000_0000, Some(4)).is_err());
        assert!(r.resolve(&mut snap, 0x3_0000_0000, None).is_err());
        assert!(r.resolve(&mut snap, 0x1_0000_0FF0, Some(0x20)).is_err());
        assert_eq!(
            r.stats(),
            ResolveStats {
                homeless: 1,
                straddles: 1,
                unbound: 2,
                bound: 1
            }
        );
        assert_eq!(r.stats().missed(), 4);
    }

    use victory_mem::{Class, Home, Kind};

    fn table() -> AddrTable {
        let mut ranges = victory_mem::RangeTable::default();
        for (id, base) in [(1u32, 0x1000_0000u64), (2, 0x1010_0000)] {
            let home = Home {
                class: Class::Section,
                kind: Kind::CardOnly,
                arena: ArenaId(id),
                offset: 0,
            };
            ranges.insert(Range::new(base, 0x10_0000), home).unwrap();
        }
        let mut t = AddrTable::new(std::sync::Arc::new(ranges));
        for id in [1u32, 2] {
            t.add_arena(
                ArenaId(id),
                ArenaVk {
                    buffer: vk::Buffer::from_raw(id as u64),
                    address: 0xAA00_0000 * id as u64,
                    size: 0x10_0000,
                },
            );
        }
        t
    }

    #[test]
    fn vk_cpu_resolve_gives_buffer_offset_and_address() {
        let t = table();
        let r = t.resolve(0x1000_1000, 0x100).unwrap();
        assert_eq!(
            (r.arena, r.offset, r.address),
            (ArenaId(1), 0x1000, 0xAA00_0000 + 0x1000)
        );
        assert_eq!(r.room, 0x10_0000 - 0x1000);
    }

    #[test]
    fn vk_cpu_open_roots_pool_offsets_clones_and_snapshots() {
        let t = table();
        // A root view has no length: the home's room is the length.
        let r = t.resolve_open(0x1010_0010).unwrap();
        assert_eq!(
            (r.arena, r.offset, r.room),
            (ArenaId(2), 0x10, 0x10_0000 - 0x10)
        );
        assert_eq!(r.address, 0xAA00_0000 * 2 + 0x10);
        assert_eq!(
            t.resolve_open(0x3000_0000),
            Err(Miss::Homeless(0x3000_0000))
        );
        // A home at a virtual offset of its arena (class B: its place in the
        // pool buffer).
        let home = Home {
            class: Class::Section,
            kind: Kind::CardOnly,
            arena: ArenaId(5),
            offset: 0x40_0000,
        };
        let mut ranges = victory_mem::RangeTable::new();
        ranges
            .insert(Range::new(0x5_0000_0000, 0x2_0000), home)
            .unwrap();
        let mut b = AddrTable::new(std::sync::Arc::new(ranges));
        b.add_arena(
            ArenaId(5),
            ArenaVk {
                buffer: vk::Buffer::from_raw(5),
                address: 0x1_0000_0000,
                size: 1 << 37,
            },
        );
        let r = b.resolve(0x5_0000_8000, 0x100).unwrap();
        assert_eq!(
            (r.arena, r.offset, r.address, r.room),
            (ArenaId(5), 0x40_8000, 0x1_0040_8000, 0x1_8000)
        );
        // Up to the home's end fits; one byte more runs out of it.
        assert!(b.resolve(0x5_0001_FF00, 0x100).is_ok());
        assert!(matches!(
            b.resolve(0x5_0001_FF00, 0x101),
            Err(Miss::Straddles(_))
        ));
        // Clones are independent snapshots.
        let mut c = b.clone();
        c.remove_arena(ArenaId(5)).unwrap();
        assert_eq!(
            c.resolve(0x5_0000_8000, 4),
            Err(Miss::Unbound(ArenaId(5), 0x5_0000_8000)),
            "a home without a Vulkan object: unbound, not homeless"
        );
        assert!(b.resolve(0x5_0000_8000, 4).is_ok());
        assert!(c.remove_arena(ArenaId(5)).is_err(), "removed twice");
        // A newer range snapshot from the engine.
        let mut ranges2 = victory_mem::RangeTable::new();
        ranges2
            .insert(
                Range::new(0x6_0000_0000, 0x1000),
                Home { offset: 0, ..home },
            )
            .unwrap();
        b.set_ranges(std::sync::Arc::new(ranges2));
        assert!(b.resolve(0x5_0000_8000, 4).is_err());
        assert_eq!(b.resolve(0x6_0000_0010, 4).unwrap().offset, 0x10);
        // Zero length is a valid lookup of one address.
        assert!(b.resolve(0x6_0000_0010, 0).is_ok());
    }

    #[test]
    fn vk_cpu_a_range_past_the_arenas_object_is_a_straddle() {
        // vk-mem 12-02 (WP-M10): a lazily imported class A arena covers its
        // committed run only; a home address past it must miss, not resolve
        // outside the buffer.
        let mut ranges = victory_mem::RangeTable::new();
        let home = Home {
            class: Class::Section,
            kind: Kind::CardOnly,
            arena: ArenaId(9),
            offset: 0,
        };
        ranges
            .insert(Range::new(0x7_0000_0000, 0x40_0000), home)
            .unwrap();
        let mut t = AddrTable::new(std::sync::Arc::new(ranges));
        t.add_arena(
            ArenaId(9),
            ArenaVk {
                buffer: vk::Buffer::from_raw(9),
                address: 0x9000_0000,
                size: 0x10_0000,
            },
        );
        assert!(
            t.resolve(0x7_0000_0000, 0x10_0000).is_ok(),
            "exactly the import"
        );
        assert!(matches!(
            t.resolve(0x7_000F_FF00, 0x200),
            Err(Miss::Straddles(_))
        ));
        assert!(matches!(
            t.resolve_open(0x7_0020_0000),
            Err(Miss::Straddles(_))
        ));
        // An open view inside the import ends where the import does.
        let r = t.resolve_open(0x7_000F_0000).unwrap();
        assert_eq!((r.offset, r.room), (0xF_0000, 0x1_0000));
    }

    #[test]
    fn vk_cpu_a_range_across_two_arenas_is_refused() {
        let t = table();
        assert!(matches!(
            t.resolve(0x100F_F000, 0x2000),
            Err(Miss::Straddles(_))
        ));
        assert_eq!(t.resolve(0x2000_0000, 4), Err(Miss::Homeless(0x2000_0000)));
    }
}
