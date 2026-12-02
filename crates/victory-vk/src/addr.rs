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

use std::collections::HashMap;
use std::sync::Arc;

use ash::vk;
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
}

#[derive(Clone)]
pub struct AddrTable {
    /// The engine's range snapshot (shared, never edited here).
    ranges: Arc<RangeTable>,
    /// Vulkan objects by arena; copied on write when an arena is added or
    /// removed, so clones stay cheap and lookups never allocate.
    arenas: Arc<HashMap<ArenaId, ArenaVk>>,
}

impl AddrTable {
    /// A table over the engine's range snapshot, with no arenas yet.
    pub fn new(ranges: std::sync::Arc<victory_mem::RangeTable>) -> AddrTable {
        AddrTable {
            ranges,
            arenas: Arc::new(HashMap::new()),
        }
    }

    /// Registers an arena's Vulkan object.
    pub fn add_arena(&mut self, id: ArenaId, vk: ArenaVk) {
        Arc::make_mut(&mut self.arenas).insert(id, vk);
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
    pub fn ranges(&self) -> &victory_mem::RangeTable {
        self.ranges.as_ref()
    }

    /// Takes the engine's newer range snapshot.
    pub fn set_ranges(&mut self, ranges: std::sync::Arc<victory_mem::RangeTable>) {
        self.ranges = ranges;
    }

    /// Translates `[addr, addr + len)`: one arena, or a [`Miss`].
    pub fn resolve(&self, addr: u64, len: u64) -> std::result::Result<Resolved, Miss> {
        let (r, home) = self.ranges.lookup(addr).ok_or(Miss::Homeless(addr))?;
        let end = addr.saturating_add(len);
        if end > r.end {
            return Err(Miss::Straddles(Range { start: addr, end }));
        }
        // No Vulkan object for the home's arena yet: a miss, not a panic.
        let arena = self.arenas.get(&home.arena).ok_or(Miss::Homeless(addr))?;
        let offset = home
            .offset
            .checked_add(addr - r.start)
            .ok_or(Miss::Homeless(addr))?;
        let address = arena
            .address
            .checked_add(offset)
            .ok_or(Miss::Homeless(addr))?;
        Ok(Resolved {
            arena: home.arena,
            buffer: arena.buffer,
            offset,
            address,
            room: r.end - addr,
        })
    }

    /// Translates a root view / descriptor address whose length the title
    /// did not give (D3D12 root views have none): the home's room is the
    /// length.
    pub fn resolve_open(&self, addr: u64) -> std::result::Result<Resolved, Miss> {
        let (r, _) = self.ranges.lookup(addr).ok_or(Miss::Homeless(addr))?;
        self.resolve(addr, r.end - addr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;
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
        assert!(
            c.resolve(0x5_0000_8000, 4).is_err(),
            "no Vulkan object: a miss"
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
    fn vk_cpu_a_range_across_two_arenas_is_refused() {
        let t = table();
        assert!(matches!(
            t.resolve(0x100F_F000, 0x2000),
            Err(Miss::Straddles(_))
        ));
        assert_eq!(t.resolve(0x2000_0000, 4), Err(Miss::Homeless(0x2000_0000)));
    }
}
