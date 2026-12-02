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

use ash::vk;
use victory_mem::{ArenaId, Range};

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
    // (implementation: WP-02: Arc<victory_mem::RangeTable> + an Arc'd map
    //  ArenaId → ArenaVk, copied on write)
}

impl AddrTable {
    /// A table over the engine's range snapshot, with no arenas yet.
    pub fn new(ranges: std::sync::Arc<victory_mem::RangeTable>) -> AddrTable {
        todo!("WP-02")
    }

    /// Registers an arena's Vulkan object.
    pub fn add_arena(&mut self, id: ArenaId, vk: ArenaVk) {
        todo!("WP-02")
    }

    /// Forgets an arena (its homes must already be gone from the ranges).
    pub fn remove_arena(&mut self, id: ArenaId) -> Result<()> {
        todo!("WP-02")
    }

    /// The title address range → home table (the engine's snapshot).
    pub fn ranges(&self) -> &victory_mem::RangeTable {
        todo!("WP-02")
    }

    /// Takes the engine's newer range snapshot.
    pub fn set_ranges(&mut self, ranges: std::sync::Arc<victory_mem::RangeTable>) {
        todo!("WP-02")
    }

    /// Translates `[addr, addr + len)`: one arena, or a [`Miss`].
    pub fn resolve(&self, addr: u64, len: u64) -> std::result::Result<Resolved, Miss> {
        todo!("WP-02")
    }

    /// Translates a root view / descriptor address whose length the title
    /// did not give (D3D12 root views have none): the home's room is the
    /// length.
    pub fn resolve_open(&self, addr: u64) -> std::result::Result<Resolved, Miss> {
        todo!("WP-02")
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
    #[ignore = "WP-02: not built yet"]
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
    #[ignore = "WP-02: not built yet"]
    fn vk_cpu_a_range_across_two_arenas_is_refused() {
        let t = table();
        assert!(matches!(
            t.resolve(0x100F_F000, 0x2000),
            Err(Miss::Straddles(_))
        ));
        assert_eq!(t.resolve(0x2000_0000, 4), Err(Miss::Homeless(0x2000_0000)));
    }
}
