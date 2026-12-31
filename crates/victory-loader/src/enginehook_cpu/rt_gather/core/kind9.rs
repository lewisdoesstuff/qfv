//! Kind 9: an entity that stands in several places at once. Its pieces come
//! from two lists, and each place gets an instance of its own for every
//! piece whose geometry exists.

use crate::enginehook_cpu::rt_gather::core::entry::Entry;
use crate::enginehook_cpu::rt_gather::core::mem::Memory;
use crate::enginehook_cpu::rt_gather::core::place::from_camera;
use crate::enginehook_cpu::rt_gather::core::title::Title;
use crate::enginehook_cpu::rt_gather::core::vec::X;
use crate::enginehook_cpu::rt_gather::core::world::World;

mod at {
    /// Entity: its places (80h bytes each), how many belong to the first
    /// list of pieces, how many there are, a flag byte, and its id.
    pub const SPOTS: u64 = 0x150;
    pub const FIRST: u64 = 0x160;
    pub const COUNT: u64 = 0x164;
    pub const FLAGS: u64 = 0x168;
    pub const ID: u64 = 0x100;
    pub const SPOT: u64 = 0x80;
    /// The title's record of the id: its table of models (110h bytes each)
    /// and the index of the entity's second model, FFFFh without one.
    pub const R_MODELS: u64 = 0x18;
    pub const R_INDEX: u64 = 0xD8;
    pub const MODEL: u64 = 0x110;
    pub const LEVELS: u64 = 0x50;
}

/// What the entity's fields say before its pieces: `None` when it stands
/// nowhere (nothing is done for it), else its second list of pieces, 0
/// without one (v600).
pub fn second_list<M: Memory, T: Title>(m: &M, title: &T, e: &Entry) -> Option<u64> {
    let ent = e.entity;
    let count = m.u32(ent + at::COUNT);
    if count == 0 || m.u64(ent + at::SPOTS) == 0 {
        return None;
    }
    if m.u8(ent + at::FLAGS) & 2 == 0 || m.u32(ent + at::FIRST) >= count {
        return Some(0);
    }
    let record = title.kind9_record(m.u32(ent + at::ID));
    if record == 0 {
        return Some(0);
    }
    let (index, models) = (m.u16(record + at::R_INDEX), m.u64(record + at::R_MODELS));
    if index == 0xFFFF || models == 0 {
        return Some(0);
    }
    let model = models + u64::from(index) * at::MODEL;
    let level = |l: u32| m.u64(model + at::LEVELS + 8 * u64::from(l));
    Some(if e.level <= 3 && level(e.level) != 0 {
        level(e.level)
    } else {
        level(0)
    })
}

/// One place of the entity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spot {
    /// Its number, the instance's eighth argument.
    pub index: u32,
    /// It belongs to the pieces of the second list.
    pub second: bool,
    pub rows: [[u8; 16]; 4],
}

/// The entity's places, in order.
pub fn spots<M: Memory>(m: &M, w: &World, e: &Entry, out: &mut Vec<Spot>) {
    let ent = e.entity;
    let (base, first) = (m.u64(ent + at::SPOTS), m.u32(ent + at::FIRST));
    if base == 0 {
        return;
    }
    let (camera, weights) = (X::from_bytes(w.camera_cell), X::from(w.cell_weights));
    for index in 0..m.u32(ent + at::COUNT) {
        let b = base + u64::from(index) * at::SPOT;
        // A row as the walk builds it: three floats, and the first again.
        let row = |at: u64| {
            X::from([
                m.f32(b + at),
                m.f32(b + at + 4),
                m.f32(b + at + 8),
                m.f32(b + at),
            ])
            .bytes()
        };
        let mut packed = [0u8; 16];
        for (lane, at) in [0x0Cu64, 0x1C, 0x2C, 0x64].into_iter().enumerate() {
            packed[4 * lane..4 * lane + 4].copy_from_slice(&m.bytes::<4>(b + at));
        }
        let place = from_camera(X::from_bytes(packed), camera, weights);
        out.push(Spot {
            index,
            second: index >= first,
            rows: [row(0), row(0x10), row(0x20), place.bytes()],
        });
    }
}

/// The instance's mask for a place: bits 6..13 of the record's flags when
/// any is set, else 40h.
#[inline]
pub fn spot_mask(flags: u64) -> u8 {
    if flags & 0x3FC0 != 0 {
        (flags >> 6) as u8
    } else {
        0x40
    }
}

#[cfg(test)]
#[path = "tests/kind9.rs"]
pub(crate) mod tests;
