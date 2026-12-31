//! The four numbers of a strands entity's fade, as plain reads with the
//! thread's kind given as a value, so that a helper can have the answer
//! of the walk's thread.
//!
//! The title's getter (slot 178h of the entity's class) reads one of two
//! copies of a few scene-wide constants, and picks the copy by the kind of
//! the thread that asks, a word of its thread-local storage. That is the
//! only thing of the thread in it. Two getters exist, and two of the slot
//! they ask first (180h); an entity of any other pair has no answer here.

use crate::enginehook_cpu::rt_gather::core::mem::Memory;
use crate::enginehook_cpu::rt_gather::core::sse::v4::V4;

/// What the getters go through (absolute addresses, and the two slots).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fades {
    pub slot: u64,
    pub slot_first: u64,
    /// The getter whose factors come from the constants, and the one
    /// whose second number is the entity's own; each with the one it asks
    /// first.
    pub shared: u64,
    pub shared_first: u64,
    pub own: u64,
    pub own_first: u64,
    /// The block with the two copies.
    pub copies: u64,
    /// The image's 1.0, the step between the first two numbers, and the
    /// two values the third is one of.
    pub one: u64,
    pub step: u64,
    pub pick: u64,
}

mod at {
    /// Entity.
    pub const DISTANCE: u64 = 0x2B4;
    pub const SECOND: u64 = 0x2C0;
    pub const FLAGS_2D0: u64 = 0x2D0;
    pub const FLAGS_2FC: u64 = 0x2FC;
    pub const FLAGS_33C: u64 = 0x33C;
    /// Constants, in a copy.
    pub const ALL: u64 = 0x00;
    pub const A: u64 = 0x08;
    pub const B: u64 = 0x0C;
    pub const C: u64 = 0x10;
    pub const D: u64 = 0x1C;
    pub const E: u64 = 0x2C;
    pub const F: u64 = 0x30;
    pub const G: u64 = 0x34;
}

/// The copy a thread of `kind` reads, from the block's start: the render's
/// for the kinds with bits 1, 2 or 5, else the game's.
fn copy(kind: u32) -> u64 {
    if kind & 0x26 != 0 { 0x100 } else { 0x80 }
}

/// What the getter of `entity` answers on a thread of `kind`; `None` when
/// its class has another getter in either slot.
pub fn fade<M: Memory>(m: &M, f: &Fades, kind: u32, entity: u64) -> Option<V4> {
    let class = m.u64(entity);
    let (getter, first) = (m.u64(class + f.slot), m.u64(class + f.slot_first));
    let c = |at: u64| m.f32(f.copies + copy(kind) + at);
    let flags = m.u8(entity + at::FLAGS_33C);
    let first = if first == f.shared_first {
        if flags & 0x1A == 2 {
            c(at::F) * c(at::A)
        } else if flags & 4 != 0 {
            c(at::G) * c(at::B)
        } else {
            c(at::ALL)
        }
    } else if first == f.own_first {
        if m.u8(entity + at::FLAGS_2FC) & 1 != 0 {
            c(at::ALL)
        } else {
            c(at::C) * c(at::ALL)
        }
    } else {
        return None;
    };
    let distance = i64::from(m.u32(entity + at::DISTANCE)) as f32;
    if getter == f.shared {
        let mut factor = if flags & 0x10 != 0 {
            c(at::D)
        } else {
            m.f32(f.one)
        };
        if flags & 2 != 0 {
            factor *= c(at::E);
        } else if flags & 4 != 0 {
            factor = c(at::F) * factor * c(at::A);
        }
        let near = first * distance;
        let third = m.f32(
            f.pick
                + if m.u8(entity + at::FLAGS_2D0) & 2 == 0 {
                    4
                } else {
                    0
                },
        );
        Some([near, near + m.f32(f.step), third, factor])
    } else if getter == f.own {
        Some([m.f32(entity + at::SECOND), distance, 0.0, 0.0].map(|x| first * x))
    } else {
        None
    }
}

#[cfg(test)]
#[path = "tests/fade.rs"]
mod tests;
