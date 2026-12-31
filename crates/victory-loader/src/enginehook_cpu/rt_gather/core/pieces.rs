//! The fourth stretch of the general arm: the entity's pieces, and for each
//! the calls the walk makes for it (geometry, then instance).
//!
//! The look fills a `Piece` for every piece that passes the scene's mask.
//! Each call is described by what the title's closure would pass on; what
//! needs the geometry record (which only exists once the commit has asked
//! for it) is left as a rule the commit applies.

use crate::enginehook_cpu::rt_gather::core::entry::{Entry, is_built};
use crate::enginehook_cpu::rt_gather::core::mem::Memory;
use crate::enginehook_cpu::rt_gather::core::place::Place;
use crate::enginehook_cpu::rt_gather::core::prep::Prep;
use crate::enginehook_cpu::rt_gather::core::vec::{self as x, X};
use crate::enginehook_cpu::rt_gather::core::world::World;

mod at {
    /// Scene: the three dwords that switch the three calls on, the byte
    /// that forces the second, the scene's mask, the copy's radius limit.
    pub const CALL_0: (u64, u64) = (0xF4, 0xF8);
    pub const CALL_1: u64 = 0xFC;
    pub const CALL_2: u64 = 0x100;
    pub const FORCE_1: u64 = 0x310;
    pub const MASK: u64 = 0xF0;
    pub const RADIUS_LIMIT: u64 = 0x2B0 + 0x124;
    /// Piece.
    pub const P_OPAQUE: u64 = 0x30;
    pub const P_SHAPE_ROW: u64 = 0x33;
    pub const P_MASKS: u64 = 0x34;
    pub const P_FLAGS: u64 = 0x35;
    pub const P_COUNT: u64 = 0x36;
    pub const P_WORD_14: u64 = 0x14;
    pub const P_WORD_16: u64 = 0x16;
    /// Entity.
    pub const E_FLAGS_125: u64 = 0x125;
    pub const E_FLAGS_12A: u64 = 0x12A;
    pub const E_RADIUS: u64 = 0xF0;
}

/// The fourth argument of a call: nothing, or the index of the entity's
/// height in the title's table of heights, which the commit finds or makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fourth {
    Zero,
    Height,
}

/// One call of the closure for a piece.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Call {
    /// Which of the three (the closure's second argument).
    pub which: u32,
    pub a3: u8,
    pub a4: Fourth,
    pub a5: u8,
    /// The call hands the attached record and the piece's number in it.
    pub a6: bool,
    /// Room for what lets the commit ask for the geometry's lines ahead:
    /// the mixed key of the title's table and the index of the entity's
    /// record there. Not filled yet (0, and `u32::MAX`).
    pub key: u64,
    pub slot: u32,
}

impl Call {
    pub const fn new(which: u32, a3: u8, a4: Fourth, a5: u8, a6: bool) -> Self {
        Self {
            which,
            a3,
            a4,
            a5,
            a6,
            key: 0,
            slot: u32::MAX,
        }
    }
}

/// One piece of an entity that passed the scene's mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub piece: u64,
    /// From the entity's second list (v689).
    pub second_list: bool,
    /// The piece counts in the attached record (v660 as a byte).
    pub counts: bool,
    /// The count of such pieces before this one (v6C4), as long as no
    /// earlier piece of the entity was cut short by a full table of heights.
    pub counted: u32,
    /// The piece's number of parts less one (v318).
    pub v318: u32,
    /// The piece's four rows (v128, v118, v108, vF8).
    pub rows: [[u8; 16]; 4],
    pub calls: [Option<Call>; 3],
}

/// The piece's rows: the entity's, through the shape's row for this piece
/// when the shape has one.
fn rows<M: Memory>(m: &M, e: &Entry, place: &Place, shape: u64, piece: u64) -> [[u8; 16]; 4] {
    let plain = [place.v5d8, place.v678, place.v258, place.v248];
    let index = u32::from(m.u8(piece + at::P_SHAPE_ROW));
    if shape == 0 || e.kind1 || m.u32(shape + 8) <= index {
        return plain;
    }
    let b = m.u64(shape) + 0x30 * u64::from(index);
    let f = |off: u64| X::splat(m.f32(b + off));
    let [r0, r1, r2, p] = plain.map(X::from_bytes);
    let column = |k: u64| x::fmadd(r2, f(0x20 + k), x::fmadd(r1, f(0x10 + k), x::mul(r0, f(k))));
    let last = x::fmadd(r2, f(0x2C), x::fmadd(f(0x1C), r1, x::fmadd(f(0x0C), r0, p)));
    [
        column(0).bytes(),
        column(4).bytes(),
        column(8).bytes(),
        last.bytes(),
    ]
}

/// The pieces of one entity, in the walk's order.
///
/// `merged`: a strands entity taken as one body, whose pieces get no call.
pub fn pieces<M: Memory>(
    m: &M,
    w: &World,
    s: u64,
    e: &Entry,
    place: &Place,
    prep: &Prep,
    merged: bool,
    out: &mut Vec<Piece>,
) {
    let list = m.u64(prep.pieces);
    let mask = m.u32(s + at::MASK) >> 8;
    let switch = u32::from(w.piece_switch) << 5;
    let word = m.u64(e.record + 8);
    let a3 = |plain: u8| if e.kind1 { 0x80 } else { plain };
    let call_0 = !merged && m.u32(s + at::CALL_0.0) != 0 && m.u32(s + at::CALL_0.1) != 0;
    let call_1 = !merged
        && if m.u32(s + at::CALL_1) != 0 {
            m.u8(s + at::FORCE_1) | prep.v5e0 != 0
        } else {
            prep.v5e0 != 0
        };
    let call_2 = !merged && (m.u32(s + at::CALL_2) != 0 || prep.v5e4);
    let mut counted = prep.counted;
    let second = if prep.second != 0 {
        m.u64(prep.second)
    } else {
        0
    };
    for j in 0..u64::from(prep.count + prep.second_count) {
        let second_list = j >= u64::from(prep.count);
        let piece = if second_list {
            m.u64(second + 8 * (j - u64::from(prep.count)))
        } else {
            m.u64(list + 8 * j)
        };
        let masks = u32::from(m.u8(piece + at::P_MASKS));
        let switched = switch & masks != 0;
        if mask & masks == 0 {
            counted += u32::from(switched);
            continue;
        }
        let counts = prep.attached != 0 && switched;
        out.push(Piece {
            piece,
            second_list,
            counts,
            counted,
            v318: u32::from(m.u16(piece + at::P_COUNT)).wrapping_sub(1),
            rows: rows(m, e, place, prep.shape, piece),
            calls: [
                call_0.then(|| {
                    Call::new(
                        0,
                        a3(0x60),
                        Fourth::Zero,
                        if e.high_125 {
                            4
                        } else {
                            (word >> 0x3A) as u8 & 8
                        },
                        counts,
                    )
                }),
                call_1.then(|| Call::new(1, a3(4), Fourth::Zero, prep.v5e0, false)),
                call_2.then(|| {
                    if prep.v5e4 {
                        Call::new(2, a3(0x40), Fourth::Height, 4, false)
                    } else {
                        Call::new(2, a3(0x40), Fourth::Zero, 0, false)
                    }
                }),
            ],
        });
        counted += u32::from(counts);
    }
}

/// What the closure passes to the title's "find or make the geometry", less
/// the scene, the entity and the piece themselves, the address of a local of
/// the walk and three zeros.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub level: u32,
    pub v528: u64,
    pub v530: u64,
    /// The flags, already shifted (argument 8).
    pub flags: u32,
    pub a9: u32,
    pub which: u32,
    pub v318: u32,
    pub v5a8: u32,
    pub attached: u64,
    pub counted: u32,
    pub a18: u8,
    pub bit56: u8,
    pub a20: u8,
    pub a21: u32,
}

/// What the closure passes to the title's "add an instance" as far as the look
/// knows it. The geometry record and its index come from the commit; so does
/// the mask when the record says "own mask".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Instance {
    /// Argument 7 when the geometry record's bit 6 is clear (else 10h).
    pub mask: u8,
    pub a6: u8,
    pub a8: Fourth,
    pub a10: u8,
    pub a11: u8,
}

/// The mask argument of the instance, given the geometry record's flags.
#[inline]
pub fn instance_mask(geometry_flags: u32, plain: u8) -> u8 {
    if geometry_flags & 0x40 != 0 {
        0x10
    } else {
        plain
    }
}

/// Steps 1 and 2 of the closure. `cut` is the number of earlier pieces of
/// this entity that counted and were cut short at the commit.
pub fn geometry<M: Memory>(
    m: &M,
    e: &Entry,
    prep: &Prep,
    piece: &Piece,
    call: &Call,
    cut: u32,
) -> Geometry {
    let word = m.u64(e.record + 8);
    let mut fl = if e.high_125 || m.u8(e.entity + at::E_FLAGS_125) & 4 != 0 {
        3
    } else if e.kind1 {
        2
    } else {
        (word >> 55) as u32 & 2
    };
    let bit56 = (word >> 56) as u8 & 1;
    let own = is_built(e.kind) || e.kind1 || bit56 != 0;
    if own {
        fl |= 0x40;
    }
    Geometry {
        level: e.level,
        v528: e.v528,
        v530: prep.v530,
        flags: fl << 16,
        a9: prep.v67c | u32::from(piece.second_list) << 7,
        which: call.which,
        v318: piece.v318,
        v5a8: prep.v5a8,
        attached: if call.a6 { prep.attached } else { 0 },
        counted: if call.a6 { piece.counted - cut } else { 0 },
        a18: m.u8(e.entity + at::E_FLAGS_12A) >> 1 & 1,
        bit56: if own { bit56 } else { 0 },
        a20: (word >> 58) as u8 & 7,
        a21: m.u32(e.record + 0x14),
    }
}

/// Steps 6 to 10 of the closure.
pub fn instance<M: Memory>(m: &M, s: u64, e: &Entry, piece: &Piece, call: &Call) -> Instance {
    let word = m.u64(e.record + 8);
    let mask = if word & 0x3FC0 != 0 {
        (word >> 6) as u8
    } else {
        call.a3
    };
    let mut a11 = m.u8(e.record + 0xF) & 2 != 0;
    if a11 && e.high_125 {
        a11 = e.v56c > 0.0 && e.v56c > e.distance2;
    }
    let a11 = a11 && m.f32(e.entity + at::E_RADIUS) >= m.f32(s + at::RADIUS_LIMIT);
    let p = piece.piece;
    let a10 = if m.u16(p + at::P_WORD_16) != 0 {
        true
    } else {
        let f = m.u8(p + at::P_FLAGS);
        let v = if f & 1 != 0 || m.u16(p + at::P_WORD_14) != 0 {
            0
        } else {
            u32::from(m.u8(p + at::P_OPAQUE)) << 7
        };
        v | u32::from(f >> 1) != 0
    };
    Instance {
        mask,
        a6: call.a5,
        a8: call.a4,
        a10: u8::from(a10),
        a11: u8::from(a11),
    }
}

#[cfg(test)]
#[path = "tests/pieces.rs"]
mod tests;
