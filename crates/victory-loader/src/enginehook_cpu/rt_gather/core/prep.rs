//! The third stretch of the general arm: what is settled for the whole
//! entity before its pieces are walked.

use crate::enginehook_cpu::rt_gather::core::entry::{Entry, is_built};
use crate::enginehook_cpu::rt_gather::core::mem::Memory;
use crate::enginehook_cpu::rt_gather::core::place::Place;
use crate::enginehook_cpu::rt_gather::core::title::Title;
use crate::enginehook_cpu::rt_gather::core::vec::{self as x, X};
use crate::enginehook_cpu::rt_gather::core::world::World;

mod at {
    /// Scene: "entities carry an id" byte, the second mask, and the bytes
    /// handed to the model's two tests.
    pub const TAGGED: u64 = 0xE9;
    pub const SECOND_MASK: u64 = 0x11A;
    pub const TEST_A: u64 = 0x311;
    pub const TEST_B: u64 = 0x40F;
    /// Entity.
    pub const ATTACHED: u64 = 0x110;
    pub const ATTACHED_WORD: u64 = 0x11C;
    pub const FLAGS_126: u64 = 0x126;
    pub const FLAGS_127: u64 = 0x127;
    pub const TABLE_BUILT: u64 = 0x320;
    pub const KIND_12: (u64, u64) = (0x1E0, 0x780);
    pub const KIND_13: (u64, u64) = (0x380, 0x920);
    /// Model: its lists of pieces by level; a list is a pointer to the
    /// pieces' pointers and, at 8, their number.
    pub const LEVELS: u64 = 0x50;
    /// Piece: the byte of its masks.
    pub const PIECE_MASKS: u64 = 0x34;
}

/// A table the commit must mark as used this frame, and which of the
/// title's two functions does it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Touch {
    pub table: u64,
    pub second_form: bool,
}

/// What holds for every piece of one entity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prep {
    pub near: bool,
    /// `[entity+110h]`, and the count of pieces of lower levels that carry
    /// the switch's bit (v4A0, v6C4).
    pub attached: u64,
    pub counted: u32,
    /// The kind's own field for kinds 12h and 13h (v530). For the others
    /// the title's record of the entity: 0 when the entity cannot have one,
    /// else the commit asks the title (`v530_asked`).
    pub v530: u64,
    pub v530_asked: bool,
    /// The id of the entity's table, -1 without one (v5A8).
    pub v5a8: u32,
    /// 2 when the entity's table is live, else 0 (v67C).
    pub v67c: u32,
    pub touch: Option<Touch>,
    /// The scene tags entities: the commit refreshes the entity's tag row.
    pub tag_row: bool,
    /// Kinds 12h and 13h in a tagging scene: after the entity's record the walk
    /// asks the title's function for the entity, and does nothing more for one it
    /// refuses.
    pub tagged: bool,
    /// The list of pieces at the entity's level (v4A8) and its length.
    pub pieces: u64,
    pub count: u32,
    /// Kind 9's second list of pieces (v600), 0 without one, and its length.
    pub second: u64,
    pub second_count: u32,
    /// The entity's shape record, 0 without one (v668).
    pub shape: u64,
    pub v5e4: bool,
    pub v5e0: u8,
    /// The entity's height in the title's steps (v5B4), its hash's upper
    /// bits and tag (v518, v288) and the height as a half float (v298).
    pub v5b4: i32,
    pub v518: u32,
    pub tag: u8,
    pub half: u16,
}

/// `fmix32`, the title's mixer for the height's key.
#[inline]
pub fn mix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^ h >> 16
}

/// The id of a live table.
fn table_id<M: Memory>(m: &M, record: u64) -> Option<(u64, u32)> {
    if record == 0 {
        return None;
    }
    let table = m.u64(record + 0x20);
    if m.u32(record + 0x1C) == 0 {
        return None;
    }
    let first = m.u64(table);
    (first != 0 && m.u32(first) != u32::MAX).then(|| (table, m.u32(first)))
}

/// The pieces of lower levels that carry the switch's bit.
fn counted_below<M: Memory>(m: &M, w: &World, model: u64, attached: u64, level: u32) -> u32 {
    let mut n = 0;
    let from = (m.u64(m.u64(attached + 0x18)) >> 0x36) as u32 & 3;
    for i in from..level {
        let list = if i <= 3 {
            m.u64(model + at::LEVELS + 8 * u64::from(i))
        } else {
            0
        };
        if list == 0 {
            continue;
        }
        let pieces = m.u64(list);
        for j in 0..u64::from(m.u16(list + 8)) {
            if u32::from(w.piece_switch) << 5
                & u32::from(m.u8(m.u64(pieces + 8 * j) + at::PIECE_MASKS))
                != 0
            {
                n += 1;
            }
        }
    }
    n
}

/// Asks for the line [`prep`] reads behind the attached record of an
/// entity of the general arm (the first read of `counted_below`).
#[inline(always)]
pub fn ask<M: Memory>(m: &M, e: &Entry) {
    let attached = m.u64(e.entity + at::ATTACHED);
    if attached != 0 {
        m.ask(m.u64(attached + 0x18));
    }
}

/// `None`: nothing is done for the entity. An entity without pieces (`count`
/// and `second_count` 0) still has its `touch` and `tag_row`.
pub fn prep<M: Memory, T: Title>(
    m: &M,
    title: &T,
    w: &World,
    s: u64,
    e: &Entry,
    place: &Place,
    near: bool,
) -> Option<Prep> {
    let second = if e.kind9 {
        match crate::enginehook_cpu::rt_gather::core::kind9::second_list(m, title, e) {
            Some(list) => list,
            None => return None,
        }
    } else {
        0
    };
    let ent = e.entity;
    let tagged = m.u8(s + at::TAGGED) == 1;
    let attached = m.u64(ent + at::ATTACHED);
    let counted = if attached != 0 {
        counted_below(m, w, e.model, attached, e.level)
    } else {
        0
    };

    let mut v530 = 0;
    let mut v530_asked =
        m.u8(ent + at::FLAGS_127) & 0x10 != 0 || m.u16(ent + at::ATTACHED_WORD) != 0xFFFF;
    let record = if e.kind <= 0x13 && is_built(e.kind) {
        m.u64(ent + at::TABLE_BUILT)
    } else if e.kind == 0x12 || e.kind == 0x13 {
        let (own, table) = if e.kind == 0x12 {
            at::KIND_12
        } else {
            at::KIND_13
        };
        v530 = m.u64(ent + own);
        v530_asked = false;
        m.u64(ent + table)
    } else {
        0
    };
    let live = table_id(m, record);
    let second_form = !is_built(e.kind);

    let pieces = m.u64(e.model + at::LEVELS + 8 * u64::from(e.level));
    let shape = if title.shape_switch(ent) {
        match title.shape(ent) {
            0 => title.shape_other(ent),
            p => p,
        }
    } else {
        title.shape_other(ent)
    };
    let v5e4 = m.u8(ent + at::FLAGS_127) & 0x80 != 0
        && has_entries(m, e.v528, m.u8(s + at::TEST_A))
        && title.model_test_a(e.v528, m.u8(s + at::TEST_A))
        && (m.u32(e.record + 8) >> 0x11) & u32::from(m.u8(s + at::SECOND_MASK)) != 0;
    let v5e0 = if m.u8(ent + at::FLAGS_126) & 8 != 0 && has_entries(m, e.v528, m.u8(s + at::TEST_B))
    {
        title.model_test_b(e.v528, m.u8(s + at::TEST_B))
    } else {
        0
    };
    let count = u32::from(m.u16(pieces + 8));

    let row3 = X::from_bytes(place.matrix[3]).get();
    let v5b4 = crate::enginehook_cpu::rt_gather::core::sse::trunc_i32(row3[2] * w.height_step);
    let h = mix32(v5b4 as u32);
    let half = x::half(row3[2]);
    Some(Prep {
        near,
        attached,
        counted,
        v530,
        v530_asked,
        v5a8: live.map_or(u32::MAX, |(_, id)| id & 0xFF_FFFF),
        v67c: if live.is_some() { 2 } else { 0 },
        touch: live.map(|(table, _)| Touch { table, second_form }),
        tag_row: tagged,
        tagged: tagged && (e.kind == 0x12 || e.kind == 0x13),
        pieces,
        count,
        second,
        second_count: if second != 0 {
            m.u16(second + 8).into()
        } else {
            0
        },
        shape,
        v5e4,
        v5e0,
        v5b4,
        v518: h >> 7,
        tag: h as u8 & 0x7F,
        half,
    })
}

/// The part of the model's two tests that needs no question: the flag's
/// bit 0 and a model that has entries.
fn has_entries<M: Memory>(m: &M, model: u64, flag: u8) -> bool {
    flag & 1 != 0 && m.u16(model + 0x18) != 0
}

#[cfg(test)]
#[path = "tests/prep.rs"]
pub(crate) mod tests;
