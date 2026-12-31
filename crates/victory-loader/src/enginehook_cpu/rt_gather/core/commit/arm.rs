//! The commit of the general arm: one entity's pieces, each with up to
//! three calls of "find or make the geometry" and "add an instance".

use super::Hands;
use crate::enginehook_cpu::rt_gather::core::heights;
use crate::enginehook_cpu::rt_gather::core::pieces::{
    Call, Fourth, Piece, geometry, instance, instance_mask,
};
use crate::enginehook_cpu::rt_gather::core::prep::Prep;
use crate::enginehook_cpu::rt_gather::core::walk::Seen;
use crate::enginehook_cpu::rt_gather::core::world::World;

pub(super) mod at {
    /// Kinds 12h and 13h: what the title's function gets for each new
    /// build record (a pointer and a number).
    pub const KIND_12: (u64, u64) = (0x4C0, 0x768);
    pub const KIND_13: (u64, u64) = (0x660, 0x908);
}

/// What one piece's calls leave for what follows them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Found {
    /// The first call found or made its geometry, and that geometry's key
    /// in the title's table.
    pub first: bool,
    pub key: u64,
}

/// The walk's state over one entity's pieces.
pub struct Turn {
    /// The entity's record of the title (v530), asked at the commit.
    pub v530: u64,
    /// The word the geometry function is handed the address of.
    pub local: u16,
    /// Pieces that counted and were cut short by a full table of heights.
    pub cut: u32,
}

/// One call of the closure: the geometry, its build record's number, and the
/// instance unless the entity's instances are its strands' or its places'.
fn call<H: Hands>(
    h: &mut H,
    w: &World,
    s: u64,
    seen: &Seen,
    turn: &mut Turn,
    piece: &Piece,
    call: &Call,
    a4: u32,
) -> Option<u64> {
    let e = &seen.entry;
    let prep = Prep {
        v530: turn.v530,
        ..seen.prep
    };
    let args = geometry(h, e, &prep, piece, call, turn.cut);
    let old = h.u16(w.build_word);
    let g = h.geometry(s, e.entity, piece.piece, &args, &mut turn.local);
    if g == 0 {
        return None;
    }
    let key = h.u64(g + 8);
    let word = h.u32(g);
    let number = if word >> 16 == 0xFFFF {
        // A geometry without a build record takes the next one's number.
        h.write(g, &(word & 0xFFFF | u32::from(old) << 16).to_le_bytes());
        if e.kind == 0x12 || e.kind == 0x13 {
            let (pointer, count) = if e.kind == 0x12 {
                at::KIND_12
            } else {
                at::KIND_13
            };
            for i in old..h.u16(w.build_word) {
                let record = h.u64(w.build_records) + u64::from(i) * super::RECORD as u64;
                h.kind_record(record, h.u64(e.entity + pointer), h.u32(e.entity + count));
            }
        }
        u32::from(old)
    } else {
        word >> 16
    };
    let kept = h.u64(g + 0x10) & 0x8000_0000_0000_0000;
    h.write(g + 0x10, &kept.to_le_bytes());
    if !(e.strands || e.kind9) {
        let i = instance(h, s, e, piece, call);
        let mask = instance_mask(h.u32(g), i.mask);
        h.instance(
            s,
            e.record,
            g,
            &piece.rows,
            number,
            i.a6,
            mask,
            a4,
            0,
            [i.a10, i.a11, 0, 0],
        );
    }
    Some(key)
}

/// The index of the entity's height in the title's table, made when it is not
/// there; `None` when the table is full.
fn height<H: Hands>(h: &mut H, w: &World, prep: &Prep) -> Option<u32> {
    let count = h.u16(w.heights_count);
    if let Some(index) = heights::find(h, w.heights, prep) {
        return Some(index);
    }
    if count > heights::FULL_ABOVE {
        return None;
    }
    let (groups, place, made) = h.height_place(w.heights, prep.v5b4);
    let pair = groups + u64::from(place >> 4) * 0x90 + u64::from(place & 0xF) * 8;
    if made {
        h.write(pair + 0x10, &prep.v5b4.to_le_bytes());
    }
    h.write(pair + 0x14, &u32::from(count).to_le_bytes());
    let now = h.u16(w.heights_count);
    h.write(w.heights_count, &now.wrapping_add(1).to_le_bytes());
    h.write(
        h.u64(w.heights_halves) + u64::from(now) * 4,
        &u32::from(prep.half).to_le_bytes(),
    );
    Some(count.into())
}

/// The calls of one piece. `None`: the piece was cut short by a full
/// table of heights and nothing follows its calls.
pub fn piece<H: Hands>(
    h: &mut H,
    w: &World,
    s: u64,
    seen: &Seen,
    turn: &mut Turn,
    piece: &Piece,
) -> Option<Found> {
    let mut found = Found::default();
    for (which, c) in piece.calls.iter().enumerate() {
        let Some(c) = c else { continue };
        let a4 = match c.a4 {
            Fourth::Zero => 0,
            Fourth::Height => match height(h, w, &seen.prep) {
                Some(index) => index,
                None => {
                    turn.cut += u32::from(piece.counts);
                    return None;
                }
            },
        };
        let key = call(h, w, s, seen, turn, piece, c, a4);
        if which == 0 {
            (found.first, found.key) = (key.is_some(), key.unwrap_or(0));
        }
    }
    Some(found)
}
