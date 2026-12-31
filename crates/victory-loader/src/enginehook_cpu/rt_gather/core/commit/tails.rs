//! The commit of what follows a piece's calls: an instance for each place
//! of a kind 9 entity, or for each strand of an entity with pieces of its
//! own.

use super::{Hands, write_cell};
use crate::enginehook_cpu::rt_gather::core::kind9::spot_mask;
use crate::enginehook_cpu::rt_gather::core::mem::Memory;
use crate::enginehook_cpu::rt_gather::core::pieces::Piece;
use crate::enginehook_cpu::rt_gather::core::tail::{cell_holds, place_now, rows_now};
use crate::enginehook_cpu::rt_gather::core::walk::{Looks, Seen};
use crate::enginehook_cpu::rt_gather::core::world::World;

/// The title's mixer of a geometry's key.
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^ x >> 33
}

/// A group of the geometry table: sixteen tags, then sixteen places.
const GROUP: u64 = 0x790;
const PLACE: u64 = 0x78;

/// The geometry of `key` in the title's current table: the address the
/// geometry function answers with, 0 when the table has none. Reads only.
pub fn geometry_of<M: Memory>(m: &M, w: &World, key: u64) -> u64 {
    let table = w.geometry_tables + 16 * u64::from(m.u32(w.geometry_current));
    let groups = m.u32(table);
    if groups == 0 {
        return 0;
    }
    let base = m.u64(table + 8);
    let hash = mix64(key) as u32;
    let (tag, mut at) = (hash as u8 & 0x7F, hash >> 7);
    loop {
        at &= groups - 1;
        let group = base + u64::from(at) * GROUP;
        let tags: [u8; 16] = m.bytes(group);
        for k in 0..16u64 {
            let place = group + 0x10 + k * PLACE;
            if tags[k as usize] == tag && m.u64(place) == key {
                return place + 8;
            }
        }
        // A group with a place never used ends the search.
        if tags.contains(&0x80) {
            return 0;
        }
        at = at.wrapping_add(1);
    }
}

/// The number of a geometry's build record: the word the instances of a
/// place or a strand carry as their fifth argument.
fn number<M: Memory>(m: &M, geometry: u64) -> u32 {
    m.u16(geometry + 2).into()
}

/// A kind 9 entity's places of the piece's list.
pub fn places<H: Hands>(
    h: &mut H,
    s: u64,
    looks: &Looks,
    seen: &Seen,
    piece: &Piece,
    geometry: u64,
) {
    if geometry == 0 {
        return;
    }
    let record = seen.entry.record;
    for spot in looks
        .spots_of(seen)
        .iter()
        .filter(|spot| spot.second == piece.second_list)
    {
        let mask = spot_mask(h.u64(record + 8));
        h.instance(
            s,
            record,
            geometry,
            &spot.rows,
            number(h, geometry),
            0,
            mask,
            spot.index,
            0,
            [0; 4],
        );
    }
}

/// The strands of an entity with pieces of its own, after one piece (the
/// instance).
pub fn strands<H: Hands>(h: &mut H, w: &World, s: u64, looks: &Looks, seen: &Seen, geometry: u64) {
    let e = &seen.entry;
    let (strands, asks) = (looks.strands_of(seen), looks.asks_of(seen));
    let (mut next, mut ask) = (0, 0);
    // The walk's running argument of the "near" function's calls.
    let mut first = u32::MAX;
    while next < strands.len() || ask < asks.len() {
        let index = match (strands.get(next), asks.get(ask)) {
            (Some(strand), Some(a)) => strand.index.min(a.index),
            (Some(strand), None) => strand.index,
            (None, Some(a)) => a.index,
            (None, None) => break,
        };
        let asked = asks.get(ask).filter(|a| a.index == index).copied();
        let strand = strands
            .get(next)
            .filter(|strand| strand.index == index)
            .copied();
        ask += usize::from(asked.is_some());
        next += usize::from(strand.is_some());
        if let Some(a) = asked {
            let taken = cell_holds(h, s, a.cell, a.size);
            let word = h.u16(w.build_word);
            let mut out = u32::MAX;
            if h.near(
                s,
                e.record,
                0,
                e.level,
                index as u16,
                first,
                Some(&mut out),
                taken,
            ) {
                if h.u16(w.build_word) != word && first == u32::MAX {
                    first = word.into();
                }
                if taken == 0 && a.cell != u32::MAX && out != u32::MAX {
                    write_cell(h, w, s, a.cell, a.size, out);
                }
                continue;
            }
        }
        let Some(strand) = strand else { continue };
        if geometry == 0 {
            continue;
        }
        // The rows and the place are the record's now: something other
        // than the walk turns them while it runs.
        let [r0, r1, r2] = rows_now(h, &strand);
        let rows = [r0, r1, r2, place_now(h, w, &strand)];
        let taken = cell_holds(h, s, strand.cell, strand.size);
        let a6 = u8::from(e.high_125) << 2;
        let instance = h.instance(
            s,
            e.record,
            geometry,
            &rows,
            number(h, geometry),
            a6,
            strand.mask,
            index,
            strand.a9,
            [0, strand.a11, taken, 0],
        );
        if taken == 0 && strand.cell != u32::MAX && instance != u32::MAX {
            write_cell(h, w, s, strand.cell, strand.size, instance);
        }
    }
}
