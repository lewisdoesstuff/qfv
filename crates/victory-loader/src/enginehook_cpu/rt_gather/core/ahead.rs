//! The lines the look will read, asked for a group of records ahead.
//!
//! Most of the walk's time is waiting for memory, and one record's wait
//! does not start before the one before it is over. Here the records
//! are taken a group at a time, ahead of the look, in passes: each pass
//! goes over the whole group, reads what the pass before asked for and
//! asks for what it points to. The reads of one pass do not depend on
//! each other, so their waits overlap, and a chain of five pointers
//! costs the group five waits and not each record five.
//!
//! Nothing read here decides anything of the look: the look reads
//! everything again at the record's turn, and its output is the same
//! with and without. A pass reads through a pointer only after the
//! same tests the look makes before it reads through it, and never past
//! a record without an entity, where the walk ends.

use crate::enginehook_cpu::rt_gather::core::entry::{FLAGGED_KINDS, ent};
use crate::enginehook_cpu::rt_gather::core::mem::Memory;

/// The records of a group: fewer than the requests one core keeps open
/// (some 24 lines), so that a pass's requests are all under way before
/// the next pass reads the first of them.
pub const GROUP: u32 = 16;

/// The line of an entity's head (class, model, frame mark): all that
/// the entry reads of an entity that is not of the frame.
const HEAD_LINE: u64 = 0x00;
/// The other lines of an entity of the frame every arm reads: its rows,
/// its place and flags, and the fields from 100h on.
const ENTITY_LINES: [u64; 3] = [0x40, 0xC0, 0x100];
/// The lines of a model the entry and the pieces read.
const MODEL_LINES: [u64; 2] = [0x00, 0x40];
/// Entity: the record whose line at 18h the general arm reads.
const OTHER: (u64, u64) = (0x110, 0x18);
/// The lines of an entity with strands that the strands' steps read
/// (200h..33Fh), its body's list (the line of 90h and 98h) and, when the
/// list is the entity's own, its first two strands.
const STRAND_LINES: [u64; 5] = [0x200, 0x240, 0x280, 0x2C0, 0x300];
const BODY: (u64, u64) = (0x220, 0x80);
const OWN_LIST: (u64, u64, u8) = (0x298, 0x33D, 0x10);
/// Model: its list of pieces; the list: its vector and count; a piece:
/// the line of its masks and count.
const PARTS: u64 = 0x50;
const COUNT: u64 = 0x08;
const PIECE_LINE: u64 = 0x30;
/// Pieces asked for at most. Sixteen were flown against four and gave
/// nothing.
const PIECES_ASKED: u64 = 4;

/// The passes over the records `from..to` of the walk's order (at most
/// [`GROUP`] of them). `false`: one of them has no entity, the walk
/// ends there and no record after it is the walk's.
pub fn group<M: Memory>(m: &M, s: u64, frame: u32, from: u32, to: u32) -> bool {
    let mut entities = [0u64; GROUP as usize];
    let mut models = [0u64; GROUP as usize];
    let mut lists = [0u64; GROUP as usize];
    let mut vectors = [0u64; GROUP as usize];
    let mut whole = true;
    // The entities' heads. Hoist the two scene list headers instead of
    // re-reading them on every record.
    let end = to.min(from.saturating_add(GROUP));
    let mut n = 0;
    if from < end {
        let first_len = m.u32(s + 0xAC);
        let base0 = if from < first_len { m.u64(s + 0xB0) } else { 0 };
        let mut base1 = 0u64;
        for i in from..end {
            let rec = if i < first_len {
                base0 + u64::from(i) * 0x18
            } else {
                if base1 == 0 {
                    base1 = m.u64(s + 0xA0);
                }
                base1 + u64::from(i - first_len) * 0x18
            };
            let entity = m.u64(rec);
            if entity == 0 {
                whole = false;
                break;
            }
            m.ask(entity + HEAD_LINE);
            entities[n] = entity;
            n += 1;
        }
    }
    // An entity of the frame: its other lines and its model's. One that
    // is not is done with here. Save `model` so pass 3 avoids re-reading it.
    let mut kept = 0;
    for k in 0..n {
        let entity = entities[k];
        if m.u32(entity + ent::FRAME) == frame {
            ENTITY_LINES.iter().for_each(|line| m.ask(entity + line));
            let model = m.u64(entity + ent::MODEL);
            MODEL_LINES.iter().for_each(|line| m.ask(model + line));
            entities[kept] = entity;
            models[kept] = model;
            kept += 1;
        }
    }
    let entities = &entities[..kept];
    let models = &models[..kept];
    // The record beside it, the lines of its strands, its model's list.
    // Record strand entities in a bitmask so pass 4 skips re-reading `KIND`.
    let mut strand_mask = 0u16;
    for k in 0..kept {
        let entity = entities[k];
        let other = m.u64(entity + OTHER.0);
        if other != 0 {
            m.ask(other + OTHER.1);
        }
        let kind = m.u8(entity + ent::KIND);
        if kind == 6 || kind == 0x1B {
            STRAND_LINES.iter().for_each(|line| m.ask(entity + line));
            strand_mask |= 1 << k;
        }
        let list_of = if m.u32(entity + ent::SLOT) != u32::MAX
            && (kind > 0x10
                || FLAGGED_KINDS >> kind & 1 == 0
                || m.u8(entity + ent::FLAGS_B16) & 8 != 0)
            && !matches!(kind, 0 | 1 | 8 | 0x15 | 0x19)
        {
            m.u64(models[k] + PARTS)
        } else {
            0
        };
        lists[k] = list_of;
        if list_of != 0 {
            m.ask(list_of);
        }
    }
    // The list's vector (saved for pass 5); a strands entity's body and own list.
    for k in 0..kept {
        let list_of = lists[k];
        if list_of != 0 {
            let vector = m.u64(list_of);
            vectors[k] = vector;
            m.ask(vector);
        }
        if strand_mask & (1 << k) != 0 {
            let entity = entities[k];
            m.ask(m.u64(entity + BODY.0) + BODY.1);
            if m.u8(entity + OWN_LIST.1) & OWN_LIST.2 != 0 {
                let strands = m.u64(entity + OWN_LIST.0);
                m.ask(strands);
                m.ask(strands + 0x40);
            }
        }
    }
    // The pieces themselves.
    for k in 0..kept {
        let list_of = lists[k];
        if list_of != 0 {
            let vector = vectors[k];
            for j in 0..u64::from(m.u16(list_of + COUNT)).min(PIECES_ASKED) {
                m.ask(m.u64(vector + 8 * j) + PIECE_LINE);
            }
        }
    }
    whole
}
