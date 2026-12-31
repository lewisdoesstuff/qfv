//! The commit: what the walk does that changes state, in the title's
//! order, from the looks of one scene. One thread, plain code.
//!
//! The functions that stay the title's are called through [`Hands`] with
//! the arguments the look worked out; values that depend on earlier
//! records are read at the call, by the same rules the check holds the
//! title's own calls to.

use crate::enginehook_cpu::rt_gather::core::composites;
use crate::enginehook_cpu::rt_gather::core::entry::{Given, Unported, composite_level};
use crate::enginehook_cpu::rt_gather::core::mem::Memory;
use crate::enginehook_cpu::rt_gather::core::pieces::Geometry;
use crate::enginehook_cpu::rt_gather::core::title::Title;
use crate::enginehook_cpu::rt_gather::core::walk::{Look, Looks, Seen, record};
use crate::enginehook_cpu::rt_gather::core::world::World;

pub mod arm;
pub mod body;
pub mod tails;

mod at {
    /// Scene: which records the head makes; the two counts and the byte
    /// handed to the title's function for each.
    pub const MERGE: u64 = 0x40A;
    pub const TAGGED: u64 = 0xE9;
    pub const HEAD_THIRD: u64 = 0xFC;
    pub const HEAD_FOURTH: u64 = 0xF8;
    /// Scene: its instances (60h each) and the table of cells.
    pub const INSTANCES: u64 = 0x28;
    pub const CELL_TABLE: u64 = 0xD0;
    pub const INSTANCE: u64 = 0x60;
    /// List record: where its entity's kept build records are in the
    /// title's heap of them, all ones without.
    pub const KEPT: u64 = 0x14;
}

/// A build record of the title, and the request the head hands over.
pub const RECORD: usize = 0x74;
pub const REQUEST: usize = 0xA8;

/// The title's functions the commit calls and the memory it writes. One
/// object: the title's functions change the memory the commit reads next.
pub trait Hands: Memory {
    /// Writes `bytes` at `at`.
    fn write(&mut self, at: u64, bytes: &[u8]);
    /// Fills a build record from a request.
    fn build_record(
        &mut self,
        request: &mut [u8; REQUEST],
        out: &mut [u8; RECORD],
        third: u32,
        fourth: u32,
        fifth: u32,
        sixth: u8,
    );
    /// The function that does a whole record of `arm`, with the walk's
    /// arguments after the scene and the record; its answer's low dword.
    fn given(&mut self, arm: Unported, scene: u64, record: u64, rest: [u64; 6]) -> u32;
    /// A record of three words, the image's geometry, rows of zeros, mask 40h.
    fn scene_instance(&mut self, scene: u64, record: [u64; 3], geometry: u64) -> u32;
    fn tail(&mut self, scene: u64);
    /// Finds or makes the geometry of a piece; its address in the title's table, 0
    /// when refused. `local`: the word whose address the walk hands over, one for
    /// each entity.
    fn geometry(
        &mut self,
        scene: u64,
        entity: u64,
        piece: u64,
        args: &Geometry,
        local: &mut u16,
    ) -> u64;
    /// Adds an instance; its number, all ones without one. `last`: the tenth to
    /// the thirteenth argument.
    #[allow(clippy::too_many_arguments)]
    fn instance(
        &mut self,
        scene: u64,
        record: u64,
        geometry: u64,
        rows: &[[u8; 16]; 4],
        a5: u32,
        a6: u8,
        mask: u8,
        a8: u32,
        a9: u64,
        last: [u8; 4],
    ) -> u32;
    /// The "near" function, for an entity or a strand.
    #[allow(clippy::too_many_arguments)]
    fn near(
        &mut self,
        scene: u64,
        record: u64,
        a3: u32,
        a4: u32,
        a5: u16,
        a6: u32,
        out: Option<&mut u32>,
        a8: u8,
    ) -> bool;
    /// The title's record of an entity.
    fn entity_record(&mut self, entity: u64) -> u64;
    /// Refreshes the entity's tag row.
    fn tag_row(&mut self, entity: u64);
    /// Marks a table as used this frame.
    fn touch(&mut self, table: u64, second_form: bool);
    /// The place of a height in the title's table: the groups, the place's number
    /// and whether it was made now.
    fn height_place(&mut self, table: u64, key: i32) -> (u64, u32, bool);
    /// Fills a new build record of a kind 12h or 13h entity.
    fn kind_record(&mut self, record: u64, pointer: u64, count: u32);
    /// The title's answer for an entity's handle, as the look asked it.
    fn handle_flag(&self, handle: u32) -> u32;
    /// `false`: the walk does nothing more for it.
    fn tagged(&mut self, entity: u64, pointer: u64, count: u32) -> bool;
    /// How many build records the pool takes.
    fn pool_room(&self) -> u32;
    /// The geometry of a merged body's entity for its strands outside the body, 0
    /// without. Both find it by the body's record, their second argument.
    fn body_geometry(&mut self, entity: u64, body: u64, own: bool) -> u64;
    /// The title's curve of a distance for a body of this kind and size.
    fn curve(&self, kind: u8, size: f32, distance: f32) -> f32;
    /// Marks a body with a word and a number (the smallest number stays).
    fn mark(&mut self, body: u64, word: u32, number: u32);
    /// Gives the title's row of entities with marked strands room for this many.
    fn grow_marked_rows(&mut self, capacity: u32);
}

/// The walk's head: the scene's own build records. Answers the numbers of the
/// first of each kind (all ones without one), which the merged bodies'
/// instances carry.
pub fn head<H: Hands>(h: &mut H, w: &World, s: u64) -> (u32, u32) {
    let fl = h.u8(s + at::MERGE);
    let mut request = [0u8; REQUEST];
    request[..8].copy_from_slice(&h.u64(w.head_owner).to_le_bytes());
    let record = |h: &mut H, request: &mut [u8; REQUEST]| {
        let mut out = [0u8; RECORD];
        let fifth = (h
            .u64(h.u64(h.u64(w.head_list) + 0x28) + 0x18)
            .wrapping_sub(h.u64(w.head_base))
            >> 5) as u32;
        h.build_record(
            request,
            &mut out,
            h.u32(s + at::HEAD_THIRD),
            h.u32(s + at::HEAD_FOURTH),
            fifth,
            h.u8(s + at::TAGGED) ^ 1,
        );
        let n = h.u16(w.build_word);
        h.write(w.build_word, &n.wrapping_add(1).to_le_bytes());
        h.write(h.u64(w.build_records) + u64::from(n) * RECORD as u64, &out);
    };
    let mut first = (u32::MAX, u32::MAX);
    if fl & 2 != 0 {
        first.0 = h.u16(w.build_word).into();
        request[0x88..0x98].copy_from_slice(&h.bytes::<16>(w.head_words));
        record(h, &mut request);
    }
    if h.u8(s + at::MERGE) & 0xFD != 0 {
        // The title tests the byte again after the first record.
        let fl = h.u8(s + at::MERGE);
        first.1 = h.u16(w.build_word).into();
        let mut request = [0u8; REQUEST];
        request[..8].copy_from_slice(&h.u64(w.head_owner).to_le_bytes());
        let (word, size, next) = if fl & 1 != 0 {
            (0x3_0000u32, 0x10u32, 0x3_0001u32)
        } else {
            (0x3_003F, 0x100, 0x3_0038)
        };
        request[0x88..0x8C].copy_from_slice(&word.to_le_bytes());
        request[0x8C..0x90].copy_from_slice(&size.to_le_bytes());
        request[0x90..0x98].copy_from_slice(&0xFFFF_FFFF_0000_FFFFu64.to_le_bytes());
        record(h, &mut request);
        request[0x88..0x8C].copy_from_slice(&next.to_le_bytes());
        record(h, &mut request);
    }
    first
}

/// The walk writes a cell of the scene's grid: the size and the instance it
/// now holds; the instance the cell held before is cleared.
pub fn write_cell<H: Hands>(h: &mut H, w: &World, s: u64, cell: u32, size: f32, instance: u32) {
    let slot = h.u64(s + at::CELL_TABLE) + u64::from(cell) * 8;
    let old = h.u32(slot + 4);
    if old != u32::MAX {
        let record = h.u64(s + at::INSTANCES) + u64::from(old) * at::INSTANCE;
        let word = h.u64(w.cleared_word);
        h.write(record + 0x50, &word.to_le_bytes());
        h.write(record, &[0; 0x40]);
    }
    h.write(slot, &size.to_le_bytes());
    h.write(slot + 4, &instance.to_le_bytes());
}

/// A record one of the title's functions does.
pub fn given<H: Hands>(h: &mut H, w: &World, s: u64, g: &Given) {
    match g.arm {
        Unported::Composite => {
            let level = composite_level(h, s, g);
            h.given(g.arm, s, g.record, [0, level.into(), 0, 0, 0, 0]);
        }
        Unported::SimpleModel => {
            // By what the entity's cell holds now: no call at all for a
            // smaller one whose record does not ask.
            let Some(eighth) = crate::enginehook_cpu::rt_gather::core::simple::eighth(h, s, g)
            else {
                return;
            };
            let instance = h.given(
                g.arm,
                s,
                g.record,
                [
                    0,
                    g.asked.into(),
                    0,
                    g.a6.into(),
                    g.a7.into(),
                    eighth.into(),
                ],
            );
            if eighth == 0 && g.cell != u32::MAX && instance != u32::MAX {
                write_cell(h, w, s, g.cell, f32::from_bits(g.radius), instance);
            }
        }
        _ => {
            h.given(g.arm, s, g.record, [0; 6]);
        }
    }
}

/// After the loop: the scene's own instance for its empty slots, and the
/// title's last function.
pub fn after<H: Hands>(h: &mut H, w: &World, s: u64) {
    if let Some(word) = crate::enginehook_cpu::rt_gather::core::after::own(h, s) {
        h.scene_instance(
            s,
            [
                0,
                word,
                crate::enginehook_cpu::rt_gather::core::after::WORD2,
            ],
            w.scene_geometry,
        );
    }
    if crate::enginehook_cpu::rt_gather::core::after::tail_due(h, s) {
        h.tail(s);
    }
}

/// One entity of the general arm.
#[allow(clippy::too_many_arguments)]
fn entity<H: Hands, T: Title>(
    h: &mut H,
    title: &T,
    w: &World,
    s: u64,
    looks: &Looks,
    seen: &Seen,
    near: bool,
    own: body::Own,
) {
    let e = &seen.entry;
    // The "near" function is asked first; an entity it takes is done.
    if near && h.near(s, e.record, 0, e.level, 0xFFFF, u32::MAX, None, 0) {
        return;
    }
    let prep = &seen.prep;
    if prep.tag_row {
        h.tag_row(e.entity);
    }
    let v530 = if prep.v530_asked {
        h.entity_record(e.entity)
    } else {
        prep.v530
    };
    if prep.tagged {
        let (pointer, count) = if e.kind == 0x12 {
            arm::at::KIND_12
        } else {
            arm::at::KIND_13
        };
        if !h.tagged(e.entity, h.u64(e.entity + pointer), h.u32(e.entity + count)) {
            return;
        }
    }
    if let Some(touch) = prep.touch {
        h.touch(touch.table, touch.second_form);
    }
    let mut turn = arm::Turn {
        v530,
        local: 0,
        cut: 0,
    };
    for piece in looks.pieces_of(seen) {
        let Some(found) = arm::piece(h, w, s, seen, &mut turn, piece) else {
            continue;
        };
        if seen.merged {
            body::round(h, title, w, s, looks, seen, own);
            continue;
        }
        if !found.first || !(e.strands || e.kind9) {
            continue;
        }
        let geometry = tails::geometry_of(h, w, found.key);
        if e.kind9 {
            tails::places(h, s, looks, seen, piece, geometry);
        } else {
            tails::strands(h, w, s, looks, seen, geometry);
        }
    }
}

/// Where the commit is in a block's rows of calls.
#[derive(Default)]
struct At {
    part: usize,
    near: usize,
}

/// One record at its turn, from the look `look` of it in `looks`.
#[allow(clippy::too_many_arguments)]
fn turn<H: Hands, T: Title>(
    h: &mut H,
    title: &T,
    w: &World,
    s: u64,
    looks: &Looks,
    at: &mut At,
    record: u64,
    look: &Look,
    own: body::Own,
) {
    // The strands an entity with parts of its own gives away, before
    // anything else of the record.
    while let Some(call) = looks
        .part_calls
        .get(at.part)
        .filter(|call| call.record == record)
    {
        h.given(
            Unported::SimpleModel,
            s,
            record,
            [
                0,
                call.level.into(),
                call.index.into(),
                call.a6.into(),
                call.a7.into(),
                0,
            ],
        );
        at.part += 1;
    }
    let asked = looks
        .near_calls
        .get(at.near)
        .is_some_and(|call| call.record == record);
    at.near += usize::from(asked);
    match look {
        Look::Nothing => {}
        Look::Given(g) => given(h, w, s, g),
        Look::Entity(seen) => entity(h, title, w, s, looks, seen, asked, own),
    }
}

/// How many records ahead the commit asks for the lines it reads of a
/// record.
const AHEAD: usize = 4;
/// The bytes of an entity's kept build records asked for: two records and
/// some, for its first pieces.
const KEPT_LINES: [u64; 3] = [0x00, 0x40, 0x80];

/// Asks for the lines the commit of record `n` of `looks` reads first. The
/// entity's kept build records, which the title's geometry function copies
/// for each piece and no look reads. And, when another processor has made
/// the look and has them in its caches: the entity's flags (the record's
/// test and the title's functions read them) and the head of its attached
/// record, which the geometry function reads.
#[inline]
fn ask_ahead<H: Memory>(h: &H, w: &World, looks: &Looks, n: usize) {
    let (Some((entity, look)), Some(held)) = (looks.entities.get(n), looks.held.get(n)) else {
        return;
    };
    if looks.afar && held.read {
        h.ask(entity + crate::enginehook_cpu::rt_gather::core::entry::ent::FLAGS_129);
    }
    let Look::Entity(seen) = look else { return };
    if looks.afar && seen.prep.attached != 0 {
        h.ask(seen.prep.attached + 0x10);
    }
    if w.kept_records != 0 && !seen.merged {
        let offset = h.u32(seen.entry.record + at::KEPT);
        if offset != u32::MAX {
            KEPT_LINES
                .iter()
                .for_each(|line| h.ask(w.kept_records + u64::from(offset) + line));
        }
    }
}

/// The whole walk of the scene `s`, in the title's order, from its looks:
/// blocks of records, each with rows of its own, one after the other.
/// Every answer of the look has its commit here: no arm can stop a walk
/// that has begun.
///
/// The title reads an entity's byte 129h and asks for its handle at the
/// record's own turn, and something other than the walk changes both
/// meanwhile: a record whose bit 40h or whose answer is no longer the
/// look's is looked at again there, by `again` (the look of one record
/// into an empty `Looks`).
pub fn commit<H: Hands, T: Title>(
    h: &mut H,
    title: &T,
    w: &World,
    s: u64,
    blocks: &[Looks],
    mut again: impl FnMut(&H, u64, &mut Looks) -> Look,
) {
    let mut walk = Walk::begin(h, w, s);
    for looks in blocks {
        walk.block(h, title, w, s, looks, &mut again);
    }
    Walk::end(h, w, s);
}

/// A walk of ours under way, block by block: [`Walk::begin`], then
/// [`Walk::block`] for each block of looks in the walk's order, then
/// [`Walk::end`]. A block can be committed as soon as it is looked at,
/// while its entities' lines are still near: the look reads nothing an
/// earlier record's commit writes.
pub struct Walk {
    own: body::Own,
    /// The place in the walk's order of the next record.
    next: u32,
    fresh: Looks,
    /// Records whose look was void (`Held::late`) and that this thread
    /// looked at itself, by the question that could not be answered.
    pub late: [u32; 4],
    /// Whether the composites' lines are asked for ahead of their turns:
    /// always, but for the measuring build's turns without.
    pub composites: bool,
}

impl Walk {
    /// The walk's head.
    pub fn begin<H: Hands>(h: &mut H, w: &World, s: u64) -> Self {
        let (within, apart) = head(h, w, s);
        Self {
            own: body::Own { within, apart },
            next: 0,
            fresh: Looks::default(),
            late: [0; 4],
            composites: true,
        }
    }

    /// What follows the walk's loop.
    pub fn end<H: Hands>(h: &mut H, w: &World, s: u64) {
        after(h, w, s);
    }

    /// The records of one block, each at its turn.
    pub fn block<H: Hands, T: Title>(
        &mut self,
        h: &mut H,
        title: &T,
        w: &World,
        s: u64,
        looks: &Looks,
        mut again: impl FnMut(&H, u64, &mut Looks) -> Look,
    ) {
        let (own, fresh, late) = (self.own, &mut self.fresh, &mut self.late);
        let mut at = At::default();
        // The composites before this record have had their lines asked for.
        let mut grouped = if self.composites { 0 } else { usize::MAX };
        let asks = looks.afar || w.kept_records != 0;
        if asks {
            (0..AHEAD).for_each(|n| ask_ahead(h, w, looks, n));
        }
        for (n, (entity, look)) in looks.entities.iter().enumerate() {
            if asks {
                ask_ahead(h, w, looks, n + AHEAD);
            }
            if n >= grouped && composites::is_one(look) {
                grouped = n + composites::group(h, title, s, &looks.entities[n..]);
            }
            let record = record(h, s, self.next);
            self.next += 1;
            let held = looks.held[n];
            // A look made where the title could not be asked is void.
            for (bit, count) in late.iter_mut().enumerate() {
                *count += u32::from(held.late >> bit & 1);
            }
            let moved = held.late != 0
                || (held.read
                    && (h.u8(
                        entity + crate::enginehook_cpu::rt_gather::core::entry::ent::FLAGS_129
                    ) & 0x40
                        != held.bit_40
                        || (held.handle != 0 && h.handle_flag(held.handle) != held.answer)));
            if moved {
                fresh.clear();
                let look = again(h, record, fresh);
                turn(
                    h,
                    title,
                    w,
                    s,
                    fresh,
                    &mut At::default(),
                    record,
                    &look,
                    own,
                );
                // The first look's calls of this record are passed over.
                at.part += looks.part_calls[at.part..]
                    .iter()
                    .take_while(|call| call.record == record)
                    .count();
                at.near += looks.near_calls[at.near..]
                    .iter()
                    .take_while(|call| call.record == record)
                    .count();
                continue;
            }
            turn(h, title, w, s, looks, &mut at, record, look, own);
        }
    }
}

#[cfg(test)]
#[path = "tests/commit.rs"]
mod tests;
