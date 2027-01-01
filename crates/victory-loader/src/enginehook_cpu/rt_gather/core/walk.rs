//! The look over a scene: the records of its two lists, in the walk's
//! order, each with what the general arm would do for it.
//!
//! The look goes in blocks of records, so that whoever commits can follow
//! a block behind or much later: the output is the same for every size of
//! block, and nothing in it points back into the look.

use crate::enginehook_cpu::rt_gather::core::ahead;
use crate::enginehook_cpu::rt_gather::core::entry::{
    Arm, Entry, Given, Held, Unported, entry_held,
};
use crate::enginehook_cpu::rt_gather::core::head::{Head, head};
use crate::enginehook_cpu::rt_gather::core::kind9::{Spot, spots};
use crate::enginehook_cpu::rt_gather::core::mem::Memory;
use crate::enginehook_cpu::rt_gather::core::merged::{self, Body};
use crate::enginehook_cpu::rt_gather::core::parts::parts;
use crate::enginehook_cpu::rt_gather::core::pieces::{Piece, pieces};
use crate::enginehook_cpu::rt_gather::core::place::{near, own_parts, place, reach};
use crate::enginehook_cpu::rt_gather::core::prep::{Prep, prep};
use crate::enginehook_cpu::rt_gather::core::strands::strands;
use crate::enginehook_cpu::rt_gather::core::tail::{self, Ask, Ready, Site, Strand};
use crate::enginehook_cpu::rt_gather::core::title::Title;
use crate::enginehook_cpu::rt_gather::core::world::World;

mod at {
    /// Scene: the second list (walked first) and the first; each a count
    /// and, four bytes on, the records.
    pub const LISTS: [u64; 2] = [0xAC, 0x9C];
    pub const RECORD: u64 = 0x18;
}

/// An entity the general arm works on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seen {
    pub entry: Entry,
    pub prep: Prep,
    /// Its pieces in [`Looks::pieces`].
    pub first: u32,
    pub len: u32,
    /// Kind 9: its places in [`Looks::spots`].
    pub first_spot: u32,
    pub spots: u32,
    /// Strands taken as one merged body.
    pub merged: bool,
    /// Strands with pieces of their own: the strands that get an instance
    /// after each piece, in [`Looks::strands`].
    pub first_strand: u32,
    pub strands: u32,
    /// The strands the "near" function is asked for, in [`Looks::asks`].
    pub first_ask: u32,
    pub asks: u32,
    /// Index of the merged body in [`Looks::bodies`], or `u32::MAX` when the
    /// entity has no merged body.
    pub body: u32,
    /// Its strands' rows made ahead, from here on in [`Looks::ready`].
    pub first_ready: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum Look {
    /// Not of this frame's scene, or nothing to do for it.
    Nothing,
    /// One of the title's functions does it, called with these.
    Given(Given),
    Entity(Seen),
}

/// The look of one walk: two rows, kept between walks.
#[derive(Default, Debug, PartialEq)]
pub struct Looks {
    /// Made on another processor than the commit's, whose caches hold
    /// nothing of it: the look then makes [`Looks::ready`], and the
    /// commit asks for the lines it will read. Whoever looks sets it;
    /// [`Looks::clear`] leaves it.
    pub afar: bool,
    /// For each record looked at, in the walk's order: its entity and what
    /// was seen.
    pub entities: Vec<(u64, Look)>,
    pub pieces: Vec<Piece>,
    pub spots: Vec<Spot>,
    pub strands: Vec<Strand>,
    /// Strands the first pass of entities with parts of their own gave
    /// to the title's simple-model function.
    pub parts_given: u32,
    /// Those strands, in the walk's order, with what it hands over.
    pub part_calls: Vec<crate::enginehook_cpu::rt_gather::core::parts::PartCall>,
    /// The entities the title's "near" function is asked for whole, in
    /// the walk's order; and, for entities with strands, the strands it
    /// is asked for (a row of each entity's, as `strands`).
    pub near_calls: Vec<NearCall>,
    pub asks: Vec<Ask>,
    /// For each record, as `entities`: what the commit holds the look
    /// to at the record's own turn.
    pub held: Vec<Held>,
    /// The rows of the merged bodies' strands, in the strands' order, one
    /// for each that gets an instance. Empty unless `afar`.
    pub ready: Vec<Ready>,
    /// Merged bodies referenced by [`Seen::body`] (`u32::MAX` = none).
    pub bodies: Vec<Body>,
}

/// One entity the walk asks the title's "near" function for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NearCall {
    pub record: u64,
    pub level: u32,
}

impl Look {
    /// The entity's kind, FFh when the look did not get that far.
    pub fn kind(&self) -> u8 {
        match self {
            Look::Entity(seen) => seen.entry.kind,
            _ => 0xFF,
        }
    }
}

impl Looks {
    pub fn clear(&mut self) {
        self.entities.clear();
        self.pieces.clear();
        self.spots.clear();
        self.strands.clear();
        self.parts_given = 0;
        self.part_calls.clear();
        self.near_calls.clear();
        self.asks.clear();
        self.held.clear();
        self.ready.clear();
        self.bodies.clear();
    }

    /// The entity's merged body in [`Looks::bodies`], if any.
    pub fn body_of(&self, seen: &Seen) -> Option<&Body> {
        (seen.body != u32::MAX)
            .then(|| self.bodies.get(seen.body as usize))
            .flatten()
    }

    pub fn pieces_of(&self, seen: &Seen) -> &[Piece] {
        &self.pieces[seen.first as usize..(seen.first + seen.len) as usize]
    }

    pub fn strands_of(&self, seen: &Seen) -> &[Strand] {
        &self.strands[seen.first_strand as usize..(seen.first_strand + seen.strands) as usize]
    }

    /// The entity's strands' rows made ahead, and those of the entities
    /// after it: one for each strand that gets an instance, in order.
    pub fn ready_from(&self, seen: &Seen) -> &[Ready] {
        self.ready.get(seen.first_ready as usize..).unwrap_or(&[])
    }

    pub fn asks_of(&self, seen: &Seen) -> &[Ask] {
        &self.asks[seen.first_ask as usize..(seen.first_ask + seen.asks) as usize]
    }

    pub fn spots_of(&self, seen: &Seen) -> &[Spot] {
        &self.spots[seen.first_spot as usize..(seen.first_spot + seen.spots) as usize]
    }
}

/// The number of records the walk goes over.
pub fn records<M: Memory>(m: &M, s: u64) -> u32 {
    at::LISTS.iter().map(|&list| m.u32(s + list)).sum()
}

/// The record at place `i` of the walk's order.
pub(crate) fn record<M: Memory>(m: &M, s: u64, mut i: u32) -> u64 {
    let mut list = at::LISTS[0];
    let first = m.u32(s + list);
    if i >= first {
        i -= first;
        list = at::LISTS[1];
    }
    m.u64(s + list + 4) + u64::from(i) * at::RECORD
}

/// Where the walk of a scene of `n` records ends: the place of its
/// first record without an entity, or `n`. Asked before the walk's
/// blocks are handed to helpers, so that none reads past the end.
pub fn end<M: Memory>(m: &M, s: u64, n: u32) -> u32 {
    (0..n).find(|&i| m.u64(record(m, s, i)) == 0).unwrap_or(n)
}

/// The look of one record. Reads only, and nothing that an earlier record's
/// work changes.
#[allow(clippy::too_many_arguments)]
pub fn look<M: Memory, T: Title>(
    m: &M,
    title: &T,
    w: &World,
    h: &Head,
    s: u64,
    record: u64,
    looks: &mut Looks,
) -> Look {
    let mut held = Held::default();
    let arm = entry_held(m, title, w, s, record, &mut held);
    held.late = title.unanswered(true);
    looks.held.push(held);
    let at = looks.held.len() - 1;
    let seen = after_entry(m, title, w, h, s, arm, looks);
    looks.held[at].late |= title.unanswered(true);
    seen
}

/// The look of one record from its entry on.
#[allow(clippy::too_many_arguments)]
fn after_entry<M: Memory, T: Title>(
    m: &M,
    title: &T,
    w: &World,
    h: &Head,
    s: u64,
    arm: Arm,
    looks: &mut Looks,
) -> Look {
    let e = match arm {
        Arm::NotInScene | Arm::Nothing => return Look::Nothing,
        Arm::Given(mut given) => {
            if given.arm == Unported::SimpleModel {
                given.cell =
                    crate::enginehook_cpu::rt_gather::core::simple::cell(m, title, w, h, s, &given);
            }
            return Look::Given(given);
        }
        Arm::General(e) => e,
    };
    let mut e = e;
    let mut own = None;
    if own_parts(m, e.entity) {
        let t = reach(m, title, h, s, &e).v5ac;
        if title.unanswered(false) != 0 {
            // A look that is void already does no more.
            return Look::Nothing;
        }
        let p = parts(m, w, s, &e, t, &mut looks.part_calls);
        looks.parts_given += p.given;
        if p.set == [0; 8] {
            return Look::Nothing;
        }
        // The pass leaves the last strand's distance in the entity's place.
        e.distance2 = p.distance2;
        own = Some(p.set);
    }
    let pl = place(m, title, w, &e);
    let (is_near, _) = near(m, s, &e);
    if is_near && !e.built && !e.strands {
        // The title's "near" function is asked first; when it takes the
        // entity, nothing below is done (the commit's answer).
        looks.near_calls.push(NearCall {
            record: e.record,
            level: e.level,
        });
    }
    let strands = if e.strands {
        let reach = reach(m, title, h, s, &e);
        if title.unanswered(false) != 0 {
            return Look::Nothing;
        }
        match strands(m, w, h, &reach, s, &e) {
            Some(st) => Some((st, reach)),
            None => return Look::Nothing,
        }
    } else {
        None
    };
    let merged = strands.is_some_and(|(st, _)| st.merged);
    let Some(pr) = prep(m, title, w, s, &e, &pl, is_near) else {
        return Look::Nothing;
    };
    let (first, first_spot, first_strand, first_ask) = (
        looks.pieces.len() as u32,
        looks.spots.len() as u32,
        looks.strands.len() as u32,
        looks.asks.len() as u32,
    );
    pieces(m, w, s, &e, &pl, &pr, merged, &mut looks.pieces);
    if e.kind9 {
        spots(m, w, &e, &mut looks.spots);
    }
    let (mut body, first_ready) = (None, looks.ready.len() as u32);
    if let Some((st, reach)) = strands.filter(|_| looks.pieces.len() as u32 != first) {
        if st.merged {
            body = merged::body(m, title, &st);
        }
        if !st.merged || body.is_some() {
            tail::each(
                m,
                title,
                w,
                h,
                &reach,
                s,
                &e,
                &st,
                is_near,
                body.as_ref(),
                own.as_ref(),
                &mut looks.strands,
                &mut looks.asks,
            );
        }
        if let Some(body) = body.as_ref().filter(|_| looks.afar) {
            let strands = looks.strands[first_strand as usize..]
                .iter()
                .filter(|strand| matches!(strand.site, Site::Within | Site::Apart));
            looks
                .ready
                .extend(strands.map(|strand| Ready::make(m, title, w, body, strand)));
        }
    }
    let body = match body {
        Some(b) => {
            let idx = looks.bodies.len() as u32;
            looks.bodies.push(b);
            idx
        }
        None => u32::MAX,
    };
    Look::Entity(Seen {
        entry: e,
        prep: pr,
        first,
        len: looks.pieces.len() as u32 - first,
        first_spot,
        spots: looks.spots.len() as u32 - first_spot,
        merged,
        first_strand,
        strands: looks.strands.len() as u32 - first_strand,
        first_ask,
        asks: looks.asks.len() as u32 - first_ask,
        body,
        first_ready,
    })
}

/// The look of the records `from..to` of the walk's order, added to `looks`. A
/// record without an entity ends the walk there: nothing is added for it and
/// the answer is `false`.
#[allow(clippy::too_many_arguments)]
pub fn look_block<M: Memory, T: Title>(
    m: &M,
    title: &T,
    w: &World,
    h: &Head,
    s: u64,
    from: u32,
    to: u32,
    looks: &mut Looks,
) -> bool {
    look_block_while(m, title, w, h, s, from, to, looks, || true)
}

/// [`look_block`] that stops where `wanted` says no, asked once every
/// [`ENTRIES`] records: for a look nobody waits for any more.
#[allow(clippy::too_many_arguments)]
pub fn look_block_while<M: Memory, T: Title>(
    m: &M,
    title: &T,
    w: &World,
    h: &Head,
    s: u64,
    from: u32,
    to: u32,
    looks: &mut Looks,
    wanted: impl Fn() -> bool,
) -> bool {
    // Hoist scene list counts and base pointers out of the per-record loop
    // (previously `record(m, s, j)` re-read them on every single entry).
    let first_len = m.u32(s + at::LISTS[0]);
    let second_len = m.u32(s + at::LISTS[1]);
    let n = first_len.wrapping_add(second_len);
    let base0 = if first_len != 0 {
        m.u64(s + at::LISTS[0] + 4)
    } else {
        0
    };
    let base1 = if second_len != 0 {
        m.u64(s + at::LISTS[1] + 4)
    } else {
        0
    };
    let to = to.min(n);
    // The groups asked for so far end at `asked`: the group the look is
    // in and the whole one after it, and none past the walk's end.
    let (mut asked, mut more) = (from, true);
    let mut i = from;
    while i < to {
        while more && asked < n && asked <= i.saturating_add(ahead::GROUP) {
            let next = n.min(asked.saturating_add(ahead::GROUP));
            more = ahead::group(m, s, w.frame, asked, next);
            asked = next;
        }
        if !wanted() {
            return false;
        }
        // The entries of a few records first, then the rest of each: an
        // entity of the general arm reads through a second pointer
        // behind its attached record, known only after its entry, and
        // the line is asked for while the records before it are done.
        let mut arms = [(0u64, Arm::NotInScene); ENTRIES];
        let mut count = 0usize;
        let mut whole = true;
        let batch_end = to.min(i.saturating_add(ENTRIES as u32));
        for j in i..batch_end {
            let record = if j < first_len {
                base0 + u64::from(j) * at::RECORD
            } else {
                base1 + u64::from(j - first_len) * at::RECORD
            };
            let entity = m.u64(record);
            if entity == 0 {
                whole = false;
                break;
            }
            let mut held = Held::default();
            let arm = entry_held(m, title, w, s, record, &mut held);
            held.late = title.unanswered(true);
            looks.held.push(held);
            if let Arm::General(e) = &arm {
                crate::enginehook_cpu::rt_gather::core::prep::ask(m, e);
            }
            arms[count] = (entity, arm);
            count += 1;
        }
        let first = looks.held.len() - count;
        for (k, (entity, arm)) in arms[..count].iter().enumerate() {
            let seen = after_entry(m, title, w, h, s, *arm, looks);
            looks.held[first + k].late |= title.unanswered(true);
            looks.entities.push((*entity, seen));
        }
        if !whole {
            return false;
        }
        i += count as u32;
    }
    true
}

/// How many records' entries are made before the rest of the first.
const ENTRIES: usize = 8;

/// The look of the whole scene, `block` records at a time; `after` gets
/// each finished block (the records' places in the order).
pub fn look_all<M: Memory, T: Title>(
    m: &M,
    title: &T,
    w: &World,
    s: u64,
    block: u32,
    looks: &mut Looks,
    mut after: impl FnMut(&Looks, u32, u32),
) {
    looks.clear();
    let h = head(m, title, w, s);
    let n = records(m, s);
    let mut from = 0;
    while from < n {
        let to = n.min(from.saturating_add(block.max(1)));
        let on = look_block(m, title, w, &h, s, from, to, looks);
        after(looks, from, looks.entities.len() as u32);
        if !on {
            break;
        }
        from = to;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enginehook_cpu::rt_gather::core::entry::ent;
    use crate::enginehook_cpu::rt_gather::core::entry::tests::{Fake, MODEL, S};
    use crate::enginehook_cpu::rt_gather::core::mem::Sparse;

    /// A scene of three records in the second list and two in the first.
    fn scene() -> Sparse {
        let mut m = Sparse::default();
        m.put_u32(S + 0xAC, 3)
            .put_u64(S + 0xB0, 0x30_0000)
            .put_u32(S + 0x9C, 2)
            .put_u64(S + 0xA0, 0x31_0000);
        m.put_u32(S + 0xF0, 0x100)
            .put_u32(S + 0xF4, 1)
            .put_u32(S + 0xF8, 1);
        let kinds = [5u8, 6, 5, 9, 5];
        for (i, kind) in kinds.into_iter().enumerate() {
            let i = i as u64;
            let record = if i < 3 {
                0x30_0000 + 0x18 * i
            } else {
                0x31_0000 + 0x18 * (i - 3)
            };
            let e = 0x40_0000 + 0x1000 * i;
            m.put_u64(record, e)
                .put_u32(e + ent::FRAME, 77)
                .put_u64(e + ent::MODEL, MODEL)
                .put_u8(e + ent::KIND, kind);
        }
        m.put_u32(0x40_2000 + ent::FRAME, 76);
        m.put_u64(MODEL + 0x10, 0x5555)
            .put_u64(MODEL + 0x50, 0x5_0000);
        m.put_u64(0x5_0000, 0x8_0000).put_u16(0x5_0000 + 8, 2);
        for j in 0..2 {
            m.put_u64(0x8_0000 + 8 * j, 0x8_1000 + 0x100 * j)
                .put_u8(0x8_1000 + 0x100 * j + 0x34, 1);
        }
        m
    }

    #[test]
    fn the_lists_are_walked_second_first_and_each_record_gets_its_arm() {
        let (m, t, w) = (scene(), Fake::default(), World::test());
        let mut looks = Looks::default();
        look_all(&m, &t, &w, S, u32::MAX, &mut looks, |_, _, _| {});
        let entities: Vec<u64> = looks.entities.iter().map(|(e, _)| *e).collect();
        assert_eq!(
            entities,
            [0x40_0000, 0x40_1000, 0x40_2000, 0x40_3000, 0x40_4000]
        );
        assert!(matches!(
            looks.entities[0].1,
            Look::Entity(Seen {
                first: 0,
                len: 2,
                ..
            })
        ));
        assert_eq!(
            looks.entities[1].1,
            Look::Nothing,
            "strands that are not live"
        );
        assert_eq!(looks.entities[2].1, Look::Nothing);
        assert_eq!(
            looks.entities[3].1,
            Look::Nothing,
            "kind 9 that stands nowhere"
        );
        assert!(matches!(
            looks.entities[4].1,
            Look::Entity(Seen {
                first: 2,
                len: 2,
                ..
            })
        ));
        assert_eq!(looks.pieces.len(), 4);
    }

    #[test]
    fn the_look_is_the_same_for_every_size_of_block() {
        let (m, t, w) = (scene(), Fake::default(), World::test());
        let mut whole = Looks::default();
        look_all(&m, &t, &w, S, u32::MAX, &mut whole, |_, _, _| {});
        for block in [0u32, 1, 2, 3, 4, 5, 64] {
            let mut looks = Looks::default();
            let mut blocks = Vec::new();
            look_all(&m, &t, &w, S, block, &mut looks, |l, from, to| {
                blocks.push((from, to, l.entities.len() as u32))
            });
            assert_eq!(looks, whole, "block {block}");
            assert!(
                blocks.iter().all(|&(_, to, seen)| to == seen),
                "a block is handed over when it is whole"
            );
            assert_eq!(blocks.last().map(|b| b.1), Some(5));
        }
    }

    #[test]
    fn a_record_without_an_entity_ends_the_walk() {
        let (mut m, t, w) = (scene(), Fake::default(), World::test());
        m.put_u64(0x31_0000, 0);
        for block in [1u32, 2, 64] {
            let mut looks = Looks::default();
            look_all(&m, &t, &w, S, block, &mut looks, |_, _, _| {});
            let entities: Vec<u64> = looks.entities.iter().map(|(e, _)| *e).collect();
            assert_eq!(entities, [0x40_0000, 0x40_1000, 0x40_2000], "block {block}");
        }
    }

    #[test]
    fn the_look_of_a_block_is_the_look_of_its_records_one_by_one_and_ends_where_the_walk_ends() {
        let (t, w) = (Fake::default(), World::test());
        let mut long = scene();
        long.put_u32(S + 0xAC, 30);
        for k in 3..30u64 {
            long.put_u64(0x30_0000 + 0x18 * k, 0x40_0000 + 0x1000 * (k % 5));
        }
        long.put_u64(0x40_0000 + 0x110, 0x9_0000)
            .put_u64(0x9_0000 + 0x18, 0x9_1000);
        let h = head(&long, &t, &w, S);
        let (mut block, mut one_by_one) = (Looks::default(), Looks::default());
        look_block(&long, &t, &w, &h, S, 0, records(&long, S), &mut block);
        for i in 0..records(&long, S) {
            let record = record(&long, S, i);
            let seen = look(&long, &t, &w, &h, S, record, &mut one_by_one);
            one_by_one.entities.push((long.u64(record), seen));
        }
        assert_eq!(block, one_by_one);
        let mut ended = scene();
        ended
            .put_u64(0x30_0000 + 0x18, 0)
            .put_u64(0x30_0000 + 0x18 * 2, 0xDEAD_0000)
            .put_u64(0x31_0000, 0xDEAD_0000);
        let m = Asking(ended, Default::default(), Default::default());
        let h = head(&m, &t, &w, S);
        look_block(&m, &t, &w, &h, S, 0, records(&m, S), &mut Looks::default());
        assert!(
            !m.2.borrow()
                .iter()
                .chain(m.1.borrow().iter())
                .any(|at| (0xDEAD_0000..0xDEAE_0000).contains(at))
        );
    }

    /// A memory that notes what it is asked for.
    struct Asking(
        Sparse,
        std::cell::RefCell<Vec<u64>>,
        std::cell::RefCell<Vec<u64>>,
    );

    impl Memory for Asking {
        fn bytes<const N: usize>(&self, at: u64) -> [u8; N] {
            self.2.borrow_mut().push(at);
            self.0.bytes(at)
        }
        fn ask(&self, at: u64) {
            self.1.borrow_mut().push(at);
        }
    }

    #[test]
    fn the_lines_of_the_records_ahead_are_asked_for_and_change_nothing() {
        let (t, w) = (Fake::default(), World::test());
        let mut plain = Looks::default();
        look_all(&scene(), &t, &w, S, 2, &mut plain, |_, _, _| {});
        let m = Asking(scene(), Default::default(), Default::default());
        let mut looks = Looks::default();
        look_all(&m, &t, &w, S, 2, &mut looks, |_, _, _| {});
        assert_eq!(
            (&looks.entities, &looks.pieces, &looks.held),
            (&plain.entities, &plain.pieces, &plain.held)
        );
        // A long scene: the five entities, over and over, group after
        // group.
        let mut long = scene();
        long.put_u32(S + 0xAC, 30);
        for k in 3..30u64 {
            long.put_u64(0x30_0000 + 0x18 * k, 0x40_0000 + 0x1000 * (k % 5));
        }
        // The first entity has an attached record and a record behind it.
        long.put_u64(0x40_0000 + 0x110, 0x9_0000)
            .put_u64(0x9_0000 + 0x18, 0x9_1000);
        let mut plain = Looks::default();
        look_all(&long, &t, &w, S, 7, &mut plain, |_, _, _| {});
        let m = Asking(long, Default::default(), Default::default());
        let mut looks = Looks::default();
        look_all(&m, &t, &w, S, 7, &mut looks, |_, _, _| {});
        assert_eq!(
            (&looks.entities, &looks.pieces, &looks.strands),
            (&plain.entities, &plain.pieces, &plain.strands)
        );
        let asked = m.1.borrow();
        let has = |at: u64| asked.contains(&at);
        // An entity of the frame: its head, then its other lines, its
        // model, the model's list, the list's vector and the pieces.
        assert!(
            has(0x40_0000) && has(0x40_0040) && has(0x40_00C0) && has(0x40_0100),
            "{asked:x?}"
        );
        assert!(
            has(MODEL)
                && has(MODEL + 0x40)
                && has(0x5_0000)
                && has(0x8_0000)
                && has(0x8_1000 + 0x30)
                && has(0x8_1100 + 0x30),
            "{asked:x?}"
        );
        // The record behind the attached one: asked for, and what the
        // look itself reads.
        assert!(
            has(0x9_1000) && m.2.borrow().contains(&0x9_1000),
            "{asked:x?}"
        );
        // One that is not of the frame: its head and no more.
        assert!(
            has(0x40_2000) && !asked.iter().any(|at| (0x40_2001..0x40_3000).contains(at)),
            "{asked:x?}"
        );
        // One with strands: their lines and its body's.
        assert!(has(0x40_1200) && has(0x40_1300) && has(0x80), "{asked:x?}");

        // Past a record without an entity, where the walk ends, nothing
        // is read: what the list holds there is not the walk's.
        let mut ended = scene();
        ended
            .put_u64(0x30_0000 + 0x18, 0)
            .put_u64(0x30_0000 + 0x18 * 2, 0xDEAD_0000)
            .put_u64(0x31_0000, 0xDEAD_0000);
        let m = Asking(ended, Default::default(), Default::default());
        look_all(&m, &t, &w, S, 2, &mut Looks::default(), |_, _, _| {});
        assert!(
            !m.2.borrow()
                .iter()
                .chain(m.1.borrow().iter())
                .any(|at| (0xDEAD_0000..0xDEAE_0000).contains(at))
        );
        assert!(
            !asked.iter().any(|at| (0x40_2040..0x40_3000).contains(at)),
            "nothing more of an entity that is not of the frame"
        );
    }

    #[test]
    fn look_excludes_inline_body_storage() {
        // Storing `Body` in `Looks::bodies` behind a `u32` index shrinks
        // every `Looks::entities` slot by ~size_of::<Body>() bytes.
        let look_size = std::mem::size_of::<Look>();
        let body_size = std::mem::size_of::<Body>();
        let with_inline_body = std::mem::size_of::<Entry>()
            + std::mem::size_of::<Prep>()
            + std::mem::size_of::<Option<Body>>()
            + 36;
        assert!(
            body_size >= 32,
            "expected Body >= 32 bytes, got {body_size}"
        );
        assert!(
            look_size <= 216 && look_size < with_inline_body,
            "Look bloated to {look_size} bytes (expected <= 216 and < {with_inline_body} without inline Body)"
        );
        assert_eq!(look_size, std::mem::size_of::<Seen>());
    }
}
