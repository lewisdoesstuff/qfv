//! The check of the look against the title's own walk: the title's calls
//! of "find or make the geometry" and "add an instance", in its order,
//! each against what the look said that call would carry.
//!
//! The look ran before the title's walk and wrote nothing of the title's.
//! What depends on the walk's earlier work (the geometry record, the
//! table of heights) is read from the title at the moment of its call.

use crate::enginehook_cpu::rt_gather::core::entry::Unported;
use crate::enginehook_cpu::rt_gather::core::heights;
use crate::enginehook_cpu::rt_gather::core::mem::Memory;
use crate::enginehook_cpu::rt_gather::core::pieces::{
    Call, Fourth, Geometry, geometry, instance, instance_mask,
};
use crate::enginehook_cpu::rt_gather::core::tail::{self, Site, Strand};
use crate::enginehook_cpu::rt_gather::core::title::Title;
use crate::enginehook_cpu::rt_gather::core::walk::{Look, Looks, Seen};
use crate::enginehook_cpu::rt_gather::core::world::World;

/// A call of "find or make the geometry" as the title made it.
#[derive(Clone, Copy, Debug)]
pub struct SeenGeometry {
    pub entity: u64,
    pub piece: u64,
    pub args: Geometry,
}

/// What the walk handed one of the title's functions: the record and the
/// arguments after it (which of them the function takes depends on it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeenCall {
    pub record: u64,
    pub a3: u32,
    pub a4: u32,
    pub a5: u32,
    pub a6: u8,
    pub a7: u8,
    pub a8: u8,
}

/// A call of "add an instance" as the title made it.
#[derive(Clone, Copy, Debug)]
pub struct SeenInstance {
    pub record: u64,
    pub geometry: u64,
    pub rows: [[u8; 16]; 4],
    pub a6: u8,
    pub mask: u8,
    pub a8: u32,
    pub a9: u64,
    pub a10: u8,
    pub a11: u8,
    pub a12: u8,
    pub a13: u8,
}

/// One difference: which value, of which entity, ours and the title's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Difference {
    pub what: &'static str,
    pub kind: u8,
    pub entity: u64,
    pub piece: u64,
    pub which: u32,
    pub ours: u64,
    pub theirs: u64,
}

/// The arms a function of the title does, with the names the counters use.
pub const ARMS: [(Unported, &str); 7] = [
    (Unported::Kind0Or21, "kind-0-or-21"),
    (Unported::Composite, "composite"),
    (Unported::Kind25, "kind-25"),
    (Unported::Kind8, "kind-8"),
    (Unported::SimpleModel, "simple-model"),
    (Unported::Kind2, "kind-2"),
    (Unported::Kind23, "kind-23"),
];

fn arm(name: Unported) -> usize {
    ARMS.iter().position(|(n, _)| *n == name).unwrap_or(0)
}

/// Where the check stands in the places of a kind 9 entity's piece.
#[derive(Clone, Copy)]
struct SpotCursor {
    at: usize,
    piece: usize,
    entity: u64,
    piece_at: u64,
    next: usize,
    /// Strands: the next of the entity's strands the "near" function is
    /// asked for, and the walk's running sixth argument of those calls
    /// (the title's word as it was before the first call of the round
    /// that moved it; all ones until then).
    ask: usize,
    first: u32,
}

/// The call of the "near" function whose answer is awaited.
#[derive(Clone, Copy)]
enum Pending {
    Entity {
        record: u64,
    },
    Strand {
        index: u32,
        word: u16,
    },
    /// The title's row was asked for the entity of the record at `at`.
    Tagged {
        at: usize,
    },
}

/// Where the check stands in the strands of a merged body: the record, the
/// round (one for each piece of the entity) and the next strand in it.
#[derive(Clone, Copy)]
struct BodyCursor {
    at: usize,
    round: usize,
    next: usize,
    /// The round got an instance of the entity's geometry: the title has
    /// that geometry, so every such strand of the round is expected.
    apart: bool,
    /// Strands of the entity's geometry passed over in the round while it
    /// had none yet.
    skipped: u32,
    /// The sixth argument of the round's instances of the body's geometry,
    /// from the title's counts when the round began.
    a6: u8,
}

/// The most differences kept with their values.
pub const KEPT: usize = 64;

/// What one walk's check found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    /// Records the look took: nothing to do, and the general arm.
    pub nothing: u32,
    pub general: u32,
    /// Records one of the title's functions does, by arm, and its calls
    /// that had every argument equal.
    pub given: [u32; ARMS.len()],
    pub same_given: [u32; ARMS.len()],
    /// Simple models the title did not call for, whose cell of the grid
    /// holds one at least as large when the check leaves the record.
    pub simple_passed: u32,
    /// The simple-model function's calls for a strand of an entity with
    /// parts of its own that had every argument equal.
    pub same_part: u32,
    /// The title's calls that had everything equal.
    pub same_geometry: u32,
    pub same_instance: u32,
    /// Instances of kind 9's places that had everything equal.
    pub same_spot: u32,
    pub same_strand: u32,
    /// Strands the title's "near" function was asked for and took.
    pub near_strands: u32,
    /// Entities the look has the "near" function asked for whole; its
    /// calls that had every argument equal, for an entity and for a
    /// strand; and the entities it took.
    pub near_asked: u32,
    pub same_near: [u32; 2],
    pub near_taken: u32,
    /// Kinds 12h and 13h of a tagging scene: the title's row was asked
    /// for the entity, the call was as expected, and it refused.
    pub tagged: [u32; 3],
    /// The call of the title's function after the scene's own instance,
    /// made when the rule says so.
    pub same_tail: u32,
    /// Strands of entities with parts of their own that the first pass
    /// gave to the title's simple-model function: work not written again.
    pub parts_given: u32,
    /// Merged bodies: instances of the body's geometry and of the
    /// entity's that equal ours, and rounds in
    /// which the title added no instance of the entity's geometry (it had
    /// none: the title's own state).
    pub same_body: [u32; 2],
    pub rounds_without_geometry: u32,
    /// Of the equal instances of the body's geometry, the ones whose
    /// rows went through the quarter turn.
    pub same_turned: u32,
    /// The scene's own instances after the loop that are what the rule
    /// gives for the scene's state at the title's call.
    pub same_scene: u32,
    /// Geometry calls whose "record of the entity" was not checked: the
    /// look leaves that question to the commit.
    pub unchecked_v530: u32,
    /// Calls matched in a later record of the same entity, the record the
    /// title was on having none left: the scene lists the entity again.
    pub listed_again: u32,
    /// Calls the look expected and a full table of heights cut.
    pub cut: u32,
    /// Differences, by the entity's kind (kinds past 31 count as 31).
    pub different: [u32; 32],
    pub total_different: u32,
    pub first: Vec<Difference>,
}

const ROWS: [&str; 8] = [
    "instance-row0-low",
    "instance-row0-high",
    "instance-row1-low",
    "instance-row1-high",
    "instance-row2-low",
    "instance-row2-high",
    "instance-row3-low",
    "instance-row3-high",
];
const STRAND_ROWS: [&str; 8] = [
    "strand-row0-low",
    "strand-row0-high",
    "strand-row1-low",
    "strand-row1-high",
    "strand-row2-low",
    "strand-row2-high",
    "strand-row3-low",
    "strand-row3-high",
];
const BODY_ROWS: [&str; 8] = [
    "body-row0-low",
    "body-row0-high",
    "body-row1-low",
    "body-row1-high",
    "body-row2-low",
    "body-row2-high",
    "body-row3-low",
    "body-row3-high",
];
const SPOT_ROWS: [&str; 8] = [
    "spot-row0-low",
    "spot-row0-high",
    "spot-row1-low",
    "spot-row1-high",
    "spot-row2-low",
    "spot-row2-high",
    "spot-row3-low",
    "spot-row3-high",
];

/// Half of a row of four, as one number.
fn half(rows: &[[u8; 16]; 4], i: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&rows[i / 2][8 * (i % 2)..8 * (i % 2) + 8]);
    u64::from_le_bytes(b)
}

/// Where the check stands in the look of one walk.
pub struct Check<'a> {
    looks: &'a Looks,
    scene: u64,
    world: &'a World,
    /// The record the title is working on, and the next call expected of
    /// it: piece and call.
    at: usize,
    piece: usize,
    call: usize,
    /// Pieces of this entity that counted and were cut.
    cut: u32,
    /// The call the title made last, if it was one of ours: the instance
    /// that follows belongs to it.
    last: Option<(usize, usize, Call)>,
    /// The title's function was called for the record the check is on.
    given_done: bool,
    /// The next of the look's strands handed to the simple-model function.
    next_part: usize,
    /// The next of the look's entities the "near" function is asked for;
    /// the call whose answer is awaited; the function took the record
    /// the check is on, so nothing more is expected of it.
    next_near: usize,
    pending: Option<Pending>,
    near_taken: bool,
    tagged_done: bool,
    /// The function after the scene's own instance was called.
    tail_done: bool,
    /// The places still expected for the piece of a kind 9 entity whose
    /// geometry the title just got.
    spots: Option<SpotCursor>,
    /// The same for the strands of an entity with pieces of its own.
    strands: Option<SpotCursor>,
    /// The same for the strands of a merged body.
    body: Option<BodyCursor>,
    pub tally: Tally,
}

impl<'a> Check<'a> {
    pub fn new(looks: &'a Looks, scene: u64, world: &'a World) -> Self {
        let mut tally = Tally::default();
        for (_, look) in &looks.entities {
            match look {
                Look::Nothing => tally.nothing += 1,
                Look::Given(g) => tally.given[arm(g.arm)] += 1,
                Look::Entity(_) => tally.general += 1,
            }
        }
        Self {
            looks,
            scene,
            world,
            at: 0,
            piece: 0,
            call: 0,
            cut: 0,
            last: None,
            given_done: false,
            next_part: 0,
            next_near: 0,
            pending: None,
            near_taken: false,
            tagged_done: false,
            tail_done: false,
            spots: None,
            strands: None,
            body: None,
            tally,
        }
    }

    fn differ(
        &mut self,
        what: &'static str,
        kind: u8,
        entity: u64,
        piece: u64,
        which: u32,
        ours: u64,
        theirs: u64,
    ) {
        self.tally.different[usize::from(kind.min(31))] += 1;
        self.tally.total_different += 1;
        if self.tally.first.len() < KEPT {
            self.tally.first.push(Difference {
                what,
                kind,
                entity,
                piece,
                which,
                ours,
                theirs,
            });
        }
    }

    fn differ_all(
        &mut self,
        seen: &Seen,
        piece: u64,
        which: u32,
        fields: &[(&'static str, u64, u64)],
    ) -> bool {
        let mut same = true;
        for &(what, ours, theirs) in fields {
            if ours != theirs {
                same = false;
                self.differ(
                    what,
                    seen.entry.kind,
                    seen.entry.entity,
                    piece,
                    which,
                    ours,
                    theirs,
                );
            }
        }
        same
    }

    /// A call the look expected and the title did not make: cut by a full
    /// table of heights, or a difference.
    fn missed<M: Memory>(&mut self, m: &M, seen: &Seen, piece: usize, call: &Call) {
        let p = self.looks.pieces_of(seen)[piece];
        let full = m.u16(self.world.heights_count) > heights::FULL_ABOVE;
        if call.a4 == Fourth::Height
            && full
            && heights::find(m, self.world.heights, &seen.prep).is_none()
        {
            self.tally.cut += 1;
            self.cut += u32::from(p.counts);
        } else {
            self.differ(
                "call-ours-only",
                seen.entry.kind,
                seen.entry.entity,
                p.piece,
                call.which,
                1,
                0,
            );
        }
    }

    /// The expected calls of the current record from the current place up
    /// to `(piece, call)` are missed.
    fn skip_to<M: Memory>(&mut self, m: &M, seen: &Seen, to: (usize, usize)) {
        let pieces = self.looks.pieces_of(seen);
        while (self.piece, self.call) != to && self.piece < pieces.len() {
            if let Some(call) = pieces[self.piece].calls[self.call] {
                self.missed(m, seen, self.piece, &call);
            }
            self.step();
        }
    }

    fn step(&mut self) {
        self.call += 1;
        if self.call == 3 {
            (self.piece, self.call) = (self.piece + 1, 0);
        }
    }

    /// Everything the current record still expects is missed; then the
    /// next record.
    fn leave<M: Memory>(&mut self, m: &M) {
        let looks = self.looks;
        if let Some((_, Look::Entity(seen))) = looks.entities.get(self.at) {
            if !self.near_taken {
                if seen.prep.tagged && !self.tagged_done {
                    self.differ(
                        "tagged-ours-only",
                        seen.entry.kind,
                        seen.entry.entity,
                        0,
                        0,
                        1,
                        0,
                    );
                }
                self.skip_to(m, seen, (usize::MAX, 0));
            }
        }
        self.near_taken = false;
        self.tagged_done = false;
        if let Some((entity, Look::Given(g))) = looks.entities.get(self.at) {
            // A simple model whose cell holds one at least as large is
            // passed over by the title; the cell may have grown since, so
            // this is counted, not proven.
            if !self.given_done
                && g.arm == Unported::SimpleModel
                && crate::enginehook_cpu::rt_gather::core::simple::eighth(m, self.scene, g)
                    .is_none()
            {
                self.tally.simple_passed += 1;
            } else if !self.given_done {
                self.differ("given-ours-only", 0xFF, *entity, 0, arm(g.arm) as u32, 1, 0);
            }
        }
        self.given_done = false;
        self.body_left(self.at);
        self.at += 1;
        (self.piece, self.call, self.cut) = (0, 0, 0);
    }

    fn explains(&self, i: usize, entity: u64) -> bool {
        self.looks
            .entities
            .get(i)
            .is_some_and(|(e, look)| *e == entity && !matches!(look, Look::Nothing))
    }

    /// The places of a kind 9 piece the title did not add are differences.
    fn flush_spots(&mut self) {
        let Some(c) = self.spots.take() else { return };
        let looks = self.looks;
        let Look::Entity(seen) = &looks.entities[c.at].1 else {
            return;
        };
        let second = looks.pieces_of(seen)[c.piece].second_list;
        for spot in looks.spots_of(seen)[c.next..]
            .iter()
            .filter(|s| s.second == second)
        {
            self.differ(
                "spot-ours-only",
                seen.entry.kind,
                c.entity,
                c.piece_at,
                spot.index,
                1,
                0,
            );
        }
    }

    /// The title's answer to the geometry call just checked: with one, a
    /// kind 9 entity's first call is followed by an instance for each of
    /// its places.
    pub fn geometry_answer<M: Memory>(&mut self, _m: &M, answer: u64) {
        let Some((at, piece, call)) = self.last else {
            return;
        };
        let looks = self.looks;
        let Look::Entity(seen) = &looks.entities[at].1 else {
            return;
        };
        if call.which != 0 || answer == 0 {
            return;
        }
        let piece_at = looks.pieces_of(seen)[piece].piece;
        let cursor = SpotCursor {
            at,
            piece,
            entity: seen.entry.entity,
            piece_at,
            next: 0,
            ask: 0,
            first: u32::MAX,
        };
        if seen.entry.kind9 {
            self.spots = Some(cursor);
        } else if seen.entry.strands && !seen.merged {
            self.strands = Some(cursor);
        }
    }

    /// A strand the look expected and the title passed over. One the
    /// title's "near" function took is passed at that call's answer, so
    /// this is a difference.
    fn strand_missed(
        &mut self,
        seen: &Seen,
        c: &SpotCursor,
        strand: &crate::enginehook_cpu::rt_gather::core::tail::Strand,
    ) {
        self.differ(
            "strand-ours-only",
            seen.entry.kind,
            c.entity,
            c.piece_at,
            strand.index,
            1,
            0,
        );
    }

    fn flush_strands(&mut self) {
        let Some(c) = self.strands.take() else { return };
        let looks = self.looks;
        let Look::Entity(seen) = &looks.entities[c.at].1 else {
            return;
        };
        for strand in &looks.strands_of(seen)[c.next..] {
            self.strand_missed(seen, &c, strand);
        }
        for ask in &looks.asks_of(seen)[c.ask..] {
            self.differ(
                "near-strand-ours-only",
                seen.entry.kind,
                c.entity,
                c.piece_at,
                ask.index,
                1,
                0,
            );
        }
    }

    /// The title is about to add the instance of one strand of an entity
    /// whose pieces have geometries of their own.
    pub fn strand<M: Memory>(&mut self, m: &M, theirs: &SeenInstance) {
        let entity = m.u64(theirs.record);
        let Some(mut c) = self.strands.filter(|c| c.entity == entity) else {
            self.differ("strand-title-only", 0xFF, entity, 0, theirs.a8, 0, 1);
            return;
        };
        let looks = self.looks;
        let Look::Entity(seen) = &looks.entities[c.at].1 else {
            return;
        };
        let strands = looks.strands_of(seen);
        let Some(i) = (c.next..strands.len()).find(|&i| strands[i].index == theirs.a8) else {
            self.differ(
                "strand-title-only",
                seen.entry.kind,
                c.entity,
                c.piece_at,
                theirs.a8,
                0,
                1,
            );
            return;
        };
        for strand in &strands[c.next..i] {
            self.strand_missed(seen, &c, strand);
        }
        c.next = i + 1;
        self.strands = Some(c);
        let ours = &strands[i];
        let mut fields = vec![
            ("strand-record", seen.entry.record, theirs.record),
            (
                "strand-a6",
                u64::from(seen.entry.high_125) << 2,
                theirs.a6.into(),
            ),
            ("strand-mask", ours.mask.into(), theirs.mask.into()),
            ("strand-a9", ours.a9, theirs.a9),
            ("strand-a10", 0, theirs.a10.into()),
            ("strand-a11", ours.a11.into(), theirs.a11.into()),
            (
                "strand-a12",
                crate::enginehook_cpu::rt_gather::core::tail::cell_taken(m, self.scene, ours)
                    .into(),
                theirs.a12.into(),
            ),
            ("strand-a13", 0, theirs.a13.into()),
        ];
        // The rows and the place are the record's at the title's own
        // moment, as the commit takes them: made here at the title's call.
        let [r0, r1, r2] = crate::enginehook_cpu::rt_gather::core::tail::rows_now(m, ours);
        let rows = [
            r0,
            r1,
            r2,
            crate::enginehook_cpu::rt_gather::core::tail::place_now(m, self.world, ours),
        ];
        fields.extend((0..8).map(|k| (STRAND_ROWS[k], half(&rows, k), half(&theirs.rows, k))));
        let same = self.differ_all(seen, c.piece_at, theirs.a8, &fields);
        self.tally.same_strand += u32::from(same);
    }

    /// The title is about to add the instance of one place of a kind 9
    /// entity.
    pub fn spot<M: Memory>(&mut self, m: &M, theirs: &SeenInstance) {
        let Some(mut c) = self.spots else {
            self.differ(
                "spot-title-only",
                0xFF,
                m.u64(theirs.record),
                0,
                theirs.a8,
                0,
                1,
            );
            return;
        };
        let looks = self.looks;
        let Look::Entity(seen) = &looks.entities[c.at].1 else {
            return;
        };
        let second = looks.pieces_of(seen)[c.piece].second_list;
        let spots = looks.spots_of(seen);
        let Some(i) = (c.next..spots.len())
            .find(|&i| spots[i].second == second && spots[i].index == theirs.a8)
        else {
            self.differ(
                "spot-title-only",
                seen.entry.kind,
                c.entity,
                c.piece_at,
                theirs.a8,
                0,
                1,
            );
            return;
        };
        for spot in spots[c.next..i].iter().filter(|s| s.second == second) {
            self.differ(
                "spot-ours-only",
                seen.entry.kind,
                c.entity,
                c.piece_at,
                spot.index,
                1,
                0,
            );
        }
        c.next = i + 1;
        self.spots = Some(c);
        let mut fields = vec![
            ("spot-record", seen.entry.record, theirs.record),
            ("spot-a6", 0, theirs.a6.into()),
            (
                "spot-mask",
                crate::enginehook_cpu::rt_gather::core::kind9::spot_mask(
                    m.u64(seen.entry.record + 8),
                )
                .into(),
                theirs.mask.into(),
            ),
            ("spot-a9", 0, theirs.a9),
            ("spot-a10", 0, theirs.a10.into()),
            ("spot-a11", 0, theirs.a11.into()),
            ("spot-a12", 0, theirs.a12.into()),
            ("spot-a13", 0, theirs.a13.into()),
        ];
        fields.extend(
            SPOT_ROWS
                .into_iter()
                .enumerate()
                .map(|(k, what)| (what, half(&spots[i].rows, k), half(&theirs.rows, k))),
        );
        let same = self.differ_all(seen, c.piece_at, theirs.a8, &fields);
        self.tally.same_spot += u32::from(same);
    }

    /// The strands `from..` of a merged body's round that the title did
    /// not add. One of the body's geometry is a difference; one of the
    /// entity's is too when the round had any, else the title had no such
    /// geometry and the round is counted.
    fn body_missed(&mut self, seen: &Seen, c: &BodyCursor, from: usize) {
        let piece = self
            .looks
            .pieces_of(seen)
            .get(c.round)
            .map_or(0, |p| p.piece);
        let mut without = c.skipped != 0;
        for strand in &self.looks.strands_of(seen)[from..] {
            match strand.site {
                Site::Marked => {}
                Site::Apart if !c.apart => without = true,
                Site::Apart => self.differ(
                    "body-apart-ours-only",
                    seen.entry.kind,
                    seen.entry.entity,
                    piece,
                    strand.index,
                    1,
                    0,
                ),
                _ => self.differ(
                    "body-within-ours-only",
                    seen.entry.kind,
                    seen.entry.entity,
                    piece,
                    strand.index,
                    1,
                    0,
                ),
            }
        }
        self.tally.rounds_without_geometry += u32::from(without);
    }

    /// The rounds of a merged body's record that are still open are
    /// missed: the rest of the round the check is in, and the ones not
    /// begun.
    fn body_left(&mut self, at: usize) {
        let looks = self.looks;
        let Some((_, Look::Entity(seen))) = looks.entities.get(at) else {
            return;
        };
        if looks.body_of(seen).is_none() {
            return;
        }
        let mut c = match self.body.take() {
            Some(c) if c.at == at => {
                self.body_missed(seen, &c, c.next);
                BodyCursor {
                    round: c.round + 1,
                    skipped: 0,
                    ..c
                }
            }
            other => {
                self.body = other;
                BodyCursor {
                    at,
                    round: 0,
                    next: 0,
                    apart: false,
                    skipped: 0,
                    a6: 0,
                }
            }
        };
        while c.round < looks.pieces_of(seen).len() {
            c.apart = false;
            self.body_missed(seen, &c, 0);
            c.round += 1;
        }
    }

    /// The sixth argument of an instance of a merged body's own geometry:
    /// 5, and 6 when the title's list of strands in bodies has room for
    /// the entity's and the strand can be marked.
    fn body_a6<M: Memory>(&self, m: &M, seen: &Seen, room: u32) -> u8 {
        let ent = seen.entry.entity;
        let fits = u32::from(m.u16(self.world.strand_count)) + u32::from(m.u32(ent + 0x228) as u16)
            < 0x8001;
        let record = m.u16(ent + 0x12E);
        let listed = m.u8(self.world.marked_on) == 1
            && record != 0xFFFF
            && m.u32(m.u64(self.world.entity_records) + u64::from(record) * 0x44 + 0x3C)
                >= 0xFFFF_0000;
        let markable = !listed || room > u32::from(m.u16(self.world.marked_count));
        5 + u8::from(fits && markable)
    }

    /// The title is about to add the instance of one strand of a merged
    /// body, of the body's own geometry (`within`) or of the entity's.
    /// `room`: the title's room for marked strands.
    pub fn body<M: Memory, T: Title>(
        &mut self,
        m: &M,
        title: &T,
        within: bool,
        room: u32,
        theirs: &SeenInstance,
    ) {
        let entity = m.u64(theirs.record);
        let site = if within { Site::Within } else { Site::Apart };
        let only = if within {
            "body-within-title-only"
        } else {
            "body-apart-title-only"
        };
        let looks = self.looks;
        let fits = |strands: &[Strand], from: usize| {
            (from..strands.len())
                .find(|&i| strands[i].index == theirs.a8 && strands[i].site == site)
        };
        // The record this instance belongs to: the one the check is in
        // while it still fits, else the next record of the entity.
        let mut from = self.at;
        let (at, seen, mut c, i) = loop {
            let Some(at) = (from..looks.entities.len()).find(|&i| self.explains(i, entity)) else {
                self.differ(only, 0xFF, entity, 0, theirs.a8, 0, 1);
                return;
            };
            let seen = match &looks.entities[at].1 {
                Look::Entity(seen) if looks.body_of(seen).is_some() => seen,
                _ => {
                    self.differ(
                        only,
                        looks.entities[at].1.kind(),
                        entity,
                        0,
                        theirs.a8,
                        0,
                        1,
                    );
                    return;
                }
            };
            let strands = looks.strands_of(seen);
            let rounds = looks.pieces_of(seen).len();
            let c = self.body.filter(|c| c.at == at).unwrap_or(BodyCursor {
                at,
                round: 0,
                next: 0,
                apart: false,
                skipped: 0,
                a6: self.body_a6(m, seen, room),
            });
            if c.round < rounds {
                if let Some(i) = fits(strands, c.next) {
                    break (at, seen, c, i);
                }
                // Not in the rest of this round: the next one begins.
                if c.round + 1 < rounds {
                    if let Some(i) = fits(strands, 0) {
                        self.body_missed(seen, &c, c.next);
                        break (
                            at,
                            seen,
                            BodyCursor {
                                at,
                                round: c.round + 1,
                                next: 0,
                                apart: false,
                                skipped: 0,
                                a6: self.body_a6(m, seen, room),
                            },
                            i,
                        );
                    }
                }
            }
            if self.looks.entities[at..]
                .iter()
                .skip(1)
                .any(|(e, _)| *e == entity)
            {
                from = at + 1;
                continue;
            }
            self.differ(only, seen.entry.kind, entity, 0, theirs.a8, 0, 1);
            return;
        };
        while self.at < at {
            self.leave(m);
        }
        let strands = looks.strands_of(seen);
        let piece = looks.pieces_of(seen)[c.round].piece;
        for strand in &strands[c.next..i] {
            match strand.site {
                Site::Marked => {}
                Site::Apart if within && !c.apart => c.skipped += 1,
                Site::Apart => self.differ(
                    "body-apart-ours-only",
                    seen.entry.kind,
                    entity,
                    piece,
                    strand.index,
                    1,
                    0,
                ),
                _ => self.differ(
                    "body-within-ours-only",
                    seen.entry.kind,
                    entity,
                    piece,
                    strand.index,
                    1,
                    0,
                ),
            }
        }
        if !within && c.skipped != 0 {
            // The title has the entity's geometry after all: the strands
            // passed over earlier in the round were expected.
            self.differ(
                "body-apart-ours-only",
                seen.entry.kind,
                entity,
                piece,
                u32::MAX,
                c.skipped.into(),
                0,
            );
            c.skipped = 0;
        }
        c.next = i + 1;
        c.apart |= !within;
        self.body = Some(c);
        let ours = &strands[i];
        let (a6, mask, a13) = if within {
            (c.a6, 0x20u8, 1u8)
        } else {
            (4, 0x40, 0)
        };
        let mut fields = vec![
            ("body-record", seen.entry.record, theirs.record),
            ("body-a6", a6.into(), theirs.a6.into()),
            ("body-mask", mask.into(), theirs.mask.into()),
            ("body-a9", ours.a9, theirs.a9),
            ("body-a10", 0, theirs.a10.into()),
            ("body-a11", 0, theirs.a11.into()),
            ("body-a12", 0, theirs.a12.into()),
            ("body-a13", a13.into(), theirs.a13.into()),
        ];
        // As for a strand with pieces of its own: the rows are made of
        // what the strand's record holds at the title's call.
        if let Some(b) = looks.body_of(seen) {
            let rows = tail::body_rows_now(m, title, self.world, b, ours);
            fields.extend((0..8).map(|k| (BODY_ROWS[k], half(&rows, k), half(&theirs.rows, k))));
        }
        let same = self.differ_all(seen, piece, theirs.a8, &fields);
        self.tally.same_body[usize::from(!within)] += u32::from(same);
        self.tally.same_turned += u32::from(
            same && within
                && looks
                    .body_of(seen)
                    .is_some_and(|b| b.own_frame && b.turn == 1),
        );
    }

    /// The walk is about to call one of the title's functions for a
    /// record.
    pub fn given<M: Memory>(&mut self, m: &M, which: Unported, theirs: &SeenCall) {
        self.flush_spots();
        self.flush_strands();
        self.last = None;
        let looks = self.looks;
        let entity = m.u64(theirs.record);
        let from = self.at + usize::from(self.given_done);
        let found = (from..looks.entities.len()).find_map(|i| match &looks.entities[i] {
            (e, Look::Given(g)) if *e == entity && g.arm == which => Some((i, *g)),
            _ => None,
        });
        let Some((at, g)) = found else {
            self.differ("given-title-only", 0xFF, entity, 0, arm(which) as u32, 0, 1);
            return;
        };
        while self.at < at {
            self.leave(m);
        }
        self.given_done = true;
        let mut fields = vec![("given-record", g.record, theirs.record)];
        match which {
            Unported::Kind2 | Unported::Kind23 => fields.push(("given-flags", 0, theirs.a3.into())),
            Unported::Composite => fields.extend([
                ("given-flags", 0, theirs.a3.into()),
                (
                    "given-level",
                    crate::enginehook_cpu::rt_gather::core::entry::composite_level(
                        m, self.scene, &g,
                    )
                    .into(),
                    theirs.a4.into(),
                ),
                ("given-fifth", 0, (theirs.a5 as u8).into()),
            ]),
            Unported::SimpleModel => {
                fields.extend([
                    ("given-flags", 0, theirs.a3.into()),
                    ("given-level", g.asked.into(), theirs.a4.into()),
                    ("given-fifth", 0, theirs.a5.into()),
                    ("given-sixth", g.a6.into(), theirs.a6.into()),
                    ("given-seventh", g.a7.into(), theirs.a7.into()),
                ]);
                // The last one follows the grid as it stands now; by the
                // same rule the title would not have called at all.
                match crate::enginehook_cpu::rt_gather::core::simple::eighth(m, self.scene, &g) {
                    Some(a8) => fields.push(("given-eighth", a8.into(), theirs.a8.into())),
                    None => fields.push(("given-not-due", 0, 1)),
                }
            }
            _ => {}
        }
        let before = self.tally.total_different;
        for (what, ours, theirs) in fields {
            if ours != theirs {
                self.differ(what, 0xFF, entity, 0, arm(which) as u32, ours, theirs);
            }
        }
        self.tally.same_given[arm(which)] += u32::from(self.tally.total_different == before);
    }

    /// The walk is about to hand a strand of an entity with parts of its
    /// own to the simple-model function. The look has them in the walk's
    /// order.
    pub fn part<M: Memory>(&mut self, m: &M, theirs: &SeenCall) {
        let calls = &self.looks.part_calls;
        let entity = m.u64(theirs.record);
        let Some(at) = (self.next_part..calls.len())
            .find(|&i| calls[i].record == theirs.record && calls[i].index == theirs.a5)
        else {
            self.differ("part-title-only", 0xFF, entity, 0, theirs.a5, 0, 1);
            return;
        };
        for passed in &calls[self.next_part..at] {
            self.differ(
                "part-ours-only",
                0xFF,
                m.u64(passed.record),
                0,
                passed.index,
                1,
                0,
            );
        }
        self.next_part = at + 1;
        let ours = calls[at];
        let fields = [
            ("part-flags", 0, u64::from(theirs.a3)),
            ("part-level", ours.level.into(), theirs.a4.into()),
            ("part-sixth", ours.a6.into(), theirs.a6.into()),
            ("part-seventh", ours.a7.into(), theirs.a7.into()),
            ("part-eighth", 0, theirs.a8.into()),
        ];
        let before = self.tally.total_different;
        for (what, ours, theirs_) in fields {
            if ours != theirs_ {
                self.differ(what, 0xFF, entity, 0, theirs.a5, ours, theirs_);
            }
        }
        self.tally.same_part += u32::from(self.tally.total_different == before);
    }

    /// The title adds the scene's own instance after the loop. What it
    /// is follows from the instances added before it, so the rule is
    /// asked at this moment.
    pub fn scene_instance<M: Memory>(&mut self, m: &M, theirs: &SeenInstance) {
        let Some(word) = crate::enginehook_cpu::rt_gather::core::after::own(m, self.scene) else {
            self.differ("scene-instance-title-only", 0xFF, 0, 0, 0, 0, 1);
            return;
        };
        let mut fields = vec![
            ("scene-instance-entity", 0, m.u64(theirs.record)),
            (
                "scene-instance-slots",
                word,
                m.u64(theirs.record + 8) & crate::enginehook_cpu::rt_gather::core::after::WORD1,
            ),
            (
                "scene-instance-word",
                crate::enginehook_cpu::rt_gather::core::after::WORD2,
                m.u64(theirs.record + 0x10),
            ),
            (
                "scene-instance-geometry",
                self.world.scene_geometry,
                theirs.geometry,
            ),
            ("scene-instance-a6", 0, theirs.a6.into()),
            ("scene-instance-mask", 0x40, theirs.mask.into()),
            ("scene-instance-a8", 0, theirs.a8.into()),
            ("scene-instance-a9", 0, theirs.a9),
            ("scene-instance-a10", 0, theirs.a10.into()),
            ("scene-instance-a11", 0, theirs.a11.into()),
            ("scene-instance-a12", 0, theirs.a12.into()),
            ("scene-instance-a13", 0, theirs.a13.into()),
        ];
        fields.extend((0..8).map(|k| ("scene-instance-rows", 0, half(&theirs.rows, k))));
        let before = self.tally.total_different;
        for (what, ours, theirs) in fields {
            if ours != theirs {
                self.differ(what, 0xFF, 0, 0, 0, ours, theirs);
            }
        }
        self.tally.same_scene += u32::from(self.tally.total_different == before);
    }

    /// The title is about to ask for a geometry.
    pub fn geometry<M: Memory>(&mut self, m: &M, theirs: &SeenGeometry) {
        if self
            .spots
            .is_some_and(|c| c.entity != theirs.entity || c.piece_at != theirs.piece)
        {
            self.flush_spots();
        }
        if self
            .strands
            .is_some_and(|c| c.entity != theirs.entity || c.piece_at != theirs.piece)
        {
            self.flush_strands();
        }
        self.last = None;
        let looks = self.looks;
        let which = theirs.args.which;
        // The record this call belongs to: the one the title is on, or, when
        // that one expects no such call any more, the next record of the
        // same entity (a scene may list an entity more than once).
        let mut kind = 0xFF;
        let mut ahead = self.at;
        let (seen, pi, ci, call) = loop {
            let Some(at) = (ahead..looks.entities.len()).find(|&i| self.explains(i, theirs.entity))
            else {
                self.differ(
                    "call-title-only",
                    kind,
                    theirs.entity,
                    theirs.piece,
                    which,
                    0,
                    1,
                );
                return;
            };
            let seen = match &looks.entities[at].1 {
                Look::Entity(seen) => seen,
                Look::Given(_) => {
                    self.differ(
                        "call-title-only",
                        kind,
                        theirs.entity,
                        theirs.piece,
                        which,
                        0,
                        1,
                    );
                    return;
                }
                Look::Nothing => return,
            };
            kind = seen.entry.kind;
            let pieces = looks.pieces_of(seen);
            let (piece, first) = if at == self.at {
                (self.piece, self.call)
            } else {
                (0, 0)
            };
            // The expected call this one is: the first from there on with
            // the same piece and number.
            let found = (piece..pieces.len())
                .flat_map(|pi| (if pi == piece { first } else { 0 }..3).map(move |ci| (pi, ci)))
                .find_map(|(pi, ci)| match pieces[pi].calls[ci] {
                    Some(c) if pieces[pi].piece == theirs.piece && c.which == which => {
                        Some((pi, ci, c))
                    }
                    _ => None,
                });
            if let Some((pi, ci, call)) = found {
                self.tally.listed_again +=
                    u32::from(at != self.at && looks.entities[self.at].0 == theirs.entity);
                while self.at < at {
                    self.leave(m);
                }
                break (seen, pi, ci, call);
            }
            ahead = at + 1;
        };
        let pieces = looks.pieces_of(seen);
        self.skip_to(m, seen, (pi, ci));
        let ours = geometry(m, &seen.entry, &seen.prep, &pieces[pi], &call, self.cut);
        let t = &theirs.args;
        let same = self.differ_all(
            seen,
            theirs.piece,
            which,
            &[
                ("geometry-level", ours.level.into(), t.level.into()),
                ("geometry-v528", ours.v528, t.v528),
                (
                    "geometry-v530",
                    if seen.prep.v530_asked {
                        t.v530
                    } else {
                        ours.v530
                    },
                    t.v530,
                ),
                ("geometry-flags", ours.flags.into(), t.flags.into()),
                ("geometry-a9", ours.a9.into(), t.a9.into()),
                ("geometry-v318", ours.v318.into(), t.v318.into()),
                ("geometry-v5a8", ours.v5a8.into(), t.v5a8.into()),
                ("geometry-attached", ours.attached, t.attached),
                ("geometry-counted", ours.counted.into(), t.counted.into()),
                ("geometry-a18", ours.a18.into(), t.a18.into()),
                ("geometry-bit56", ours.bit56.into(), t.bit56.into()),
                ("geometry-a20", ours.a20.into(), t.a20.into()),
                ("geometry-a21", ours.a21.into(), t.a21.into()),
            ],
        );
        self.tally.same_geometry += u32::from(same);
        self.tally.unchecked_v530 += u32::from(seen.prep.v530_asked);
        self.last = Some((self.at, pi, call));
        self.step();
    }

    /// The title is about to add an instance for the geometry it just got.
    pub fn instance<M: Memory>(&mut self, m: &M, theirs: &SeenInstance) {
        let Some((at, pi, call)) = self.last.take() else {
            self.differ(
                "instance-title-only",
                0xFF,
                m.u64(theirs.record),
                0,
                0,
                0,
                1,
            );
            return;
        };
        let looks = self.looks;
        let Look::Entity(seen) = &looks.entities[at].1 else {
            return;
        };
        let piece = looks.pieces_of(seen)[pi];
        let ours = instance(m, self.scene, &seen.entry, &piece, &call);
        let a8 = match ours.a8 {
            Fourth::Zero => 0,
            Fourth::Height => heights::find(m, self.world.heights, &seen.prep).unwrap_or(u32::MAX),
        };
        let mut fields = vec![
            ("instance-record", seen.entry.record, theirs.record),
            ("instance-a6", ours.a6.into(), theirs.a6.into()),
            (
                "instance-mask",
                instance_mask(m.u32(theirs.geometry), ours.mask).into(),
                theirs.mask.into(),
            ),
            ("instance-a8", a8.into(), theirs.a8.into()),
            ("instance-a9", 0, theirs.a9),
            ("instance-a10", ours.a10.into(), theirs.a10.into()),
            ("instance-a11", ours.a11.into(), theirs.a11.into()),
            ("instance-a12", 0, theirs.a12.into()),
            ("instance-a13", 0, theirs.a13.into()),
        ];
        fields.extend(
            ROWS.into_iter()
                .enumerate()
                .map(|(i, what)| (what, half(&piece.rows, i), half(&theirs.rows, i))),
        );
        let same = self.differ_all(seen, piece.piece, call.which, &fields);
        self.tally.same_instance += u32::from(same);
    }

    /// The title's walk is over: what the look still expected is missed.
    pub fn finish<M: Memory>(mut self, m: &M) -> Tally {
        self.flush_spots();
        self.flush_strands();
        self.tally.parts_given = self.looks.parts_given;
        for i in self.next_part..self.looks.part_calls.len() {
            let passed = self.looks.part_calls[i];
            self.differ(
                "part-ours-only",
                0xFF,
                m.u64(passed.record),
                0,
                passed.index,
                1,
                0,
            );
        }
        self.tally.near_asked = self.looks.near_calls.len() as u32;
        for i in self.next_near..self.looks.near_calls.len() {
            self.differ(
                "near-ours-only",
                0xFF,
                m.u64(self.looks.near_calls[i].record),
                0,
                0,
                1,
                0,
            );
        }
        while self.at < self.looks.entities.len() {
            self.leave(m);
        }
        if !self.tail_done && crate::enginehook_cpu::rt_gather::core::after::tail_due(m, self.scene)
        {
            self.differ("tail-ours-only", 0xFF, 0, 0, 0, 1, 0);
        }
        self.tally
    }
}

mod near;
#[cfg(test)]
pub use near::SeenNear;

#[cfg(test)]
#[path = "tests/compare.rs"]
pub(crate) mod tests;
