//! The check of the walk's calls of two functions that stay the title's:
//! the "near" function, asked for a whole entity or for one strand, and
//! the function the walk ends with.

use super::{Check, Pending};
use crate::enginehook_cpu::rt_gather::core::mem::Memory;
use crate::enginehook_cpu::rt_gather::core::walk::Look;

/// A call of the "near" function as the title makes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeenNear {
    pub record: u64,
    pub a3: u32,
    pub a4: u32,
    pub a5: u16,
    pub a6: u32,
    /// What the seventh argument points at before the call; `None`
    /// when it points nowhere.
    pub out: Option<u32>,
    pub a8: u8,
}

impl Check<'_> {
    fn near_fields(
        &mut self,
        entity: u64,
        which: u32,
        fields: &[(&'static str, u64, u64)],
    ) -> bool {
        let before = self.tally.total_different;
        for &(what, ours, theirs) in fields {
            if ours != theirs {
                self.differ(what, 0xFF, entity, 0, which, ours, theirs);
            }
        }
        self.tally.total_different == before
    }

    /// The walk is about to ask the "near" function for a whole entity.
    /// The look has those in the walk's order.
    pub fn near_entity<M: Memory>(&mut self, m: &M, theirs: &SeenNear) {
        self.flush_spots();
        self.flush_strands();
        self.last = None;
        self.pending = None;
        let calls = &self.looks.near_calls;
        let entity = m.u64(theirs.record);
        let Some(at) = (self.next_near..calls.len()).find(|&i| calls[i].record == theirs.record)
        else {
            self.differ("near-title-only", 0xFF, entity, 0, 0, 0, 1);
            return;
        };
        for passed in &calls[self.next_near..at] {
            self.differ("near-ours-only", 0xFF, m.u64(passed.record), 0, 0, 1, 0);
        }
        self.next_near = at + 1;
        let same = self.near_fields(
            entity,
            0,
            &[
                ("near-flags", 0, theirs.a3.into()),
                ("near-level", calls[at].level.into(), theirs.a4.into()),
                ("near-index", 0xFFFF, theirs.a5.into()),
                ("near-first", u32::MAX.into(), theirs.a6.into()),
                ("near-out", 0, theirs.out.is_some().into()),
                ("near-eighth", 0, theirs.a8.into()),
            ],
        );
        self.tally.same_near[0] += u32::from(same);
        self.pending = Some(Pending::Entity {
            record: theirs.record,
        });
    }

    /// The walk is about to ask the "near" function for one strand of an
    /// entity with pieces of its own, in the round of the piece whose
    /// geometry it just got.
    pub fn near_strand<M: Memory>(&mut self, m: &M, theirs: &SeenNear) {
        self.pending = None;
        let entity = m.u64(theirs.record);
        let index = u32::from(theirs.a5);
        let Some(mut c) = self.strands.filter(|c| c.entity == entity) else {
            self.differ("near-strand-title-only", 0xFF, entity, 0, index, 0, 1);
            return;
        };
        let looks = self.looks;
        let Look::Entity(seen) = &looks.entities[c.at].1 else {
            return;
        };
        let asks = looks.asks_of(seen);
        let Some(i) = (c.ask..asks.len()).find(|&i| asks[i].index == index) else {
            self.differ(
                "near-strand-title-only",
                seen.entry.kind,
                entity,
                c.piece_at,
                index,
                0,
                1,
            );
            return;
        };
        for passed in &asks[c.ask..i] {
            self.differ(
                "near-strand-ours-only",
                seen.entry.kind,
                entity,
                c.piece_at,
                passed.index,
                1,
                0,
            );
        }
        c.ask = i + 1;
        self.strands = Some(c);
        let same = self.near_fields(
            entity,
            index,
            &[
                ("near-strand-record", seen.entry.record, theirs.record),
                ("near-strand-flags", 0, theirs.a3.into()),
                (
                    "near-strand-level",
                    seen.entry.level.into(),
                    theirs.a4.into(),
                ),
                ("near-strand-first", c.first.into(), theirs.a6.into()),
                (
                    "near-strand-out",
                    u32::MAX.into(),
                    theirs.out.map_or(0, u64::from),
                ),
                (
                    "near-strand-eighth",
                    crate::enginehook_cpu::rt_gather::core::tail::cell_holds(
                        m,
                        self.scene,
                        asks[i].cell,
                        asks[i].size,
                    )
                    .into(),
                    theirs.a8.into(),
                ),
            ],
        );
        self.tally.same_near[1] += u32::from(same);
        self.pending = Some(Pending::Strand {
            index,
            word: m.u16(self.world.build_word),
        });
    }

    /// The "near" function's answer to the call just checked: with one,
    /// the entity or the strand is done there and the walk goes to the
    /// next.
    pub fn near_answer<M: Memory>(&mut self, m: &M, taken: bool) {
        let Some(pending) = self.pending.take() else {
            return;
        };
        if !taken {
            return;
        }
        let looks = self.looks;
        match pending {
            Pending::Entity { record } => {
                self.tally.near_taken += 1;
                let found = (self.at..looks.entities.len()).find(|&i| matches!(&looks.entities[i].1, Look::Entity(seen) if seen.entry.record == record));
                if let Some(at) = found {
                    while self.at < at {
                        self.leave(m);
                    }
                    self.near_taken = true;
                }
            }
            Pending::Strand { index, word } => {
                self.tally.near_strands += 1;
                let Some(mut c) = self.strands else { return };
                // The walk keeps the word of the round's first call that
                // moved it.
                if m.u16(self.world.build_word) != word && c.first == u32::MAX {
                    c.first = word.into();
                }
                let Look::Entity(seen) = &looks.entities[c.at].1 else {
                    return;
                };
                let strands = looks.strands_of(seen);
                if let Some(i) = (c.next..strands.len()).find(|&i| strands[i].index == index) {
                    for strand in &strands[c.next..i] {
                        self.strand_missed(seen, &c, strand);
                    }
                    c.next = i + 1;
                }
                self.strands = Some(c);
            }
            Pending::Tagged { .. } => {}
        }
    }

    /// The walk is about to ask the title's row for a kind 12h or 13h entity of a
    /// tagging scene, with a pointer and a count of the entity's.
    pub fn tagged<M: Memory>(&mut self, m: &M, entity: u64, pointer: u64, count: u32) {
        self.pending = None;
        let looks = self.looks;
        let found = (self.at..looks.entities.len()).find(|&i| matches!(&looks.entities[i], (e, Look::Entity(seen)) if *e == entity && seen.prep.tagged));
        let Some(at) = found else {
            self.differ("tagged-title-only", 0xFF, entity, 0, 0, 0, 1);
            return;
        };
        while self.at < at {
            self.leave(m);
        }
        let Look::Entity(seen) = &looks.entities[at].1 else {
            return;
        };
        let (p, c) = if seen.entry.kind == 0x12 {
            (0x4C0, 0x768)
        } else {
            (0x660, 0x908)
        };
        self.tally.tagged[0] += 1;
        let same = self.near_fields(
            entity,
            0,
            &[
                ("tagged-pointer", m.u64(entity + p), pointer),
                ("tagged-count", m.u32(entity + c).into(), count.into()),
            ],
        );
        self.tally.tagged[1] += u32::from(same);
        self.tagged_done = true;
        self.pending = Some(Pending::Tagged { at });
    }

    /// The row's answer: a refused entity gets nothing more.
    pub fn tagged_answer(&mut self, taken: bool) {
        if let Some(Pending::Tagged { at }) = self.pending.take() {
            if !taken && self.at == at {
                self.tally.tagged[2] += 1;
                self.near_taken = true;
            }
        }
    }

    /// The walk is about to call the title's last function for the scene.
    pub fn tail<M: Memory>(&mut self, m: &M) {
        if self.tail_done || !crate::enginehook_cpu::rt_gather::core::after::tail_due(m, self.scene)
        {
            self.differ("tail-title-only", 0xFF, 0, 0, 0, 0, 1);
        } else {
            self.tally.same_tail += 1;
        }
        self.tail_done = true;
    }
}
