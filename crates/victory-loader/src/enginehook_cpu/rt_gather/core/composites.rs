//! The lines the title's composite function will read, asked for a few
//! composites ahead of their turn.
//!
//! A composite is an entity made of components, each a row of parts with
//! models of their own. The title's function goes part by part down a
//! chain of pointers (the component, the part, its model at the level, the
//! model's list, the list's vector, the pieces), and no look reads any of
//! it: each step waits for memory alone. Here the chain is walked for a
//! group of composites at once, a step at a time, as `ahead` does for the
//! look: the waits of one step overlap.
//!
//! Only on the walk's thread, right before the group's first turn. Nothing
//! read here decides anything: the title's function reads everything
//! again, and a pointer is read through only after the title's own tests of
//! it, in the title's order: of a part, its bit, its class's answer that it
//! is drawn, its type, and that what holds its model is loaded. Only parts
//! of type 0 are followed past themselves: nearly all of them are, and the
//! other types have more tests of their classes before the title reads on.

use crate::enginehook_cpu::rt_gather::core::entry::{Given, Unported, composite_level, ent};
use crate::enginehook_cpu::rt_gather::core::mem::Memory;
use crate::enginehook_cpu::rt_gather::core::title::Title;
use crate::enginehook_cpu::rt_gather::core::walk::Look;

/// The composites of a group: each has parts enough by itself to keep
/// all the requests one core has under way.
pub const GROUP: usize = 4;
/// Components and parts followed of one group; the ones past these are
/// left to wait at their turn.
const COMPONENTS: usize = 64;
const PARTS: usize = 128;
/// Pieces of a model asked for, as `ahead` does.
const PIECES: u64 = 4;

mod at {
    /// Entity: the count of components and the list of pointers to them;
    /// a byte the function reads on another line.
    pub const COUNT: u64 = 0x854;
    pub const LIST: u64 = 0x858;
    pub const FLAGS_B60: u64 = 0xB60;
    /// The entity's shape: all ones, nothing is done for it.
    pub const SHAPE_NUMBER: u64 = 0x0C;
    /// Component: its count of parts, and the pointers to them.
    pub const PART_COUNT: u64 = 0x14;
    pub const PARTS: u64 = 0x18;
    /// Part: the byte with the bit the title tests first, and a byte on
    /// the last line it reads.
    pub const FLAGS_5E: (u64, u8) = (0x5E, 0x10);
    pub const FLAGS_29C: u64 = 0x29C;
    /// What holds the model of a part of type 0: the model.
    pub const INNER: u64 = 0x18;
    /// Model: a pointer handed on for each piece, and the lists of pieces
    /// by level; a list: its vector and count; a piece: its second line.
    pub const MODEL_WORD: u64 = 0x10;
    pub const LISTS: u64 = 0x50;
    pub const PIECE_COUNT: u64 = 0x08;
    pub const PIECE_LINE: u64 = 0x30;
    pub const LINE: u64 = 0x40;
}

/// Up to `N` addresses under way, each with its composite's level.
struct Row<const N: usize> {
    items: [(u64, u32); N],
    len: usize,
}

impl<const N: usize> Row<N> {
    fn new() -> Self {
        Self {
            items: [(0, 0); N],
            len: 0,
        }
    }

    fn push(&mut self, address: u64, level: u32) {
        if let Some(item) = self.items.get_mut(self.len) {
            *item = (address, level);
            self.len += 1;
        }
    }

    /// One step: each address becomes what `next` finds behind it, and
    /// goes out of the row where that is 0.
    fn step(&mut self, mut next: impl FnMut(u64, u32) -> u64) {
        let mut kept = 0;
        for i in 0..self.len {
            let (address, level) = self.items[i];
            let on = next(address, level);
            if on != 0 {
                self.items[kept] = (on, level);
                kept += 1;
            }
        }
        self.len = kept;
    }

    fn items(&self) -> &[(u64, u32)] {
        &self.items[..self.len]
    }
}

/// Whether the look gives the record to the title's composite function.
#[inline(always)]
pub fn is_one(look: &Look) -> bool {
    matches!(
        look,
        Look::Given(Given {
            arm: Unported::Composite,
            ..
        })
    )
}

/// Asks for the lines of the first [`GROUP`] composites of `entities`
/// (records looked at, in the walk's order). How many records it went
/// over: the next group begins after them.
pub fn group<M: Memory, T: Title>(m: &M, title: &T, s: u64, entities: &[(u64, Look)]) -> usize {
    let mut over = entities.len();
    let mut composites = Row::<GROUP>::new();
    for (n, (entity, look)) in entities.iter().enumerate() {
        let Look::Given(
            given @ Given {
                arm: Unported::Composite,
                ..
            },
        ) = look
        else {
            continue;
        };
        composites.push(*entity, composite_level(m, s, given));
        if composites.len == GROUP {
            over = n + 1;
            break;
        }
    }
    // Nothing is done for an entity without a model or a shape.
    let mut shapes = [0u64; GROUP];
    let mut n = 0;
    composites.step(|entity, _| {
        let shape = if m.u64(entity + ent::MODEL) != 0 {
            title.shape(entity)
        } else {
            0
        };
        if shape == 0 {
            return 0;
        }
        m.ask(shape + at::SHAPE_NUMBER);
        m.ask(entity + at::COUNT);
        m.ask(entity + at::FLAGS_B60);
        shapes[n] = shape;
        n += 1;
        entity
    });
    // The lists of components, in place of the entities.
    let mut counts = [0u32; GROUP];
    let (mut from, mut to) = (0, 0);
    composites.step(|entity, _| {
        let shape = shapes[from];
        from += 1;
        let count = m.u32(entity + at::COUNT).min(COMPONENTS as u32);
        if count == 0 || m.u32(shape + at::SHAPE_NUMBER) == u32::MAX {
            return 0;
        }
        let list = m.u64(entity + at::LIST);
        (0..=(u64::from(count) * 8 - 1) / at::LINE).for_each(|line| m.ask(list + line * at::LINE));
        counts[to] = count;
        to += 1;
        list
    });
    let mut components = Row::<COMPONENTS>::new();
    for (&(list, level), count) in composites.items().iter().zip(counts) {
        for i in 0..u64::from(count) {
            let component = m.u64(list + 8 * i);
            if component != 0 {
                m.ask(component + at::PART_COUNT);
                m.ask(component + at::PART_COUNT + at::LINE);
                components.push(component, level);
            }
        }
    }
    let mut parts = Row::<PARTS>::new();
    for &(component, level) in components.items() {
        for i in 0..u64::from(m.u32(component + at::PART_COUNT)).min(PARTS as u64) {
            let part = m.u64(component + at::PARTS + 8 * i);
            if part != 0 {
                m.ask(part);
                m.ask(part + at::FLAGS_5E.0);
                m.ask(part + at::FLAGS_29C);
                parts.push(part, level);
            }
        }
    }
    // What holds the part's model at the level. The class's table is a
    // line of its own, the same for many parts. At level 0 the title asks
    // the part's class for it: not followed.
    parts.step(|part, level| {
        let on = level != 0
            && m.u8(part + at::FLAGS_5E.0) & at::FLAGS_5E.1 != 0
            && title.part_drawn(part)
            && title.part_type(part) == 0;
        let holds = if on {
            title.part_model(part, level == 3)
        } else {
            0
        };
        if holds != 0 {
            m.ask(holds + at::INNER);
        }
        holds
    });
    parts.step(|holds, _| {
        let model = m.u64(holds + at::INNER);
        if model != 0 {
            m.ask(model + at::MODEL_WORD);
            m.ask(model + at::LISTS);
        }
        model
    });
    // The list of pieces the title takes: the level's before it at levels 1
    // and 2, else the first. Then its vector, and the pieces.
    parts.step(|model, level| {
        let list = m.u64(model + at::LISTS + 8 * u64::from(if level == 2 { 1u32 } else { 0 }));
        if list != 0 {
            m.ask(list);
        }
        list
    });
    for (list, _) in parts.items() {
        m.ask(m.u64(*list));
    }
    for (list, _) in parts.items() {
        let vector = m.u64(*list);
        for i in 0..u64::from(m.u16(list + at::PIECE_COUNT)).min(PIECES) {
            let piece = m.u64(vector + 8 * i);
            m.ask(piece);
            m.ask(piece + at::PIECE_LINE);
        }
    }
    over
}

#[cfg(test)]
#[path = "tests/composites.rs"]
mod tests;
