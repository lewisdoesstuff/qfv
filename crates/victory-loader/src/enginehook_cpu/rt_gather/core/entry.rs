//! The first decision about one entity of the list: is it part of this
//! frame's scene, and which arm of the walk handles it.

use crate::enginehook_cpu::rt_gather::core::mem::Memory;
use crate::enginehook_cpu::rt_gather::core::sse::v4;
use crate::enginehook_cpu::rt_gather::core::title::Title;
use crate::enginehook_cpu::rt_gather::core::world::World;

/// Offsets inside an entity.
pub mod ent {
    pub const MODEL: u64 = 0x08;
    pub const FRAME: u64 = 0x10;
    pub const SLOT: u64 = 0xC0;
    pub const HANDLE: u64 = 0xE4;
    pub const RADIUS: u64 = 0xF0;
    pub const OWNER: u64 = 0xF4;
    pub const STATE: u64 = 0x122;
    pub const FLAGS_125: u64 = 0x125;
    pub const FLAGS_129: u64 = 0x129;
    pub const FLAGS_12A: u64 = 0x12A;
    pub const KIND: u64 = 0x138;
    pub const PART: u64 = 0x148;
    pub const FLAGS_B16: u64 = 0xB16;
    pub const FLAGS_B18: u64 = 0xB18;
    pub const LEVEL: u64 = 0xB1A;
}

/// Offsets inside a list record (18h bytes: entity, flag word, more flags).
pub mod rec {
    pub const ENTITY: u64 = 0x00;
    pub const FLAGS: u64 = 0x08;
    pub const MORE: u64 = 0x10;
    pub const STRIDE: u64 = 0x18;
}

/// Kinds whose bit is set here are "built" kinds (4, 10, 15, 16, 17).
pub const BUILT_KINDS: u32 = 0x38410;
/// Kinds up to 10h with a bit here need their own flag to be walked.
pub(crate) const FLAGGED_KINDS: u32 = 0x12002;

/// An arm of the walk that is not written again yet. The comparison counts
/// the entity under this name and leaves it out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Unported {
    /// Kinds 0 and 15h.
    Kind0Or21,
    /// Kind 1 at a low level: the composite entities.
    Composite,
    Kind25,
    Kind8,
    /// A model of the simple shape: one instance, and the scene's grid.
    SimpleModel,
    Kind2,
    Kind23,
}

/// An arm whose work one function of the title does: title's, called by
/// our commit, not yet written again. What the walk hands it beside the
/// scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Given {
    pub arm: Unported,
    pub record: u64,
    /// The level the record asks for after the entity's own rules.
    pub asked: u32,
    /// The record's flags.
    pub flags: u64,
    pub entity: u64,
    /// The simple model only: the entity's cell in the scene's grid
    /// (`u32::MAX` without one; set by the look, which has the grid), its
    /// radius as bits, the two bytes the walk hands over, and bit 7 of
    /// the entity's byte 125h.
    pub cell: u32,
    pub radius: u32,
    pub a6: u8,
    pub a7: u8,
    pub high_125: bool,
}

/// The level the walk hands the composite function: the asked one from 3 up,
/// or while the scene (the child scene for a record with bit 15) has handled
/// fewer composites than its limit; else 2. The count is raised by the
/// composite function itself, so this is asked at the call's moment.
pub fn composite_level<M: Memory>(m: &M, s: u64, g: &Given) -> u32 {
    let child = m.u64(s + 0xE0);
    let x = if child != 0 && g.flags & 0x8000 != 0 {
        child
    } else {
        s
    };
    if g.asked >= 3 || m.u32(x + 0x110) < m.u32(x + 0x330) {
        g.asked
    } else {
        2
    }
}

/// What the entry decides.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arm {
    /// Not of this frame, no slot, or a flagged kind without its flag.
    NotInScene,
    /// Kind 10h reaching the general arm, or a level the model has not.
    Nothing,
    /// One of the title's functions does the entity.
    Given(Given),
    General(Entry),
}

/// The walk's state for one entity at the door of the general arm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entry {
    pub entity: u64,
    /// The list record.
    pub record: u64,
    pub kind: u8,
    /// Kinds 6 and 1Bh.
    pub strands: bool,
    pub kind9: bool,
    pub kind1: bool,
    /// The title's answer about the entity's handle (0 without a handle).
    pub handle_flag: u32,
    /// The "always" flag of the entry (the walk's bpl).
    pub always: bool,
    /// Bit 7 of the entity's byte 125h.
    pub high_125: bool,
    pub flags_12a: u8,
    pub flags_129: u8,
    /// The kind is one of the built kinds.
    pub built: bool,
    pub radius: f32,
    /// Square of the distance from the camera to the entity's centre.
    pub distance2: f32,
    /// The square of `[scene+414h]`.
    pub v56c: f32,
    /// The level the record asks for after the entity's own rules (r15d).
    pub asked: u32,
    /// The level the general arm works at (0..=3).
    pub level: u32,
    pub model: u64,
    /// `[model+10h]`.
    pub v528: u64,
}

/// The built kinds test the walk makes in several places.
#[inline]
pub fn is_built(kind: u8) -> bool {
    kind < 0x12 && BUILT_KINDS >> kind & 1 != 0
}

/// The title's test of an entity's parts (pure reads of the entity).
pub fn parts_flag<M: Memory>(m: &M, e: u64) -> bool {
    if m.u8(e + 0x339) & 8 != 0 {
        return true;
    }
    let d = m.u8(e + 0x37D);
    if d & 2 != 0 {
        return true;
    }
    let any = |at: [u64; 4]| at.iter().any(|&a| m.bytes::<32>(e + a) != [0; 32]);
    let first = [0x220, 0x240, 0x260, 0x280];
    let live = if d & 8 == 0 {
        any(first) || d & 4 != 0
    } else {
        if m.u8(e + 0x37C) & 0x40 != 0 && m.u8(e + 0x1D5) != 1 {
            return true;
        }
        any(first) || any([0x2A0, 0x2C0, 0x2E0, 0x300]) || d & 4 != 0
    };
    if live && m.u8(e + ent::STATE) != 5 {
        return true;
    }
    let part = m.u64(e + ent::PART);
    part != 0 && m.u8(part + 0x40) & 8 != 0
}

/// The entry of the walk for the list record at `record`.
pub fn entry<M: Memory, T: Title>(m: &M, title: &T, world: &World, s: u64, record: u64) -> Arm {
    entry_held(m, title, world, s, record, &mut Held::default())
}

/// What the look read of a record's entity that something other than the walk
/// changes while it runs, and that the title reads at the record's own turn:
/// the commit holds the look to them there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Held {
    /// The look got as far as reading them (the entity is of the frame).
    pub read: bool,
    /// The entity's handle (0: none, nothing asked) and the title's
    /// answer for it.
    pub handle: u32,
    pub answer: u32,
    /// Bit 40h of the entity's byte 129h.
    pub bit_40: u8,
    /// The look was made where a question of the title's could not be
    /// answered (`title::unanswered`'s bits): it is void, and the
    /// commit looks at the record itself at its turn.
    pub late: u8,
}

/// Whether the look of `e` reads through the entity's model: the tests
/// of [`entry_held`] before its first such read (the entity is of the
/// frame and in the scene, and is of no kind handed over whole before
/// the model is looked at). For the lines asked ahead.
#[inline(always)]
pub fn reads_model<M: Memory>(m: &M, frame: u32, e: u64) -> bool {
    if m.u32(e + ent::FRAME) != frame || m.u32(e + ent::SLOT) == u32::MAX {
        return false;
    }
    let kind = m.u8(e + ent::KIND);
    if kind <= 0x10 && FLAGGED_KINDS >> kind & 1 != 0 && m.u8(e + ent::FLAGS_B16) & 8 == 0 {
        return false;
    }
    !matches!(kind, 0 | 1 | 8 | 0x15 | 0x19)
}

/// The same, and what the commit holds the look to.
pub fn entry_held<M: Memory, T: Title>(
    m: &M,
    title: &T,
    world: &World,
    s: u64,
    record: u64,
    held: &mut Held,
) -> Arm {
    let frame = world.frame;
    let e = m.u64(record + rec::ENTITY);
    if m.u32(e + ent::FRAME) != frame || m.u32(e + ent::SLOT) == u32::MAX {
        return Arm::NotInScene;
    }
    let kind = m.u8(e + ent::KIND);
    if kind <= 0x10 && FLAGGED_KINDS >> kind & 1 != 0 && m.u8(e + ent::FLAGS_B16) & 8 == 0 {
        return Arm::NotInScene;
    }
    let strands = kind == 6 || kind == 0x1B;
    let kind9 = kind == 9;
    let kind1 = kind == 1;
    let handle = m.u32(e + ent::HANDLE);
    let handle_flag = if handle != 0 {
        title.handle_flag(handle)
    } else {
        0
    };
    let flags_12a = m.u8(e + ent::FLAGS_12A);
    let word = m.u64(record + rec::FLAGS);
    let always = if word & 0x4007 == 0x4000 {
        true
    } else {
        flags_12a & 0x80 != 0 || (word & 0x10_0000_0000_0000 != 0 && handle_flag as u8 != 0)
    };
    let high_125 = m.u8(e + ent::FLAGS_125) >> 7 != 0;
    let v56c = {
        let a = m.f32(s + 0x414);
        a * a
    };
    let flags_129 = m.u8(e + ent::FLAGS_129);
    *held = Held {
        read: true,
        handle,
        answer: handle_flag,
        bit_40: flags_129 & 0x40,
        late: 0,
    };
    let built = is_built(kind);
    let radius = m.f32(e + ent::RADIUS);
    let centre = title.centre(e);
    let d = v4::sub(world.camera, centre);
    let d = v4::blend(v4::mul(d, d), [0.0; 4], 8);
    let distance2 = v4::hadd(v4::hadd(d))[0];

    let mut asked = if built && parts_flag(m, e) {
        0
    } else {
        (word >> 3 & 7) as u32
    };
    if kind == 0x10 || (asked == 0 && kind1) {
        asked = u32::from(m.u8(e + ent::LEVEL));
    }

    let given = |arm| {
        Arm::Given(Given {
            arm,
            record,
            asked,
            flags: word,
            entity: e,
            cell: u32::MAX,
            radius: 0,
            a6: 0,
            a7: 0,
            high_125,
        })
    };
    if kind == 0x15 || kind == 0 {
        return given(Unported::Kind0Or21);
    }
    let composite = kind1
        && (asked < 3 || word & 0x80_0000_0000_0000 != 0 || m.u8(e + ent::FLAGS_B18) & 2 != 0);
    if composite {
        return given(Unported::Composite);
    }
    if kind == 0x19 {
        return given(Unported::Kind25);
    }
    if kind == 8 {
        return given(Unported::Kind8);
    }
    if !kind1
        && simple_model(
            m,
            title,
            world,
            s,
            e,
            record,
            kind,
            handle_flag,
            flags_12a,
            always,
            radius,
            distance2,
        )
    {
        // The level, as the general arm takes it; kind 10h is handed over at any
        // level.
        let model = m.u64(e + ent::MODEL);
        let mut level = asked;
        if level == 7 {
            level = title.level_for(m.u32(s + 0xF0), model + 0x20);
            if level == u32::MAX {
                return Arm::Nothing;
            }
        }
        if kind != 0x10 && (level > 3 || m.u64(model + 0x50 + u64::from(level) * 8) == 0) {
            return Arm::Nothing;
        }
        return Arm::Given(Given {
            arm: Unported::SimpleModel,
            record,
            asked: level,
            flags: word,
            entity: e,
            cell: u32::MAX,
            radius: radius.to_bits(),
            a6: handle_flag as u8,
            a7: flags_12a >> 4 & 1,
            high_125,
        });
    }
    if kind == 2 {
        return given(Unported::Kind2);
    }
    if kind == 0x17 {
        return given(Unported::Kind23);
    }
    if kind == 0x10 {
        return Arm::Nothing;
    }
    let model = m.u64(e + ent::MODEL);
    let wanted = if kind1 && asked == 3 { 0 } else { asked };
    let level = if wanted == 7 {
        let l = title.level_for(m.u32(s + 0xF0), model + 0x20);
        if l == u32::MAX {
            return Arm::Nothing;
        }
        l
    } else if wanted > 3 {
        return Arm::Nothing;
    } else {
        wanted
    };
    if m.u64(model + 0x50 + 8 * u64::from(level)) == 0 {
        return Arm::Nothing;
    }
    Arm::General(Entry {
        entity: e,
        record,
        kind,
        strands,
        kind9,
        kind1,
        handle_flag,
        always,
        high_125,
        flags_12a,
        flags_129,
        built,
        radius,
        distance2,
        v56c,
        asked,
        level,
        model,
        v528: m.u64(model + 0x10),
    })
}

/// Whether the entity takes the simple-model arm.
#[allow(clippy::too_many_arguments)]
fn simple_model<M: Memory, T: Title>(
    m: &M,
    title: &T,
    world: &World,
    s: u64,
    e: u64,
    record: u64,
    kind: u8,
    handle_flag: u32,
    flags_12a: u8,
    always: bool,
    radius: f32,
    distance2: f32,
) -> bool {
    let parts = m.u64(m.u64(e + ent::MODEL) + 0x50);
    if parts == 0 {
        return false;
    }
    let first = m.u64(m.u64(parts));
    if first == 0 || m.u8(first + 0x31) & 1 == 0 {
        return false;
    }
    if flags_12a & 0x40 != 0 && m.u8(s + 0x410) != 0 {
        return false;
    }
    let shape = title.shape(e);
    if shape == 0 || m.u64(shape) == 0 || m.u32(shape + 8) == 0 || m.u32(shape + 0xC) == u32::MAX {
        return false;
    }
    if handle_flag as u8 | (flags_12a & 0x10) == 0 && m.u8(shape + 0x25) == 1 {
        let exempt = world.switches[0] != 0
            && world.switches[1] == 1
            && m.u32(e + ent::OWNER) != 0
            && m.u8(record + 0xA) & 1 == 0;
        if !exempt && m.u8(shape + 0x24) != 1 {
            return false;
        }
    }
    if m.u8(e + ent::FLAGS_125) & 0x80 != 0 && !is_built(kind) {
        return false;
    }
    if m.u8(s + 0x313) != 1 {
        return false;
    }
    if always {
        return true;
    }
    let reach = radius + m.f32(s + 0x318);
    // `ucomiss` then "not below": true only for ordered, greater or equal.
    reach * reach >= distance2
}

#[cfg(test)]
#[path = "tests/entry.rs"]
pub(crate) mod tests;
