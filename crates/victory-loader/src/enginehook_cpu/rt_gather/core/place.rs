//! The second stretch of the general arm: the thresholds that hold for this
//! entity, its frame and place relative to the camera's cell, and whether
//! it is near.

use crate::enginehook_cpu::rt_gather::core::entry::Entry;
use crate::enginehook_cpu::rt_gather::core::head::{Head, RADIANS};
use crate::enginehook_cpu::rt_gather::core::mem::Memory;
use crate::enginehook_cpu::rt_gather::core::sse;
use crate::enginehook_cpu::rt_gather::core::title::Title;
use crate::enginehook_cpu::rt_gather::core::vec::{self as x, X};
use crate::enginehook_cpu::rt_gather::core::world::World;

/// Offsets used here.
mod at {
    /// Scene: its child scene, and the pair "near allowed, near margin".
    pub const CHILD: u64 = 0xE0;
    pub const NEAR_ON: u64 = 0x2F4;
    pub const NEAR_MARGIN: u64 = 0x2F8;
    /// The render-side copy inside a scene, and the same three in it.
    pub const COPY: u64 = 0x2B0;
    pub const COPY_ANGLE: u64 = 0x24;
    pub const COPY_NEAR_ON: u64 = 0x44;
    pub const COPY_NEAR_MARGIN: u64 = 0x48;
    /// Entity: the word whose sign says "has parts of its own" and the
    /// byte that confirms it; the frame kept by the built kinds, the second
    /// one and the bit that selects it.
    pub const PARTS_WORD: u64 = 0x14;
    pub const PARTS_BYTE: u64 = 0x33D;
    pub const FRAME: u64 = 0x40;
    pub const FRAME_2: u64 = 0x150;
    pub const FRAME_2_ON: u64 = 0x1A0;
    pub const KIND: u64 = 0x138;
    pub const FLAGS_125: u64 = 0x125;
    pub const NEAR_BYTE: u64 = 0x12C;
}

/// Kinds, counted from 2, that are never near (2, 12, 14, 26).
const NEVER_NEAR: u32 = 0x100_1401;

/// The thresholds of one entity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reach {
    pub v5c0: f32,
    pub v660: f32,
    pub v5ac: f32,
    pub v5b0: f32,
}

pub fn reach<M: Memory, T: Title>(m: &M, title: &T, head: &Head, s: u64, e: &Entry) -> Reach {
    let (mut t, mut v660, mut v5c0) = (head.v500, head.v238, head.v578);
    if !e.high_125 {
        (t, v660, v5c0) = (head.x12, head.x10, head.x8);
    }
    if e.flags_129 & 0x40 != 0 {
        (t, v660, v5c0) = (head.v57c, head.x6, head.x9);
    }
    let mut v5b0 = t;
    let child = m.u64(s + at::CHILD);
    if m.u8(e.record + 9) & 0x80 != 0 && child != 0 && e.high_125 {
        let a = title.tan(RADIANS * m.f32(child + at::COPY + at::COPY_ANGLE));
        v5b0 = sse::min(t, a * a);
    }
    Reach {
        v5c0,
        v660,
        v5ac: t,
        v5b0,
    }
}

/// The entity has parts that each get an instance.
pub fn own_parts<M: Memory>(m: &M, entity: u64) -> bool {
    m.u16(entity + at::PARTS_WORD) & 0x8000 != 0 && m.u8(entity + at::PARTS_BYTE) & 4 != 0
}

/// The frame and place of one entity as the walk leaves them on its stack.
/// Rows are kept as bytes: one lane of `v198` holds cell numbers, not a
/// float.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    /// The entity's own four rows (v478, v468, v458, v448).
    pub matrix: [[u8; 16]; 4],
    /// The bounds' rows as the getter gave them (v1C8, v1B8, v1A8).
    pub bounds: [[u8; 16]; 3],
    /// The bounds' place, brought to the camera's cell and packed again.
    pub v198: [u8; 16],
    pub v5d8: [u8; 16],
    pub v678: [u8; 16],
    pub v258: [u8; 16],
    pub v248: [u8; 16],
}

/// `1 / cell` as the walk makes it: the processor's estimate and one step
/// of refinement.
#[inline]
fn inverse(cell: X, one: X) -> X {
    let r = x::rcp(cell);
    let e = x::fnmadd(cell, r, one);
    x::fmadd(e, r, r)
}

/// A packed place minus the camera's: floats where they are floats, words
/// where they are cell numbers, the numbers then weighted in.
#[inline]
pub(crate) fn from_camera(p: X, camera: X, weights: X) -> X {
    let d = x::blend::<8>(x::sub(p, camera), x::sub_words(p, camera));
    x::fmadd(x::upper_words(d), weights, d)
}

/// The scales a frame carries in the fourth lanes of its second and third
/// rows, plus one: row 1's for lanes 0, 1 and 3, row 2's for lane 2.
#[inline]
fn scales(r1: X, r2: X, one: X) -> X {
    let t = x::shuf::<0x33>(r2, r1);
    x::add(x::shuf::<0x8F>(r1, t), one)
}

pub fn place<M: Memory, T: Title>(m: &M, title: &T, w: &World, e: &Entry) -> Place {
    let matrix = title.matrix(e.entity);
    let b = title.bounds(e.entity);
    let camera = X::from_bytes(w.camera_cell);
    let cell = X::splat(w.cell);
    let one = X::splat(w.one);
    let weights = X::from(w.cell_weights);
    let inv = inverse(cell, one);

    let pos = from_camera(X::from(b[3]), camera, weights);
    let q = x::trunc(x::mul(pos, inv));
    let rem = x::fnmadd(cell, q, pos);
    let v198 = x::lane3_from_lane0(x::blend::<3>(pos, rem), x::trunc_words(q));
    let (b1, b2) = (X::from(b[1]), X::from(b[2]));
    let scale = scales(b1, b2, one);

    let (v5d8, v678, v258, v248);
    if e.built {
        let src = e.entity
            + if m.u8(e.entity + at::FRAME_2_ON) & 1 != 0 {
                at::FRAME_2
            } else {
                at::FRAME
            };
        let (r0, r1, r2, p) = (
            X::from(m.v4(src)),
            X::from(m.v4(src + 0x10)),
            X::from(m.v4(src + 0x20)),
            X::from_bytes(m.bytes(src + 0x30)),
        );
        let s4 = scales(r1, r2, one);
        let w2 = X::from([w.cell_weights[0], w.cell_weights[1], 0.0, 0.0]);
        let pos = from_camera(p, camera, w2);
        let q = x::trunc(x::mul(pos, inv));
        let back = x::fmadd(X::splat(w.cell_back), q, pos);
        let packed = x::lane3_from_lane0(x::blend::<3>(pos, back), x::trunc_words(q));
        v5d8 = x::mul(s4, r0);
        v678 = x::mul(s4, r1);
        v258 = x::mul(s4, r2);
        v248 = x::fmadd(x::upper_words(packed), w2, packed);
    } else if e.strands {
        v5d8 = X::from([w.one, 0.0, 0.0, 0.0]);
        v678 = X::from([w.row1[0], w.row1[1], 0.0, 0.0]);
        let mut wide = [0u8; 16];
        wide[..8].copy_from_slice(&i64::from(w.row2[0]).to_le_bytes());
        wide[8..].copy_from_slice(&i64::from(w.row2[1]).to_le_bytes());
        v258 = X::from_bytes(wide);
        v248 = X::zero();
    } else {
        v5d8 = x::mul(scale, X::from(b[0]));
        v678 = x::mul(scale, b1);
        v258 = x::mul(scale, b2);
        v248 = x::fmadd(x::upper_words(v198), weights, v198);
    }
    let raw = |v: crate::enginehook_cpu::rt_gather::core::sse::v4::V4| X::from(v).bytes();
    Place {
        matrix: matrix.map(raw),
        bounds: [raw(b[0]), raw(b[1]), raw(b[2])],
        v198: v198.bytes(),
        v5d8: v5d8.bytes(),
        v678: v678.bytes(),
        v258: v258.bytes(),
        v248: v248.bytes(),
    }
}

/// The title's "near" test, pure reads of the entity.
pub fn near_test<M: Memory>(
    m: &M,
    entity: u64,
    flags: u64,
    radius: f32,
    distance: f32,
    on: u8,
    margin: f32,
) -> bool {
    if on & 1 == 0 {
        return false;
    }
    let kind = m.u8(entity + at::KIND);
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(radius + margin >= distance) && kind != 0x1B && kind != 6 {
        return false;
    }
    if flags & 7 != 0 {
        return false;
    }
    let k = kind.wrapping_sub(2);
    if k < 0x19 && NEVER_NEAR >> k & 1 != 0 {
        return false;
    }
    m.u8(entity + at::FLAGS_125) & 0x80 != 0 && m.u8(entity + at::NEAR_BYTE) & 1 != 0
}

/// Whether the entity is near: the scene's own rule, and the child scene's
/// when the record asks for it. Also the distance itself (v6B0 at that point).
pub fn near<M: Memory>(m: &M, s: u64, e: &Entry) -> (bool, f32) {
    let distance = x::sqrt(e.distance2);
    let flags = m.u64(e.record + 8);
    if near_test(
        m,
        e.entity,
        flags,
        e.radius,
        distance,
        m.u8(s + at::NEAR_ON),
        m.f32(s + at::NEAR_MARGIN),
    ) {
        return (true, distance);
    }
    let child = m.u64(s + at::CHILD);
    if flags & 0x8000 == 0 || child == 0 {
        return (false, distance);
    }
    let c = child + at::COPY;
    (
        near_test(
            m,
            e.entity,
            flags,
            e.radius,
            distance,
            m.u8(c + at::COPY_NEAR_ON),
            m.f32(c + at::COPY_NEAR_MARGIN),
        ),
        distance,
    )
}

#[cfg(test)]
#[path = "tests/place.rs"]
mod tests;
