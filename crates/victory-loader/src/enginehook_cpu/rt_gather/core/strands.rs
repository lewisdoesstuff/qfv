//! Kinds 6 and 1Bh, the strands: whether the entity is walked at all, and
//! whether its pieces get geometries of their own or the entity is taken as
//! one merged body.

use crate::enginehook_cpu::rt_gather::core::entry::Entry;
use crate::enginehook_cpu::rt_gather::core::head::Head;
use crate::enginehook_cpu::rt_gather::core::mem::Memory;
use crate::enginehook_cpu::rt_gather::core::place::Reach;
use crate::enginehook_cpu::rt_gather::core::vec::{self as x, X};
use crate::enginehook_cpu::rt_gather::core::world::World;

mod at {
    /// Scene: the byte that allows merged bodies.
    pub const MERGE: u64 = 0x40A;
    /// Entity.
    pub const BODY: u64 = 0x220;
    pub const WIDTH: u64 = 0x25C;
    pub const OWN_LIST: u64 = 0x298;
    pub const LIVE: u64 = 0x2A8;
    pub const FLAGS_2D0: u64 = 0x2D0;
    pub const MERGED: u64 = 0x320;
    pub const SIZE: (u64, u64) = (0x32C, 0x330);
    pub const FLAGS_33C: u64 = 0x33C;
    pub const FLAGS_33D: u64 = 0x33D;
    /// The body record: its list and the list's count, its box.
    pub const B_LIST: u64 = 0x90;
    pub const B_COUNT: u64 = 0x98;
    pub const B_MIN: u64 = 0xA0;
    pub const B_MAX: u64 = 0xB0;
}

/// Above this angle (degrees) the scene never merges by size.
const WIDE: f32 = 30.0;

/// What the walk settles for a strands entity before its pieces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strands {
    /// The entity is taken as one merged body: its pieces get no geometry
    /// of their own (v6B0).
    pub merged: bool,
    /// The record of the merged body, 0 when it is not to be used (v618).
    pub body: u64,
    /// The entity's width, 0 when the threshold angle is not positive
    /// (v63C).
    pub width: f32,
}

/// The distance from the camera to a box: 0 inside, and 0 when its square
/// is below the smallest normal number. The square root is the processor's
/// estimate with one refinement, as the walk makes it.
pub fn box_distance(camera: [f32; 4], min: [f32; 4], max: [f32; 4]) -> f32 {
    let (lo, hi, half) = (X::from(min), X::from(max), X::splat(0.5));
    let from_centre = x::abs(x::fnmadd(x::add(hi, lo), half, X::from(camera)));
    let outside = x::max(X::zero(), x::fmadd(half, x::sub(lo, hi), from_centre));
    let sq = x::mul(outside, outside).get();
    let d2 = (sq[0] + sq[1]) + (sq[2] + 0.0);
    root(d2)
}

/// The square root as the walk makes it: the processor's estimate of the
/// reciprocal root with one refinement, times the number; 0 below the
/// smallest normal number.
pub fn root(d2: f32) -> f32 {
    let y = x::rsqrt(d2);
    let refined = crate::enginehook_cpu::rt_gather::core::sse::fma(
        crate::enginehook_cpu::rt_gather::core::sse::fma(y * y * d2, -0.5, 0.5),
        y,
        y,
    );
    if f32::MIN_POSITIVE <= d2 {
        refined * d2
    } else {
        0.0
    }
}

/// `None`: nothing is done for the entity.
pub fn strands<M: Memory>(
    m: &M,
    w: &World,
    head: &Head,
    reach: &Reach,
    s: u64,
    e: &Entry,
) -> Option<Strands> {
    let ent = e.entity;
    if m.u8(ent + at::LIVE) & 2 == 0 {
        return None;
    }
    let own_list = m.u8(ent + at::FLAGS_33D) & 0x10 != 0;
    let list = if own_list {
        ent + at::OWN_LIST
    } else {
        let body = m.u64(ent + at::BODY);
        if m.u16(body + at::B_COUNT) == 0 {
            return None;
        }
        body + at::B_LIST
    };
    if m.u64(list) == 0 {
        return None;
    }
    let positive = reach.v660 > 0.0;
    let width = if positive {
        m.f32(ent + at::WIDTH)
    } else {
        0.0
    };
    let flags = m.u8(ent + at::FLAGS_2D0);
    let body = if flags & 8 != 0 || e.high_125 {
        m.u64(ent + at::MERGED)
    } else {
        0
    };
    let apart = Strands {
        merged: false,
        body,
        width,
    };
    if !positive || own_list {
        return Some(apart);
    }
    let record = m.u64(ent + at::BODY);
    if record == 0 {
        return Some(apart);
    }
    let distance = box_distance(w.camera, m.v4(record + at::B_MIN), m.v4(record + at::B_MAX));
    if distance > head.x13 {
        return None;
    }
    let size = crate::enginehook_cpu::rt_gather::core::sse::max(
        m.f32(ent + at::SIZE.0),
        m.f32(ent + at::SIZE.1),
    ) * width;
    if distance * reach.v5c0 > size {
        return None;
    }
    if m.u8(s + at::MERGE) == 0 {
        return Some(apart);
    }
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(head.v4e8 >= WIDE) && flags & 8 == 0 && !(distance * head.v4ec > size) {
        return Some(apart);
    }
    Some(Strands {
        merged: body != 0 && m.u8(ent + at::FLAGS_33C) & 0x40 != 0,
        ..apart
    })
}

#[cfg(test)]
#[path = "tests/strands.rs"]
mod tests;
