//! Strands taken as one merged body: the body's record and the rows of a
//! strand's instance, which are the strand's own rows made orthonormal,
//! scaled by the body's sizes and carried to the body's place.

use crate::enginehook_cpu::rt_gather::core::mem::Memory;
use crate::enginehook_cpu::rt_gather::core::sse::{self, v4, v4::V4};
use crate::enginehook_cpu::rt_gather::core::strands::Strands;
use crate::enginehook_cpu::rt_gather::core::title::Title;
use crate::enginehook_cpu::rt_gather::core::vec::{self as x, X};
use crate::enginehook_cpu::rt_gather::core::world::World;

mod at {
    /// The body record: which of its axes is the long one, its number in
    /// the title's table of bodies, its place, its size, the id of its
    /// picture, whether it carries a frame of its own.
    pub const TURN: u64 = 0x25;
    pub const NUMBER: u64 = 0x28;
    pub const PLACE: u64 = 0x40;
    pub const SIZE: u64 = 0x50;
    pub const PICTURE: u64 = 0x8C;
    pub const OWN_FRAME: u64 = 0xD1;
    /// The picture's record: its two sides, 16 bits each.
    pub const P_SIDES: u64 = 0x38;
}

/// What the walk reads of the merged body before the strands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    /// The body's record.
    pub record: u64,
    pub place: V4,
    pub size: f32,
    /// 0, 1 or more: which of the three scales takes the second side.
    pub turn: u8,
    pub own_frame: bool,
    pub number: u16,
    /// The picture's sides over the longer one; 1 and 1 without a picture.
    pub sides: [f32; 2],
}

/// The merged body of a strands entity. `None`: the body has no picture
/// id, and the walk does nothing for the entity's strands.
pub fn body<M: Memory, T: Title>(m: &M, title: &T, st: &Strands) -> Option<Body> {
    let b = st.body;
    let picture = m.u32(b + at::PICTURE);
    if picture == u32::MAX {
        return None;
    }
    let record = title.body_picture(picture);
    let sides = if record == 0 {
        [1.0, 1.0]
    } else {
        let both = m.u32(record + at::P_SIDES);
        let (low, high) = (both as u16, (both >> 16) as u16);
        let inverse = 1.0 / f32::from(if high <= low { low } else { high });
        [f32::from(low) * inverse, f32::from(high) * inverse]
    };
    Some(Body {
        record: b,
        place: m.v4(b + at::PLACE),
        size: m.f32(b + at::SIZE),
        turn: m.u8(b + at::TURN),
        own_frame: m.u8(b + at::OWN_FRAME) != 0,
        number: m.u16(b + at::NUMBER),
        sides,
    })
}

pub fn frame(rows: [V4; 4], v: V4) -> [V4; 4] {
    let t = [v[0], v[1], v[2], 1.0];
    let carried = |j: usize| {
        let p = [
            rows[0][j] * t[0],
            rows[1][j] * t[1],
            rows[2][j] * t[2],
            rows[3][j] * t[3],
        ];
        (p[0] + p[1]) + (p[2] + p[3])
    };
    let unit = |r: V4| {
        let len2 = (r[0] * r[0] + r[1] * r[1]) + (r[2] * r[2] + 0.0);
        let y = x::rsqrt(len2);
        let g = sse::fma(sse::fma(y * y * len2, -0.5, 0.5), y, y);
        [g * r[0], g * r[1], g * r[2], 0.0]
    };
    [
        unit(rows[0]),
        unit(rows[1]),
        unit(rows[2]),
        [carried(0), carried(1), carried(2), 1.0],
    ]
}

/// The three scales of a strand in a body: its two sizes (as the strand's
/// record divides them) times the body's size and the picture's sides,
/// placed by the body's long axis.
fn scales(b: &Body, sizes: (f32, f32)) -> (f32, f32, f32) {
    let first = sizes.0 * (b.size * b.sides[0]);
    let second = sizes.1 * (b.size * b.sides[1]);
    match b.turn {
        0 => (second, first, first),
        1 => (first, second, first),
        _ => (first, first, second),
    }
}

const ZERO: V4 = [0.0; 4];

/// `c0 * a + c1 * b + c2 * c` in the walk's order: a product, then two
/// fused steps.
fn mix(a: V4, b: V4, c: V4, by: [f32; 3]) -> V4 {
    v4::fma(
        c,
        v4::splat(by[2]),
        v4::fma(b, v4::splat(by[1]), v4::mul(v4::splat(by[0]), a)),
    )
}

/// The rows of the instance of a strand that is not inside the body's reach:
/// the strand's unit rows by the three scales, and the body's place carried
/// through the strand's rows.
pub fn rows_apart(b: &Body, plain: [V4; 4], sizes: (f32, f32)) -> [V4; 4] {
    let (sa, sb, sc) = scales(b, sizes);
    let [n0, n1, n2, t] = frame(plain, b.place);
    [
        mix(n0, n1, n2, [sa, 0.0, 0.0]),
        v4::fma(n2, ZERO, v4::fma(n1, v4::splat(sb), v4::mul(ZERO, n0))),
        v4::fma(n2, v4::splat(sc), v4::fma(n1, ZERO, v4::mul(ZERO, n0))),
        v4::fma(ZERO, n2, v4::fma(ZERO, n1, v4::fma(ZERO, n0, t))),
    ]
}

/// The frame a body with a frame of its own gives its scales when its long
/// axis is the second: a quarter turn about the third axis, which the walk
/// works out each time from constants (the two polynomials, the turn as four
/// numbers). The same steps here, so that the bits are the title's.
fn quarter_turn() -> [[f32; 3]; 3] {
    let f = f32::from_bits;
    let r = f(0xB3A2_2169).mul_add(1.0, f(0xBFC9_0FDA).mul_add(1.0, f(0x3F49_0FDB)));
    let z = r * r;
    let sine = f(0xB94C_8C6E)
        .mul_add(z, f(0x3C08_8342))
        .mul_add(z, f(0xBE2A_AAA1))
        .mul_add(z * r, r);
    let cosine = f(0xBAB2_4993)
        .mul_add(z, f(0x3D2A_A036))
        .mul_add(z, f(0xBEFF_FFDF))
        .mul_add(z, 1.0);
    // The turn's third and fourth numbers, and the third doubled.
    let (c, w) = (cosine, -sine);
    let c2 = c + c;
    [
        [(-c2).mul_add(c, 1.0), w * c2, 0.0],
        [(-w).mul_add(c2, 0.0), -c2.mul_add(c, -1.0), 0.0],
        [0.0, 0.0, 1.0],
    ]
}

/// The rows of the instance of a strand inside the body's reach, for a body
/// with a frame of its own: the same through a matrix of the three scales,
/// turned when the long axis is the second.
pub fn rows_within(b: &Body, plain: [V4; 4], sizes: (f32, f32)) -> [V4; 4] {
    let (sa, sb, sc) = scales(b, sizes);
    let [n0, n1, n2, t] = frame(plain, b.place);
    let (xs, ys, zs) = (
        [sa, 0.0, 0.0, 0.0],
        [0.0, sb, 0.0, 0.0],
        [0.0, 0.0, sc, 0.0],
    );
    let scaled = |r: [f32; 3]| mix(xs, ys, zs, r);
    let [r0, r1, r2] = if b.turn == 1 {
        quarter_turn()
    } else {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    };
    let (m0, m1, m2) = (scaled(r0), scaled(r1), scaled(r2));
    let m3 = v4::fma(ZERO, zs, v4::fma(ZERO, ys, v4::mul(xs, ZERO)));
    let through = |k: V4| mix(n0, n1, n2, [k[0], k[1], k[2]]);
    [
        through(m0),
        through(m1),
        through(m2),
        v4::fma(
            n2,
            v4::splat(m3[2]),
            v4::fma(n1, v4::splat(m3[1]), v4::fma(n0, v4::splat(m3[0]), t)),
        ),
    ]
}

/// The rows of a strand's instance in a merged body. `within`: the strand
/// is inside the body's reach (the instance of the body's own geometry),
/// else it gets the instance of the entity's.
pub fn rows<T: Title>(
    title: &T,
    w: &World,
    b: &Body,
    plain: [[u8; 16]; 4],
    sizes: (f32, f32),
    within: bool,
) -> [[u8; 16]; 4] {
    let p = plain.map(|r| X::from_bytes(r).get());
    let out = if !within {
        rows_apart(b, p, sizes)
    } else if b.own_frame {
        rows_within(b, p, sizes)
    } else {
        title.body_frame(
            &p,
            w.body_axis,
            b.place,
            [b.size, b.sides[0], b.sides[1], sizes.0, sizes.1],
            b.turn.into(),
            b.number.into(),
        )
    };
    out.map(|r| X::from(r).bytes())
}

#[cfg(test)]
#[path = "tests/merged.rs"]
mod tests;
