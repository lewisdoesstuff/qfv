//! What the walk works out once per scene before its first entity: the
//! thresholds of distance and angle, the origin of the scene's grid and the
//! shading records the scene itself asks for.
//!
//! Every value is computed with the title's operations in the title's order. The names `vNNN` are the walk's
//! own slots, kept so that the body's rules can name them without a second
//! table; the doc of each says what it is as far as that is known.

use crate::enginehook_cpu::rt_gather::core::mem::Memory;
use crate::enginehook_cpu::rt_gather::core::sse::{self, v4::V4};
use crate::enginehook_cpu::rt_gather::core::world::World;

/// Degrees to radians, the title's constant (bits 3C8EFA35h).
pub const RADIANS: f32 = f32::from_bits(0x3C8E_FA35);
/// The largest angle a threshold may have, in degrees.
const WIDEST: f32 = 8.0;
/// The index that means "no scale" in the table of scales.
const NO_SCALE: i32 = 0x57F;

/// The title's own tangent: the thresholds must have its bits.
pub trait Tangent {
    fn tan(&self, radians: f32) -> f32;
}

/// Offsets inside the scene record (the render-side copy is part of it).
mod scene {
    pub const CHILD: u64 = 0xE0;
    pub const ENTITIES_A: u64 = 0x9C;
    pub const ENTITIES_B: u64 = 0xAC;
    pub const ANGLE_A: u64 = 0x2D4;
    pub const ANGLE_B: u64 = 0x2D8;
    pub const ANGLE_C: u64 = 0x2EC;
    pub const EXTENT: u64 = 0x2F0;
    pub const REACH: u64 = 0x2F8;
    pub const CELL: u64 = 0x2FC;
    pub const NEAR: u64 = 0x394;
    pub const ANGLE_D: u64 = 0x400;
    pub const RECORDS: u64 = 0x40A;
    pub const SCALE_A: u64 = 0x444;
    pub const SCALE_B: u64 = 0x448;
}

/// The scene-wide values of one walk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Head {
    /// Square of the child scene's reach, 0 without a child.
    pub v580: f32,
    /// `[scene+400h]`, an angle in degrees, and its tangent.
    pub v4e8: f32,
    pub v4ec: f32,
    /// First angle after its scale and clamp (degrees), and its tangent.
    pub v238: f32,
    pub v578: f32,
    /// Second angle after its scale and clamp (the walk's xmm10).
    pub x10: f32,
    /// Tangent of the second angle (xmm8) and its square (xmm12).
    pub x8: f32,
    pub x12: f32,
    /// Tangent of the third angle when it is positive, else `x8` (xmm9),
    /// and its square.
    pub x9: f32,
    pub v57c: f32,
    /// The third angle itself, in degrees (the walk's xmm6).
    pub x6: f32,
    /// Half the extent in cells, truncated.
    pub v5a0: i64,
    /// The grid's origin: `[f(c0), f(c1), 0, f(c0)]`.
    pub v378: V4,
    pub v338: f32,
    pub v570: f32,
    pub v574: f32,
    /// `fade[3] - fade[2]` (the walk's xmm14 in the loop).
    pub x14: f32,
    /// `[scene+2F8h]` (xmm11) and its square.
    pub x11: f32,
    pub v4f8: f32,
    /// `max([scene+394h], [scene+2F0h])` (xmm13) and its square.
    pub x13: f32,
    pub v4f0: f32,
    /// `[scene+394h]` squared (xmm7 in the loop), and 0.85 of it.
    pub x7: f32,
    pub v4fc: f32,
    /// `v578` squared.
    pub v500: f32,
    /// `1 / (fade far - fade near)`.
    pub v4f4: f32,
    /// `(v5a0 as u32) >> 1`, the same in four lanes.
    pub v348: u32,
    /// Entities of the second list (walked first) and of both lists.
    pub second: u32,
    pub total: u32,
    /// The shading records the head writes before the first entity.
    pub records: HeadRecords,
}

/// The records the scene asks for itself (commit work, in this order).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeadRecords {
    /// Bit 1 of the scene's byte: one record.
    pub single: bool,
    /// Any other bit: two more records.
    pub pair: bool,
    /// Bit 0, which picks the two variants of the pair.
    pub variant: bool,
}

impl HeadRecords {
    pub fn count(self) -> u16 {
        u16::from(self.single) + 2 * u16::from(self.pair)
    }
    /// The walk's two remembered indices for a record counter that stands at
    /// `counter` on entry: of the single record and of the pair's first.
    pub fn indices(self, counter: u16) -> (Option<u16>, Option<u16>) {
        let single = self.single.then_some(counter);
        let pair = self
            .pair
            .then_some(counter.wrapping_add(u16::from(self.single)));
        (single, pair)
    }
}

/// One clamped angle: `scale * degrees`, 0 when negative, at most 8.
#[allow(clippy::if_same_then_else)]
fn clamped(scale: f32, degrees: f32, scale_first: bool) -> f32 {
    // The two call sites multiply in opposite operand order; the product of
    // two floats does not depend on it, the NaN payload could: kept anyway.
    let t = if scale_first {
        scale * degrees
    } else {
        degrees * scale
    };
    sse::zero_if_less(t, 0.0, sse::min(WIDEST, t))
}

fn scale<M: Memory>(m: &M, world: &World, index: i32) -> f32 {
    if index == NO_SCALE {
        1.0
    } else {
        m.f32(
            world
                .scales
                .wrapping_add((index as i64 as u64).wrapping_mul(4)),
        )
    }
}

/// The head of the walk over `scene`.
pub fn head<M: Memory, T: Tangent>(m: &M, title: &T, world: &World, s: u64) -> Head {
    let x11 = m.f32(s + scene::REACH);
    let child = m.u64(s + scene::CHILD);
    let v580 = if child != 0 {
        let a = m.f32(child + scene::REACH);
        a * a
    } else {
        0.0
    };
    let v4e8 = m.f32(s + scene::ANGLE_D);
    let near = m.f32(s + scene::NEAR);
    let extent = m.f32(s + scene::EXTENT);
    let v4ec = title.tan(v4e8 * RADIANS);

    let v238 = clamped(
        scale(m, world, m.i32(s + scene::SCALE_A)),
        m.f32(s + scene::ANGLE_A),
        false,
    );
    let v578 = title.tan(v238 * RADIANS);
    let x10 = clamped(
        scale(m, world, m.i32(s + scene::SCALE_B)),
        m.f32(s + scene::ANGLE_B),
        true,
    );
    let x8 = title.tan(x10 * RADIANS);
    let x12 = x8 * x8;
    let third = m.f32(s + scene::ANGLE_C);
    let (x9, v57c) = if third > 0.0 {
        let t = title.tan(third * RADIANS);
        (t, t * t)
    } else {
        (x8, x12)
    };

    let cell = m.f32(s + scene::CELL);
    let (v5a0, v378) = if cell > 0.0 {
        let cells = sse::trunc_i64_f64(f64::from(extent) * 0.5 / f64::from(cell));
        let inverse = 1.0 / cell;
        let origin = |c: f32| cell.mul_add(-0.5 - sse::round_toward_zero(c * inverse), c);
        let c0 = origin(world.camera[0]);
        let c1 = origin(world.camera[1]);
        (cells, [c0, c1, 0.0, c0])
    } else {
        (0, [0.0; 4])
    };

    let [v338, v570, v574, from] = world.fade;
    let x14 = from - v574;

    let flags = m.u8(s + scene::RECORDS);
    let records = HeadRecords {
        single: flags & 2 != 0,
        pair: flags & 0xFD != 0,
        variant: flags & 1 != 0,
    };

    let second = m.u32(s + scene::ENTITIES_B);
    let total = m.u32(s + scene::ENTITIES_A).wrapping_add(second);
    let x13 = sse::max(near, extent);
    let x7 = near * near;
    Head {
        v580,
        v4e8,
        v4ec,
        v238,
        v578,
        x10,
        x8,
        x12,
        x9,
        v57c,
        x6: third,
        v5a0,
        v378,
        v338,
        v570,
        v574,
        x14,
        x11,
        v4f8: x11 * x11,
        x13,
        v4f0: x13 * x13,
        x7,
        v4fc: x7 * f32::from_bits(0x3F59_999A),
        v500: v578 * v578,
        v4f4: 1.0 / (v570 - v338),
        v348: (v5a0 as u32) >> 1,
        second,
        total,
        records,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enginehook_cpu::rt_gather::core::mem::Sparse;

    struct Std;
    impl Tangent for Std {
        fn tan(&self, radians: f32) -> f32 {
            radians.tan()
        }
    }

    const S: u64 = 0x1000;
    fn world() -> World {
        World::test()
    }

    fn scene() -> Sparse {
        let mut m = Sparse::default();
        m.put_f32(S + 0x2F8, 3.0)
            .put_f32(S + 0x400, 45.0)
            .put_f32(S + 0x394, 2.0)
            .put_f32(S + 0x2D4, 4.0)
            .put_f32(S + 0x2D8, 20.0)
            .put_f32(S + 0x2F0, 100.0)
            .put_u32(S + 0x444, NO_SCALE as u32)
            .put_u32(S + 0x448, 2)
            .put_f32(world().scales + 8, 0.25)
            .put_u32(S + 0x9C, 5)
            .put_u32(S + 0xAC, 7);
        m
    }

    #[test]
    fn the_angles_are_scaled_clamped_and_turned_into_tangents() {
        let h = head(&scene(), &Std, &world(), S);
        assert_eq!(h.v238, 4.0);
        assert_eq!(h.v578, (4.0 * RADIANS).tan());
        // 20 degrees at a quarter scale: 5.
        assert_eq!(h.x10, 5.0);
        assert_eq!(h.x12, h.x8 * h.x8);
        // No third angle: it follows the second.
        assert_eq!((h.x9, h.v57c), (h.x8, h.x12));
        assert_eq!(h.v4ec, (45.0 * RADIANS).tan());
        assert_eq!(h.v500, h.v578 * h.v578);
    }

    #[test]
    fn an_angle_is_zero_when_negative_and_eight_at_most() {
        let mut m = scene();
        m.put_f32(S + 0x2D4, -1.0)
            .put_f32(S + 0x2D8, 400.0)
            .put_f32(S + 0x2EC, 6.0);
        let h = head(&m, &Std, &world(), S);
        assert_eq!(h.v238, 0.0);
        assert_eq!(h.x10, 8.0);
        assert_eq!(h.x9, (6.0 * RADIANS).tan());
        assert_eq!(h.v57c, h.x9 * h.x9);
        assert_eq!(h.x12, h.x8 * h.x8);
    }

    #[test]
    fn the_distances_and_the_fade_are_the_walks() {
        let h = head(&scene(), &Std, &world(), S);
        assert_eq!((h.x11, h.v4f8), (3.0, 9.0));
        assert_eq!((h.x13, h.v4f0), (100.0, 10000.0));
        assert_eq!(h.x7, 4.0);
        assert_eq!(h.v4fc, 4.0 * f32::from_bits(0x3F59_999A));
        assert_eq!(h.x14, 2.5);
        assert_eq!(h.v4f4, 1.0 / 20.0);
        assert_eq!((h.second, h.total), (7, 12));
        assert_eq!(h.v580, 0.0);
    }

    #[test]
    fn a_child_scene_gives_the_square_of_its_reach() {
        let mut m = scene();
        m.put_u64(S + 0xE0, 0x5000).put_f32(0x5000 + 0x2F8, 6.0);
        assert_eq!(head(&m, &Std, &world(), S).v580, 36.0);
    }

    #[test]
    fn the_grid_origin_snaps_the_centre_to_half_a_cell() {
        let mut m = scene();
        m.put_f32(S + 0x2FC, 8.0);
        let w = World {
            camera: [21.0, -3.0, 0.0, 0.0],
            ..world()
        };
        let h = head(&m, &Std, &w, S);
        // 100 * 0.5 / 8 = 6.25 cells.
        assert_eq!(h.v5a0, 6);
        assert_eq!(h.v348, 3);
        // 21 - 8 * (0.5 + trunc(21 / 8)) = 1, and -3 - 8 * (0.5 + 0) = -7.
        assert_eq!(h.v378, [1.0, -7.0, 0.0, 1.0]);
        // No cell size: no grid.
        let h = head(&scene(), &Std, &world(), S);
        assert_eq!((h.v5a0, h.v378), (0, [0.0; 4]));
    }

    #[test]
    fn the_scenes_own_records_follow_its_byte() {
        let mut m = scene();
        m.put_u8(S + 0x40A, 0b0000_0111);
        let r = head(&m, &Std, &world(), S).records;
        assert_eq!(
            r,
            HeadRecords {
                single: true,
                pair: true,
                variant: true
            }
        );
        assert_eq!(r.count(), 3);
        assert_eq!(r.indices(40), (Some(40), Some(41)));
        m.put_u8(S + 0x40A, 0b0000_0010);
        let r = head(&m, &Std, &world(), S).records;
        assert_eq!((r.count(), r.indices(40)), (1, (Some(40), None)));
        m.put_u8(S + 0x40A, 0);
        assert_eq!(head(&m, &Std, &world(), S).records.count(), 0);
    }
}
