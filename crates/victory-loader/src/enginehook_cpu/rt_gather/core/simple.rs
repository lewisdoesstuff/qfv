//! The simple models: what the walk works out before it hands a record to
//! the title's simple-model function (title's, called by our commit, not
//! yet written again).

use crate::enginehook_cpu::rt_gather::core::entry::Given;
use crate::enginehook_cpu::rt_gather::core::head::Head;
use crate::enginehook_cpu::rt_gather::core::mem::Memory;
use crate::enginehook_cpu::rt_gather::core::sse;
use crate::enginehook_cpu::rt_gather::core::title::Title;
use crate::enginehook_cpu::rt_gather::core::world::World;

mod at {
    /// Scene: the count of cells of its grid, the table (a size and an
    /// instance for each), the size of a cell.
    pub const CELLS: u64 = 0xCC;
    pub const CELL_TABLE: u64 = 0xD0;
    pub const CELL: u64 = 0x2FC;
}

/// The entity's cell in the scene's grid, `u32::MAX` without a grid, for
/// an entity that takes none, or outside it. Look work.
pub fn cell<M: Memory, T: Title>(m: &M, title: &T, w: &World, h: &Head, s: u64, g: &Given) -> u32 {
    if h.v5a0 as u32 == 0 || !g.high_125 {
        return u32::MAX;
    }
    let place = title.matrix(g.entity)[3];
    let inverse = 1.0 / m.f32(s + at::CELL);
    let lane = |k: usize| {
        sse::trunc_i32(sse::round_up(
            ((place[k] - w.camera[k]) + h.v378[k]) * inverse,
        ))
        .wrapping_add(h.v348 as i32)
    };
    let i = lane(0).wrapping_mul(h.v5a0 as i32).wrapping_add(lane(1)) as u32;
    if i < m.u32(s + at::CELLS) {
        i
    } else {
        u32::MAX
    }
}

/// The size the entity's cell holds now.
fn held<M: Memory>(m: &M, s: u64, g: &Given) -> f32 {
    m.f32(m.u64(s + at::CELL_TABLE) + u64::from(g.cell) * 8)
}

/// The last argument of the call as the grid stands now, `None` when the
/// walk does not call at all: 0 for an entity without a cell or larger
/// than what its cell holds (the title then writes the cell after the
/// call), 1 for a smaller one whose record has bit 15, and no call for a
/// smaller one without. Commit work: the cells are written as the walk
/// goes.
pub fn eighth<M: Memory>(m: &M, s: u64, g: &Given) -> Option<u8> {
    if g.cell == u32::MAX || f32::from_bits(g.radius) > held(m, s, g) {
        Some(0)
    } else if g.flags & 0x8000 != 0 {
        Some(1)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enginehook_cpu::rt_gather::core::entry::Unported;
    use crate::enginehook_cpu::rt_gather::core::entry::tests::{Fake, S};
    use crate::enginehook_cpu::rt_gather::core::mem::Sparse;

    const TABLE: u64 = 0xF_0000;

    fn given(cell: u32, flags: u64) -> Given {
        Given {
            arm: Unported::SimpleModel,
            record: 0,
            asked: 0,
            flags,
            entity: 0x40_0000,
            cell,
            radius: 5.0f32.to_bits(),
            a6: 0,
            a7: 0,
            high_125: true,
        }
    }

    #[test]
    fn the_cell_is_taken_from_the_entitys_place_when_the_scene_has_a_grid() {
        let (mut m, t, w) = (Sparse::default(), Fake::default(), World::test());
        m.put_f32(S + 0x2FC, 4.0).put_u32(S + 0xCC, 1000);
        let mut h = crate::enginehook_cpu::rt_gather::core::head::head(&m, &t, &w, S);
        (h.v5a0, h.v348, h.v378) = (0, 0, [0.0; 4]);
        assert_eq!(cell(&m, &t, &w, &h, S, &given(0, 0)), u32::MAX, "no grid");
        (h.v5a0, h.v348) = (10, 5);
        let place = t.matrix(0x40_0000)[3];
        let lane = |k: usize| ((place[k] - w.camera[k]) / 4.0).ceil() as i32 + 5;
        assert_eq!(
            cell(&m, &t, &w, &h, S, &given(0, 0)),
            (lane(0) * 10 + lane(1)) as u32
        );
        assert_eq!(
            cell(
                &m,
                &t,
                &w,
                &h,
                S,
                &Given {
                    high_125: false,
                    ..given(0, 0)
                }
            ),
            u32::MAX
        );
        m.put_u32(S + 0xCC, 1);
        assert_eq!(
            cell(&m, &t, &w, &h, S, &given(0, 0)),
            u32::MAX,
            "outside the grid"
        );
    }

    #[test]
    fn the_last_argument_follows_what_the_cell_holds_at_the_call() {
        let mut m = Sparse::default();
        m.put_u64(S + 0xD0, TABLE).put_f32(TABLE + 8 * 3, 4.0);
        assert_eq!(eighth(&m, S, &given(u32::MAX, 0)), Some(0));
        assert_eq!(
            eighth(&m, S, &given(3, 0)),
            Some(0),
            "larger than what the cell holds"
        );
        m.put_f32(TABLE + 8 * 3, 5.0);
        assert_eq!(
            eighth(&m, S, &given(3, 0)),
            None,
            "not larger, and the record does not ask: no call"
        );
        assert_eq!(eighth(&m, S, &given(3, 0x8000)), Some(1));
    }
}
