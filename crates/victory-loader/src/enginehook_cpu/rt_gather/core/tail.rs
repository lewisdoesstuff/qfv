//! Strands, after a piece's calls: the walk goes over the entity's strands
//! and adds an instance of the piece's geometry for each one that passes.
//! Which strands pass, and with what, does not depend on the piece: the
//! look works the list out once for the entity.
//!
//! Written for the entity whose pieces have geometries of their own. The
//! merged body takes other paths of the same loop, which are not here yet.

use crate::enginehook_cpu::rt_gather::core::entry::Entry;
use crate::enginehook_cpu::rt_gather::core::head::Head;
use crate::enginehook_cpu::rt_gather::core::lanes::{self, Batch, Same};
use crate::enginehook_cpu::rt_gather::core::mem::Memory;
use crate::enginehook_cpu::rt_gather::core::merged::{self, Body};
use crate::enginehook_cpu::rt_gather::core::place::Reach;
use crate::enginehook_cpu::rt_gather::core::sse;
use crate::enginehook_cpu::rt_gather::core::strands::Strands;
use crate::enginehook_cpu::rt_gather::core::title::Title;
use crate::enginehook_cpu::rt_gather::core::vec as x;
use crate::enginehook_cpu::rt_gather::core::world::World;

mod at {
    /// Scene: which instances a merged body's strands get (bit 1: the
    /// body's own, bits 0 and 2: the entity's).
    pub const MERGE: u64 = 0x40A;
    /// Scene: it marks the bodies its strands are seen from.
    pub const MARKS: u64 = 0x409;
    /// Scene: the table of cells (a float and an index each) and its
    /// length; the switch and mask of far strands; the size of a cell; the
    /// size from which a strand is "big"; the limit of a body's reach.
    pub const CELLS: u64 = 0xCC;
    pub const CELL_TABLE: u64 = 0xD0;
    pub const FAR_ON: u64 = 0xEA;
    pub const FAR_MASK: u64 = 0x118;
    pub const CELL: u64 = 0x2FC;
    pub const BIG: u64 = 0x3D4;
    pub const BODY_LIMIT: u64 = 0x404;
    /// Entity: its body record, the count of strands, its width, its own
    /// list, two sets of bits over the strands with their lengths (hidden
    /// ones, ones with a height), flags.
    pub const BODY: u64 = 0x220;
    pub const COUNT: u64 = 0x228;
    pub const WIDTH: u64 = 0x25C;
    pub const OWN_LIST: u64 = 0x298;
    pub const FLAGS_2D0: u64 = 0x2D0;
    pub const HIDDEN: (u64, u64) = (0x2E0, 0x2EC);
    pub const TALL: (u64, u64) = (0x2F0, 0x2FC);
    pub const FLAGS_33C: u64 = 0x33C;
    pub const FLAGS_33D: u64 = 0x33D;
    /// The body record's list; the merged body's reach.
    pub const B_LIST: u64 = 0x90;
    pub const M_REACH: u64 = 0x58;
    /// A strand: three rows whose fourth lanes are its place, two sizes
    /// (as divisors) and a height as a half float.
    pub const STRAND: u64 = 0x40;
    pub const S_SIZES: (u64, u64) = (0x30, 0x38);
    pub const S_HEIGHT: u64 = 0x3C;
    /// The list record: the byte whose bit 1 lets a big strand be marked.
    pub const L_BYTE_F: u64 = 0xF;
}

/// The title's margin on a fade's edges.
pub(crate) const EDGE: f32 = f32::from_bits(0xB3D6_BF95);

/// Which of the walk's calls adds a strand's instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    /// An entity with pieces of its own.
    Own,
    /// A merged body, the strand inside the body's reach: the body's own geometry.
    Within,
    /// A merged body, the strand outside it: the entity's.
    Apart,
    Marked,
}

/// One strand that gets an instance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strand {
    pub site: Site,
    /// Its number, the instance's eighth argument.
    pub index: u32,
    /// Its record in the entity's list.
    pub at: u64,
    /// The instance's mask. Its rows are not here: the commit makes them
    /// of what the record holds at its own moment (`rows_now`,
    /// `place_now`, `body_rows_now`).
    pub mask: u8,
    pub a9: u64,
    pub a11: u8,
    /// Its cell in the scene's table, `u32::MAX` without one, and its
    /// size: the instance's twelfth argument is whether the cell already
    /// holds a size at least as large, which only the commit knows.
    pub cell: u32,
    pub size: f32,
}

/// One strand the walk asks the title's "near" function for, before
/// anything else of it: the function may take the strand, and then no
/// instance follows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ask {
    pub index: u32,
    /// The strand's cell and size, for the call's last argument.
    pub cell: u32,
    pub size: f32,
}

#[inline(always)]
fn bit_in<M: Memory>(m: &M, bits: u64, len: u32, i: u32) -> bool {
    bits != 0 && i < len && m.u32(bits + u64::from(i >> 5) * 4) >> (i & 31) & 1 != 0
}

/// The strand's three rows as its record holds them now. Something other
/// than the walk turns them while it runs, so the commit copies them at
/// its own moment, as the title does.
pub fn rows_now<M: Memory>(m: &M, strand: &Strand) -> [[u8; 16]; 3] {
    [
        m.bytes(strand.at),
        m.bytes(strand.at + 0x10),
        m.bytes(strand.at + 0x20),
    ]
}

/// The strand's place from the camera as its record holds it now: the
/// place is the rows' fourth lanes and moves with them, more rarely.
pub fn place_now<M: Memory>(m: &M, w: &World, strand: &Strand) -> [u8; 16] {
    let (r, c) = (strand.at, w.camera);
    x::X::from([
        m.f32(r + 0x0C) - c[0],
        m.f32(r + 0x1C) - c[1],
        m.f32(r + 0x2C) - c[2],
        m.f32(r + 0x1C) - c[3],
    ])
    .bytes()
}

/// A strand's record, copied whole (it is one line), read as a memory of
/// its own from 0 on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record([u8; at::STRAND as usize]);

impl Record {
    fn of<M: Memory>(m: &M, strand: &Strand) -> Self {
        Self(m.bytes(strand.at))
    }
}

impl Memory for Record {
    #[inline(always)]
    fn bytes<const N: usize>(&self, at: u64) -> [u8; N] {
        let mut out = [0; N];
        out.copy_from_slice(&self.0[at as usize..at as usize + N]);
        out
    }
}

/// The rows of a merged body's strand made ahead of the commit, by who
/// looked at it, and the strand's record they were made of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ready {
    of: Record,
    rows: [[u8; 16]; 4],
}

impl Ready {
    pub fn make<M: Memory, T: Title>(
        m: &M,
        title: &T,
        w: &World,
        body: &Body,
        strand: &Strand,
    ) -> Self {
        let of = Record::of(m, strand);
        Self {
            of,
            rows: body_rows_now(&of, title, w, body, &Strand { at: 0, ..*strand }),
        }
    }
}

/// [`body_rows_now`] with the rows in `ready` when the strand's record
/// still holds every byte they were made of: the rows are a function of
/// those bytes, the walk's own values and the body as looked at.
pub fn body_rows_ready<M: Memory, T: Title>(
    m: &M,
    title: &T,
    w: &World,
    body: &Body,
    strand: &Strand,
    ready: Option<&Ready>,
) -> [[u8; 16]; 4] {
    match ready {
        Some(ready) if ready.of == Record::of(m, strand) => ready.rows,
        _ => body_rows_now(m, title, w, body, strand),
    }
}

/// The two sizes of a strand as its record divides them.
pub(crate) fn sizes<M: Memory>(m: &M, r: u64) -> (f32, f32) {
    (
        1.0 / m.f32(r + at::S_SIZES.0),
        1.0 / m.f32(r + at::S_SIZES.1),
    )
}

/// The rows of a merged body's strand from what its record holds now.
pub fn body_rows_now<M: Memory, T: Title>(
    m: &M,
    title: &T,
    w: &World,
    body: &Body,
    strand: &Strand,
) -> [[u8; 16]; 4] {
    let [r0, r1, r2] = rows_now(m, strand);
    merged::rows(
        title,
        w,
        body,
        [r0, r1, r2, place_now(m, w, strand)],
        sizes(m, strand.at),
        strand.site == Site::Within,
    )
}

/// The twelfth argument of a strand's instance: 0 when it has no cell or
/// is larger than what the cell holds now, else 1.
pub fn cell_taken<M: Memory>(m: &M, s: u64, strand: &Strand) -> u8 {
    cell_holds(m, s, strand.cell, strand.size)
}

/// The same for a cell and a size: the last argument of the "near"
/// function's call for a strand.
pub fn cell_holds<M: Memory>(m: &M, s: u64, cell: u32, size: f32) -> u8 {
    if cell == u32::MAX {
        return 0;
    }
    let held = m.f32(m.u64(s + at::CELL_TABLE) + u64::from(cell) * 8);
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    u8::from(!(size > held))
}

/// The strands of an entity that get an instance after each piece, in
/// order. `near` is the entity's answer to the near test; `body` is the
/// merged body when the entity is taken as one. `asks` gets the strands
/// the "near" function is asked for, whether an instance follows or not.
#[allow(clippy::too_many_arguments)]
pub fn each<M: Memory, T: Title>(
    m: &M,
    title: &T,
    w: &World,
    h: &Head,
    reach: &Reach,
    s: u64,
    e: &Entry,
    st: &Strands,
    near: bool,
    body: Option<&Body>,
    set: Option<&[u32; 8]>,
    out: &mut Vec<Strand>,
    asks: &mut Vec<Ask>,
) {
    let ent = e.entity;
    let count = m.u32(ent + at::COUNT);
    if count == 0 {
        return;
    }
    let list = if m.u8(ent + at::FLAGS_33D) & 0x10 != 0 {
        m.u64(ent + at::OWN_LIST)
    } else {
        m.u64(m.u64(ent + at::BODY) + at::B_LIST)
    };
    let fade = title.fade(ent);
    let fade_near = sse::min(fade[0], fade[1] + EDGE);
    let fade_inverse = 1.0 / (fade[1] - fade_near);
    let (flags_2d0, flags_33c) = (m.u8(ent + at::FLAGS_2D0), m.u8(ent + at::FLAGS_33C));
    let flags = m.u64(e.record + 8);
    let camera = w.camera;
    let far_on = m.u8(s + at::FAR_ON);
    let far_mask = u64::from(m.u8(s + at::FAR_MASK));
    let merge = m.u8(s + at::MERGE);

    // The numbers of the strands' tests are made a batch of strands at a
    // time, before any test of the batch (`lanes`): every strand's, also
    // of those a test below passes over.
    let m_reach = if st.body != 0 {
        m.f32(st.body + at::M_REACH)
    } else {
        0.0
    };
    let reaches = m_reach > 0.0;
    let body_limit = if reaches {
        m.f32(s + at::BODY_LIMIT)
    } else {
        0.0
    };
    let fades = !reaches && flags_33c & 6 != 0;
    let hidden_bits = m.u64(ent + at::HIDDEN.0);
    let hidden_len = if hidden_bits != 0 {
        m.u32(ent + at::HIDDEN.1)
    } else {
        0
    };
    let tall_bits = if fades { m.u64(ent + at::TALL.0) } else { 0 };
    let tall_len = if tall_bits != 0 {
        m.u32(ent + at::TALL.1)
    } else {
        0
    };
    let big = if fades { m.f32(s + at::BIG) } else { 0.0 };
    let can_mark_big = fades && m.u8(e.record + at::L_BYTE_F) & 2 != 0;
    let want_cell = body.is_none() && h.v5a0 as u32 != 0 && e.high_125;
    let (cell_inverse, cell_count) = if want_cell {
        (1.0 / m.f32(s + at::CELL), m.u32(s + at::CELLS))
    } else {
        (0.0, 0)
    };
    let within_limit = sse::max(h.v4f8, if flags & 0x8000 != 0 { h.v580 } else { 0.0 });
    let far = if e.high_125 { h.v4f0 } else { h.x7 };
    let near_bits = flags >> 17 & ((1 << 35) - 1);
    let own_mask = (flags & 0x3FC0 != 0).then_some((flags >> 6) as u8);
    let marks = body.is_some() && m.u8(s + at::MARKS) == 1;
    let same = Same {
        camera: [camera[0], camera[1], camera[2]],
        width: m.f32(ent + at::WIDTH),
        fades,
        v338: h.v338,
        v570: h.v570,
        v4f4: h.v4f4,
        x14: h.x14,
        v574: h.v574,
        near: fade_near,
        inverse: fade_inverse,
        fade2: fade[2],
        fade3: fade[3],
    };
    let form = lanes::form().1;
    let mut batch = Batch::default();

    for index in 0..count {
        let r = list + u64::from(index) * at::STRAND;
        let lane = index as usize % lanes::N;
        if lane == 0 {
            for (k, i) in (index..count.min(index.saturating_add(lanes::N as u32))).enumerate() {
                let r = list + u64::from(i) * at::STRAND;
                // A strand is one line: the next batch's is asked for.
                m.ask(r + lanes::N as u64 * at::STRAND);
                (batch.x[k], batch.y[k], batch.z[k]) =
                    (m.f32(r + 0x0C), m.f32(r + 0x1C), m.f32(r + 0x2C));
                (batch.s0[k], batch.s1[k]) = (m.f32(r + at::S_SIZES.0), m.f32(r + at::S_SIZES.1));
                if same.fades {
                    batch.height[k] = if bit_in(m, tall_bits, tall_len, i) {
                        x::unhalf(m.u16(r + at::S_HEIGHT))
                    } else {
                        0.0
                    };
                }
            }
            form(&same, &mut batch);
        }
        if bit_in(m, hidden_bits, hidden_len, index) {
            continue;
        }
        // Own parts: of the first 256 only the ones the first pass kept.
        if set
            .is_some_and(|set| index < 0x100 && set[(index >> 5) as usize] >> (index & 31) & 1 == 0)
        {
            continue;
        }
        let centre = [batch.x[lane], batch.y[lane], batch.z[lane], batch.y[lane]];
        let (d2, widest, size) = (batch.d2[lane], batch.widest[lane], batch.size[lane]);
        let mut a11 = 0.0 < e.v56c && d2 < e.v56c && e.high_125;

        let mut mask = 0x60u8;
        if reaches {
            let a = m_reach * sse::max(1.0, widest);
            let b = if 0.0 < body_limit && body_limit < a {
                body_limit
            } else {
                a
            };
            let (a2, b2) = (a * a, b * b);
            if flags_2d0 & 8 != 0 && a2 >= d2 {
                if b2 >= d2 {
                    continue;
                }
                mask = 0x20;
            } else if flags_2d0 & 8 == 0 && d2 > b2 {
                if d2 > a2 {
                    continue;
                }
                mask = 0x40;
            }
        } else if flags_33c & 6 != 0 {
            if 1.0 > batch.fade[lane] {
                continue;
            }
            a11 = can_mark_big && size >= big;
        }

        let mut cell = u32::MAX;
        if want_cell {
            let lane = |k: usize| {
                sse::trunc_i32(sse::round_up(
                    ((centre[k] - camera[k]) + h.v378[k]) * cell_inverse,
                ))
                .wrapping_add(h.v348 as i32)
            };
            let i = lane(0).wrapping_mul(h.v5a0 as i32).wrapping_add(lane(1)) as u32;
            if i < cell_count {
                cell = i;
            }
        }

        if near && body.is_none() {
            if within_limit >= d2 {
                if d2 * reach.v5b0 > size * size {
                    continue;
                }
                asks.push(Ask { index, cell, size });
            }
        }

        let bits = if d2 > far {
            if flags_33c & 6 == 0 || far_on != 1 {
                continue;
            }
            far_mask
        } else {
            near_bits
        };
        if st.width > 0.0 {
            let t = widest * st.width;
            if d2 * reach.v5ac > t * t {
                continue;
            }
        }
        let a9 = bits
            | if d2 > h.v4fc && far_on != 0 {
                far_mask
            } else {
                0
            };
        let strand = Strand {
            site: Site::Own,
            index,
            at: r,
            mask,
            a9,
            a11: a11.into(),
            cell,
            size,
        };
        if body.is_none() {
            out.push(Strand {
                mask: own_mask.unwrap_or(mask),
                ..strand
            });
            continue;
        }
        // A merged body's strand gets the body's own geometry when the
        // body's reach takes it (bit 5 of the mask: inside the reach, or
        // between its two edges), and the entity's when it is not wholly
        // inside; each when the scene asks, so one in between gets both.
        if mask & 0x20 != 0 && merge & 2 != 0 {
            out.push(Strand {
                site: Site::Within,
                mask: 0x20,
                ..strand
            });
        }
        if mask != 0x20 && merge & 5 != 0 {
            out.push(Strand {
                site: Site::Apart,
                mask: 0x40,
                ..strand
            });
        }
        let either = (mask & 0x20 != 0 && merge & 2 != 0) || (mask != 0x20 && merge & 5 != 0);
        if !either && marks {
            out.push(Strand {
                site: Site::Marked,
                ..strand
            });
        }
    }
}

#[cfg(test)]
#[path = "tests/tail.rs"]
pub(crate) mod tests;
