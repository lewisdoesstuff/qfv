//! The commit of a merged body's strands: one round for each piece of
//! the entity.

use super::Hands;
use crate::enginehook_cpu::rt_gather::core::strands::root;
use crate::enginehook_cpu::rt_gather::core::tail::{Site, Strand, body_rows_ready};
use crate::enginehook_cpu::rt_gather::core::title::Title;
use crate::enginehook_cpu::rt_gather::core::walk::{Looks, Seen};
use crate::enginehook_cpu::rt_gather::core::world::World;

mod at {
    /// Scene: which geometries its merged bodies' strands get, and
    /// whether it marks the bodies its strands are seen from.
    pub const MERGE: u64 = 0x40A;
    pub const MARKS: u64 = 0x409;
    /// Entity: the count of its strands and its record's number.
    pub const COUNT: u64 = 0x228;
    pub const RECORD: u64 = 0x12E;
    /// The title's record of an entity: 44h bytes; the word the round
    /// leaves and the dword that says its strands can be marked.
    pub const E_RECORD: u64 = 0x44;
    pub const E_MARKABLE: u64 = 0x3C;
    pub const E_FIRST: u64 = 0x3E;
    /// The body's record: what its mark is made of.
    pub const B_KIND: u64 = 0x24;
    pub const B_SIZE: u64 = 0x50;
}

/// The title takes this many strands in merged bodies in all.
const STRANDS: u32 = 0x8000;
/// What a body's mark carries beside its number.
const MARK: u32 = 0x14;

/// Of a look made on another processor: how many strands ahead the
/// commit asks for a strand's record. One strand's instance takes about as
/// long as a line from that processor.
const AHEAD: usize = 2;

/// The numbers of the scene's own build records (the head's), which the
/// instances of the two sites carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Own {
    pub within: u32,
    pub apart: u32,
}

/// Takes `n` more strands of the title's count; the count before, FFFFh when
/// they do not fit.
fn take<H: Hands>(h: &mut H, w: &World, n: u16) -> u16 {
    let old = h.u16(w.strand_count);
    let sum = u32::from(n) + u32::from(old);
    if sum > STRANDS {
        return 0xFFFF;
    }
    h.write(w.strand_count, &(sum as u16).to_le_bytes());
    old
}

/// The body's mark for a strand seen from `d2` away (the square): the title's
/// curve of the distance, in the image's steps.
fn mark<H: Hands>(h: &mut H, w: &World, body: u64, strand: &Strand) {
    let (r, c) = (strand.at, w.camera);
    let sq = |at: u64, k: usize| {
        let d = c[k] - h.f32(r + at);
        d * d
    };
    let d2 = (sq(0x0C, 0) + sq(0x1C, 1)) + (sq(0x2C, 2) + 0.0);
    let steps = h.curve(h.u8(body + at::B_KIND), h.f32(body + at::B_SIZE), root(d2)) * w.mark_scale;
    h.mark(
        body,
        MARK,
        crate::enginehook_cpu::rt_gather::core::sse::trunc_i64(steps) as u32,
    );
}

/// One round of a merged body: the entity's geometry for strands outside the
/// body, then each strand that passes.
#[allow(clippy::too_many_arguments)]
pub fn round<H: Hands, T: Title>(
    h: &mut H,
    title: &T,
    w: &World,
    s: u64,
    looks: &Looks,
    seen: &Seen,
    own: Own,
) {
    let e = &seen.entry;
    let merge = h.u8(s + at::MERGE);
    // Asked even when the round then does nothing.
    let of = looks.body_of(seen).map_or(0, |body| body.record);
    let geometry = if merge & 0xFD != 0 {
        h.body_geometry(e.entity, of, merge & 4 != 0)
    } else {
        0
    };
    let marked_before = h.u16(w.marked_count);
    // No room for one more build record: no round.
    if h.pool_room().wrapping_sub(1) <= u32::from(h.u16(w.build_word)) {
        return;
    }
    let Some(&body) = looks.body_of(seen) else {
        return;
    };
    let fits =
        u32::from(h.u16(w.strand_count)) + u32::from(h.u32(e.entity + at::COUNT) as u16) <= STRANDS;
    let number = h.u16(e.entity + at::RECORD);
    let record = h.u64(w.entity_records) + u64::from(number) * at::E_RECORD;
    let listed =
        h.u8(w.marked_on) == 1 && number != 0xFFFF && h.u32(record + at::E_MARKABLE) >= 0xFFFF_0000;
    let marks = h.u8(s + at::MARKS) == 1;
    let strands = looks.strands_of(seen);
    let mut ready = looks.ready_from(seen).iter();
    let mut last = 0u32;
    let mut i = 0;
    while i < strands.len() {
        let index = strands[i].index;
        let first = i;
        while i < strands.len() && strands[i].index == index {
            let strand = &strands[i];
            if looks.afar {
                if let Some(next) = strands.get(i + AHEAD) {
                    h.ask(next.at);
                }
            }
            i += 1;
            match strand.site {
                Site::Within => {
                    // Room in the list of marked strands, asked for each.
                    let free = !listed || title.strand_room() > u32::from(h.u16(w.marked_count));
                    let rows = body_rows_ready(h, title, w, &body, strand, ready.next());
                    let a6 = 5 + u8::from(fits && free);
                    let instance = h.instance(
                        s,
                        e.record,
                        w.body_geometry,
                        &rows,
                        own.within,
                        a6,
                        0x20,
                        index,
                        strand.a9,
                        [0, 0, 0, 1],
                    );
                    if instance != u32::MAX && free && listed {
                        let n = h.u16(w.marked_count);
                        h.write(w.marked_count, &n.wrapping_add(1).to_le_bytes());
                        h.write(
                            h.u64(w.marked_list) + u64::from(n) * 2,
                            &(index as u16).to_le_bytes(),
                        );
                        last = index;
                    }
                }
                Site::Apart => {
                    let ready = ready.next();
                    if geometry != 0 {
                        let rows = body_rows_ready(h, title, w, &body, strand, ready);
                        h.instance(
                            s, e.record, geometry, &rows, own.apart, 4, 0x40, index, strand.a9,
                            [0; 4],
                        );
                    }
                }
                Site::Own | Site::Marked => {}
            }
        }
        if marks {
            mark(h, w, body.record, &strands[first]);
        }
    }
    // The entity's strands that were marked in this round, as one row.
    let marked = h.u16(w.marked_count);
    if !listed || marked <= marked_before || number == 0xFFFF {
        return;
    }
    let (capacity, mut count) = (h.u32(w.marked_rows), h.u32(w.marked_rows + 4));
    if count == capacity {
        h.grow_marked_rows(capacity + (capacity / 2).max(1));
        count = h.u32(w.marked_rows + 4);
    }
    h.write(w.marked_rows + 4, &count.wrapping_add(1).to_le_bytes());
    let row = h.u64(w.marked_rows + 8) + u64::from(count) * 0x10;
    h.write(row, &e.entity.to_le_bytes());
    let span = u32::from(marked.wrapping_sub(marked_before)) << 16 | u32::from(marked_before);
    h.write(row + 8, &span.to_le_bytes());
    let first = take(h, w, last.wrapping_add(1) as u16);
    h.write(record + at::E_FIRST, &first.to_le_bytes());
}
