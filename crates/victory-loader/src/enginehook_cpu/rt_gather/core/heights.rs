//! The title's table of heights: one entry for each distinct height (in the
//! title's steps) of the entities whose third call carries one. Finding an
//! entry only reads; making one is the commit's.

use crate::enginehook_cpu::rt_gather::core::mem::Memory;
use crate::enginehook_cpu::rt_gather::core::prep::Prep;

/// A group: sixteen tags, then sixteen pairs "key, index".
const GROUP: u64 = 0x90;
/// The table takes no new height once it holds more than this many.
pub const FULL_ABOVE: u16 = 0x1C;

/// The index of the entity's height in the table at `table` (its header:
/// the number of groups, then at 8 the groups).
pub fn find<M: Memory>(m: &M, table: u64, prep: &Prep) -> Option<u32> {
    let groups = m.u32(table);
    if groups == 0 {
        return None;
    }
    let base = m.u64(table + 8);
    let mut at = prep.v518;
    loop {
        at &= groups - 1;
        let group = base + u64::from(at) * GROUP;
        let tags: [u8; 16] = m.bytes(group);
        for k in 0..16u64 {
            if tags[k as usize] == prep.tag && m.i32(group + 0x10 + 8 * k) == prep.v5b4 {
                return Some(m.u32(group + 0x14 + 8 * k));
            }
        }
        // A place never used is the tag 80h exactly: the title's test
        // lets every other tag with bit 7 pass.
        if tags.contains(&0x80) {
            return None;
        }
        at = at.wrapping_add(1);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::enginehook_cpu::rt_gather::core::mem::Sparse;

    pub(crate) const GROUPS: u64 = 0x2000;

    /// Puts `key -> index` in the one-group table at `table`, place `k`.
    pub(crate) fn put(m: &mut Sparse, table: u64, k: u64, key: i32, index: u32) {
        let h = crate::enginehook_cpu::rt_gather::core::prep::mix32(key as u32);
        m.put_u32(table, 1).put_u64(table + 8, GROUPS);
        m.put_u8(GROUPS + k, h as u8 & 0x7F)
            .put_u32(GROUPS + 0x10 + 8 * k, key as u32)
            .put_u32(GROUPS + 0x14 + 8 * k, index);
        m.put_u8(GROUPS + 15, 0x80);
    }

    fn prep_with(v5b4: i32) -> Prep {
        let h = crate::enginehook_cpu::rt_gather::core::prep::mix32(v5b4 as u32);
        Prep {
            near: false,
            attached: 0,
            counted: 0,
            v530: 0,
            v530_asked: false,
            v5a8: 0,
            v67c: 0,
            touch: None,
            tag_row: false,
            tagged: false,
            pieces: 0,
            count: 0,
            second: 0,
            second_count: 0,
            shape: 0,
            v5e4: true,
            v5e0: 0,
            v5b4,
            v518: h >> 7,
            tag: h as u8 & 0x7F,
            half: 0,
        }
    }

    #[test]
    fn a_height_is_found_by_tag_and_key_and_the_search_ends_at_an_empty_place() {
        const T: u64 = 0x1000;
        const G: u64 = 0x3000;
        let p = prep_with(10);
        let mut m = Sparse::default();
        m.put_u32(T, 2).put_u64(T + 8, G);
        let home = u64::from(p.v518 & 1);
        let other = home ^ 1;
        // The home group is full of other heights with the same tag; the
        // next one has empty places.
        for k in 0..16 {
            m.put_u8(G + home * GROUP + k, p.tag)
                .put_u32(G + home * GROUP + 0x10 + 8 * k, 99);
            m.put_u8(G + other * GROUP + k, 0x80);
        }
        assert_eq!(find(&m, T, &p), None);
        m.put_u8(G + other * GROUP + 3, p.tag)
            .put_u32(G + other * GROUP + 0x10 + 24, 10)
            .put_u32(G + other * GROUP + 0x14 + 24, 7);
        assert_eq!(find(&m, T, &p), Some(7));
        m.put_u32(T, 0);
        assert_eq!(find(&m, T, &p), None);
    }
}
