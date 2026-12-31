//! After the loop: the scene's own instance, for the slots of the scene
//! that no instance went into. All of it is state the walk's instances
//! leave behind, so it is the commit's; the check reads it at the title's
//! call.

use crate::enginehook_cpu::rt_gather::core::mem::Memory;

mod at {
    /// Scene: the counts of its two lists, its parent and the parent's
    /// count; the number of slots and the count of instances in each.
    pub const LISTS: [u64; 2] = [0xAC, 0x9C];
    pub const PARENT: u64 = 0xD8;
    pub const P_COUNT: u64 = 0x114;
    pub const SLOTS: u64 = 0x10C;
    pub const SLOT_COUNTS: u64 = 0x38;
    /// Scene: the switch and the size the last function is called for.
    pub const TAIL_ON: u64 = 0x11C;
    pub const TAIL_SIZE: u64 = 0x3C8;
}

/// The third word of the record the title builds for it.
pub const WORD2: u64 = 0xFFFF_FFFF_FF00_0000;
/// The bits of the second word the title sets; the two above are whatever
/// its stack held, and the instance function reads neither.
pub const WORD1: u64 = 0x3FFF_FFFF_FFFF_FFFF;

/// The scene has something listed, or its parent has.
pub fn listed<M: Memory>(m: &M, s: u64) -> bool {
    if at::LISTS.iter().any(|&list| m.u32(s + list) != 0) {
        return true;
    }
    let parent = m.u64(s + at::PARENT);
    parent != 0 && m.u32(parent + at::P_COUNT) != 0
}

/// The slots, of the first 64, that hold no instance yet: one bit each.
pub fn empty_slots<M: Memory>(m: &M, s: u64) -> u64 {
    let counts = m.u64(s + at::SLOT_COUNTS);
    (0..m.u32(s + at::SLOTS).min(64)).fold(0, |bits, i| {
        bits | u64::from(m.u32(counts + u64::from(i) * 4) == 0) << i
    })
}

/// The second word of the record of the scene's own instance as things
/// stand now, `None` when the title adds none: the empty slots as the
/// record's mask (bits 17..51).
pub fn own<M: Memory>(m: &M, s: u64) -> Option<u64> {
    let empty = if listed(m, s) { empty_slots(m, s) } else { 0 };
    (empty != 0).then(|| ((empty << 17) & 0x000F_FFFF_FFFE_0000) + 0x38)
}

/// The walk ends by calling the title's last function for the scene.
pub fn tail_due<M: Memory>(m: &M, s: u64) -> bool {
    listed(m, s) && m.u8(s + at::TAIL_ON) != 0 && m.f32(s + at::TAIL_SIZE) > 0.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enginehook_cpu::rt_gather::core::mem::Sparse;

    const S: u64 = 0x1000;
    const COUNTS: u64 = 0x2000;

    #[test]
    fn the_empty_slots_of_a_scene_with_something_listed_get_the_instance() {
        let mut m = Sparse::default();
        m.put_u32(S + 0x10C, 3)
            .put_u64(S + 0x38, COUNTS)
            .put_u32(COUNTS, 2)
            .put_u32(COUNTS + 8, 1);
        assert_eq!(own(&m, S), None, "nothing listed and no parent");
        m.put_u32(S + 0x9C, 1);
        assert_eq!(own(&m, S), Some((0b010 << 17) + 0x38));
        m.put_u32(COUNTS + 4, 5);
        assert_eq!(own(&m, S), None, "every slot holds something");
        m.put_u32(S + 0x9C, 0)
            .put_u32(COUNTS + 4, 0)
            .put_u64(S + 0xD8, 0x3000);
        assert_eq!(own(&m, S), None, "a parent that lists nothing");
        m.put_u32(0x3000 + 0x114, 1);
        assert_eq!(own(&m, S), Some((0b010 << 17) + 0x38));
    }

    #[test]
    fn the_last_function_wants_something_listed_the_switch_and_a_size() {
        let mut m = Sparse::default();
        m.put_u32(S + 0x9C, 1).put_u8(S + 0x11C, 1);
        assert!(!tail_due(&m, S), "no size");
        m.put_f32(S + 0x3C8, 0.5);
        assert!(tail_due(&m, S));
        m.put_u8(S + 0x11C, 0);
        assert!(!tail_due(&m, S), "switched off");
        m.put_u8(S + 0x11C, 1).put_u32(S + 0x9C, 0);
        assert!(!tail_due(&m, S), "nothing listed");
    }
}
