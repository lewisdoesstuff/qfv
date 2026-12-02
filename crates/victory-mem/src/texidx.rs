//! Textures over title memory, by title virtual range, for invalidation
//! (review A4, L29: 125 of ~1,091 sampled textures change in place).
//! Owner: vk-mem (WP-M1b, Haiku body).
//!
//! **Keyed by virtual range, for every class** (review re-2, C-new-1.1):
//! - class A and C writes are logged by virtual range and looked up here
//!   directly;
//! - class B writes are logged by physical page (momentary views), and the
//!   drain looks them up at every virtual page the physical page shows at
//!   (`PageTable::aliases`): a texture's own range stays mapped while the
//!   texture lives, so its alias is always there;
//! - a texture can be watched before its finer levels are mapped (levels on
//!   demand): the watch is the virtual extent, not the pages.
//!
//! Dirty reports are byte ranges of title memory, not subresource masks:
//! the texture layer maps bytes to subresources with its own layout (no
//! 64-subresource limit, arrays and cubes included).
//!
//! Textures may overlap (aliased placed textures); each is reported.
//! Watch and forget run on texture create and destroy (title threads);
//! lookups run on the submitting thread's drain. Internal lock, `&self`.

use crate::{Range, TextureId};

pub struct TextureIndex {
    // (implementation: WP-M1b: extents by TextureId, plus a bucket index by
    //  2 MiB region → textures over it; behind one Mutex)
}

impl TextureIndex {
    pub fn new() -> TextureIndex {
        todo!("WP-M1b")
    }

    /// Texture `t` lies over title memory `extent` (its whole placed size).
    /// Watching a texture already watched replaces its extent.
    pub fn watch(&self, t: TextureId, extent: Range) {
        todo!("WP-M1b")
    }

    /// Texture `t` is gone. Forgetting one never watched is a no-op.
    pub fn forget(&self, t: TextureId) {
        todo!("WP-M1b")
    }

    /// The textures over `range`, each with the part of `range` inside its
    /// extent, ordered by `TextureId`. Cost: the 2 MiB regions `range`
    /// touches plus the textures over them.
    pub fn over(&self, range: Range) -> Vec<(TextureId, Range)> {
        todo!("WP-M1b")
    }

    /// Textures watched.
    pub fn len(&self) -> usize {
        todo!("WP-M1b")
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for TextureIndex {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "WP-M1b: not built yet"]
    fn over_clips_to_each_texture_and_reports_overlaps() {
        let x = TextureIndex::new();
        x.watch(TextureId(2), Range::new(0x1000, 0x3000));
        x.watch(TextureId(1), Range::new(0x2000, 0x4000)); // aliases t2
        x.watch(TextureId(3), Range::new(0x10_0000, 0x1000));
        assert_eq!(
            x.over(Range::new(0x2800, 0x1000)),
            vec![
                (TextureId(1), Range::new(0x2800, 0x1000)),
                (TextureId(2), Range::new(0x2800, 0x1000)),
            ]
        );
        assert_eq!(
            x.over(Range::new(0x3800, 0x1000)),
            vec![
                (TextureId(1), Range::new(0x3800, 0x1000)),
                (TextureId(2), Range::new(0x3800, 0x800)),
            ]
        );
        assert!(x.over(Range::new(0x8000, 0x1000)).is_empty());
    }

    #[test]
    #[ignore = "WP-M1b: not built yet"]
    fn forget_and_rewatch() {
        let x = TextureIndex::new();
        x.watch(TextureId(1), Range::new(0x1000, 0x1000));
        x.watch(TextureId(1), Range::new(0x40_0000, 0x1000)); // moved
        assert!(x.over(Range::new(0x1000, 0x1000)).is_empty());
        assert_eq!(x.len(), 1);
        x.forget(TextureId(1));
        x.forget(TextureId(9));
        assert!(x.over(Range::new(0x40_0000, 0x1000)).is_empty());
        assert!(x.is_empty());
    }

    #[test]
    #[ignore = "WP-M1b: not built yet"]
    fn a_texture_spanning_many_regions_is_found_from_each() {
        let x = TextureIndex::new();
        let ext = Range::new(0x1F_F000, 0x60_2000); // crosses 4 regions
        x.watch(TextureId(5), ext);
        for at in [0x1F_F000u64, 0x20_0000, 0x50_0000, 0x80_0000] {
            assert_eq!(
                x.over(Range::new(at, 0x100)),
                vec![(TextureId(5), Range::new(at, 0x100))],
                "at {at:#x}"
            );
        }
        assert!(x.over(Range::new(ext.end, 0x100)).is_empty());
    }
}
