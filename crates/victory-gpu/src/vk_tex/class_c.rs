//! T3.2: the class C texture refresh, the glue side
//! (`vk/STRUCTURAL-REWRITES-PLAN-2026-12-08.md` §6.2,
//! `vk/mem-M20c-class-c-design.md` §4b).
//!
//! A texture whose source is class C (a BAR arena placed at the title's
//! address, `SourceClass::ClassC`) cannot be guarded: `VirtualProtect` is
//! refused on the BAR mapping, and a CPU read of it runs at 3-11 MB/s, so
//! hashing it on the CPU is no answer either. With
//! `VICTORY_VK_CLASS_C_TEX=copy` (default off):
//!
//! - [`guard`] turns the engine's refresh on (cap
//!   `VICTORY_VK_CLASS_C_TEX_MB`, default 64, a submission) before it asks for
//!   the guard, so the engine registers the texture where it refuses the
//!   guard (`Engine::guard_texture_source`);
//! - every submission whose lists name a registered texture marks the named
//!   part dirty (`engine/gpu_read.rs`, a fair rotation under the cap), and
//!   the release hook uploads it as any dirty texture;
//! - the upload reads the arena on the card: a GPU-detiled subresource's
//!   detile reads the BAR arena's device address (`victory_vk::vram::
//!   bar_home_address`, registered by `vk_arenas`), and a CPU-detiled one
//!   reads only its own bytes (`victory_vk::tex`'s class C branch).
//!
//! Counted on the `vk card memory by allocator` line as `class_c_tex=`.

use victory_mem::{Engine, Range, TextureId};
use victory_vk::tex;

/// The source's title ranges (empty subresources skipped).
pub(crate) fn ranges(source: &tex::Source) -> Vec<Range> {
    source
        .subresources
        .iter()
        .filter(|&&(_, len)| len > 0)
        .map(|&(offset, len)| Range::new(source.address + offset, len))
        .collect()
}

/// The refresh's cap a submission: 0 (off) unless `copy`.
pub(crate) fn cap(copy: bool, cap_bytes: u64) -> u64 {
    if copy { cap_bytes.max(1) } else { 0 }
}

/// `vk_tex`'s `guard_source`: arms the refresh when it is on, then asks the
/// engine for the texture's guard (class B), or its registration for the
/// refresh (class C).
pub(crate) fn guard(engine: &Engine, id: TextureId, source: &tex::Source) -> bool {
    let copy = victory_vk::vram::class_c_tex_copy();
    guard_with(
        engine,
        cap(
            copy,
            if copy {
                victory_vk::vram::class_c_tex_cap()
            } else {
                0
            },
        ),
        id,
        source,
    )
}

fn guard_with(engine: &Engine, cap: u64, id: TextureId, source: &tex::Source) -> bool {
    if cap != 0 {
        // One atomic store: the first texture may be guarded before the
        // first release sets it.
        engine.set_class_c_refresh(cap);
    }
    engine.guard_texture_source(id, &ranges(source))
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_mem::{ArenaId, Class, Home, Kind};

    fn source(address: u64, subs: &[(u64, u64)]) -> tex::Source {
        tex::Source {
            address,
            tiling: 0,
            subresources: subs.to_vec(),
            source_bda: None,
        }
    }

    #[test]
    fn class_c_ranges_skip_empty_subresources() {
        let s = source(0x1000, &[(0, 0x100), (0x100, 0), (0x200, 0x40)]);
        assert_eq!(
            ranges(&s),
            vec![Range::new(0x1000, 0x100), Range::new(0x1200, 0x40)]
        );
    }

    #[test]
    fn class_c_cap_is_zero_unless_copy() {
        assert_eq!(cap(false, 64 << 20), 0);
        assert_eq!(cap(true, 64 << 20), 64 << 20);
        assert_eq!(cap(true, 0), 1, "copy with a zero cap is still on");
    }

    /// The whole path without a card: a class C texture is registered at its
    /// guard, marked when a submission names it, and not before the refresh
    /// is on.
    #[test]
    fn class_c_texture_is_refreshed_when_named() {
        let e = Engine::new(Range::new(0, 1 << 37));
        let c = 0x2_0000_0000u64;
        e.edit_ranges(|t| {
            t.insert(
                Range::new(c, 0x40_0000),
                Home {
                    class: Class::CardArena,
                    kind: Kind::CardMapped,
                    arena: ArenaId(3),
                    offset: 0,
                },
            )
            .unwrap();
        });
        let s = source(c + 0x10000, &[(0, 0x4000), (0x4000, 0x1000)]);
        // Off: refused, not registered.
        assert!(!guard_with(&e, 0, TextureId(1), &s));
        assert_eq!(e.class_c_counters().registered, 0);
        // On.
        assert!(!guard_with(&e, 64 << 20, TextureId(1), &s));
        let k = e.class_c_counters();
        assert_eq!(k.registered, 1);
        let plan = e.begin_submission(1, &[Range::new(c + 0x14000, 0x100)]);
        assert_eq!(
            plan.dirty_textures,
            vec![(TextureId(1), Range::new(c + 0x14000, 0x100))]
        );
        assert!(e.class_c_counters().marks >= 1);
    }
}
