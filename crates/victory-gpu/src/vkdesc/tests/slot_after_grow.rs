//! WP-M17 (vk-lead's change 3): `repoint` covers a slot that was filled
//! *before* a grow. A class B texture is made with only its tail mapped; a
//! sampled view is written into a heap slot; the title maps the finer levels
//! and the step grows the texture; then the slot must hold the descriptor of
//! the new image (and not the old one's), and the reverse map must name the new
//! image.
//!
//! Written for the card, NOT RUN yet (it was held by main's rung 1 jobs). It
//! runs in the vk child like the other `gpu_vk_` tests of this module
//! (`in_vk`). It compares the slot's 16 stored bytes
//! (`Heap::slot_bytes`) with the descriptor of the view over each image rather
//! than sampling through a compute dispatch: victory-vk's heap-read program
//! (`desc/test_shaders.rs`) is private to that crate and not reachable from
//! here. A texel read through the slot would additionally prove the driver
//! resolves the descriptor, which the bytes cannot; that needs the program
//! (or another one) exposed to victory-gpu's tests.

use std::collections::{BTreeMap, BTreeSet};
use std::ptr::NonNull;
use std::sync::Mutex;
use std::time::Duration;

use super::*;
use crate::vk_tex::StepBudget;
use victory_mem::engine::PageBytes;
use victory_mem::{ArenaId, Class, Home, Kind, PAGE, PhysPage, SectionId};

/// Every page of the title's pool reads zeros (the first registration in the
/// process wins).
struct ZeroPages(Mutex<BTreeMap<PhysPage, Box<[u8]>>>);

impl PageBytes for ZeroPages {
    fn with(&self, pages: &[PhysPage], f: &mut dyn FnMut(&[Option<NonNull<u8>>])) {
        let mut m = self.0.lock().unwrap();
        let ptrs: Vec<Option<NonNull<u8>>> = pages
            .iter()
            .map(|p| {
                let b = m
                    .entry(*p)
                    .or_insert_with(|| vec![0u8; PAGE as usize].into_boxed_slice());
                NonNull::new(b.as_mut_ptr())
            })
            .collect();
        f(&ptrs);
    }
}

/// The 64 KiB pages (virtual addresses) of level `l`, all layers.
fn level_pages(src: &tex::Source, mips: u32, l: u32) -> BTreeSet<u64> {
    let mut out = BTreeSet::new();
    for (i, &(off, len)) in src.subresources.iter().enumerate() {
        if i as u32 % mips == l && len > 0 {
            let (lo, hi) = (src.address + off, src.address + off + len);
            out.extend((lo / PAGE..hi.div_ceil(PAGE)).map(|p| p * PAGE));
        }
    }
    out
}

/// The title maps every page of level `l` and its hook tells the engine.
fn map_level(b: &Backend, src: &tex::Source, mips: u32, l: u32) {
    let pages = level_pages(src, mips, l);
    for &va in &pages {
        b.engine.map(
            va,
            PhysPage {
                section: SectionId(0x5eed),
                page: (va / PAGE) as u32,
            },
        );
    }
    if let (Some(&lo), Some(&hi)) = (pages.first(), pages.last()) {
        b.engine.presence_changed(Range::new(lo, hi + PAGE - lo));
    }
}

#[test]
fn gpu_vk_a_slot_written_before_a_grow_names_the_new_image_after_it() {
    // Its own child (the parent's `in_vk` child names only the tests directly
    // in `vkdesc::tests`).
    if crate::backend::selected() != crate::backend::Backend::Vk {
        crate::test_child::run_self_in_child(
            &[("VICTORY_BACKEND", "vk"), ("VICTORY_VK_VVL", "1")],
            "the backend is chosen once per process",
        );
        return;
    }
    let b = backend();
    crate::vk_tex::register();
    let t = crate::vk_tex::global();
    t.set_presence(true);
    let base = 0x10_0000_0000u64 + 77 * (64 << 20);
    b.engine
        .set_page_bytes(Box::new(ZeroPages(Mutex::new(BTreeMap::new()))));
    let _ = b.engine.edit_ranges(|r| {
        r.insert(
            Range::new(base, 64 << 20),
            Home {
                class: Class::Section,
                kind: Kind::CardOnly,
                arena: ArenaId(0x5eed),
                offset: 0,
            },
        )
    });
    // 1024x1024 R32_UINT (a uint view: its format class is what a uint
    // sampling program reads), four levels of 64, 16, 4 and 1 pages.
    let d = victory_decode::texture::Desc {
        dimension: 3,
        alignment: 0,
        width: 1024,
        height: 1024,
        depth_or_array_size: 1,
        mip_levels: 4,
        format: 42,
        sample_count: 1,
        layout: 0,
        flags: 0,
    };
    let (td, _) = crate::vk_tex::texture_desc(&d, base).expect("a desc");
    let src = td.source.clone().expect("a class B source");
    // The title has only the tail mapped when the texture is made.
    map_level(b, &src, 4, 3);
    map_level(b, &src, 4, 2);
    let key = TexKey::Resource(0xfeed_0001);
    let vt = t.get_or_create(key, &d, base).expect("create");
    assert!(vt.first_level() >= 1, "made at the tail, not whole");
    flush_prelude(b);

    // The slot is filled now, as the title's descriptor write does.
    const SLOT: u32 = 900;
    let words = srv_look(42, 4, 0x1688, [0, ALL, 0, 0, 0, 0]);
    let view = View::Shader(0x1234, Some(words));
    let before = vt.texture();
    let mut old = None;
    let filled = {
        let mut rev = rev();
        let f = fill(b, SLOT, &view, false, Some(vt.as_ref()), &mut old);
        rev.set(
            SLOT,
            Named {
                key,
                view: view.clone(),
                unordered: false,
                texture_id: vt.id(),
                image: match f {
                    Fill::Image(i) => Some(i),
                    _ => None,
                },
            },
        );
        f
    };
    assert!(matches!(filled, Fill::Image(i) if i == before.image));
    // The descriptor a view over `img` is, as `fill` makes it.
    let descriptor = |img: &crate::vk_tex::TexImage| -> [u8; 16] {
        let looked = look(Some(&words), false, &img.desc)
            .and_then(|l| resident(l, img.first_level))
            .expect("the view of this image");
        let (_, bytes) = b
            .views
            .get(&b.dev, &looked.view_desc(img.image), 0)
            .expect("a view");
        let mut out = [0u8; 16];
        out[..bytes.as_slice().len()].copy_from_slice(bytes.as_slice());
        out
    };
    let old_bytes = descriptor(&before);
    assert_eq!(b.heap.slot_bytes(SLOT), Some(old_bytes));

    // The title streams in the finer levels; the step grows the texture.
    map_level(b, &src, 4, 1);
    map_level(b, &src, 4, 0);
    let h = b.submit.handle();
    let budget = StepBudget {
        max_items: 100,
        max_time: Duration::from_secs(60),
        max_grow_bytes: u64::MAX,
    };
    for _ in 0..50 {
        t.residency_step(budget);
        if t.pending_swaps() == 0 && t.presence_waiting().0 == 0 {
            break;
        }
        // The copy item is submitted: wait for everything so far.
        assert!(h.wait_epoch(h.submitted(), 10_000_000_000).unwrap());
    }
    assert_eq!(vt.first_level(), 0, "grown to every level");
    let after = vt.texture();
    assert_ne!(after.image, before.image, "a new image");

    // The slot filled before the grow now holds the new image's descriptor.
    let new_bytes = descriptor(&after);
    assert_ne!(new_bytes, old_bytes, "another image, another view");
    assert_eq!(
        b.heap.slot_bytes(SLOT),
        Some(new_bytes),
        "repoint rewrote the slot"
    );
    {
        let rev = rev();
        let n = &rev.by_slot[&SLOT];
        assert_eq!((n.image, n.texture_id), (Some(after.image), vt.id()));
        assert_eq!(rev.slots_of(&key), vec![SLOT]);
    }

    // The release nulls the slot (the retire does it) and the key goes.
    let _ = b.heap.write_null(SLOT, NullKind::SampledImage);
    drop(before);
    drop(after);
    drop(vt);
    assert!(t.release(&key, || {}, || forget_key(key), || {}));
    vvl_clean();
}
