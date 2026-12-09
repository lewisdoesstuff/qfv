//! WP-20b phase 1: the card tests of grow and shrink (`mem/residency.rs`),
//! written before the body. They pin the design note's GPU list
//! (victory-notes/vk/wp20b-design-2026-12-02.md, "Tests"):
//!
//! - grow from tail-only to full: the new image's levels match the title
//!   bytes, and the levels the old image held are *copied* (the title's
//!   bytes of them are poisoned first, so a re-upload would show);
//! - shrink: the remaining levels are intact, and the new image is smaller;
//! - a list in flight that reads the old image across the swap sees the
//!   right bytes, and the old image is destroyed only after `last` (the
//!   validation layer is the judge: run with `VICTORY_VK_VVL=1`).
//!
//! This file is a child of `tex::tests` because it uses that module's rig
//! (`Rig`, `Subject`, the readback helpers) and their private fields. Card
//! tests: run through gpu-test.sh (or t3-gpu-test.sh), with
//! `VICTORY_VK_VVL=1`.
//!
//! **No `Submitter` here:** `OneShot` runs the swap's item as a one-shot
//! command buffer and waits for it, as the rest of this module's tests run
//! their lists. That orders the item before everything recorded after it on
//! the one queue, which is what phase 1 needs the real `run_item` to do for
//! the copy. A test with a real `Submitter` (an item racing a title list on
//! two queues) belongs to the step's integration tests, after the body.

use std::cell::Cell;

use super::*;
use crate::mem::residency::{ItemRunner, Residency, ResidencyCtx};

/// `run_item` as a one-shot command buffer, waited for. `epoch` is the
/// number of items run; `submitted()` is that epoch.
struct OneShot<'a> {
    dev: &'a Device,
    epoch: Cell<u64>,
}

impl<'a> OneShot<'a> {
    fn new(dev: &'a Device) -> OneShot<'a> {
        OneShot {
            dev,
            epoch: Cell::new(0),
        }
    }
}

impl ItemRunner for OneShot<'_> {
    fn submitted(&self) -> GpuEpoch {
        e(self.epoch.get())
    }

    fn run_item(
        &self,
        after: GpuEpoch,
        record: &mut dyn FnMut(&ash::Device, vk::CommandBuffer),
    ) -> Result<GpuEpoch> {
        assert!(
            after.passed(&e(self.epoch.get())),
            "`after` names an epoch that was never handed out: {after:?}"
        );
        self.dev
            .once(|cb| record(&self.dev.device, cb))
            .map_err(Error::Other)?;
        self.epoch.set(self.epoch.get() + 1);
        Ok(e(self.epoch.get()))
    }
}

fn ctx<'a>(rig: &'a Rig, dev: &'a Device, run: &'a OneShot<'a>) -> ResidencyCtx<'a> {
    ResidencyCtx {
        dev,
        arena: &rig.arena,
        views: &rig.views,
        heap: &rig.heap,
        retire: &rig.retired,
        ring: &rig.ring,
        engine: &rig.engine,
        policy: &rig.policy,
        run,
    }
}

/// A texture of every level of `s`, uploaded in full.
fn full_texture(rig: &Rig, dev: &Device, id: u32, s: &Subject) -> Texture {
    let t = rig.create(dev, id, &s.desc);
    rig.flush_prelude(dev);
    let n = s.desc.source.as_ref().unwrap().subresources.len() as u32;
    let all: Vec<u32> = (0..n).collect();
    let (rest, tickets) = rig.upload(dev, &t, &all);
    assert!(rest.is_empty(), "the ring holds it all: {rest:?} came back");
    rig.release(&tickets);
    t
}

/// The subresources of `s` (title numbering) whose level is `from..`.
fn levels_from(s: &Subject, from: u32) -> Vec<u32> {
    let mips = s.desc.mips;
    let n = s.desc.source.as_ref().unwrap().subresources.len() as u32;
    (0..n).filter(|i| i % mips >= from).collect()
}

/// Reads `subs` of `t` back (the readbacks recorded first, then `between`
/// runs, then the list): into a zeroed title buffer laid out as `s`, which
/// is returned. `between` is where a swap happens "while the list is
/// recorded and not yet run".
fn read_back_subs(
    rig: &Rig,
    dev: &Device,
    t: &Texture,
    s: &Subject,
    subs: &[u32],
    between: impl FnOnce(),
) -> TitleMem {
    let copy = TitleMem::new(s.layout.size as usize, s.layout.alignment.max(256) as usize);
    let src = s.desc.source.as_ref().unwrap();
    // A second `Texture` value over the same image whose source is the copy.
    let t2 = Texture {
        id: t.id,
        image: t.image,
        format: t.format,
        place: t.place,
        first_level: t.first_level,
        desc: TextureDesc {
            source: Some(Source {
                address: copy.address(),
                ..src.clone()
            }),
            ..t.desc.clone()
        },
    };
    let mut rec = rig.recorder(dev);
    let backs: Vec<Readback> = subs
        .iter()
        .map(|&i| record_readback(&mut rec, &rig.ring, t, i).unwrap())
        .collect();
    let recorded = rec.finish().unwrap();
    between();
    let tickets = rig.run(dev, recorded);
    rig.release(&tickets);
    let epoch = e(rig.epoch.get());
    for b in backs {
        finish_readback(&rig.engine, &rig.ring, &t2, b, epoch).unwrap();
    }
    rig.ring.recycle(epoch);
    copy
}

/// `copy` holds `orig`'s bytes for every subresource of `subs`.
fn assert_bytes(s: &Subject, orig: &[u8], copy: &TitleMem, subs: &[u32], what: &str) {
    let src = s.desc.source.as_ref().unwrap();
    for &i in subs {
        let (off, len) = src.subresources[i as usize];
        let (off, len) = (off as usize, len as usize);
        let diff = orig[off..off + len]
            .iter()
            .zip(&copy.bytes()[off..off + len])
            .position(|(a, b)| a != b);
        assert_eq!(diff, None, "{what}: subresource {i} differs (first byte)");
    }
}

/// The title's tail block and everything below the tail, as `Subject`s are
/// made: 2 layers of 6 levels, a 64 KiB-tiled RGBA8 texture whose levels
/// from 2 share a tail block.
fn tiled() -> Subject {
    subject(formats::Swizzle::SW_64KB_S, 300, 200, 6, 2)
}

#[test]
fn vk_gpu_residency_grow_from_tail_only_to_full_uploads_the_new_levels_and_copies_the_old() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let rig = Rig::new(dev, "resid-grow", 8 << 20, 2);
    let mut s = tiled();
    let src = s.desc.source.clone().unwrap();
    let orig = s.mem.bytes().to_vec();
    let tail = crate::tex::tail_first(&src.subresources, s.desc.mips);
    assert!(
        tail > 0 && tail < s.desc.mips,
        "the subject has a tail and finer levels: tail from {tail}"
    );
    let run = OneShot::new(dev);
    let res = Residency::new(dev).unwrap();
    let cx = ctx(&rig, dev, &run);

    // A texture that holds only its tail (made by a shrink: its levels are
    // the title's), then the title's tail bytes are poisoned.
    let full = full_texture(&rig, dev, 1, &s);
    let tail_only = res.shrink(&cx, &full, tail).unwrap();
    assert_eq!(tail_only.new.first_level, tail);
    res.retire_replaced(&cx, full, e(1_000));
    for i in levels_from(&s, tail) {
        let (off, len) = src.subresources[i as usize];
        s.mem.bytes_mut()[off as usize..(off + len) as usize].fill(0xEE);
    }

    // Grow it to every level: the finer levels come from the title, the
    // tail from the image that holds it.
    let grown = res.grow(&cx, &tail_only.new, 0).unwrap();
    assert_eq!(grown.new.first_level, 0);
    assert_ne!(grown.new.image, tail_only.new.image, "a new image");
    let mut up = grown.uploaded.clone();
    up.sort_unstable();
    let finer: Vec<u32> = (0..src.subresources.len() as u32)
        .filter(|i| i % s.desc.mips < tail)
        .collect();
    assert_eq!(
        up, finer,
        "the levels only the new image holds are uploaded"
    );
    assert!(grown.not_done.is_empty(), "{:?}", grown.not_done);
    assert!(
        grown.e_copy.passed(&run.submitted()),
        "the item signalled E_copy and it has been reached (waited)"
    );
    // The upload's ring tickets were committed at E_copy: recycling it frees
    // the ring.
    rig.ring.recycle(grown.e_copy);
    assert_eq!(rig.ring.counts()[0].0, 0, "the ring is back after E_copy");

    // Every level of the new image is the original: the finer ones from the
    // title, the tail from the old image (the title's bytes are poisoned).
    let all: Vec<u32> = (0..src.subresources.len() as u32).collect();
    let copy = read_back_subs(&rig, dev, &grown.new, &s, &all, || {});
    assert_bytes(&s, &orig, &copy, &all, "grown image");
    assert_eq!(
        copy.bytes(),
        &orig[..],
        "the whole texture, padding included"
    );

    res.retire_replaced(&cx, tail_only.new, e(1_000));
    rig.end(dev, vec![grown.new]);
    k.vvl_check().unwrap();
}

#[test]
fn vk_gpu_residency_shrink_keeps_the_remaining_levels_intact_and_frees_the_rest() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let rig = Rig::new(dev, "resid-shrink", 8 << 20, 2);
    let s = tiled();
    let orig = s.mem.bytes().to_vec();
    let run = OneShot::new(dev);
    let res = Residency::new(dev).unwrap();
    let cx = ctx(&rig, dev, &run);

    let full = full_texture(&rig, dev, 1, &s);
    let full_bytes = rig.in_use();
    let kept = levels_from(&s, 2);
    assert!(!kept.is_empty() && kept.len() < s.desc.mips as usize * 2);

    let smaller = res.shrink(&cx, &full, 2).unwrap();
    assert_eq!(smaller.new.first_level, 2);
    assert!(
        smaller.uploaded.is_empty() && smaller.not_done.is_empty(),
        "a shrink uploads nothing"
    );
    assert!(smaller.new.place.size < full.place.size, "fewer levels");
    // Until `last`, both images exist.
    assert!(rig.in_use() > full_bytes, "old and new are both held");

    // The remaining levels are the original.
    let copy = read_back_subs(&rig, dev, &smaller.new, &s, &kept, || {});
    assert_bytes(&s, &orig, &copy, &kept, "shrunk image");

    res.retire_replaced(&cx, full, e(1_000));
    rig.retired.reached(e(1_000));
    assert!(
        rig.in_use() < full_bytes,
        "after `last` only the smaller image is held: {} of {full_bytes}",
        rig.in_use()
    );
    rig.end(dev, vec![smaller.new]);
    k.vvl_check().unwrap();
}

#[test]
fn vk_gpu_residency_a_list_reading_the_old_image_across_the_swap_sees_correct_bytes() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let rig = Rig::new(dev, "resid-inflight", 8 << 20, 2);
    let s = tiled();
    let src = s.desc.source.clone().unwrap();
    let orig = s.mem.bytes().to_vec();
    let tail = crate::tex::tail_first(&src.subresources, s.desc.mips);
    let run = OneShot::new(dev);
    let res = Residency::new(dev).unwrap();
    let cx = ctx(&rig, dev, &run);

    let full = full_texture(&rig, dev, 1, &s);
    let old = res.shrink(&cx, &full, tail).unwrap().new;
    res.retire_replaced(&cx, full, e(1_000));
    let held = levels_from(&s, tail);

    // The list that reads `old` is recorded, then the swap happens (phase 1
    // and the old image's retirement queued), then the list runs, then the
    // retire closure: the old image must still be alive and unchanged when
    // the list runs, and gone only after `last`.
    let mut grown = None;
    let copy = read_back_subs(&rig, dev, &old, &s, &held, || {
        grown = Some(res.grow(&cx, &old, 0).unwrap());
    });
    assert_bytes(&s, &orig, &copy, &held, "old image read across the swap");
    let grown = grown.unwrap();

    // The re-point is the caller's; `last` is read after it, then:
    let before = rig.in_use();
    res.retire_replaced(&cx, old, e(500));
    assert_eq!(rig.in_use(), before, "queued, not destroyed");
    rig.retired.reached(e(499));
    assert_eq!(rig.in_use(), before, "one epoch short of `last`");
    rig.retired.reached(e(500));
    assert!(rig.in_use() < before, "destroyed once `last` passed");

    // And the new image holds everything.
    let all: Vec<u32> = (0..src.subresources.len() as u32).collect();
    let copy = read_back_subs(&rig, dev, &grown.new, &s, &all, || {});
    assert_bytes(&s, &orig, &copy, &all, "new image");
    rig.end(dev, vec![grown.new]);
    k.vvl_check().unwrap();
}

#[test]
fn vk_gpu_residency_a_partial_image_skips_levels_below_first_level_in_uploads_and_readbacks() {
    // WP-20b: `Texture::first_level` shifts the mip index and a subresource
    // below it is "done" (nothing recorded) for an upload and an error for a
    // readback.
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let rig = Rig::new(dev, "resid-partial", 8 << 20, 2);
    let s = tiled();
    let src = s.desc.source.clone().unwrap();
    let orig = s.mem.bytes().to_vec();
    let tail = crate::tex::tail_first(&src.subresources, s.desc.mips);
    let run = OneShot::new(dev);
    let res = Residency::new(dev).unwrap();
    let cx = ctx(&rig, dev, &run);

    let full = full_texture(&rig, dev, 1, &s);
    let part = res.shrink(&cx, &full, tail).unwrap().new;
    res.retire_replaced(&cx, full, e(1_000));
    assert_eq!(part.first_level, tail);
    let all: Vec<u32> = (0..src.subresources.len() as u32).collect();
    let held = levels_from(&s, tail);
    assert!(part.holds(held[0]) && !part.holds(0));

    // Asking for everything: the levels below `first_level` are done, one
    // staged piece per held subresource, nothing returned.
    let (rest, tickets) = rig.upload(dev, &part, &all);
    assert!(rest.is_empty(), "{rest:?}");
    assert_eq!(tickets.len(), held.len());
    rig.release(&tickets);
    // Only below `first_level`: nothing at all.
    let below: Vec<u32> = all.iter().copied().filter(|i| !part.holds(*i)).collect();
    let (rest, tickets) = rig.upload(dev, &part, &below);
    assert!(rest.is_empty() && tickets.is_empty());

    // The held levels read back as the original (the mip shift is right); a
    // level below is an error, and costs no ring space.
    let copy = read_back_subs(&rig, dev, &part, &s, &held, || {});
    assert_bytes(&s, &orig, &copy, &held, "partial image");
    let mut rec = rig.recorder(dev);
    assert!(record_readback(&mut rec, &rig.ring, &part, 0).is_err());
    rig.arenas.give_back(rec.finish().unwrap().arena);

    rig.end(dev, vec![part]);
    k.vvl_check().unwrap();
}

#[test]
fn vk_gpu_residency_refuses_a_texture_with_a_render_depth_or_storage_usage() {
    // WP-M16: residency only ever touches sampled-only textures (vkdesc does
    // not offset a render-target view on a shrunk image and an unordered view
    // of a dropped level is refused). `tex::create` does not track such a
    // texture; grow and shrink refuse it as well, whatever the caller asked
    // (defence in depth), before an image is made or an item is run.
    use vk::ImageUsageFlags as U;
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let rig = Rig::new(dev, "resid-usage", 8 << 20, 2);
    let run = OneShot::new(dev);
    let res = Residency::new(dev).unwrap();
    let cx = ctx(&rig, dev, &run);

    // A sampled-only texture holding the tail: the grow below is legal.
    let s = tiled();
    let tail = crate::tex::tail_first(&s.desc.source.as_ref().unwrap().subresources, s.desc.mips);
    let sampled = full_texture(&rig, dev, 1, &s);
    let part = res.shrink(&cx, &sampled, tail).unwrap().new;
    res.retire_replaced(&cx, sampled, e(1_000));
    assert_eq!(rig.policy.wanted(part.id), Some(0), "tracked: sampled-only");
    let items = run.submitted();
    let mut kept = vec![part];

    for (n, extra) in [U::STORAGE, U::COLOR_ATTACHMENT].into_iter().enumerate() {
        // Shrink of a full texture made with that usage.
        let mut s = tiled();
        s.desc.usage |= extra;
        let t = full_texture(&rig, dev, 10 + n as u32, &s);
        let r = res.shrink(&cx, &t, tail);
        let err = r
            .err()
            .expect("a shrink of a storage or render texture is refused");
        assert!(err.to_string().contains("usage"), "{err}");
        assert_eq!(rig.policy.wanted(t.id), None, "{extra:?}: not tracked");

        // And the grow of a partial one: the same image as `part` under a
        // description with that usage.
        let held = Texture {
            id: kept[0].id,
            image: kept[0].image,
            format: kept[0].format,
            place: kept[0].place,
            first_level: kept[0].first_level,
            desc: TextureDesc {
                usage: kept[0].desc.usage | extra,
                ..kept[0].desc.clone()
            },
        };
        let err = res
            .grow(&cx, &held, 0)
            .err()
            .expect("a grow is refused too");
        assert!(err.to_string().contains("usage"), "{err}");
        kept.push(t);
    }
    assert_eq!(run.submitted(), items, "no item was run for a refused swap");
    rig.end(dev, kept);
    k.vvl_check().unwrap();
}

// ---- vk-residency-batch: several swaps on one item ----

/// Every subresource of `s` (title numbering).
fn all_subs(s: &Subject) -> Vec<u32> {
    (0..s.desc.source.as_ref().unwrap().subresources.len() as u32).collect()
}

#[test]
fn vk_gpu_residency_a_batch_is_one_item_and_its_images_match_single_swaps() {
    // The same three swaps (a grow from the tail, a shrink, a move) run once
    // each on their own item and once together on one item: one
    // `run_item`, one epoch for all, and every image of the batch reads back
    // byte for byte as its single-swap twin (and as the title's original).
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let rig = Rig::new(dev, "resid-batch", 8 << 20, 2);
    let mut s = tiled();
    let src = s.desc.source.clone().unwrap();
    let orig = s.mem.bytes().to_vec();
    let tail = crate::tex::tail_first(&src.subresources, s.desc.mips);
    let run = OneShot::new(dev);
    let res = Residency::new(dev).unwrap();
    let cx = ctx(&rig, dev, &run);

    // Twins: (a, b) hold the tail only, (c, d) and (e, f) every level.
    let mut replaced = Vec::new();
    let mut tail_only = |id: u32| {
        let full = full_texture(&rig, dev, id, &s);
        let part = res.shrink(&cx, &full, tail).unwrap().new;
        replaced.push(full);
        part
    };
    let part_a = tail_only(1);
    let part_b = tail_only(2);
    let full_c = full_texture(&rig, dev, 3, &s);
    let full_d = full_texture(&rig, dev, 4, &s);
    let full_e = full_texture(&rig, dev, 5, &s);
    let full_f = full_texture(&rig, dev, 6, &s);
    // The title's tail bytes are poisoned: a grow must copy the tail.
    for i in levels_from(&s, tail) {
        let (off, len) = src.subresources[i as usize];
        s.mem.bytes_mut()[off as usize..(off + len) as usize].fill(0xEE);
    }

    // One item each.
    let items0 = run.epoch.get();
    let single = [
        res.grow(&cx, &part_a, 0).unwrap(),
        res.shrink(&cx, &full_c, 2).unwrap(),
        res.relocate(&cx, &full_e).unwrap(),
    ];
    assert_eq!(run.epoch.get(), items0 + 3);
    // One item for the three.
    let jobs = vec![
        (&part_b, res.prepare_grow(&cx, &part_b, 0).unwrap()),
        (&full_d, res.prepare_shrink(&cx, &full_d, 2).unwrap()),
        (&full_f, res.prepare_relocate(&cx, &full_f).unwrap()),
    ];
    assert_eq!(run.epoch.get(), items0 + 3, "preparing runs no item");
    let batch: Vec<_> = res
        .begin(&cx, jobs)
        .into_iter()
        .map(|r| r.unwrap())
        .collect();
    assert_eq!(run.epoch.get(), items0 + 4, "one item for the batch");
    let e_batch = e(items0 + 4);
    assert!(batch.iter().all(|w| w.e_copy == e_batch));
    for w in single.iter().chain(&batch) {
        rig.ring.recycle(w.e_copy);
    }
    assert_eq!(rig.ring.counts()[0].0, 0, "the ring is back after E_copy");

    // The same shapes, uploads and outstanding sets as the singles.
    let firsts = |v: &[crate::mem::residency::Swap]| {
        v.iter()
            .map(|w| (w.new.first_level, w.uploaded.clone(), w.not_done.clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(firsts(&single), firsts(&batch));
    assert_eq!(batch[0].new.first_level, 0);
    assert_eq!(batch[1].new.first_level, 2);
    assert_eq!(batch[2].new.first_level, 0);
    assert_ne!(batch[2].new.image, full_f.image, "moved: a new image");

    // Pixel for pixel: every subresource each new image holds.
    for (n, (one, many)) in single.iter().zip(&batch).enumerate() {
        let held: Vec<u32> = all_subs(&s)
            .into_iter()
            .filter(|&i| many.new.holds(i))
            .collect();
        let a = read_back_subs(&rig, dev, &one.new, &s, &held, || {});
        let b = read_back_subs(&rig, dev, &many.new, &s, &held, || {});
        assert_bytes(&s, &orig, &b, &held, &format!("batched swap {n}"));
        assert_eq!(a.bytes(), b.bytes(), "swap {n}: batched == single");
    }

    for old in [part_a, part_b, full_c, full_d, full_e, full_f]
        .into_iter()
        .chain(replaced)
    {
        res.retire_replaced(&cx, old, e(1_000));
    }
    rig.end(
        dev,
        single.into_iter().chain(batch).map(|w| w.new).collect(),
    );
    k.vvl_check().unwrap();
}

/// An item that runs the recording on the card and then reports it did
/// not go out (as `run_item` failing after its callback).
struct Refusing<'a>(OneShot<'a>);

impl ItemRunner for Refusing<'_> {
    fn submitted(&self) -> GpuEpoch {
        self.0.submitted()
    }

    fn run_item(
        &self,
        after: GpuEpoch,
        record: &mut dyn FnMut(&ash::Device, vk::CommandBuffer),
    ) -> Result<GpuEpoch> {
        self.0.run_item(after, record)?;
        Err(Error::Other("refused".into()))
    }
}

#[test]
fn vk_gpu_residency_a_batch_whose_item_fails_frees_every_image_and_its_ring_tickets() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let rig = Rig::new(dev, "resid-batch-fail", 8 << 20, 2);
    let s = tiled();
    let src = s.desc.source.clone().unwrap();
    let tail = crate::tex::tail_first(&src.subresources, s.desc.mips);
    let run = OneShot::new(dev);
    let res = Residency::new(dev).unwrap();
    let cx = ctx(&rig, dev, &run);
    let full_a = full_texture(&rig, dev, 1, &s);
    let part = res.shrink(&cx, &full_a, tail).unwrap().new;
    res.retire_replaced(&cx, full_a, e(1_000));
    let full_b = full_texture(&rig, dev, 2, &s);
    rig.ring.recycle(e(run.epoch.get()));
    let (bytes0, ring0) = (rig.in_use(), rig.ring.counts()[0].0);
    assert_eq!(ring0, 0);

    let refusing = Refusing(OneShot::new(dev));
    refusing.0.epoch.set(run.epoch.get());
    let cx_refusing = ResidencyCtx {
        run: &refusing,
        ..ctx(&rig, dev, &run)
    };
    let jobs = vec![
        (&part, res.prepare_grow(&cx_refusing, &part, 0).unwrap()),
        (
            &full_b,
            res.prepare_shrink(&cx_refusing, &full_b, 2).unwrap(),
        ),
    ];
    assert!(rig.in_use() > bytes0, "the new images are allocated");
    let out = res.begin(&cx_refusing, jobs);
    assert_eq!(out.len(), 2);
    for r in &out {
        let err = r.as_ref().err().expect("every job fails");
        assert!(err.to_string().contains("refused"), "{err}");
    }
    assert_eq!(rig.in_use(), bytes0, "both new images freed at once");
    assert_eq!(
        rig.ring.counts()[0].0,
        0,
        "the grow's staging was given back (cancelled)"
    );
    rig.end(dev, vec![part, full_b]);
    k.vvl_check().unwrap();
}

#[test]
fn vk_gpu_residency_a_job_whose_recording_fails_leaves_the_rest_of_its_batch() {
    // One grow's upload cannot be staged (its description names a format
    // with no title layout): that job fails and its new image waits for the
    // item; the other grow and a shrink on the same item are whole.
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let rig = Rig::new(dev, "resid-batch-job", 8 << 20, 2);
    let s = tiled();
    let src = s.desc.source.clone().unwrap();
    let orig = s.mem.bytes().to_vec();
    let tail = crate::tex::tail_first(&src.subresources, s.desc.mips);
    let run = OneShot::new(dev);
    let res = Residency::new(dev).unwrap();
    let cx = ctx(&rig, dev, &run);
    let mut replaced = Vec::new();
    let mut tail_only = |id: u32| {
        let full = full_texture(&rig, dev, id, &s);
        let part = res.shrink(&cx, &full, tail).unwrap().new;
        replaced.push(full);
        part
    };
    let part_a = tail_only(1);
    let part_b = tail_only(2);
    let full_c = full_texture(&rig, dev, 3, &s);

    let mut bad = res.prepare_grow(&cx, &part_a, 0).unwrap();
    // D24S8: the title keeps stencil in a plane of its own; no layout.
    bad.new.desc.dxgi = 45;
    let items0 = run.epoch.get();
    let out = res.begin(
        &cx,
        vec![
            (&part_a, bad),
            (&part_b, res.prepare_grow(&cx, &part_b, 0).unwrap()),
            (&full_c, res.prepare_shrink(&cx, &full_c, 2).unwrap()),
        ],
    );
    assert_eq!(run.epoch.get(), items0 + 1, "one item");
    let mut out = out.into_iter();
    assert!(out.next().unwrap().is_err(), "the bad job fails");
    let grown = out.next().unwrap().unwrap();
    let shrunk = out.next().unwrap().unwrap();
    // The failed job's image is queued to retire at E_copy, not freed
    // under the item.
    assert!(rig.retired.pending() > 0);
    let before = rig.in_use();
    rig.retired.reached(grown.e_copy);
    assert!(rig.in_use() < before, "retired once E_copy passed");
    rig.ring.recycle(grown.e_copy);

    let all = all_subs(&s);
    let copy = read_back_subs(&rig, dev, &grown.new, &s, &all, || {});
    assert_bytes(&s, &orig, &copy, &all, "the other grow");
    let kept = levels_from(&s, 2);
    let copy = read_back_subs(&rig, dev, &shrunk.new, &s, &kept, || {});
    assert_bytes(&s, &orig, &copy, &kept, "the shrink");

    for old in [part_a, part_b, full_c].into_iter().chain(replaced) {
        res.retire_replaced(&cx, old, e(1_000));
    }
    rig.end(dev, vec![grown.new, shrunk.new]);
    k.vvl_check().unwrap();
}
