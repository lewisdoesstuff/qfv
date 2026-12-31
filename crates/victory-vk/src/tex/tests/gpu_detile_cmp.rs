//! `VICTORY_VK_CLASS_B_GPU_DETILE`'s card tests: class B uploads detiled on
//! the card (`tex::gpu_detile`) land in the image byte for byte as the CPU's
//! `Layout::detile` lays the same title bytes out, across the seg1 video
//! planes' shapes (R8 1920x1088 and 960x544 in 64 KiB blocks), odd sizes,
//! BCn, RGBA8 and 8- and 16-byte elements, mips (tails included) and array
//! layers; and the fused hash skips through the raw pieces as it does through
//! the scratch.
//!
//! A child of `tex::tests` (its rig, readback and class B helpers).

use super::*;

/// Random-looking bytes (xorshift), never all zero.
pub(super) fn noise(seed: u64, n: usize) -> Vec<u8> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 24) as u8
        })
        .collect()
}

/// A 2D texture of format `dxgi` whose title bytes (the whole layout,
/// padding too) are noise, as a class B source at `va` over section pages
/// from 0. Subresource `i` is `layer * mips + mip`, owning its mip's bytes
/// up to the next larger offset (the tail mips the tail block).
pub(super) struct Case {
    pub(super) layout: formats::Layout,
    pub(super) desc: TextureDesc,
    pub(super) tiled: Vec<u8>,
}

pub(super) fn case(
    rig: &Rig,
    sw: formats::Swizzle,
    (width, height, mips, layers): (u32, u32, u32, u32),
    dxgi: u32,
    seed: u64,
) -> Case {
    let f = formats::format(dxgi).unwrap();
    let layout = formats::Layout::new(&formats::Desc {
        dimension: formats::Dimension::Tex2d,
        width,
        height,
        depth: layers,
        mips,
        element_bytes: f.bytes,
        block: f.block,
        samples: 1,
        swizzle: sw,
    })
    .unwrap();
    assert!(layout.addressable());
    let pages = layout.size.div_ceil(PAGE) as u32;
    assert!(pages <= PAGES, "{pages} pages");
    let tiled = noise(seed, layout.size as usize);
    let va = POOL + 0x10_0000;
    rig.fake.write(0, &tiled);
    map_pages(rig, va, 0, pages);
    let mut subs = Vec::new();
    for layer in 0..layers {
        for mip in 0..mips {
            let m = &layout.mips[mip as usize];
            let next = layout
                .mips
                .iter()
                .map(|o| o.offset)
                .filter(|&o| o > m.offset)
                .min()
                .unwrap_or(layout.slice_size);
            subs.push((
                u64::from(layer) * layout.slice_size + m.offset,
                next - m.offset,
            ));
        }
    }
    let desc = TextureDesc {
        dxgi,
        image_type: vk::ImageType::TYPE_2D,
        extent: vk::Extent3D {
            width,
            height,
            depth: 1,
        },
        mips,
        layers,
        samples: vk::SampleCountFlags::TYPE_1,
        usage: all_uses(),
        source: Some(Source {
            address: va,
            tiling: sw.0,
            subresources: subs,
            source_bda: None,
        }),
    };
    Case {
        layout,
        desc,
        tiled,
    }
}

/// Every subresource of `t` read back as tight linear rows.
pub(super) fn read_linear(rig: &Rig, dev: &Device, t: &Texture, n: u32) -> Vec<Vec<u8>> {
    let mut rec = rig.recorder(dev);
    let backs: Vec<Readback> = (0..n)
        .map(|i| record_readback(&mut rec, &rig.ring, t, i).unwrap())
        .collect();
    let recorded = rec.finish().unwrap();
    let tickets = rig.run(dev, recorded);
    rig.release(&tickets);
    let epoch = e(rig.epoch.get());
    let out = backs
        .iter()
        // SAFETY: a down piece of `len` mapped bytes the card wrote, its
        // submission waited for (`Rig::run`) and made visible to the host.
        .map(|b| {
            unsafe { std::slice::from_raw_parts(b.staged.ptr, b.staged.len as usize) }.to_vec()
        })
        .collect();
    for b in backs {
        abandon_readback(&rig.ring, b, epoch);
    }
    rig.ring.recycle(epoch);
    out
}

/// The CPU's detile of every subresource of `c` from `tiled` (tight rows).
pub(super) fn cpu_linear(c: &Case, tiled: &[u8]) -> Vec<Vec<u8>> {
    let l = &c.layout;
    let mut out = Vec::new();
    for layer in 0..c.desc.layers {
        for mip in 0..c.desc.mips {
            let m = l.mips[mip as usize];
            let row = (m.width * l.desc.element_bytes) as usize;
            let mut v = vec![0u8; row * m.height as usize];
            l.detile(tiled, mip, layer, &mut v, row, row * m.height as usize)
                .unwrap();
            out.push(v);
        }
    }
    out
}

/// The image's subresources equal the CPU's detile, byte for byte.
pub(super) fn same(what: &str, got: &[Vec<u8>], want: &[Vec<u8>]) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.len() >= w.len(),
            "{what} sub {i}: {} < {}",
            g.len(),
            w.len()
        );
        let diff = g[..w.len()].iter().zip(w).position(|(a, b)| a != b);
        assert_eq!(diff, None, "{what} sub {i}: first differing byte");
    }
}

#[test]
fn vk_gpu_class_b_gpu_detile_matches_the_cpu_detile_byte_for_byte() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    if !(gpu_detile_ready(&dev.device) && class_b_gpu_detile_on()) {
        eprintln!("SKIPPED: VICTORY_VK_CLASS_B_GPU_DETILE=0 or no pipeline");
        return;
    }
    use formats::Swizzle as S;
    // (swizzle, (w, h, mips, layers), dxgi, detiled on the card at all).
    // LINEAR ones are staged raw instead (no dispatch; checked below).
    let cases = [
        // LINEAR planes (the video decoder's likely layout), padded pitches
        // (odd widths), mips and layers, a block format.
        (S::LINEAR, (1920, 1088, 1, 1), 61, false),
        (S::LINEAR, (960, 544, 1, 1), 61, false),
        (S::LINEAR, (333, 77, 3, 2), 61, false),
        (S::LINEAR, (300, 200, 4, 1), 28, false),
        (S::LINEAR, (256, 128, 2, 1), 71, false),
        // The seg1 video planes (R8_UNORM = 61).
        (S::SW_64KB_S, (1920, 1088, 1, 1), 61, true),
        (S::SW_64KB_D, (1920, 1088, 1, 1), 61, true),
        (S::SW_64KB_S, (960, 544, 1, 1), 61, true),
        (S::SW_64KB_D, (960, 544, 1, 1), 61, true),
        (S::SW_4KB_S, (960, 544, 1, 1), 61, true),
        // Odd sizes: rows not a multiple of 4 bytes stay on the CPU (every
        // mip of the first); the second's mip 0 goes to the card, its small
        // mips and the tail stay on the CPU.
        (S::SW_64KB_S, (333, 77, 4, 1), 61, false),
        (S::SW_64KB_S, (332, 1001, 6, 1), 61, true),
        (S::SW_4KB_D, (130, 3, 1, 1), 61, false),
        // RGBA8 (28) with mips and layers, BC1 (71), BC7 (98), RGBA16F (10),
        // RGBA32F (2).
        (S::SW_64KB_D, (500, 300, 4, 2), 28, true),
        (S::SW_64KB_S, (1024, 1024, 3, 1), 71, true),
        (S::SW_4KB_D, (512, 512, 2, 1), 98, true),
        (S::SW_256B_S, (256, 200, 2, 1), 10, true),
        (S::SW_64KB_D, (128, 100, 3, 2), 2, true),
    ];
    for (i, (sw, dims, dxgi, on_card)) in cases.into_iter().enumerate() {
        let rig = Rig::new(dev, &format!("gpudet{i}"), 32 << 20, 4);
        let c = case(&rig, sw, dims, dxgi, 0x9E37_79B9 + i as u64);
        let what = format!("{dims:?} f{dxgi} sw{}", sw.0);
        let n = c.desc.source.as_ref().unwrap().subresources.len() as u32;
        let all: Vec<u32> = (0..n).collect();
        let t = rig.create(dev, 1, &c.desc);
        rig.flush_prelude(dev);
        let want = cpu_linear(&c, &c.tiled);

        // On the card: as the CPU lays it out.
        let (subs0, _) = gpu_detile_counts();
        let raw0 = CARD_WAYS[1].load(Ordering::Relaxed);
        let p = rig.upload_planned_gpu(dev, &t, &all, None, true);
        assert!(p.up.not_done.is_empty(), "{what}: {:?}", p.up.not_done);
        rig.release(&p.tickets);
        let (subs1, _) = gpu_detile_counts();
        assert_eq!(
            subs1 > subs0,
            on_card,
            "{what}: on the card ({subs0} -> {subs1})"
        );
        // LINEAR: every subresource staged raw (the copy applies the pitch).
        if sw == S::LINEAR {
            let raw = CARD_WAYS[1].load(Ordering::Relaxed) - raw0;
            assert_eq!(raw, u64::from(n), "{what}: staged raw");
        }
        same(
            &format!("{what} card"),
            &read_linear(&rig, dev, &t, n),
            &want,
        );

        // The CPU path over new bytes, then the card's again: each upload
        // replaces the whole image with what the CPU's detile says.
        let fresh = noise(0x51ED_0000 + i as u64, c.layout.size as usize);
        rig.fake.write(0, &fresh);
        let p = rig.upload_planned_gpu(dev, &t, &all, None, false);
        assert!(p.up.not_done.is_empty(), "{what}");
        rig.release(&p.tickets);
        let want2 = cpu_linear(&c, &fresh);
        same(
            &format!("{what} cpu"),
            &read_linear(&rig, dev, &t, n),
            &want2,
        );
        rig.fake.write(0, &c.tiled);
        let p = rig.upload_planned_gpu(dev, &t, &all, None, true);
        rig.release(&p.tickets);
        same(
            &format!("{what} card again"),
            &read_linear(&rig, dev, &t, n),
            &want,
        );
        rig.end(dev, vec![t]);
    }
    k.vvl_check().unwrap();
}

#[test]
fn vk_gpu_class_b_gpu_detile_fused_hash_skips_through_the_raw_pieces() {
    // `Fused`: a class B job the card detiles is hashed by its copy into the
    // raw piece. Unchanged: skipped after the copy, both its pieces given
    // back (no ticket). One subresource changed: only it is staged, on the
    // card, and the image reads back as the new bytes.
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    if !(gpu_detile_ready(&dev.device) && class_b_gpu_detile_on()) {
        eprintln!("SKIPPED: VICTORY_VK_CLASS_B_GPU_DETILE=0 or no pipeline");
        return;
    }
    let rig = Rig::new(dev, "gpudet-fused", 32 << 20, 4);
    let c = case(
        &rig,
        formats::Swizzle::SW_64KB_D,
        (960, 544, 3, 2),
        61,
        0xF00D,
    );
    let n = c.desc.source.as_ref().unwrap().subresources.len() as u32;
    let all: Vec<u32> = (0..n).collect();
    let t = rig.create(dev, 1, &c.desc);
    rig.flush_prelude(dev);
    let plan = |prev: &'static [(u32, u64)], mode| HashPlan {
        prev,
        mode,
        stripes: false,
        keep: false,
        narrow: &[],
        prev_stripes: &[],
    };
    let first = rig.upload_planned_gpu(dev, &t, &all, Some(plan(&[], HashMode::CopyOnly)), true);
    assert!(first.up.not_done.is_empty());
    rig.release(&first.tickets);
    let hashes: &'static [(u32, u64)] = first.fresh.clone().leak();
    assert!(
        hashes.len() >= 2,
        "the card jobs were hashed by their copy: {hashes:?}"
    );
    same(
        "first",
        &read_linear(&rig, dev, &t, n),
        &cpu_linear(&c, &c.tiled),
    );

    let again = rig.upload_planned_gpu(dev, &t, &all, Some(plan(hashes, HashMode::Fused)), true);
    let mut hashed: Vec<u32> = hashes.iter().map(|h| h.0).collect();
    hashed.sort_unstable();
    let mut skipped = again.skipped.clone();
    skipped.sort_unstable();
    assert_eq!(skipped, hashed, "unchanged: skipped");
    assert!(again.after_copy as usize >= hashed.len());
    rig.release(&again.tickets);

    // Layer 1, mip 0 changes (its bytes in the noise flipped).
    let src = c.desc.source.as_ref().unwrap();
    let changed = c.desc.mips;
    let (rel, len) = src.subresources[changed as usize];
    let mut now = c.tiled.clone();
    for b in &mut now[rel as usize..(rel + len) as usize] {
        *b ^= 0xA5;
    }
    rig.fake.write(0, &now);
    let (subs0, _) = gpu_detile_counts();
    let p = rig.upload_planned_gpu(dev, &t, &all, Some(plan(hashes, HashMode::Fused)), true);
    assert!(p.up.not_done.is_empty());
    assert_eq!(
        p.fresh.iter().map(|h| h.0).collect::<Vec<_>>(),
        vec![changed],
        "only the changed one staged"
    );
    assert!(gpu_detile_counts().0 > subs0, "on the card");
    rig.release(&p.tickets);
    same(
        "changed",
        &read_linear(&rig, dev, &t, n),
        &cpu_linear(&c, &now),
    );
    rig.end(dev, vec![t]);
    k.vvl_check().unwrap();
}
