//! vk-dirty-stripe-upload's card tests: a re-upload whose changed 64 KiB
//! stripes are a few stages only their rectangles (`tex::partial`), and the
//! image reads back exactly as a whole upload of the new bytes would leave
//! it.
//!
//! A child of `tex::tests` (its rig, `Subject`, readback helpers).

use super::*;

/// [`subject`] in any format (`dxgi`): element size and block from
/// `victory-formats`, bytes from the same pattern, tiled by `Layout::tile`.
fn subject_fmt(
    sw: formats::Swizzle,
    width: u32,
    height: u32,
    mips: u32,
    layers: u32,
    dxgi: u32,
) -> Subject {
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
    let mut mem = TitleMem::new(layout.size as usize, layout.alignment.max(PAGE) as usize);
    let mut subs = Vec::new();
    for layer in 0..layers {
        for mip in 0..mips {
            let m = &layout.mips[mip as usize];
            let row = (m.width * f.bytes) as usize;
            let rows = m.height as usize;
            let linear: Vec<u8> = (0..row * rows).map(|i| pattern(layer, mip, i)).collect();
            layout
                .tile(mem.bytes_mut(), mip, layer, &linear, row, row * rows)
                .unwrap();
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
            address: mem.address(),
            tiling: sw.0,
            subresources: subs,
            source_bda: None,
        }),
    };
    Subject { desc, layout, mem }
}

/// For each stripe of subresource `sub` (title range `range`, texture
/// offset `rel`), the texture offsets of the first and last element whose
/// bytes start in it (empty: a stripe of padding only).
fn elements_by_stripe(s: &Subject, sub: u32, range: Range, rel: u64) -> Vec<Vec<u64>> {
    let mips = s.desc.mips;
    let (layer, mip) = (sub / mips, sub % mips);
    let m = s.layout.mips[mip as usize];
    let n = stripe_hash::stripe_count(range);
    let mut first = vec![u64::MAX; n];
    let mut last = vec![0u64; n];
    let page0 = range.start & !(PAGE - 1);
    for y in 0..m.height {
        for x in 0..m.width {
            let o = s.layout.offset(mip, x, y, layer).unwrap();
            let abs = range.start + (o - rel);
            let i = ((abs - page0) / PAGE) as usize;
            first[i] = first[i].min(o);
            last[i] = last[i].max(o);
        }
    }
    (0..n)
        .map(|i| {
            if first[i] == u64::MAX {
                Vec::new()
            } else {
                vec![first[i], last[i]]
            }
        })
        .collect()
}

/// The image's hashes and stripe hashes as `vk_tex` keeps them, after an
/// upload that did `p` (every subresource asked was done).
fn settle(hashes: &mut Vec<(u32, u64)>, stripes: &mut Vec<(u32, Vec<u64>)>, p: &Planned) {
    for &(s, d) in &p.fresh {
        match hashes.iter_mut().find(|h| h.0 == s) {
            Some(h) => h.1 = d,
            None => hashes.push((s, d)),
        }
    }
    for (s, v) in &p.stripes {
        stripes.retain(|(k, _)| k != s);
        stripes.push((*s, v.clone()));
    }
}

/// One texture through every change shape: one stripe, disjoint stripes,
/// the first and last, and most of them (whole). Each round is checked by
/// reading the whole image back.
fn run_changes(rig: &Rig, dev: &Device, id: u32, mut s: Subject, what: &str) -> Texture {
    let t = rig.create(dev, id, &s.desc);
    rig.flush_prelude(dev);
    let all: Vec<u32> = (0..s.desc.source.as_ref().unwrap().subresources.len() as u32).collect();
    let first = rig.upload_planned(
        dev,
        &t,
        &all,
        Some(HashPlan {
            prev: &[],
            mode: HashMode::First,
            stripes: true,
            keep: false,
            narrow: &[],
            prev_stripes: &[],
        }),
    );
    assert!(first.up.not_done.is_empty(), "{what}");
    rig.release(&first.tickets);
    read_back_and_compare(rig, dev, &t, &s);
    let (mut hashes, mut stripes) = (Vec::new(), Vec::new());
    settle(&mut hashes, &mut stripes, &first);

    // The largest subresource changes; the others must be skipped.
    let src = s.desc.source.clone().unwrap();
    let sub = 0u32;
    let (rel, len) = src.subresources[sub as usize];
    assert!(
        len >= partial::MIN_BYTES,
        "{what}: big enough to go in part"
    );
    let range = Range {
        start: src.address + rel,
        end: src.address + rel + len,
    };
    let at = elements_by_stripe(&s, sub, range, rel);
    let n = at.len();
    let with: Vec<usize> = (0..n).filter(|&i| !at[i].is_empty()).collect();
    let pick = |want: &[usize]| -> Vec<usize> {
        let mut v: Vec<usize> = want
            .iter()
            .map(|&w| *with.iter().min_by_key(|&&i| i.abs_diff(w)).unwrap())
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let cases: Vec<(&str, Vec<usize>, bool)> = vec![
        ("one stripe", pick(&[n / 2]), true),
        ("disjoint stripes", pick(&[1, n / 3, 2 * n / 3]), true),
        ("first and last", pick(&[0, n - 1]), true),
        ("most stripes", with[..with.len() * 3 / 4].to_vec(), false),
        ("one stripe again", pick(&[n / 4]), true),
    ];
    let bpe = s.layout.desc.element_bytes as usize;
    for (round, (name, which, part)) in cases.into_iter().enumerate() {
        for &i in &which {
            for &o in &at[i] {
                let b = &mut s.mem.bytes_mut()[o as usize..o as usize + bpe];
                for (k, v) in b.iter_mut().enumerate() {
                    *v ^= 0x5A ^ (round as u8 + k as u8);
                }
            }
        }
        let mode = [HashMode::First, HashMode::Fused, HashMode::CopyOnly][round % 3];
        let p = rig.upload_planned(
            dev,
            &t,
            &all,
            Some(HashPlan {
                prev: &hashes,
                mode,
                stripes: true,
                keep: false,
                narrow: &[],
                prev_stripes: &stripes,
            }),
        );
        let ctx = format!("{what}: {name} ({} stripes of {n}), {mode:?}", which.len());
        assert!(p.up.not_done.is_empty(), "{ctx}: {:?}", p.up.not_done);
        let mut skipped = p.skipped.clone();
        skipped.sort_unstable();
        // `CopyOnly` hashes no CPU detile of class A memory: those stage.
        if mode != HashMode::CopyOnly {
            assert_eq!(skipped, all[1..].to_vec(), "{ctx}: the others skipped");
        }
        assert!(!skipped.contains(&0), "{ctx}");
        if part {
            assert_eq!(p.partial.0, 1, "{ctx}: in part");
            assert!(p.partial.1 > 0, "{ctx}: bytes saved");
            assert_eq!(p.partial.2, 0, "{ctx}");
        } else {
            assert_eq!((p.partial.0, p.partial.2), (0, 1), "{ctx}: whole (dense)");
        }
        rig.release(&p.tickets);
        read_back_and_compare(rig, dev, &t, &s);
        settle(&mut hashes, &mut stripes, &p);
    }
    t
}

#[test]
fn vk_gpu_partial_uploads_read_back_as_whole_uploads_class_a() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let s64 = formats::Swizzle::SW_64KB_S;
    let d64 = formats::Swizzle::SW_64KB_D;
    // (swizzle, width, height, mips, layers, dxgi): R9G9B9E5 (f67) at the
    // run-1765 sizes, BC1 (71) and BC7 (98), RGBA8 in 4 KiB blocks, and a
    // linear R9G9B9E5.
    let cases = [
        (s64, 2048, 456, 1, 1, 67),
        (s64, 2048, 2048, 1, 1, 67),
        (s64, 2560, 1440, 1, 1, 67),
        (d64, 1280, 720, 1, 2, 67),
        (s64, 1024, 1024, 3, 1, 71),
        (s64, 2048, 512, 1, 1, 98),
        (formats::Swizzle::SW_4KB_S, 1000, 600, 2, 2, 28),
        (formats::Swizzle::LINEAR, 2048, 456, 1, 1, 67),
    ];
    for (i, (sw, w, h, mips, layers, dxgi)) in cases.into_iter().enumerate() {
        let rig = Rig::new(dev, &format!("partial-a{i}"), 32 << 20, 4);
        let what = format!("{w}x{h} m{mips} l{layers} f{dxgi} sw{}", sw.0);
        let t = run_changes(
            &rig,
            dev,
            1,
            subject_fmt(sw, w, h, mips, layers, dxgi),
            &what,
        );
        rig.end(dev, vec![t]);
    }
    k.vvl_check().unwrap();
}

#[test]
fn vk_gpu_partial_uploads_read_back_as_whole_uploads_class_b() {
    // Class B: the bytes only through the engine's pages (the rectangles'
    // blocks copied out of them page by page).
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let rig = Rig::new(dev, "partial-b", 16 << 20, 4);
    let mut made = Vec::new();
    for (id, (sw, w, h, dxgi, first, dst_first)) in [
        (formats::Swizzle::LINEAR, 512, 384, 28u32, 0u32, 32u32),
        (formats::Swizzle::SW_4KB_S, 512, 512, 67, 12, 48),
        // A seg1 video plane's shape (R8, 64 KiB blocks): its rectangles
        // on the card (`VICTORY_VK_CLASS_B_GPU_DETILE`).
        (formats::Swizzle::SW_64KB_S, 960, 544, 61, 64, 96),
    ]
    .into_iter()
    .enumerate()
    {
        let s = subject_fmt(sw, w, h, 1, 1, dxgi);
        let pages = s.layout.size.div_ceil(PAGE) as u32;
        let va = POOL + u64::from(first) * PAGE;
        let src = put_class_b(&rig, &s, va, first);
        let mut desc = s.desc.clone();
        desc.source = Some(src.clone());
        let t = rig.create(dev, 10 + id as u32, &desc);
        rig.flush_prelude(dev);
        let first_up = rig.upload_planned(
            dev,
            &t,
            &[0],
            Some(HashPlan {
                prev: &[],
                mode: HashMode::First,
                stripes: true,
                keep: false,
                narrow: &[],
                prev_stripes: &[],
            }),
        );
        rig.release(&first_up.tickets);
        let (mut hashes, mut stripes) = (Vec::new(), Vec::new());
        settle(&mut hashes, &mut stripes, &first_up);
        // The texel offsets per stripe, from the host copy of the bytes.
        let range = Range {
            start: va,
            end: va + src.subresources[0].1,
        };
        let at = elements_by_stripe(&s, 0, range, 0);
        let n = at.len();
        let bpe = s.layout.desc.element_bytes as usize;
        let dst_va = POOL + u64::from(dst_first) * PAGE;
        map_pages(&rig, dst_va, dst_first, pages);
        for (round, (which, part)) in [
            (vec![n / 2], true),
            (vec![0, n - 1], true),
            ((0..n * 3 / 4).collect::<Vec<_>>(), false),
            (vec![1], true),
        ]
        .into_iter()
        .enumerate()
        {
            for &i in &which {
                for &o in &at[i] {
                    let fa = u64::from(first) * PAGE + o;
                    let mut b = rig.fake.read(fa, bpe);
                    for (k, v) in b.iter_mut().enumerate() {
                        *v ^= 0x3C ^ (round as u8 + k as u8);
                    }
                    rig.fake.write(fa, &b);
                }
            }
            let mode = [HashMode::First, HashMode::Fused][round % 2];
            let (gpu_subs0, gpu_bytes0) = gpu_detile_counts();
            let p = rig.upload_planned(
                dev,
                &t,
                &[0],
                Some(HashPlan {
                    prev: &hashes,
                    mode,
                    stripes: true,
                    keep: false,
                    narrow: &[],
                    prev_stripes: &stripes,
                }),
            );
            let ctx = format!("class B sw{} round {round} {mode:?}", sw.0);
            assert!(p.up.not_done.is_empty(), "{ctx}");
            assert_eq!(p.partial.0, u32::from(part), "{ctx}: {:?}", p.partial);
            // `VICTORY_VK_CLASS_B_GPU_DETILE` (on): a tiled class B upload's
            // rectangles (or whole subresource) were detiled on the card,
            // and in part only their bytes.
            if gpu_detile_ready(&dev.device)
                && class_b_gpu_detile_on()
                && gpu_detile::can_gpu_detile(&s.layout)
            {
                let (subs, bytes) = gpu_detile_counts();
                assert!(subs > gpu_subs0, "{ctx}: detiled on the card");
                let m = s.layout.mips[0];
                let whole = u64::from(m.width * s.layout.desc.element_bytes) * u64::from(m.height);
                if part {
                    assert!(
                        bytes - gpu_bytes0 < whole,
                        "{ctx}: {} bytes detiled",
                        bytes - gpu_bytes0
                    );
                }
            }
            rig.release(&p.tickets);
            read_back_into(
                &rig,
                dev,
                &t,
                Source {
                    address: dst_va,
                    ..src.clone()
                },
            );
            let got = rig
                .fake
                .read(u64::from(dst_first) * PAGE, s.layout.size as usize);
            let want = rig
                .fake
                .read(u64::from(first) * PAGE, s.layout.size as usize);
            assert_eq!(
                got.iter().zip(&want).position(|(x, y)| x != y),
                None,
                "{ctx}: reads back as the new bytes"
            );
            settle(&mut hashes, &mut stripes, &p);
        }
        made.push(t);
    }
    rig.end(dev, made);
    k.vvl_check().unwrap();
}

#[test]
fn vk_gpu_partial_upload_cut_by_a_full_ring_is_not_done_and_leaves_the_image() {
    // The ring runs out partway through a partial subresource's
    // rectangles: none of them is recorded, the subresource is not done
    // (no new digest), and the image still reads back as the old bytes.
    // With room again, the same upload goes in part.
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let rig = Rig::new(dev, "partial-cut", 4 << 20, 2);
    let mut s = subject_fmt(formats::Swizzle::SW_64KB_S, 1024, 1024, 1, 1, 67);
    let t = rig.create(dev, 1, &s.desc);
    rig.flush_prelude(dev);
    let first = rig.upload_planned(
        dev,
        &t,
        &[0],
        Some(HashPlan {
            prev: &[],
            mode: HashMode::First,
            stripes: true,
            keep: false,
            narrow: &[],
            prev_stripes: &[],
        }),
    );
    assert!(first.up.not_done.is_empty());
    rig.release(&first.tickets);
    let (mut hashes, mut stripes) = (Vec::new(), Vec::new());
    settle(&mut hashes, &mut stripes, &first);
    let old = s.mem.bytes().to_vec();

    // 1024x1024 R9G9B9E5 in 64 KiB blocks: 64 stripes, one block each. 12
    // scattered ones change: 12 rectangles of 64 KiB (and as many raw
    // pieces on the GPU path).
    let src = s.desc.source.clone().unwrap();
    let range = Range {
        start: src.address,
        end: src.address + src.subresources[0].1,
    };
    let at = elements_by_stripe(&s, 0, range, 0);
    let which: Vec<usize> = (0..12).map(|i| i * 5 + 1).collect();
    for &i in &which {
        for &o in &at[i] {
            s.mem.bytes_mut()[o as usize] ^= 0x77;
        }
    }
    // Room for about 3 rectangles.
    let hold = [
        rig.ring.take(Direction::Up, 4 << 20, 256).unwrap(),
        rig.ring
            .take(Direction::Up, (4 << 20) - (200 << 10), 256)
            .unwrap(),
    ];
    let plan = HashPlan {
        prev: &hashes,
        mode: HashMode::First,
        stripes: true,
        keep: false,
        narrow: &[],
        prev_stripes: &stripes,
    };
    let p = rig.upload_planned(dev, &t, &[0], Some(plan));
    assert_eq!(p.up.not_done, vec![0], "cut: not done");
    assert!(p.up.ring_full);
    assert!(p.fresh.is_empty() && p.stripes.is_empty(), "no new digest");
    assert!(p.tickets.is_empty(), "nothing of it recorded");
    rig.release(&p.tickets);
    // The image still holds the old bytes.
    let new = s.mem.bytes().to_vec();
    s.mem.bytes_mut().copy_from_slice(&old);
    read_back_and_compare(&rig, dev, &t, &s);
    s.mem.bytes_mut().copy_from_slice(&new);
    rig.ring.cancel(&[hold[0].ticket, hold[1].ticket]);

    let p = rig.upload_planned(
        dev,
        &t,
        &[0],
        Some(HashPlan {
            prev: &hashes,
            mode: HashMode::First,
            stripes: true,
            keep: false,
            narrow: &[],
            prev_stripes: &stripes,
        }),
    );
    assert!(p.up.not_done.is_empty());
    assert_eq!(p.partial.0, 1);
    assert_eq!(p.partial.1, (4 << 20) - 12 * (64 << 10), "12 blocks staged");
    rig.release(&p.tickets);
    read_back_and_compare(&rig, dev, &t, &s);
    rig.end(dev, vec![t]);
    k.vvl_check().unwrap();
}

#[test]
fn vk_cpu_partial_stripes_of_an_image_are_used_only_while_they_are_its_digest() {
    // `HashPlan::stripes_of`: listed, the right count, big enough, and
    // combining to the digest the image holds; anything else goes whole.
    let range = Range {
        start: 16 * PAGE,
        end: 24 * PAGE,
    };
    let s: Vec<u64> = (0..8).map(|i| i * 77 + 1).collect();
    let d = stripe_hash::combine(8 * PAGE, s.iter().copied());
    let st: Vec<(u32, Vec<u64>)> = vec![(3, s.clone())];
    let plan = |prev: &[(u32, u64)], st: &[(u32, Vec<u64>)]| -> Option<Vec<u64>> {
        HashPlan {
            prev,
            mode: HashMode::Fused,
            stripes: true,
            keep: false,
            narrow: &[],
            prev_stripes: st,
        }
        .stripes_of(3, range)
        .map(<[u64]>::to_vec)
    };
    assert_eq!(plan(&[(3, d)], &st), Some(s.clone()));
    assert_eq!(plan(&[(3, d ^ 1)], &st), None, "another digest");
    assert_eq!(plan(&[(4, d)], &st), None, "no digest for it");
    assert_eq!(plan(&[(3, d)], &[]), None, "no stripes");
    let short: Vec<(u32, Vec<u64>)> = vec![(3, s[..7].to_vec())];
    let d7 = stripe_hash::combine(8 * PAGE, s[..7].iter().copied());
    assert_eq!(
        plan(&[(3, d7)], &short),
        None,
        "a stripe count of another range"
    );
    let small = Range {
        start: 16 * PAGE,
        end: 19 * PAGE,
    };
    let s3: Vec<(u32, Vec<u64>)> = vec![(3, s[..3].to_vec())];
    let d3 = stripe_hash::combine(3 * PAGE, s[..3].iter().copied());
    let p = HashPlan {
        prev: &[(3, d3)],
        mode: HashMode::First,
        stripes: true,
        keep: false,
        narrow: &[],
        prev_stripes: &s3,
    };
    assert_eq!(p.stripes_of(3, small), None, "under MIN_BYTES");
}
