//! `VICTORY_VK_CLASS_C_GPU_DETILE`'s card tests (GitHub issue #7): a tiled
//! class C texture is detiled by the compute shader straight out of its BAR
//! arena, byte for byte as the CPU's `Layout::detile` lays the same bytes
//! out, with no CPU read of the arena; what must not go that way (LINEAR,
//! rectangles, a source in no arena, the switch off) goes as it did before.
//!
//! A child of `tex::tests`; the cases and readbacks are `gpu_detile_cmp`'s.

use super::gpu_detile_cmp::{Case, case, cpu_linear, noise, read_linear, same};
use super::*;

/// Card memory the CPU maps, bound whole to one buffer, as a placed class C
/// arena is; its title addresses are the mapping's.
struct Arena {
    buf: crate::device::Buf,
    len: u64,
}

impl Arena {
    /// An arena of `len` bytes, known to `rig`'s engine and the BAR homes.
    fn new(dev: &Device, rig: &Rig, len: u64) -> Arena {
        use vk::MemoryPropertyFlags as P;
        let len = len.next_multiple_of(PAGE);
        let buf = dev
            .buffer(
                len,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                P::DEVICE_LOCAL | P::HOST_VISIBLE | P::HOST_COHERENT,
            )
            .unwrap();
        let a = Arena { buf, len };
        rig.engine.edit_ranges(|t| {
            t.insert(
                Range::new(a.at(), len),
                Home {
                    class: Class::CardArena,
                    kind: Kind::CardMapped,
                    arena: ArenaId(2),
                    offset: 0,
                },
            )
            .unwrap()
        });
        a.add_home();
        a
    }

    fn at(&self) -> u64 {
        self.buf.mapped as u64
    }

    fn add_home(&self) {
        crate::vram::bar_home_add(self.at(), self.len, self.buf.address, self.buf.buffer);
    }

    fn write(&self, first: u64, bytes: &[u8]) {
        assert!(first + bytes.len() as u64 <= self.len);
        // SAFETY: inside the mapping; no submission of ours is pending.
        unsafe {
            self.buf
                .mapped
                .add(first as usize)
                .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len())
        };
    }

    fn free(self, dev: &Device) {
        crate::vram::bar_home_remove(self.at());
        dev.free(&self.buf);
    }
}

/// `c` as a class C texture whose bytes start `first` bytes into `a`.
fn in_arena(c: &Case, a: &Arena, first: u64) -> TextureDesc {
    a.write(first, &c.tiled);
    TextureDesc {
        source: Some(Source {
            address: a.at() + first,
            ..c.desc.source.clone().unwrap()
        }),
        ..c.desc.clone()
    }
}

/// Sets the class C switch, and back to on when dropped.
struct Switch;

impl Switch {
    fn off() -> Switch {
        set_class_c_gpu_detile(false);
        Switch
    }
}

impl Drop for Switch {
    fn drop(&mut self) {
        set_class_c_gpu_detile(true);
    }
}

/// `class_c_totals` now less `before`.
fn went(before: [u64; 6]) -> [u64; 6] {
    let now = class_c_totals();
    std::array::from_fn(|i| now[i] - before[i])
}

/// The path is on here (else the caller says so and returns).
fn on(dev: &Device) -> bool {
    let on = gpu_detile_ready(&dev.device)
        && class_c_gpu_detile_on()
        && crate::vram::class_c_card_read();
    if !on {
        eprintln!("SKIPPED: class C GPU detile is off by the environment, or no pipeline");
    }
    on
}

#[test]
fn vk_gpu_class_c_gpu_detile_matches_the_cpu_detile_byte_for_byte() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    if !on(dev) {
        return;
    }
    use formats::Swizzle as S;
    // (swizzle, (w, h, mips, layers), dxgi, the source's place in the arena).
    let cases = [
        // Mips down to 1x1 (the tail) and layers: RGBA8, BC1, BC7, RGBA16F,
        // RGBA32F.
        (S::SW_64KB_D, (500, 300, 9, 2), 28, 0),
        (S::SW_64KB_S, (1024, 1024, 11, 1), 71, 3 * PAGE),
        (S::SW_64KB_S, (512, 512, 10, 2), 98, PAGE),
        (S::SW_4KB_D, (512, 512, 10, 1), 98, 0x1000),
        (S::SW_256B_S, (256, 200, 2, 1), 10, 0x300),
        (S::SW_64KB_D, (128, 100, 3, 2), 2, PAGE),
        // The depth pyramids the title writes: R32_FLOAT, 128x72, 7 mips.
        (S::SW_64KB_S, (128, 72, 7, 1), 41, PAGE),
        // R8 and RG8: rows that are not whole words (padded in the piece),
        // to a width of one texel.
        (S::SW_64KB_S, (333, 77, 9, 1), 61, 2 * PAGE),
        (S::SW_4KB_D, (130, 3, 1, 1), 61, 0x2000),
        (S::SW_64KB_D, (201, 99, 8, 2), 49, PAGE),
        // Under a class B job's 16 KiB floor.
        (S::SW_4KB_S, (16, 16, 1, 1), 28, 0x5000),
    ];
    for (i, (sw, dims, dxgi, first)) in cases.into_iter().enumerate() {
        let rig = Rig::new(dev, &format!("classc-det{i}"), 32 << 20, 4);
        let c = case(&rig, sw, dims, dxgi, 0xC1A5_5C00 + i as u64);
        let what = format!("{dims:?} f{dxgi} sw{}", sw.0);
        let size = c.layout.size;
        let arena = Arena::new(dev, &rig, first + size + PAGE);
        // Other bytes all around the texture.
        arena.write(0, &noise(0xBAD0 + i as u64, arena.len as usize));
        let desc = in_arena(&c, &arena, first);
        let n = desc.source.as_ref().unwrap().subresources.len() as u32;
        let all: Vec<u32> = (0..n).collect();
        let t = rig.create(dev, 1, &desc);
        rig.flush_prelude(dev);
        let want = cpu_linear(&c, &c.tiled);

        let before = class_c_totals();
        let p = rig.upload_planned_gpu(dev, &t, &all, None, true);
        assert!(p.up.not_done.is_empty(), "{what}: {:?}", p.up.not_done);
        let linear: u64 = want.iter().map(|v| v.len() as u64).sum();
        assert_eq!(
            went(before),
            [u64::from(n), linear, 0, 0, 0, 0],
            "{what}: every one detiled on the card, no CPU read"
        );
        assert_eq!(p.tickets.len(), n as usize, "{what}: no raw pieces");
        rig.release(&p.tickets);
        assert!(!rig.ring.held(&p.tickets), "{what}: every piece is back");
        let got = read_linear(&rig, dev, &t, n);
        same(&format!("{what} card"), &got, &want);

        // The CPU writes new bytes (no flush of ours: the submission makes
        // them visible); by the CPU path, then the card's.
        let fresh = noise(0x51ED_C000 + i as u64, size as usize);
        arena.write(first, &fresh);
        let want2 = cpu_linear(&c, &fresh);
        for card in [false, true] {
            let before = class_c_totals();
            let p = rig.upload_planned_gpu(dev, &t, &all, None, card);
            assert!(p.up.not_done.is_empty(), "{what}");
            rig.release(&p.tickets);
            let w = went(before);
            let (gpu, cpu) = if card { (n, 0) } else { (0, n) };
            assert_eq!(
                (w[0], w[4]),
                (u64::from(gpu), u64::from(cpu)),
                "{what}: {w:?}"
            );
            let got = read_linear(&rig, dev, &t, n);
            same(&format!("{what} rewritten, card {card}"), &got, &want2);
            // Other bytes for the second pass to replace.
            if !card {
                arena.write(first, &c.tiled);
                let p = rig.upload_planned_gpu(dev, &t, &all, None, true);
                rig.release(&p.tickets);
                arena.write(first, &fresh);
            }
        }
        rig.end(dev, vec![t]);
        arena.free(dev);
    }
    k.vvl_check().unwrap();
}

#[test]
fn vk_gpu_class_c_gpu_detile_reads_what_the_card_wrote_before_it() {
    // The arena's bytes written by a copy in the same command buffer, with no
    // barrier but the upload's own: the detile reads the new ones. And a copy
    // over them after the upload does not reach the image.
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    if !on(dev) {
        return;
    }
    let rig = Rig::new(dev, "classc-written", 32 << 20, 4);
    let c = case(
        &rig,
        formats::Swizzle::SW_64KB_D,
        (1024, 1024, 5, 1),
        28,
        0xAB1E,
    );
    let size = c.layout.size;
    let arena = Arena::new(dev, &rig, size);
    let desc = in_arena(&c, &arena, 0);
    let n = desc.source.as_ref().unwrap().subresources.len() as u32;
    let all: Vec<u32> = (0..n).collect();
    let t = rig.create(dev, 1, &desc);
    rig.flush_prelude(dev);
    use vk::MemoryPropertyFlags as P;
    let from = dev
        .buffer(
            size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            P::HOST_VISIBLE | P::HOST_COHERENT,
        )
        .unwrap();
    let new = noise(0xFEED, size as usize);
    // SAFETY: `size` mapped bytes, no submission reads them yet.
    unsafe {
        from.mapped
            .copy_from_nonoverlapping(new.as_ptr(), size as usize)
    };
    let mut tickets = Vec::new();
    dev.once(|cb| {
        dev.barrier(cb);
        let whole = [vk::BufferCopy::default().size(size)];
        // SAFETY: recording; both buffers live and are `size` bytes or more.
        unsafe {
            dev.device
                .cmd_copy_buffer(cb, from.buffer, arena.buf.buffer, &whole)
        };
        let p = prepare_upload_ring_planned(&rig.ring, &rig.engine, true, &t, &all, None).unwrap();
        emit_uploads(&dev.device, cb, std::slice::from_ref(&p), &mut tickets);
        // SAFETY: as above.
        unsafe {
            dev.device
                .cmd_fill_buffer(cb, arena.buf.buffer, 0, vk::WHOLE_SIZE, 0x5A5A_5A5A)
        };
    })
    .unwrap();
    rig.release(&tickets);
    same(
        "written by the card",
        &read_linear(&rig, dev, &t, n),
        &cpu_linear(&c, &new),
    );
    rig.end(dev, vec![t]);
    arena.free(dev);
    dev.free(&from);
    k.vvl_check().unwrap();
}

#[test]
fn vk_gpu_class_c_linear_stays_on_the_card_copy() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    if !on(dev) {
        return;
    }
    let rig = Rig::new(dev, "classc-linear", 32 << 20, 4);
    let c = case(
        &rig,
        formats::Swizzle::LINEAR,
        (333, 77, 3, 2),
        61,
        0x11EA_F00D,
    );
    let arena = Arena::new(dev, &rig, PAGE + c.layout.size);
    let desc = in_arena(&c, &arena, PAGE);
    let n = desc.source.as_ref().unwrap().subresources.len() as u32;
    let all: Vec<u32> = (0..n).collect();
    let t = rig.create(dev, 1, &desc);
    rig.flush_prelude(dev);
    let want = cpu_linear(&c, &c.tiled);
    let _ = take_class_c_detile_ways();
    let before = class_c_totals();
    let p = rig.upload_planned_gpu(dev, &t, &all, None, true);
    assert!(p.up.not_done.is_empty());
    rig.release(&p.tickets);
    let w = went(before);
    assert_eq!((w[0], w[2], w[4]), (0, u64::from(n), 0), "{w:?}");
    assert_eq!(
        take_class_c_detile_ways(),
        format!("card:0/linear:{n}/small:0/layout:0/rect:0/shape:0/ring:0/row4:0/arena:0")
    );
    same("linear", &read_linear(&rig, dev, &t, n), &want);
    rig.end(dev, vec![t]);
    arena.free(dev);
    k.vvl_check().unwrap();
}

#[test]
fn vk_gpu_class_c_gpu_detile_falls_back_to_the_cpu() {
    // The switch off, and a source in no placed arena: the CPU reads and
    // detiles, as before. Class B's switch does not matter to class C.
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    if !on(dev) {
        return;
    }
    let rig = Rig::new(dev, "classc-fallback", 32 << 20, 4);
    let c = case(
        &rig,
        formats::Swizzle::SW_64KB_S,
        (300, 200, 6, 2),
        28,
        0xFA11,
    );
    let arena = Arena::new(dev, &rig, PAGE + c.layout.size);
    let desc = in_arena(&c, &arena, PAGE);
    let n = desc.source.as_ref().unwrap().subresources.len() as u32;
    let all: Vec<u32> = (0..n).collect();
    let mut tiled = c.tiled.clone();
    let t = rig.create(dev, 1, &desc);
    rig.flush_prelude(dev);
    // Each step: new bytes, an upload, how many the card and the CPU took.
    let mut step = |what: &str, card: u32| {
        for b in &mut tiled {
            *b = b.wrapping_mul(5).wrapping_add(1);
        }
        arena.write(PAGE, &tiled);
        let before = class_c_totals();
        let p = rig.upload_planned(dev, &t, &all, None);
        assert!(p.up.not_done.is_empty(), "{what}");
        assert_eq!(p.tickets.len(), n as usize, "{what}: a piece each");
        rig.release(&p.tickets);
        let w = went(before);
        assert_eq!(
            (w[0], w[4], w[5] > 0),
            (u64::from(card), u64::from(n - card), card == 0),
            "{what}: {w:?}"
        );
        same(
            what,
            &read_linear(&rig, dev, &t, n),
            &cpu_linear(&c, &tiled),
        );
    };
    step("on", n);
    {
        let _off = Switch::off();
        step("switched off", 0);
    }
    step("on again", n);
    let b = class_b_gpu_detile_on();
    set_class_b_gpu_detile(false);
    step("class B's off", n);
    set_class_b_gpu_detile(b);

    crate::vram::bar_home_remove(arena.at());
    let _ = take_class_c_detile_ways();
    step("in no arena", 0);
    let ways = take_class_c_detile_ways();
    assert!(ways.ends_with(&format!("/arena:{n}")), "{ways}");
    arena.add_home();
    step("in one again", n);
    rig.end(dev, vec![t]);
    arena.free(dev);
    k.vvl_check().unwrap();
}

#[test]
fn vk_gpu_class_c_refuses_rectangles_and_ranges_the_shader_would_leave() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let rig = Rig::new(dev, "classc-refuse", 4 << 20, 2);
    let c = case(
        &rig,
        formats::Swizzle::SW_64KB_D,
        (512, 512, 1, 1),
        28,
        0x4EC7,
    );
    let arena = Arena::new(dev, &rig, PAGE + c.layout.size);
    let desc = in_arena(&c, &arena, PAGE);
    let t = rig.create(dev, 1, &desc);
    rig.flush_prelude(dev);
    let src = desc.source.as_ref().unwrap();
    let shape = shape(&t, src).unwrap();
    let ask = |job: &Job, at: u64| {
        gpu_source(&rig.ring, &shape, at, job, true, None).map(|g| (g.ticket(), g.tiled))
    };
    let mut job = Job::whole(0, sub_of(&t, src, &shape, 0).unwrap(), Vec::new());

    // Whole: from its place in the arena, and no ring piece.
    match ask(&job, src.address) {
        Ok((None, Tiled::Arena(from))) => assert_eq!(from, arena.buf.address + PAGE),
        _ => panic!("the whole subresource goes on the card"),
    }
    // One byte short of what the shader reads.
    let whole = job.sub.range;
    job.sub.range.end -= 1;
    assert!(matches!(ask(&job, src.address), Err(Reject::Shape)));
    // Not where the layout puts it.
    job.sub.range = whole;
    assert!(matches!(ask(&job, src.address - 256), Err(Reject::Shape)));
    // Past the arena's end.
    job.sub.range.end = arena.at() + arena.len + 1;
    assert!(matches!(ask(&job, src.address), Err(Reject::Arena)));
    // A dirty rectangle.
    job.sub.range = whole;
    let g = partial::Geometry::of(&shape.layout, 0, 0, 0, whole.end - whole.start).unwrap();
    // The first stripe changed.
    let old = vec![0u64; stripe_hash::stripe_count(whole)];
    let mut new = old.clone();
    new[0] = 1;
    let rects = partial::dirty_rects(&g, whole, &old, &new).unwrap();
    job.rect = Some((rects[0], g));
    assert!(matches!(ask(&job, src.address), Err(Reject::Rect)));

    rig.end(dev, vec![t]);
    arena.free(dev);
    k.vvl_check().unwrap();
}

#[test]
fn vk_gpu_class_c_is_not_hashed_and_gives_every_ticket_back() {
    // With a hash plan (as the release hook gives one): class C is never
    // hashed, so nothing is skipped, and only linear pieces were taken.
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    if !on(dev) {
        return;
    }
    let rig = Rig::new(dev, "classc-plan", 32 << 20, 4);
    let c = case(
        &rig,
        formats::Swizzle::SW_64KB_D,
        (960, 544, 3, 2),
        61,
        0x5C1B,
    );
    let arena = Arena::new(dev, &rig, c.layout.size);
    let desc = in_arena(&c, &arena, 0);
    let n = desc.source.as_ref().unwrap().subresources.len() as u32;
    let all: Vec<u32> = (0..n).collect();
    let t = rig.create(dev, 1, &desc);
    rig.flush_prelude(dev);
    let prev: Vec<(u32, u64)> = all.iter().map(|&i| (i, 7)).collect();
    for mode in [HashMode::First, HashMode::Fused, HashMode::CopyOnly] {
        let plan = HashPlan {
            prev: &prev,
            mode,
            stripes: true,
            keep: false,
            narrow: &[],
            prev_stripes: &[],
        };
        let p = rig.upload_planned_gpu(dev, &t, &all, Some(plan), true);
        assert!(p.up.not_done.is_empty() && p.skipped.is_empty() && p.fresh.is_empty());
        assert_eq!(p.tickets.len(), n as usize);
        rig.release(&p.tickets);
        assert!(!rig.ring.held(&p.tickets));
    }
    // Prepared and never recorded: its pieces go back, and no other.
    let p = prepare_upload_ring_planned(&rig.ring, &rig.engine, true, &t, &all, None).unwrap();
    assert_eq!(p.gpu.iter().flatten().count(), n as usize);
    let tickets: Vec<Ticket> = p.staged.iter().map(|s| s.ticket).collect();
    cancel_gpu(&rig.ring, &p.gpu);
    assert!(
        rig.ring.held(&tickets),
        "no linear piece among the raw ones"
    );
    cancel(&rig.ring, &p.staged);
    assert!(!rig.ring.held(&tickets));
    same(
        "planned",
        &read_linear(&rig, dev, &t, n),
        &cpu_linear(&c, &c.tiled),
    );
    rig.end(dev, vec![t]);
    arena.free(dev);
    k.vvl_check().unwrap();
}
