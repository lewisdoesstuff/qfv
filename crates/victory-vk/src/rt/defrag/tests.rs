use super::super::tests::{MISS, Push, T10, results, trace};
use super::*;
use crate::mem::VramPressure as V;
use crate::shader::pipeline::WithRobustness;
use crate::testkit::Kit;

const MB: u64 = 1 << 20;

fn slab(id: u64, class: u8, cap: u64, used: u64) -> SlabFill {
    SlabFill {
        id,
        class,
        cap,
        used,
        max_free: cap - used,
        draining: false,
        skip: false,
    }
}

/// [`defrag_plan`] where everything can move.
fn plan(slabs: &[SlabFill], pm: u64, max: usize) -> Vec<u64> {
    let all = slabs.iter().map(|s| (s.id, s.used)).collect();
    defrag_plan(slabs, &all, pm, max)
}

#[test]
fn vk_cpu_wave_d_defrag_plan_picks_emptiest_slabs_others_can_absorb() {
    // Class 1 (16 MiB): two nearly empty, one half full, one full.
    let slabs = [
        slab(1, 1, 16 * MB, 2 * MB),
        slab(2, 1, 16 * MB, 15 * MB),
        slab(3, 1, 16 * MB, 8 * MB),
        slab(4, 1, 16 * MB, MB),
        // Class 0 (8 MiB): one slab alone is never a victim.
        slab(5, 0, 8 * MB, MB),
    ];
    // 4 (1 MB) then 1 (2 MB): 3 MB moved into 1 + 8 MB of room.
    assert_eq!(plan(&slabs, 350, 4), vec![4, 1]);
    assert_eq!(plan(&slabs, 350, 1), vec![4], "at most `max`");
    assert!(plan(&slabs, 50, 4).is_empty(), "none that empty");
    // No room for the victims' bytes (+25 %) elsewhere: none.
    let full = [slab(1, 1, 16 * MB, 5 * MB), slab(2, 1, 16 * MB, 12 * MB)];
    assert!(plan(&full, 350, 4).is_empty());
    // An empty slab is not a victim (the pool frees those itself), and
    // its room does not count (a move into it frees nothing).
    let empty = [slab(1, 1, 16 * MB, 0), slab(2, 1, 16 * MB, 4 * MB)];
    assert!(plan(&empty, 350, 4).is_empty());
    // Each class picks its own.
    let both = [
        slab(1, 0, 8 * MB, MB),
        slab(2, 0, 8 * MB, 4 * MB),
        slab(3, 1, 16 * MB, MB),
        slab(4, 1, 16 * MB, 10 * MB),
        slab(5, FIXED_CLASS, 8 * MB, MB),
        slab(6, FIXED_CLASS, 8 * MB, 4 * MB),
    ];
    assert_eq!(plan(&both, 350, 4), vec![1, 3, 5]);
}

#[test]
fn vk_cpu_defrag_plan_passes_over_slabs_that_cannot_empty() {
    let mut slabs = vec![
        slab(1, 1, 16 * MB, MB),
        slab(2, 1, 16 * MB, 2 * MB),
        slab(3, 1, 16 * MB, 3 * MB),
        slab(4, 1, 16 * MB, 10 * MB),
    ];
    // Slab 1 holds one structure that cannot move. It was the emptiest, so
    // it took a victim's place in every pass and never emptied.
    let movable = HashMap::from([(1, MB / 2), (2, 2 * MB), (3, 3 * MB), (4, 10 * MB)]);
    assert_eq!(defrag_plan(&slabs, &movable, 350, 1), vec![2]);
    // One whose structure found no room is left alone for a while.
    slabs[1].skip = true;
    assert_eq!(defrag_plan(&slabs, &movable, 350, 1), vec![3]);
    // The room of a slab being emptied does not count.
    for i in [0, 1, 3] {
        slabs[i].draining = true;
    }
    assert!(defrag_plan(&slabs, &movable, 350, 1).is_empty());
}

#[test]
fn vk_cpu_defrag_pace_bursts_on_holes_and_pressure() {
    let base = DefragPace {
        every: 60,
        fill_pm: 350,
        victims: 4,
        bytes: 16 * MB,
        moves: 256,
    };
    let pace = |held, used, p| defrag_pace(held * MB, used * MB, p, base);
    // The pool's normal slack is left alone, also when the card is short.
    assert_eq!(pace(200, 160, V::Normal), None);
    assert_eq!(pace(200, 160, V::Over), None);
    // A full pool with some holes trickles.
    assert_eq!(pace(1560, 1286, V::Normal), Some(base));
    // The city after a cutscene, whatever the pressure; and any large holes
    // while the card is short.
    let burst = pace(1112, 267, V::Normal).unwrap();
    assert!(burst.every == 5 && burst.victims == 8 && burst.fill_pm == 600);
    assert_eq!(pace(1560, 1286, V::High), Some(burst));
}

#[test]
fn vk_cpu_writes_stamp_only_what_has_run() {
    let w = Writes::default();
    assert_eq!(w.stamp(), None, "nothing written yet");
    w.note_recorded(100);
    assert_eq!(w.stamp(), None, "its build has not run");
    w.note_ran();
    let built = w.stamp();
    assert_eq!(built, Some(1));
    assert_eq!(w.idle(160), 60);
    // Written again since a copy was recorded: never that stamp again.
    w.note_recorded(200);
    assert_eq!(w.stamp(), None);
    w.note_ran();
    assert_ne!(w.stamp(), built);
    assert_eq!(w.idle(210), 10);
    // One copy at a time.
    assert!(w.take() && !w.take() && w.taken());
    w.release();
    assert!(w.take());
    // No build goes in place while it is copied, and none is copied while a
    // build in place has not run.
    assert_eq!(w.begin_copy(), Some(2));
    assert!(!w.write_in_place(220));
    w.release();
    assert!(w.write_in_place(221));
    assert_eq!(w.begin_copy(), None);
    assert!(w.write_in_place(222), "a refused copy holds nothing");
}

/// A mesh of `n` triangles: the unit triangle a ray of `trace` hits, and the
/// rest far below the rays.
fn mesh(dev: &Device, n: u32) -> (Buf, [Geometry; 1]) {
    let vb = dev
        .buffer(
            u64::from(n) * 36,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .unwrap();
    for (i, w) in vb.words().chunks_exact_mut(9).enumerate() {
        let (x, y) = if i == 0 {
            (0.0, 0.0)
        } else {
            ((i % 256) as f32 * 2.0, -1000.0 - (i / 256) as f32 * 2.0)
        };
        let v = [x, y, 0.0, x + 1.0, y, 0.0, x, y + 1.0, 0.0f32];
        for (w, f) in w.iter_mut().zip(v) {
            *w = f.to_bits();
        }
    }
    let g = Geometry {
        vertices: vb.address,
        vertex_stride: 12,
        vertex_format: vk::Format::R32G32B32_SFLOAT,
        max_vertex: n * 3 - 1,
        indices: None,
        triangles: n,
        opaque: true,
        no_duplicate_any_hit: false,
        transform: None,
    };
    (vb, [g])
}

/// The city after a cutscene: 97 slabs, 1,112 MB held, ~267 MB live, each
/// slab kept by a few survivors. The passes at the burst's pace give nearly
/// all of it back, every moved BLAS is still hit by rays, and slabs held by a
/// structure that cannot move stay without stopping the others.
#[test]
fn vk_gpu_defrag_gives_back_the_holes_a_cutscene_leaves() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    if !supported(dev) || !accel_slab_enabled() || crate::mem::tight_vram() {
        eprintln!("SKIPPED: no ray query, no slabs, or small slabs on this card");
        return;
    }
    let d = &dev.device;
    let f = accel_fns(dev).unwrap();
    let mine = |fills: Vec<SlabFill>, old: &[u64]| -> Vec<SlabFill> {
        fills.into_iter().filter(|s| !old.contains(&s.id)).collect()
    };
    let old: Vec<u64> = slab_fills(dev).iter().map(|s| s.id).collect();
    let sum = |v: &[SlabFill]| {
        let of = |f: fn(&SlabFill) -> u64| v.iter().map(f).sum::<u64>() / MB;
        (of(|s| s.cap), of(|s| s.used))
    };

    // The survivors: real BLASes, together a fourth of each slab, of a mesh for
    // each size class. What the cutscene had beside them only takes room.
    let (big_vb, big) = mesh(dev, 40_000);
    let (small_vb, small) = mesh(dev, 1_500);
    let (big_size, small_size) = (
        blas_sizes_static(dev, &big).unwrap().structure,
        blas_sizes_static(dev, &small).unwrap().structure,
    );
    assert!(big_size > ACCEL_SMALL_CLASS_MAX && small_size <= ACCEL_SMALL_CLASS_MAX);
    let mut scratch = BuildScratch::new(dev);
    let mut live: Vec<Accel> = Vec::new();
    let mut fillers = Vec::new();
    for (geometry, size, class, slabs) in [(&big, big_size, 1, 42), (&small, small_size, 0, 55)] {
        let cap = accel_slab_class(size).1;
        let step = size.next_multiple_of(ACCEL_OFFSET_ALIGN);
        let keep = (cap / 4 / step).max(1);
        for _ in 0..slabs {
            let n = keep as usize;
            dev.once(|cb| {
                for _ in 0..n {
                    live.push(build_blas(dev, cb, &mut scratch, geometry).unwrap());
                }
                barrier(dev, cb);
            })
            .unwrap();
            scratch.reset();
            let at = live.last().unwrap().slab_id();
            while slab_fills(dev)
                .iter()
                .any(|s| Some(s.id) == at && s.class == class && s.max_free >= step)
            {
                fillers.push(
                    create(
                        dev,
                        f,
                        vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
                        size,
                        Mobility::Static,
                    )
                    .unwrap(),
                );
            }
        }
    }
    // One in a slab of its own class: the title's next frame of it.
    let tlas = new_tlas(dev, 3).unwrap();
    let fixed = slab_fills(dev)
        .iter()
        .find(|s| Some(s.id) == tlas.slab_id())
        .unwrap()
        .class;
    assert_eq!(
        fixed >= FIXED_CLASS,
        defrag_on(),
        "a TLAS pins no BLAS slab"
    );
    let full = mine(slab_fills(dev), &old);
    for a in fillers {
        destroy(dev, a);
    }
    // Survivor 0 cannot move (as one a recording still builds).
    let pinned = live[0].slab_id().unwrap();
    let start = mine(slab_fills(dev), &old);
    let usage0 = crate::mem::usage(dev).device_usage / MB;
    let (held0, used0) = sum(&start);
    assert_eq!(start.len(), full.len(), "a survivor keeps each slab");
    assert!(
        held0 > 1000 && used0 * 3 < held0,
        "{held0} MB, {used0} live"
    );

    // Passes as the builder makes them, one copy a recording.
    let base = DefragPace {
        every: 60,
        fill_pm: 350,
        victims: 4,
        bytes: 16 * MB,
        moves: 256,
    };
    let (mut passes, mut frames, mut moved, mut copy_ms) = (0, 0, 0u64, 0f64);
    while passes < 100 {
        let fills = mine(slab_fills(dev), &old);
        let (held, used) = fills
            .iter()
            .fold((0, 0), |(c, u), s| (c + s.cap, u + s.used));
        let Some(pace) = defrag_pace(held, used, V::Normal, base) else {
            break;
        };
        let mut movable: HashMap<u64, u64> = HashMap::new();
        for a in &live[1..] {
            let (id, len) = a.slab_use().unwrap();
            *movable.entry(id).or_default() += len;
        }
        let victims = defrag_plan(&fills, &movable, pace.fill_pm, pace.victims);
        slabs_mark(dev, &victims, V::Normal);
        if victims.is_empty() {
            break;
        }
        assert!(!victims.contains(&pinned));
        passes += 1;
        frames += pace.every;
        let mut bytes = 0;
        let mut pick: Vec<usize> = Vec::new();
        for v in &victims {
            for (i, a) in live.iter().enumerate() {
                if a.slab_id() == Some(*v) && bytes < pace.bytes && pick.len() < pace.moves {
                    bytes += a.size;
                    pick.push(i);
                }
            }
        }
        let srcs: Vec<&Accel> = pick.iter().map(|&i| &live[i]).collect();
        let mut mark = 0;
        let mut dests = Vec::new();
        let t = std::time::Instant::now();
        dev.once(|cb| {
            dests = clone_blas_batch(dev, cb, &srcs, &victims).unwrap();
            mark = record_ran_mark(dev, cb, &mut scratch).unwrap();
            // SAFETY: a mapped word of `scratch`.
            assert_eq!(unsafe { *(mark as *const u32) }, 0, "not run yet");
        })
        .unwrap();
        copy_ms += t.elapsed().as_secs_f64() * 1e3;
        // SAFETY: as above; the card has run it.
        assert_eq!(unsafe { *(mark as *const u32) }, 1, "the card ran it");
        scratch.reset();
        for (i, dst) in pick.into_iter().zip(dests) {
            if let Some(dst) = dst {
                assert!(!victims.contains(&dst.slab_id().unwrap()));
                moved += dst.size;
                destroy(dev, std::mem::replace(&mut live[i], dst));
            }
        }
    }
    let end = mine(slab_fills(dev), &old);
    let (held1, used1) = sum(&end);
    let usage1 = crate::mem::usage(dev).device_usage / MB;
    eprintln!(
        "vk_gpu_defrag: slabs {} -> {}, held {held0} -> {held1} MB, live {used0} -> {used1} MB, \
         card usage {usage0} -> {usage1} MB, {passes} passes ({frames} frames), {} MB copied in \
         {copy_ms:.1} ms with the waits",
        start.len(),
        end.len(),
        moved / MB,
    );
    assert_eq!(used0, used1, "nothing lost, nothing twice");
    assert!(held1 < used1 + 150, "{held1} MB held for {used1} MB");
    assert!(frames <= 300, "{frames} frames");
    assert!(
        usage0 - usage1 > (held0 - held1) * 9 / 10,
        "back to the driver"
    );
    assert_eq!(live[0].slab_id(), Some(pinned));

    // Every BLAS, moved or not, is hit where it was.
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let out = dev
        .buffer(4 * 8, vk::BufferUsageFlags::STORAGE_BUFFER, host)
        .unwrap();
    let code: Vec<u8> = rayq_spv::RAYQ_COMP
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let module = dev.shader_module(&code).unwrap();
    let push = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(size_of::<Push>() as u32)];
    let mut rob = crate::shader::pipeline::robustness(false);
    // SAFETY: valid create infos; `rob` and the module outlive the call.
    let (layout, pipe) = unsafe {
        let layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )
            .unwrap();
        let ci = [vk::ComputePipelineCreateInfo::default()
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main")
                    .with_robustness(&mut rob),
            )
            .layout(layout)];
        let pipe = d
            .create_compute_pipelines(vk::PipelineCache::null(), &ci, None)
            .map_err(|(_, e)| e)
            .unwrap()[0];
        (layout, pipe)
    };
    // The big ones all, and some of the many small ones.
    let some: Vec<&Accel> = live
        .iter()
        .enumerate()
        .filter(|(i, a)| a.size > ACCEL_SMALL_CLASS_MAX || i % 16 == 0)
        .map(|(_, a)| a)
        .collect();
    for three in some.chunks_exact(3) {
        let instances: Vec<Instance> = three
            .iter()
            .enumerate()
            .map(|(i, a)| Instance {
                transform: [
                    [1.0, 0.0, 0.0, (i % 2) as f32 * 2.0],
                    [0.0, 1.0, 0.0, (i / 2) as f32 * 2.0],
                    [0.0, 0.0, 1.0, 0.0],
                ],
                custom_index: i as u32,
                contribution: 0,
                mask: 0xff,
                flags: vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE,
                blas: a.address,
            })
            .collect();
        out.words().fill(0);
        dev.once(|cb| {
            rebuild_tlas(dev, cb, &mut scratch, &tlas, &instances).unwrap();
            barrier(dev, cb);
            trace(dev, cb, pipe, layout, &tlas, &out);
        })
        .unwrap();
        scratch.reset();
        assert_eq!(results(&out), [(0, T10), (1, T10), (2, T10), MISS]);
    }

    destroy(dev, tlas);
    for a in live {
        destroy(dev, a);
    }
    scratch.destroy(dev);
    // SAFETY: the card is idle (`once` waits).
    unsafe {
        d.destroy_pipeline(pipe, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_shader_module(module, None);
    }
    for b in [&out, &big_vb, &small_vb] {
        dev.free(b);
    }
    k.vvl_check().unwrap();
}
