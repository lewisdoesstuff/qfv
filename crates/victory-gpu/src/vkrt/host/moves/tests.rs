use super::*;
use crate::test_card::{backend, in_vk_with, vvl_clean};

const MB: u64 = 1 << 20;

/// The manager on a card, with one triangle mesh every BLAS is built of.
struct Rig {
    m: &'static VkRtManager,
    geometry: [Geometry; 1],
}

impl Rig {
    fn new(triangles: u32) -> Rig {
        let b = backend();
        let vb = b
            .dev
            .buffer(
                u64::from(triangles) * 36,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        for (i, w) in vb.words().chunks_exact_mut(9).enumerate() {
            let (x, y) = ((i % 256) as f32, (i / 256) as f32);
            let v = [x, y, 0.0, x + 0.9, y, 0.0, x, y + 0.9, 0.1f32];
            for (w, f) in w.iter_mut().zip(v) {
                *w = f.to_bits();
            }
        }
        // Frame 0 is before the first pass.
        crate::frame::pass_for_test(1000);
        Rig {
            m: manager().expect("hardware RT on the test card"),
            // The buffer lives as long as the process.
            geometry: [Geometry {
                vertices: vb.address,
                vertex_stride: 12,
                vertex_format: vk::Format::R32G32B32_SFLOAT,
                max_vertex: triangles * 3 - 1,
                indices: None,
                triangles,
                opaque: true,
                no_duplicate_any_hit: false,
                transform: None,
            }],
        }
    }

    /// A recording of `f`, run on the card or (`run` false) given up; its
    /// `RtKeep` is what the caller drops when the list is done with.
    fn list(&self, run: bool, f: impl Fn(vk::CommandBuffer, &RtKeep)) -> Arc<RtKeep> {
        let keep = Arc::new(RtKeep::new(self.m.b));
        let h = self.m.b.submit.handle();
        if run {
            let (_, _, e) = h
                .run_item_ex(QueueKind::Graphics, GpuEpoch::default(), &mut |_, cb| {
                    f(cb, &keep);
                })
                .unwrap();
            assert!(h.wait_epoch(e, 10_000_000_000).unwrap());
        } else {
            let d = &self.m.b.dev.device;
            // SAFETY: a pool and a command buffer of this call's own, never
            // submitted.
            unsafe {
                let pool = d
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .queue_family_index(self.m.b.dev.queues.family),
                        None,
                    )
                    .unwrap();
                let cb = d
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(pool)
                            .command_buffer_count(1),
                    )
                    .unwrap()[0];
                d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
                    .unwrap();
                f(cb, &keep);
                d.end_command_buffer(cb).unwrap();
                d.destroy_command_pool(pool, None);
            }
        }
        keep
    }

    /// An op with no builds: what the manager does of its own.
    fn own_work(&self, cb: vk::CommandBuffer, keep: &RtKeep) {
        let op = VkRtOp::Build(Vec::new());
        self.m.execute_op(&mut self.m.b.addr(), cb, keep, op);
    }

    /// Builds the BLASes at `vas` as a title's list does.
    fn build(&self, vas: &[u64], run: bool) {
        let keep = self.list(run, |cb, keep| {
            let mut scratch = keep.scratch.lock().unwrap();
            let scratch = scratch.as_mut().unwrap();
            let entries = vas
                .iter()
                .map(|&va| {
                    let blas = rt::build_blas(&self.m.b.dev, cb, scratch, &self.geometry).unwrap();
                    let owned = Owned::new(self.m.b, blas);
                    owned.writes.note_recorded(crate::frame::current());
                    keep.wrote.lock().unwrap().push(owned.clone());
                    keep.held.lock().unwrap().push(owned.clone());
                    (va, Entry::new(AsKind::Blas, owned, 1, false, 1))
                })
                .collect();
            self.m.insert_blas_entries(entries, false);
            rt::barrier(&self.m.b.dev, cb);
            self.m.mark_ran(cb, scratch, keep);
        });
        drop(keep);
    }

    fn at(&self, va: u64) -> Arc<Owned> {
        self.m.as_map.read().unwrap()[&va].accel.clone()
    }

    fn held_live(&self) -> (u64, u64) {
        let of = |f: fn(&rt::SlabFill) -> u64| {
            rt::slab_fills(&self.m.b.dev).iter().map(f).sum::<u64>() / MB
        };
        (of(|s| s.cap), of(|s| s.used))
    }

    /// Lets what was replaced go: the grace, the pins, the card's epoch.
    fn settle(&self) {
        crate::frame::pass_for_test(8);
        self.m.defer_accel(None);
        // The drop thread's and the retire queue's turn.
        std::thread::sleep(std::time::Duration::from_millis(20));
        let h = self.m.b.submit.handle();
        let at = h.submitted();
        assert!(h.wait_epoch(at, 10_000_000_000).unwrap());
        self.m.b.submit.retire().reached(at);
    }
}

fn va(n: u64) -> u64 {
    0x4_0000_0000 + n * 0x1_0000
}

/// The map takes a copy only once the card has made it, and not when the
/// original was written, replaced or freed since, nor from a recording that
/// never ran.
#[test]
fn gpu_a_blas_copy_is_named_only_once_the_card_made_it() {
    if !in_vk_with(&[("VICTORY_VK_HW_RT", "1")]) {
        return;
    }
    let r = Rig::new(256);
    let vas: Vec<u64> = (0..5).map(va).collect();
    r.build(&vas, true);
    // One whose build is only recorded, in a list given up.
    r.build(&[va(9)], false);
    crate::frame::pass_for_test(MOVE_IDLE_FRAMES);
    let now = crate::frame::current();
    {
        let map = r.m.as_map.read().unwrap();
        assert!(vas.iter().all(|v| map[v].movable(now)));
        assert!(!map[&va(9)].movable(now), "the card never built it");
    }

    let copy = |run: bool| {
        r.list(run, |cb, keep| {
            let mut moves = keep.moves.lock().unwrap();
            for &va in &vas {
                let src = r.at(va);
                assert!(src.writes.take());
                let stamp = src.writes.begin_copy().unwrap();
                let dst = rt::clone_blas_batch(&r.m.b.dev, cb, &[src.accel().unwrap()], &[])
                    .unwrap()
                    .remove(0)
                    .unwrap();
                moves.push(Move {
                    va,
                    src,
                    dst: Owned::new(r.m.b, dst),
                    stamp,
                    compaction: false,
                });
            }
            drop(moves);
            let mut s = keep.scratch.lock().unwrap();
            r.m.mark_ran(cb, s.as_mut().unwrap(), keep);
        })
    };
    let before: Vec<Arc<Owned>> = vas.iter().map(|&v| r.at(v)).collect();
    let same = |i: usize| Arc::ptr_eq(&r.at(vas[i]), &before[i]);

    // Never submitted: nothing changes, and the originals may move again.
    drop(copy(false));
    assert!((0..5).all(same));
    assert!(before.iter().all(|o| !o.writes.taken()));

    let keep = copy(true);
    assert!((0..5).all(same), "a list recorded now names the originals");
    // Meanwhile: 1 is to be built in place (refused, a new one is built),
    // 2 is a title copy's source, 3 is freed, 4 is built anew.
    assert!(!before[1].writes.write_in_place(now));
    r.m.as_map
        .write()
        .unwrap()
        .get_mut(&vas[2])
        .unwrap()
        .aliased = true;
    r.m.title_memory_freed(vas[3], 0x100);
    r.build(&[vas[4]], true);
    let anew = r.at(vas[4]);
    let generation = r.m.blas_gen.load(Ordering::Relaxed);
    drop(keep);
    assert!(!same(0), "the copy took its place");
    assert!(r.at(vas[0]).writes.stamp().is_some());
    assert!(same(1) && same(2));
    assert!(!r.m.as_map.read().unwrap().contains_key(&vas[3]));
    assert!(Arc::ptr_eq(&r.at(vas[4]), &anew));
    assert_eq!(r.m.blas_gen.load(Ordering::Relaxed), generation + 1);
    let (table, _) = r.m.remap_for_tlas().unwrap();
    assert_eq!(table.lookup(vas[0]), Some(r.at(vas[0]).address()));
    assert_eq!(table.lookup(vas[1]), Some(before[1].address()));
    r.settle();
    vvl_clean();
}

/// A cutscene's BLASes come and go around the city's: the manager's own
/// passes give their slabs back while the title's lists go on.
#[test]
fn gpu_the_defrag_empties_a_cutscenes_slabs() {
    if !in_vk_with(&[("VICTORY_VK_HW_RT", "1")]) {
        return;
    }
    let r = Rig::new(8_000);
    // The city's one in eight.
    let all: Vec<u64> = (0..1200).map(va).collect();
    for batch in all.chunks(100) {
        r.build(batch, true);
    }
    // A TLAS build's pins, as every frame has.
    let pins = r.m.remap_for_tlas();
    drop(pins);
    for (i, &v) in all.iter().enumerate() {
        if i % 8 != 0 {
            r.m.title_memory_freed(v, 0x100);
        }
    }
    drop(r.m.remap_for_tlas());
    let (held0, _) = r.held_live();
    let mut frames = 0;
    while frames < 600 {
        drop(r.list(true, |cb, keep| r.own_work(cb, keep)));
        drop(r.m.remap_for_tlas());
        r.settle();
        frames += 8;
    }
    let (held, live) = r.held_live();
    eprintln!("gpu_the_defrag: held {held0} -> {held} MB, live {live} MB");
    assert!(
        held0 > 4 * live,
        "the holes a cutscene leaves: {held0} MB for {live}"
    );
    assert!(held < live + 80, "{held} MB held for {live}");
    let map = r.m.as_map.read().unwrap();
    assert_eq!(map.len(), all.len() / 8);
    drop(map);
    vvl_clean();
}
