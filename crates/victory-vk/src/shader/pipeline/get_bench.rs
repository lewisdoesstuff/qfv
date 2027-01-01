//! What [`CompilePool::get`] costs a recording. Prints; asserts nothing about
//! time.

use std::sync::Barrier;

use ash::vk::Handle;

use super::*;
use crate::testkit::Kit;

const PIPELINES: u64 = 3000;
/// Pipelines a thread asks for in a frame, each once.
const ASKED: usize = 400;

#[test]
fn vk_gpu_p99_bench_pool_get() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let dir = std::env::temp_dir().join(format!("vk-pool-get-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let heap = crate::desc::Heap::new(dev, 1024).unwrap();
    let samplers = crate::desc::SamplerHeap::new(dev, 16, &dir).unwrap();
    let sets = (heap.set_layout, samplers.set_layout);
    let layouts = Layouts::new(dev, sets.0, sets.1, heap.root_views.set_layout);
    let layouts = Arc::new(layouts);
    let cache = Arc::new(Cache::open(&dir).unwrap());
    let pool = CompilePool::new(dev, layouts.clone(), cache, 1).unwrap();
    let sh = &pool.shared;
    // (No pipelines of the driver's: nothing binds them.)
    let fake = |n: u64| Pipeline {
        pipeline: vk::Pipeline::from_raw(n + 1),
        layout: vk::PipelineLayout::from_raw(7),
        bind_point: vk::PipelineBindPoint::GRAPHICS,
        optimised: true,
        push: [StagePush::default(); 6],
        push_bytes: 64,
        robust: false,
        strip_cut: false,
        uav_writes: false,
        has_dynamic_stride: false,
        uses_ray_query: false,
    };
    let ids: Vec<u64> = (0..PIPELINES).map(|_| sh.new_ticket().unwrap()).collect();
    for &id in &ids {
        sh.publish_live(id, fake(id), None);
    }
    for (what, cold) in [("in the caches", false), ("after 8 MB of others", true)] {
        for threads in [1usize, 6] {
            let gate = Barrier::new(threads);
            let one = |me: usize| {
                let mut other = vec![1u8; 8 << 20];
                let mut s = me as u64 * 0x9E37_79B9 + 1;
                let mut all = Vec::new();
                for frame in 1..=300u64 {
                    // The first of them in no order, the same for each thread.
                    let mine: Vec<Ticket> = (0..ASKED)
                        .map(|i| {
                            s ^= s << 13;
                            s ^= s >> 7;
                            s ^= s << 17;
                            Ticket(ids[(i * 7 + (s % 5) as usize * 7) % ids.len()])
                        })
                        .collect();
                    if cold {
                        for b in other.iter_mut().step_by(64) {
                            *b = b.wrapping_add(1);
                        }
                    }
                    if gate.wait().is_leader() {
                        sh.frame.store(frame, Ordering::Release);
                    }
                    gate.wait();
                    let t = Instant::now();
                    for &t in &mine {
                        std::hint::black_box(pool.get(std::hint::black_box(t)));
                    }
                    all.push(t.elapsed().as_nanos() as f64 / ASKED as f64);
                }
                std::hint::black_box(&other);
                all.sort_unstable_by(f64::total_cmp);
                // (The machine has other work: the median tells of that.)
                all[all.len() / 10]
            };
            let ns = std::thread::scope(|s| {
                let one = &one;
                let all: Vec<_> = (0..threads).map(|i| s.spawn(move || one(i))).collect();
                all.into_iter().map(|t| t.join().unwrap()).sum::<f64>() / threads as f64
            });
            eprintln!("get, {what}, on {threads}: {ns:.0} ns");
        }
    }
    for &id in &ids {
        sh.slot(id).unwrap().made.take();
    }
    pool.destroy(dev);
    Arc::into_inner(layouts).unwrap().destroy(dev);
    heap.destroy(dev);
    samplers.destroy(dev);
    let _ = std::fs::remove_dir_all(&dir);
}
