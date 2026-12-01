//! Re-audit (2026-11-29, reaudit-parked-2026-11-29.md §2.2): what a slot
//! written in dynamic slots costs per record, with and without SLOT_VIEW's
//! entries (`entries::made_over` in `keep`) and PORT_CBV=aligned's rows
//! (`set_cbv_rows`, a dword in a mapped upload buffer, written by the fill
//! loop and again by `keep`). Run 710 against 692: the table fill went
//! 10.6 -> 14.1 us (+~0.5 us a record) with SLOT_VIEW=1 + PORT_CBV=aligned.
//! Ignored; run once per env (`VICTORY_SLOT_VIEW`, `VICTORY_PORT_CBV`):
//! `... fill_bench --ignored --nocapture --test-threads=1`.

use super::HostHeap;

#[test]
#[ignore]
fn gpu_fill_bench() {
    const SLOTS: u32 = 6 * 4096;
    let Some(heap) = HostHeap::new(false, 1 << 16) else {
        return; // no host GPU
    };
    let buffers: Vec<crate::descriptor::This> = (0..256)
        .map(|_| crate::resource::test_buffer(65536))
        .collect();
    // Records of buffer views (as the ring's placed views), read back as views.
    let mut staging = vec![[0u8; 32]; 256];
    let views: Vec<crate::descriptor::View> = (0..256)
        .filter_map(|i| {
            let at = staging[i].as_mut_ptr() as u64;
            crate::descriptor::create_srv(std::ptr::null(), buffers[i], std::ptr::null(), at);
            crate::descriptor::view(at)
        })
        .collect();
    assert!(!views.is_empty());
    let rounds = 20u32;
    // ns a record per thread; each thread its own slots (its own lists' dynamic runs).
    let time = |threads: u32, step: &(dyn Fn(u32, u32) + Sync)| -> f64 {
        let total: f64 = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .map(|t| {
                    scope.spawn(move || {
                        let per = SLOTS / threads;
                        let began = std::time::Instant::now();
                        for round in 0..rounds {
                            for i in 0..per {
                                step(t * per + i, round + i);
                            }
                        }
                        began.elapsed().as_nanos() as f64
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).sum()
        });
        total / f64::from(rounds * SLOTS)
    };
    let n = views.len() as u32;
    type Step<'a> = (&'a str, Box<dyn Fn(u32, u32) + Sync + 'a>);
    let steps: Vec<Step> = vec![
        (
            "make_at, a buffer view (fill loop's view)",
            Box::new(|s, r| heap.make_at(s, &views[(r % n) as usize])),
        ),
        (
            "set_cbv_rows(0) (fill loop, aligned)",
            Box::new(|s, _| heap.set_cbv_rows(s, 0)),
        ),
        ("keep(None)", Box::new(|s, _| heap.keep(s, None))),
        (
            "entries::made_over",
            Box::new(|s, _| super::entries::made_over(heap.id, s)),
        ),
        (
            "fill record as the loop does it (rows + make_at)",
            Box::new(|s, r| {
                heap.set_cbv_rows(s, 0);
                heap.make_at(s, &views[(r % n) as usize]);
            }),
        ),
    ];
    println!(
        "fill_bench: ns a record per thread (SLOT_VIEW entries {}, PORT_CBV aligned rows {})",
        heap.entries.is_some(),
        heap.cbv_rows.is_some()
    );
    for (name, step) in &steps {
        let [a, b, c] = [1, 4, 6].map(|t| time(t, step.as_ref()));
        println!("  {name:52} 1 thr {a:7.1}   4 thr {b:7.1}   6 thr {c:7.1}");
    }
    drop(staging);
}
