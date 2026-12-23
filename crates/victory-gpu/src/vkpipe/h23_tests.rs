use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::{Bound, BoundKey, RecentTicket};
use victory_vk::shader::pipeline::Ticket;

fn bound(colors: &[u32], depth: u32, samples: u32, rects: bool) -> Bound {
    Bound::new(colors, depth, samples).with_rects(rects)
}

// H23: the lock-free key gives equal words exactly when the bounds the
// `tickets` map is keyed by are equal (trailing empty slots, sample count
// 0 and 1, more than 8 slots, the rectangle flag).
#[test]
fn vk_cpu_h23_bound_words_are_equal_exactly_when_bounds_are() {
    let cases: Vec<(Vec<u32>, u32, u32, bool)> = vec![
        (vec![], 0, 0, false),
        (vec![], 0, 1, false),
        (vec![0], 0, 1, false),
        (vec![0, 0, 0], 0, 1, false),
        (vec![28], 0, 1, false),
        (vec![28, 0], 0, 1, false),
        (vec![28, 0, 0, 0, 0, 0, 0, 0], 0, 1, false),
        (vec![28, 0, 0, 0, 0, 0, 0, 0, 5], 0, 1, false),
        (vec![28, 0, 0, 0, 0, 0, 0, 0, 0], 0, 1, false),
        (vec![0, 28], 0, 1, false),
        (vec![28, 10], 0, 1, false),
        (vec![28, 10], 40, 1, false),
        (vec![28, 10], 40, 4, false),
        (vec![28, 10], 40, 4, true),
        (vec![10, 28], 40, 4, true),
        (vec![1, 2, 3, 4, 5, 6, 7, 8], 45, 8, false),
        (vec![1, 2, 3, 4, 5, 6, 7, 8, 9], 45, 8, false),
        (vec![1, 2, 3, 4, 5, 6, 7, 0], 45, 8, false),
    ];
    for a in &cases {
        for b in &cases {
            let ba = bound(&a.0, a.1, a.2, a.3);
            let bb = bound(&b.0, b.1, b.2, b.3);
            let wa = Bound::key_words(&a.0, a.1, a.2, a.3);
            let wb = Bound::key_words(&b.0, b.1, b.2, b.3);
            assert_eq!(ba == bb, wa == wb, "{a:?} against {b:?}");
        }
    }
}

#[test]
fn vk_cpu_h23_recent_ticket_gives_only_the_pair_it_keeps() {
    let r = RecentTicket::default();
    let k1 = Bound::key_words(&[28], 40, 1, false);
    let k2 = Bound::key_words(&[28], 40, 4, false);
    assert_eq!(r.get(&k1), None, "empty");
    r.put(&k1, Ticket(7));
    assert_eq!(r.get(&k1), Some(Ticket(7)));
    assert_eq!(r.get(&k2), None);
    r.put(&k1, Ticket(7));
    r.put(&k2, Ticket(9));
    assert_eq!(r.get(&k1), None, "replaced");
    assert_eq!(r.get(&k2), Some(Ticket(9)));
}

// Readers on other threads see either nothing or a pair the writer put,
// never one key with another's ticket (each key's ticket is its first
// word, so a torn read would show as a mismatch).
#[test]
fn vk_cpu_h23_recent_ticket_reads_are_never_torn() {
    let r = Arc::new(RecentTicket::default());
    let stop = Arc::new(AtomicBool::new(false));
    let keys: Vec<BoundKey> = (1..=16u32)
        .map(|i| Bound::key_words(&[i, i + 1, i + 2], i * 3, 1 + (i % 4), i % 2 == 0))
        .collect();
    let readers: Vec<_> = (0..3)
        .map(|_| {
            let (r, stop, keys) = (r.clone(), stop.clone(), keys.clone());
            std::thread::spawn(move || {
                let mut hits = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    for k in &keys {
                        if let Some(t) = r.get(k) {
                            assert_eq!(t, Ticket(u64::from(k[0])), "torn pair");
                            hits += 1;
                        }
                    }
                }
                hits
            })
        })
        .collect();
    for round in 0..20_000usize {
        let k = &keys[round % keys.len()];
        r.put(k, Ticket(u64::from(k[0])));
    }
    stop.store(true, Ordering::Relaxed);
    for h in readers {
        h.join().expect("a reader saw a torn pair");
    }
}

// H23 bench (`--ignored`, release; CPU only): one PSO's ticket for one format set, as a
// draw whose list caches missed asks it, by the lock-free pair against the path before it
// (a `Bound`, the PSO's mutex, the hashed map), on 1 and on 6 threads at once.
#[test]
#[ignore]
fn serial_vk_cpu_h23_bench_recent_ticket() {
    use std::collections::HashMap;
    use std::sync::Mutex;
    let colors = [28u32, 10, 0, 0];
    let (depth, samples) = (40u32, 1u32);
    let map: Mutex<HashMap<Bound, Ticket>> = Mutex::new(HashMap::new());
    map.lock()
        .unwrap()
        .insert(bound(&colors, depth, samples, false), Ticket(5));
    let recent = RecentTicket::default();
    recent.put(&Bound::key_words(&colors, depth, samples, false), Ticket(5));
    let (map, recent) = (Arc::new(map), Arc::new(recent));
    const N: u64 = 2_000_000;
    for threads in [1usize, 6] {
        let run = |locked: bool| {
            let t0 = std::time::Instant::now();
            let hs: Vec<_> = (0..threads)
                .map(|_| {
                    let (map, recent) = (map.clone(), recent.clone());
                    std::thread::spawn(move || {
                        let mut acc = 0u64;
                        for _ in 0..N {
                            let c = std::hint::black_box(&colors);
                            let t = if locked {
                                let b = Bound::new(c, depth, samples).with_rects(false);
                                *map.lock().unwrap().get(&b).unwrap()
                            } else {
                                let w = Bound::key_words(c, depth, samples, false);
                                recent.get(&w).unwrap()
                            };
                            acc = acc.wrapping_add(t.0);
                        }
                        acc
                    })
                })
                .collect();
            for h in hs {
                assert_eq!(h.join().unwrap(), 5 * N);
            }
            t0.elapsed().as_nanos() as f64 / N as f64
        };
        let (locked, free) = (run(true), run(false));
        eprintln!(
            "h23 bench {threads} thread(s): mutex+alloc+hash {locked:.1} ns/ask, lock-free {free:.1} ns/ask (wall per ask per thread)"
        );
    }
}
