//! vk-page-bind-opt: a golden digest of everything the page table answers
//! over a long random stream of operations. The digest was taken from the
//! hash-map `Inner` (local/vk-main e395f97c3) before the dense bind tables
//! replaced it, so the dense tables are checked to answer exactly as the
//! maps did: every bind, in order, every return value and every counter.
//!
//! The stream mixes backings the dense table holds (`block < 2^16`,
//! `page < 2^12`) with ones only its hash fallback holds, recycles freed
//! backings (as the backend's free list does), replaces live backings, and
//! remaps a few addresses often enough to park and unpark backings.

use crate::page::{Backing, Bind, PageTable};
use crate::{PAGE, PhysPage, Range, SectionId};

const A: u64 = 1 << 34;
const W: Range = Range::new(A, 1 << 30);

/// FNV-1a over the `Debug` text of each answer.
struct Digest(u64);

impl Digest {
    fn add(&mut self, what: &str, v: &impl std::fmt::Debug) {
        for b in what.bytes().chain(format!("{v:?}").bytes()) {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self, m: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % m
    }
}

/// What a stream exercised (kept out of the digest).
#[derive(Debug, Default)]
struct Seen {
    /// Binds of a parking page to a backing, and back to zero.
    park: u32,
    unpark: u32,
    /// Binds to a backing inside / outside the dense table's reach.
    dense: u32,
    fallback: u32,
    give_back: u32,
    replace: u32,
}

impl Seen {
    fn binds(&mut self, binds: &[Bind]) {
        for b in binds {
            match (b.va >= W.end, b.to) {
                (true, Some(_)) => self.park += 1,
                (true, None) => self.unpark += 1,
                _ => {}
            }
            match b.to {
                Some(k) if k.block < 1 << 16 && k.page < 1 << 12 => self.dense += 1,
                Some(_) => self.fallback += 1,
                None => {}
            }
        }
    }
}

/// Runs the stream and returns its digest.
fn run(seed: u64, steps: u32, seen: &mut Seen) -> u64 {
    let t = PageTable::new(W);
    let mut d = Digest(0xcbf2_9ce4_8422_2325);
    let mut r = Rng(seed);
    let mut free: Vec<Backing> = Vec::new();
    let mut fresh = 0u32;
    let mut new_backing = |r: &mut Rng, free: &mut Vec<Backing>| -> Backing {
        if !free.is_empty() && r.next(3) != 0 {
            let at = r.next(free.len() as u64) as usize;
            return free.swap_remove(at);
        }
        fresh += 1;
        match r.next(4) {
            // The fallback: outside the dense table's reach.
            0 => Backing {
                block: (1 << 20) + fresh,
                page: r.next(1 << 20) as u32,
            },
            1 => Backing {
                block: fresh % 7,
                page: (1 << 12) + fresh,
            },
            // Dense, as the sparse pool hands them out (64 pages a block).
            _ => Backing {
                block: fresh / 64,
                page: fresh % 64,
            },
        }
    };
    for step in 0..steps {
        let va = A + r.next(24) * PAGE;
        let ph = PhysPage {
            section: SectionId(1 + r.next(3) as u32),
            page: r.next(12) as u32,
        };
        match r.next(20) {
            0..=4 => d.add("map", &t.map(va, ph)),
            5 | 6 => d.add("unmap", &t.unmap(va)),
            7 => {
                t.name(Range::new(va, 1 + r.next(3 * PAGE)));
            }
            8 => {
                let range = Range::new(va, 1 + r.next(2 * PAGE));
                if r.next(2) == 0 {
                    t.pin(range);
                    t.unpin(range);
                } else {
                    t.pin(range);
                }
            }
            9 | 10 => {
                let n = t.take_newly_named(step);
                d.add("take", &n);
                let batch = r.next(2) == 0;
                let entries: Vec<(PhysPage, Backing)> = n
                    .back
                    .iter()
                    .map(|&q| (q, new_backing(&mut r, &mut free)))
                    .collect();
                if batch {
                    t.set_backings_many(&entries, |q, b, ok| {
                        d.add("many", &(q, b, ok));
                        if !ok {
                            free.push(b);
                        }
                    });
                } else {
                    for (q, b) in entries {
                        let ok = t.set_backing(q, b);
                        d.add("set", &ok);
                        if !ok {
                            free.push(b);
                        }
                    }
                }
            }
            11 => {
                // Replace a live backing (the old one is the caller's to free).
                if let Some(old) = t.backing(ph) {
                    let b = new_backing(&mut r, &mut free);
                    seen.replace += 1;
                    d.add("replace", &t.set_backing(ph, b));
                    if old != b {
                        free.push(old);
                    }
                }
            }
            12 => {
                let mut pages = t.parked_pages();
                pages.sort_unstable();
                d.add("parked", &pages);
                for q in pages {
                    if r.next(2) == 0 {
                        let got = t.give_back(q);
                        d.add("give_back", &got);
                        seen.give_back += u32::from(got.is_some());
                        free.extend(got);
                    }
                }
            }
            13 | 14 => {
                let gone = t.clear_backing(&[ph]);
                d.add("clear", &gone);
                free.extend(gone.iter().map(|g| g.1));
            }
            15 => {
                if r.next(6) == 0 {
                    let gone = t.drop_section(ph.section);
                    d.add("drop", &gone);
                    free.extend(gone.iter().map(|g| g.1));
                }
            }
            16 => {
                let cold = t.cold(step, r.next(4) as u32, 1 + r.next(8) as usize);
                d.add("cold", &cold);
                let gone = t.clear_backing(&cold);
                d.add("clear cold", &gone);
                free.extend(gone.iter().map(|g| g.1));
            }
            17 => {
                d.add("orphans", &t.orphans());
                d.add("counters", &t.counters());
                // (The alias offsets follow the map's order: left out.)
                let (snap, _) = t.backed_snapshot();
                let mut snap: Vec<_> = snap.iter().map(|&(q, age, _, n)| (q, age, n)).collect();
                snap.sort_unstable();
                d.add("snapshot", &snap);
            }
            18 => {
                d.add("aliases", &t.aliases(ph));
                d.add("backing", &t.backing(ph));
                d.add("backings", &t.backings(&[ph]));
            }
            _ => {
                let range = Range::new(va, PAGE);
                let got = t.take_binds_resolving(&[range]);
                seen.binds(&got.0);
                d.add("resolving", &got);
            }
        }
        if r.next(3) == 0 {
            let binds = t.take_binds();
            seen.binds(&binds);
            d.add("binds", &binds);
        }
    }
    let binds = t.take_binds();
    seen.binds(&binds);
    d.add("final binds", &binds);
    d.add("final orphans", &t.orphans());
    d.add("final counters", &t.counters());
    d.0
}

/// The digests of the hash-map `Inner` (e395f97c3) for these streams, taken
/// again when `cold` began to hand out the longest idle pages before whole cold
/// blocks (the stream clears the backing of what `cold` returns; nothing else
/// had changed). Before: `756c_b964_f14b_8d20`, `b086_a17c_be24_f085`.
#[test]
#[ignore = "slow golden digest (120k steps); run in release with --ignored"]
fn page_table_answers_match_the_hash_map_inner() {
    let mut seen = Seen::default();
    let got: Vec<u64> = [
        (0x9E37_79B9_7F4A_7C15, 60_000),
        (0x2545_F491_4F6C_DD1D, 60_000),
    ]
    .iter()
    .map(|&(seed, steps)| run(seed, steps, &mut seen))
    .collect();
    println!("digests: {got:#x?}, {seen:?}");
    // The streams reach every path of the bind tables.
    assert!(
        seen.park > 100
            && seen.unpark > 100
            && seen.dense > 1000
            && seen.fallback > 1000
            && seen.give_back > 10
            && seen.replace > 100,
        "{seen:?}"
    );
    assert_eq!(got, GOLDEN);
}

const GOLDEN: [u64; 2] = [0xddd4_c1a5_561a_bec9, 0x6097_e884_be2f_9f13];
