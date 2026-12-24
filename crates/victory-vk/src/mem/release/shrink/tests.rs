use std::collections::HashSet;

use victory_mem::{ArenaId, Class, Home, Kind, Range, SectionId};

use super::*;
use crate::mem::release::tests::{RING, Rig, pattern, recorded, same};
use crate::testkit::Kit;

/// What [`card`] says in a test: `(per mille of the budget, bytes over)`.
pub(super) static CARD: Mutex<Option<(u64, u64)>> = Mutex::new(None);

const MB: u64 = 1 << 20;

#[test]
fn vk_cpu_shrink_takes_more_the_shorter_the_card_is() {
    let r = |fill, over| rule(fill, over, 200 * MB, 30);
    assert_eq!(r(890, 0), None, "the card has room");
    let normal = r(920, 100 * MB).unwrap();
    assert_eq!((normal.frames, normal.thin, normal.limit), (600, 0, 1600));
    assert!(normal.spare_recalled);
    let high = r(970, 100 * MB).unwrap();
    assert_eq!((high.frames, high.thin), (120, 8));
    let over = r(1032, 4096 * MB).unwrap();
    assert_eq!((over.frames, over.thin), (30, 16));
    assert_eq!(over.limit as u64, SCAN_MAX / PAGE);
    assert!(!over.spare_recalled);
    // Thinning frees nothing at once: not past 512 MiB of free backings.
    assert_eq!(over.thin_limit as u64, 312 * MB / PAGE);
    assert_eq!(rule(1032, MB, 600 * MB, 30).unwrap().thin_limit, 0);
}

/// `SparsePool`'s blocks and free lists alone: the fullest block's backings
/// first, whole empty blocks freed down to a cushion.
#[derive(Default)]
struct Blocks {
    free: Vec<Option<Vec<u32>>>,
}

impl Blocks {
    const N: usize = 64;

    fn back(&mut self) -> Backing {
        let at = (0..self.free.len())
            .filter(|&i| self.free[i].as_ref().is_some_and(|f| !f.is_empty()))
            .min_by_key(|&i| self.free[i].as_ref().unwrap().len());
        let at = at.unwrap_or_else(|| {
            let all = Some((0..Self::N as u32).rev().collect());
            match self.free.iter().position(Option::is_none) {
                Some(i) => {
                    self.free[i] = all;
                    i
                }
                None => {
                    self.free.push(all);
                    self.free.len() - 1
                }
            }
        });
        Backing {
            block: at as u32,
            page: self.free[at].as_mut().unwrap().pop().unwrap(),
        }
    }

    fn reclaim(&mut self, freed: &[(PhysPage, Backing)], cushion: usize) {
        for (_, b) in freed {
            self.free[b.block as usize].as_mut().unwrap().push(b.page);
        }
        for i in 0..self.free.len() {
            let empty = self.free[i].as_ref().is_some_and(|f| f.len() == Self::N);
            if empty && self.free_pages() >= Self::N + cushion {
                self.free[i] = None;
            }
        }
    }

    fn free_pages(&self) -> usize {
        self.free.iter().flatten().map(Vec::len).sum()
    }

    fn held_mb(&self) -> u64 {
        (self.free.iter().flatten().count() * Self::N) as u64 * PAGE / MB
    }
}

/// The playtest's course, an eighth its size: a city that names 1,000 of its
/// 4,500 pages in every frame, another one of them each frame; a cutscene
/// that names 4,500 of its own meanwhile; and the city again. `(MB after the
/// city, at the cutscene's peak, 2,000 frames after it, and MB backed in those)`, with the
/// reclaim's
/// refill alone or with the shrink, the card short from the cutscene on.
fn city_cutscene_city(shrink: bool) -> [u64; 4] {
    const A: u64 = 1 << 34;
    let window = Range::new(A, 1 << 30);
    let e = Engine::new(window);
    e.edit_ranges(|t| {
        t.insert(
            window,
            Home {
                class: Class::Section,
                kind: Kind::CardOnly,
                arena: ArenaId(1),
                offset: 0,
            },
        )
        .unwrap()
    });
    let phys = |n: u64| PhysPage {
        section: SectionId(7),
        page: n as u32,
    };
    let page = |n: u64| Range::new(A + n * PAGE, 4);
    for n in 0..9000 {
        e.map(A + n * PAGE, phys(n));
    }
    let mut x = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 20) % n
    };
    let mut near: VecDeque<u64> = (0..1000).map(|_| rnd(4500)).collect();
    let mut blocks = Blocks::default();
    let mut scan = Scan {
        pages: VecDeque::new(),
        frame: 0,
        frames: 0,
        chunk: 0,
    };
    let (city, cut) = (3000u32, 200u32);
    let reserve = (16 * MB / PAGE) as usize;
    let mut out = [0; 4];
    for f in 1..=city + cut + 2000 {
        near.pop_front();
        near.push_back(rnd(4500));
        let mut named: Vec<Range> = near.iter().copied().map(page).collect();
        if (city..city + cut).contains(&f) {
            let at = 4500 + u64::from((f - city) / 4) * 90;
            named.extend((at..at + 90).map(page));
        }
        let plan = e.begin_submission(f, &named);
        let mut freed = plan.free;
        // `reclaim_cold`: over the high mark a dry free list is refilled,
        // and only then.
        if f > city && f % 15 == 0 && blocks.free_pages() < reserve {
            let want = 2 * reserve - blocks.free_pages();
            freed.extend(e.reclaim_sections(f, 30, want).0);
        } else if shrink && f > city {
            if scan.pages.is_empty() && f % 15 == 0 {
                let over = blocks.held_mb().saturating_sub(out[0] / 2) * MB;
                let free = blocks.free_pages() as u64 * PAGE;
                if let Some(r) = rule(1020, over, free, 30) {
                    scan.look(&e, f, r);
                }
            }
            freed.extend(scan.take(&e, f));
        }
        let backed: Vec<_> = plan.back.iter().map(|&p| (p, blocks.back())).collect();
        if f >= city + cut {
            out[3] += backed.len() as u64;
        }
        e.backed_many(&backed);
        e.take_binds();
        blocks.reclaim(&freed, 0);
        if f == city {
            out[0] = blocks.held_mb();
        }
        out[1] = out[1].max(blocks.held_mb());
    }
    // Every page named in the last frame is backed, each by its own backing.
    let now: HashSet<u64> = near.into_iter().collect();
    let at: HashSet<Backing> = now
        .iter()
        .map(|&n| e.pages.backing(phys(n)).unwrap())
        .collect();
    assert_eq!(at.len(), now.len());
    out[2] = blocks.held_mb();
    out[3] = out[3] * PAGE / MB;
    out
}

#[test]
fn vk_cpu_shrink_undoes_the_cutscenes_ratchet() {
    let [city, peak, after, backed] = city_cutscene_city(false);
    eprintln!("refill alone: city {city} MB, peak {peak}, after {after}, {backed} MB backed");
    let [city, peak, less, backed] = city_cutscene_city(true);
    eprintln!("shrink: city {city} MB, peak {peak}, after {less}, {backed} MB backed");
    assert!(after > city * 9 / 10, "{after} MB kept without the shrink");
    assert!(less < after * 2 / 3, "{less} of {after} MB");
}

/// The release's own path on the card: a cutscene's cold pages leave the
/// pool in whole blocks, a page still in use keeps its bytes, and one that
/// comes back has its bytes again.
#[test]
fn vk_gpu_shrink_gives_cold_blocks_back_to_the_driver() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            *CARD.lock().unwrap_or_else(PoisonError::into_inner) = None;
        }
    }
    let Some(k) = Kit::for_test() else { return };
    // 384 MiB, 96 blocks.
    const PAGES: u64 = 6144;
    let rig = Rig::new(k, 31, RING, false);
    let _reset = Reset;
    let held = |rig: &Rig| rig.pool.lock().unwrap().bytes();
    let before = held(&rig).0;
    // The odd ones, but for the city's, are a section of the cutscene's.
    let scene = SectionId(9031);
    let city_page = |i: u64| i % 97 == 0;
    for i in 0..PAGES {
        if i % 2 == 0 || city_page(i) {
            rig.page_at(i, i as u32, (i % 250) as u8);
        } else {
            let p = PhysPage {
                section: scene,
                page: i as u32,
            };
            rig.bytes.put(p, pattern(1, PAGE as usize));
            rig.engine.map(rig.va(i), p);
        }
    }
    // One page in 97 is the city's, named in every release.
    let city: Vec<Range> = (0..PAGES)
        .step_by(97)
        .map(|i| Range::new(rig.va(i), 0x40))
        .collect();
    let city = recorded(&city, &[]);
    let release = |lists: &[&crate::list::Recorded]| {
        let r = rig.release(lists);
        rig.staging.recycle(r.epoch);
        rig.retire_through(r.epoch);
        r
    };
    for at in (0..PAGES).step_by(1024) {
        let all = Range::new(rig.va(at), 1024 * PAGE);
        release(&[&city, &recorded(&[all], &[])]);
    }
    let peak = held(&rig).0;
    assert!(peak - before >= (PAGES - 64) * PAGE - 16 * MB);
    // The title frees it: free backings all over the blocks, over the
    // reserve, so the reclaim itself never runs.
    rig.engine.drop_section(scene);
    release(&[&city]);
    release(&[&city]);
    let (start, free) = held(&rig);
    assert!(free > 128 * MB, "{} MB free", free / MB);
    let usage = crate::mem::usage(&k.dev).device_usage;

    // With room on the card nothing goes, however cold.
    *CARD.lock().unwrap() = Some((800, 0));
    for _ in 0..60 {
        release(&[&city]);
    }
    assert_eq!(held(&rig).0, start);
    // 3 % over the budget.
    *CARD.lock().unwrap() = Some((1030, 512 * MB));
    let mut frames = 0;
    while frames < 1500 && held(&rig).0 > before + 160 * MB {
        release(&[&city]);
        frames += 1;
        if frames % 20 == 0 {
            // Scans are a quarter of a second apart.
            std::thread::sleep(std::time::Duration::from_millis(60));
        }
    }
    let (end, end_free) = held(&rig);
    let back = usage.saturating_sub(crate::mem::usage(&k.dev).device_usage);
    eprintln!(
        "vk_gpu_shrink: {} MB held ({} free) -> {} MB ({} free) in {frames} releases, {} MB back \
         to the driver; {}",
        start / MB,
        free / MB,
        end / MB,
        end_free / MB,
        back / MB,
        take_report()
    );
    // What is left is the free list's cushion (the test card has room).
    assert!(end <= before + 160 * MB && start - end >= 200 * MB);
    assert!(back + 16 * MB >= start - end, "the driver has them");
    for i in [0, 97, 97 * 40] {
        let want = pattern((i % 250) as u8, PAGE as usize);
        same(&rig.pool_read(rig.va(i), PAGE), &want, "a page in use");
    }
    // A page the pool gave up comes back.
    let gone = (0..PAGES)
        .step_by(2)
        .find(|&i| rig.engine.pages.backing(rig.phys(i as u32)).is_none())
        .expect("a page was given up");
    release(&[&recorded(&[Range::new(rig.va(gone), 0x40)], &[])]);
    let want = pattern((gone % 250) as u8, PAGE as usize);
    same(
        &rig.pool_read(rig.va(gone), PAGE),
        &want,
        "a page that came back",
    );
    rig.finish();
}
