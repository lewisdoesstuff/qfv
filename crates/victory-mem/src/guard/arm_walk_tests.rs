//! The arm's walks ([`arm_walk`](super::arm_walk)) against the code they stand
//! in for: two tables driven alike.

use super::arm_walk::Walks;
use super::*;
use crate::SectionId;

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

const OLD: Walks = Walks {
    once: false,
    wide: false,
    merge: false,
};
const PAGES: u32 = 60;

fn pg(n: u32) -> PhysPage {
    PhysPage {
        section: SectionId(1 + n % 3),
        page: n,
    }
}

fn run(page: PhysPage, unit: u32, units: u32) -> PhysRange {
    PhysRange {
        page,
        offset: unit * UNIT,
        len: units * UNIT,
    }
}

fn table(walks: Walks, keep: bool, rest: bool) -> GuardTable {
    let t = GuardTable::new();
    t.force_walks(walks);
    t.force_w28b(true);
    t.force_keep_open(keep);
    // Off, or so long that every recent fault rests until it is off again.
    t.set_card_rest_us(if rest { 1_000_000 } else { 0 });
    t.force_armed_finals(true);
    t
}

/// All there is to know of the pages, but when each was stamped.
fn state(t: &GuardTable) -> Vec<String> {
    let mut inner = t.lock();
    let sets = format!(
        "{:?} {:?} {:?}",
        inner.hot_pages.in_order().to_vec(),
        inner.rest_pages.in_order().to_vec(),
        inner.c
    );
    let page = |n| {
        inner.pages.get(&pg(n)).map_or_else(String::new, |g| {
            format!(
                "{n}: {:?} {} {:?} {:?} {:?} {:?} {} {:?} {:?} {:?}",
                g.protect,
                g.card,
                [g.armed, g.hot, g.probe, g.hashed, g.changed_frame],
                [g.watched, g.rest, g.seq, g.part],
                g.fin.pending,
                g.fin.fin,
                g.hist_sub,
                g.streak,
                g.hist,
                g.age,
            ) + &format!("{:?} {:?}", g.hashes, g.stamp.map(|s| s != 0))
        })
    };
    std::iter::once(sets).chain((0..PAGES).map(page)).collect()
}

/// Random faults, pushes, judges, pre-judges, claims, dropped and backed pages
/// and finals: the same ops, lists and state after every arm, whichever walks a
/// table takes.
#[test]
fn arm_walks_leave_the_table_as_the_old_ones_did() {
    let walk = |once, wide, merge| Walks { once, wide, merge };
    let all = walk(true, true, true);
    let one = [
        walk(true, false, false),
        walk(false, true, false),
        walk(false, false, true),
    ];
    let (mut hot, mut kept_n, mut unkept_n, mut cooled) = (0, 0, 0, 0u64);
    let seeds = if cfg!(debug_assertions) { 6u64 } else { 24u64 };
    for seed in 1..=seeds {
        let new = if seed % 2 == 0 {
            all
        } else {
            one[seed as usize / 2 % 3]
        };
        let (keep, rest) = (seed % 3 != 0, seed % 4 == 1);
        let sides = [table(OLD, keep, rest), table(new, keep, rest)];
        let same = |what: &str, round: u32| {
            assert_eq!(
                state(&sides[0]),
                state(&sides[1]),
                "{what}, seed {seed} round {round} {new:?}"
            );
        };
        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let pages: Vec<_> = (0..PAGES).map(pg).collect();
        sides.iter().for_each(|t| drop(t.after_push(&pages, &[])));
        let mut bytes = vec![0u8; crate::PAGE as usize];
        let mut carry: Vec<PhysRange> = Vec::new();
        let mut hot_units = 0u64;
        for round in 0..260u32 {
            sides
                .iter()
                .for_each(|t| t.set_frame(round / (1 + seed as u32 % 3)));
            if rest && round % 40 == 20 {
                // The rests end, as they would by the clock.
                sides.iter().for_each(|t| t.set_card_rest_us(0));
            } else if rest && round % 40 == 0 {
                sides.iter().for_each(|t| t.set_card_rest_us(1_000_000));
            }
            // The title's stores: some units often, others now and then, and
            // for a while none.
            let quiet = (100..240).contains(&round);
            for n in 0..PAGES {
                for _ in 0..if quiet { 0 } else { 3 } {
                    let u = if rng.chance(80) {
                        (n * 7 + rng.below(3) as u32 * 2) % 16
                    } else {
                        rng.below(16) as u32
                    };
                    if rng.chance(40) {
                        let hit = sides.each_ref().map(|t| t.on_touch(pg(n), u * UNIT, true));
                        assert_eq!(hit[0], hit[1]);
                    }
                }
            }
            match rng.below(12) {
                0 => {
                    let p = [pg(rng.below(u64::from(PAGES)) as u32)];
                    let ops = sides.each_ref().map(|t| t.forget(&p));
                    assert_eq!(ops[0], ops[1]);
                }
                1 => {
                    let p = [pg(rng.below(u64::from(PAGES)) as u32)];
                    let ops = sides.each_ref().map(|t| t.claimed(&p));
                    assert_eq!(ops[0], ops[1]);
                    if rng.chance(70) {
                        sides.iter().for_each(|t| drop(t.finish_fetch(&p)));
                    }
                }
                2 => {
                    let r = [run(pg(rng.below(u64::from(PAGES)) as u32), 2, 5)];
                    let n = sides.each_ref().map(|t| t.mark_final_pending(&r));
                    assert_eq!(n[0], n[1]);
                }
                _ => {}
            }
            // The carry judged: some of it changed.
            let hashed: Vec<_> = (carry.iter())
                .map(|&r| {
                    if rng.chance(4) {
                        return None;
                    }
                    let at = r.offset as usize;
                    if rng.chance(8) {
                        bytes[at] = bytes[at].wrapping_add(1);
                    }
                    Some(GuardTable::hash_run(r, &bytes[at..at + r.len as usize]))
                })
                .collect();
            let verdicts = sides.each_ref().map(|t| t.prejudge_hot(&hashed));
            assert_eq!(verdicts[0], verdicts[1]);
            let (mut kept, mut pushed) = (Vec::new(), Vec::new());
            for (r, v) in carry.iter().zip(&verdicts[0]) {
                if *v == Prejudged::Kept {
                    kept.push(*r);
                } else {
                    pushed.push(*r);
                }
            }
            for n in 0..PAGES {
                if rng.chance(30) {
                    let u = rng.below(16) as u32;
                    pushed.push(run(pg(n), u, 1 + rng.below(u64::from(16 - u)) as u32));
                }
            }
            pushed.sort_unstable_by_key(|r| (r.page, r.offset));
            // Nobody hands these over, but the answer is the same.
            match rng.below(25) {
                0 => kept.reverse(),
                1 if kept.len() > 4 => kept.swap(0, 3),
                2 => kept.iter_mut().step_by(5).for_each(|r| r.len -= 8),
                3 => kept.extend_from_within(..kept.len() / 3),
                _ => {}
            }
            // Now and then a hot page is backed again.
            let backed: Vec<_> = (0..PAGES).filter(|_| rng.chance(1)).map(pg).collect();
            let got = sides
                .each_ref()
                .map(|t| t.after_push_kept(&backed, &pushed, &kept));
            assert_eq!(got[0], got[1], "seed {seed} round {round} {new:?}");
            // (The lists tell at once; the rest within a few rounds.)
            if round % 6 == 0 {
                same("after the arm", round);
            }
            let hashed: Vec<_> = (pushed.iter())
                .map(|&r| {
                    let at = r.offset as usize;
                    Some(GuardTable::hash_run(r, &bytes[at..at + r.len as usize]))
                })
                .collect();
            let verdicts = sides.each_ref().map(|t| {
                let mut v = Vec::new();
                t.judge_prehashed_opt(&hashed, &mut v);
                v
            });
            assert_eq!(verdicts[0], verdicts[1]);
            let [(_, next, unkept), _] = got;
            hot += next.len();
            kept_n += kept.len();
            unkept_n += unkept.len();
            let units = sides[0].counters().hot_units;
            cooled += if quiet {
                hot_units.saturating_sub(units)
            } else {
                0
            };
            hot_units = units;
            carry = next;
        }
        same("at the end", 260);
    }
    let scale = if cfg!(debug_assertions) { 4 } else { 1 };
    assert!(
        hot > 50_000 / scale && kept_n > 20_000 / scale,
        "{hot} hot, {kept_n} kept"
    );
    assert!(
        unkept_n > 500 / scale && cooled > 1000 / scale as u64,
        "{unkept_n}, {cooled}"
    );
}

/// Pages that come, go and come back between two looks: the sorted pages are
/// the set's.
#[test]
fn a_mended_page_list_is_the_sorted_set() {
    let mut rng = Rng(77);
    let mut s = SortedPageSet {
        merge: true,
        ..SortedPageSet::default()
    };
    let mut want = std::collections::BTreeSet::new();
    let steps = if cfg!(debug_assertions) { 500 } else { 3000 };
    for step in 0..steps {
        for _ in 0..rng.below(6) {
            let p = pg(rng.below(40) as u32);
            if rng.chance(50) {
                assert_eq!(s.insert(p), want.insert(p));
            } else {
                assert_eq!(s.remove(&p), want.remove(&p));
            }
        }
        if rng.chance(30) {
            let odd = step % 2;
            let mut seen = Vec::new();
            s.retain_sorted(|p| {
                seen.push(p);
                p.page % 7 != odd
            });
            assert_eq!(seen, want.iter().copied().collect::<Vec<_>>());
            want.retain(|p| p.page % 7 != odd);
            assert_eq!(s.in_order(), want.iter().copied().collect::<Vec<_>>());
        }
    }
}
