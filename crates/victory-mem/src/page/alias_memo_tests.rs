//! H20 (`VICTORY_VK_HOT_FX_MEMO`): [`AliasMemo`] against the table's own
//! alias lists, through random maps, remaps, unmaps and dropped sections.

use super::*;
use crate::SectionId;

const BASE: u64 = 1 << 34;
const VPAGES: u64 = 256;

fn pp(section: u32, page: u32) -> PhysPage {
    PhysPage {
        section: SectionId(section),
        page,
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A random ascending set of distinct pages (sections 1..=3, pages 0..40).
fn ask(r: &mut Rng) -> Vec<PhysPage> {
    let mut v: Vec<PhysPage> = (0..r.below(60))
        .map(|_| pp(1 + r.below(3) as u32, r.below(40) as u32))
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// One random change of the table's aliases.
fn change(t: &PageTable, r: &mut Rng) {
    let va = BASE + r.below(VPAGES) * PAGE;
    match r.below(20) {
        0..=10 => {
            t.map(va, pp(1 + r.below(3) as u32, r.below(40) as u32));
        }
        11..=18 => {
            t.unmap(va);
        }
        _ => {
            t.drop_section(SectionId(1 + r.below(3) as u32));
        }
    }
}

fn check(t: &PageTable, m: &AliasMemo, pages: &[PhysPage], what: &str) {
    for (k, &p) in pages.iter().enumerate() {
        assert_eq!(m.aliases(k), t.aliases(p).as_slice(), "{what}: page {p:?}");
    }
}

/// After every refresh, each asked page's list is the table's, whatever
/// changed between refreshes (0 to a few dozen changes; sections dropped
/// whole now and then), and the memo copies most pages once warm.
#[test]
fn alias_memo_is_the_tables_aliases_through_random_changes() {
    let t = PageTable::new(Range::new(BASE, VPAGES * PAGE));
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let mut m = AliasMemo::default();
    let (mut from_memo, mut looked) = (0u64, 0u64);
    for round in 0..4000 {
        let n = match r.below(4) {
            0 => 0,
            1 => 1,
            2 => r.below(8),
            _ => r.below(40),
        };
        for _ in 0..n {
            change(&t, &mut r);
        }
        // Often the same hot set again (the release's case), sometimes a
        // new one.
        let pages = if round % 7 == 0 {
            ask(&mut r)
        } else {
            let mut v: Vec<PhysPage> = (0..30).map(|i| pp(1 + i % 3, i)).collect();
            v.sort_unstable();
            v
        };
        t.refresh_alias_memo(&mut m, &pages);
        check(&t, &m, &pages, &format!("round {round}"));
        let [a, b, _] = m.take_stats();
        from_memo += a;
        looked += b;
    }
    assert!(
        from_memo > 4 * looked,
        "the memo copies most pages: {from_memo} copied, {looked} looked up"
    );
}

/// More changes between two refreshes than the log keeps: the memo starts
/// again (counted) and is still exact.
#[test]
fn alias_memo_starts_again_past_the_log() {
    let t = PageTable::new(Range::new(BASE, VPAGES * PAGE));
    let mut r = Rng(0x2545_f491_4f6c_dd1d);
    let mut m = AliasMemo::default();
    let pages: Vec<PhysPage> = (0..40).map(|i| pp(1, i)).collect();
    for i in 0..40u64 {
        t.map(BASE + i * PAGE, pp(1, i as u32));
    }
    t.refresh_alias_memo(&mut m, &pages);
    check(&t, &m, &pages, "first");
    assert_eq!(m.take_stats()[2], 1, "an empty memo starts");
    for _ in 0..ALIAS_LOG_CAP + 10 {
        let va = BASE + r.below(VPAGES) * PAGE;
        t.map(va, pp(1, r.below(40) as u32));
    }
    t.refresh_alias_memo(&mut m, &pages);
    check(&t, &m, &pages, "past the log");
    let [_, looked, again] = m.take_stats();
    assert_eq!((looked, again), (40, 1), "every page looked up again");
    // Nothing changed: all from the memo, no look-up.
    t.refresh_alias_memo(&mut m, &pages);
    check(&t, &m, &pages, "unchanged");
    assert_eq!(m.take_stats(), [40, 0, 0]);
    // One page remapped: only it is looked up.
    t.map(BASE, pp(1, 7));
    t.refresh_alias_memo(&mut m, &pages);
    check(&t, &m, &pages, "one remap");
    let [hit, looked, _] = m.take_stats();
    // The remap took `BASE` from one page and gave it to page 7.
    assert!(looked <= 2 && hit >= 38, "{hit} copied, {looked} looked up");
}

/// The memo carries pages not asked for (a hot set that comes back), but
/// never more than 4 x the asked pages + 4,096.
#[test]
fn alias_memo_stays_bounded() {
    let t = PageTable::new(Range::new(BASE, VPAGES * PAGE));
    let mut m = AliasMemo::default();
    for s in 0..3000u32 {
        let pages: Vec<PhysPage> = (0..4).map(|i| pp(10 + s, i)).collect();
        t.refresh_alias_memo(&mut m, &pages);
        assert!(m.held() <= 4 * 4 + 4096 + 4, "{} held", m.held());
    }
    // An empty ask keeps an empty list working.
    t.refresh_alias_memo(&mut m, &[]);
    assert!(m.held() <= 4096 + 4);
}
