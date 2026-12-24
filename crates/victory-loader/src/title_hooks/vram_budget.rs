//! The title's streaming, told when the card is really full.
//!
//! The title streams textures into a pool of a fixed size (6.1 GiB on a Series
//! X). On a PC the card may be full long before the pool is: other programs,
//! the driver and QFV's own images are in no figure of the title's. Windows
//! then moves card memory to the PC's, and frames take three times as long.
//! QFV gives up what nothing draws (`victory-vk`'s `mem::wddm`), but it cannot
//! give up live textures. Only the title can decide to load less.
//!
//! **How the title decides.** Each frame it subtracts the pool's used bytes
//! from its size, and what is asked for has to fit in the difference
//! ([`LOADS`]). When something does not fit, a second pass ([`EVICTS`])
//! takes the difference again, as a signed number, and gives back mips of the
//! lowest priority until it is not negative. So bytes *added* to the used
//! figure at those places make the title keep that much less.
//!
//! **What is added** ([`Budget`]) is worked out once a reading of the card's
//! memory ([`reading`], every 250 ms), as a cap on the pool:
//!
//! | The card | The cap |
//! |---|---|
//! | is short of room for half a second | what is in use now: no growth |
//! | has memory of ours moved off it for two seconds | lower by what is missing |
//! | has plenty of room for five seconds | rises by 128 MB a second |
//!
//! **Why mips do not come and go.** The shortage is taken once, as a cap, not
//! added anew each frame. QFV holds an image's memory for 30 s after the title
//! gave it up, so what was asked for counts as on its way for [`SETTLE_MS`],
//! and the next step waits until the title has reached the cap. The cap rises
//! only while there is [`PLENTY`] of room, far from [`HEADROOM`], where it is
//! set: in between, nothing moves. It is never under half the pool.
//!
//! **While the title waits for a load** ([`LOADING`]) nothing is added. It
//! waits for as long as it takes, so it must get what it asks for. It also
//! traps when it is over its budget there and can free nothing. That trap
//! ([`TRAP`]) is left out: it could still hit in the first frame of a load.
//!
//! The pool's own accounts are never touched: the title allocates and frees
//! against its real figures.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};

use super::{Class, Draft, Hook, Refused, title};

pub static HOOK: Hook = Hook {
    name: "vram-budget",
    switch: "VICTORY_HOOK_VRAM_BUDGET",
    class: Class::Tier,
    what: "streamed textures: the title keeps fewer while the card is full",
    plan,
    live: Some(&LIVE),
    report: Some(report),
};

static LIVE: AtomicBool = AtomicBool::new(true);

/// `mov rax, [rip+size]; ret` and the same for the used bytes, and what they
/// read.
const SIZE_FN: (usize, [u8; 8]) = (0x67_E510, [0x48, 0x8B, 0x05, 0x49, 0xFB, 0x5B, 0x09, 0xC3]);
const USED_FN: (usize, [u8; 8]) = (0x67_E520, [0x48, 0x8B, 0x05, 0xB1, 0x41, 0x25, 0x09, 0xC3]);
const SIZE: usize = 0x9C3_E060;
const USED: usize = 0x98D_26D8;

/// The calls of the used bytes: in the pass that gives mips back, which takes
/// `size - used` as signed;
const EVICTS: (usize, [u8; 5]) = (0x3E4_48A8, [0xE8, 0x73, 0x9C, 0x83, 0xFC]);
/// in the one that maps what was asked for, which hands the difference on as
/// a count of pages;
const LOADS: (usize, [u8; 5]) = (0x1B_2BFC, [0xE8, 0x1F, 0xB9, 0x4C, 0x00]);
/// and in the title's answer to "how much is left", the smaller of that and
/// of its free memory, compared as *unsigned*: below zero it would be
/// everything.
const LEFT: (usize, [u8; 5]) = (0x67_E4CE, [0xE8, 0x4D, 0x00, 0x00, 0x00]);

/// `int3`, then the jump to the function's end, for a load that is waited for
/// while streaming is over its budget and has nothing to free.
const TRAP: usize = 0x227_9DAA;
const AFTER_TRAP: [u8; 2] = [0xEB, 0x94];
/// The trap's own condition: bit 0 of the first byte, or a second byte over 1.
const LOADING: [usize; 2] = [0xAB7_31E0, 0x744_6278];

const MB: u64 = 1 << 20;
/// Less room than this and the card counts as full (`mem::wddm::SHORT_ROOM`).
const HEADROOM: u64 = 192 * MB;
/// The room from which the cap may rise.
const PLENTY: u64 = 768 * MB;
/// Readings in a row (four a second) before the cap is set, lowered, raised.
const SHORT_FOR: u32 = 2;
const DEMOTED_FOR: u32 = 8;
const PLENTY_FOR: u32 = 20;
/// How long what the title gave up may take to leave the card: QFV's hold of
/// 30 s and some more.
const SETTLE_MS: u64 = 35_000;
/// How much the cap rises with a reading.
const RISE: u64 = 32 * MB;
/// A smaller shortage is not worth a cut.
const CUT_MIN: u64 = 64 * MB;
/// The title is at the cap when it is over it by less than this; a cap that
/// is further above what is in use does not hold anything.
const SLACK: u64 = 256 * MB;

/// What the card's memory looks like.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reading {
    /// Card memory of ours that is in the PC's memory, bytes.
    pub demoted: u64,
    /// What still fits on the card, bytes.
    pub room: u64,
}

/// What a reading did to the cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Did {
    Nothing,
    /// Set to what is in use.
    Held,
    /// Lowered by this many bytes.
    Cut(u64),
    /// Raised a step.
    Raised,
    /// Gone: the whole pool again.
    Ended,
}

/// The cap on the title's pool, and what led to it.
#[derive(Debug, Default)]
struct Budget {
    /// `None`: the title's own size.
    cap: Option<u64>,
    /// Readings in a row that said so.
    short: u32,
    demoted: u32,
    plenty: u32,
    /// The last cut: when, and the bytes not yet seen to leave the card.
    cut: Option<(u64, u64)>,
}

impl Budget {
    /// Takes one reading at `now` (ms); `None` when there was no figure, which
    /// is nothing to hold memory back for.
    fn step(&mut self, now: u64, size: u64, used: u64, r: Option<Reading>) -> Did {
        let r = r.unwrap_or(Reading {
            demoted: 0,
            room: u64::MAX / 2,
        });
        let count = |n: u32, more: bool| if more { n.saturating_add(1) } else { 0 };
        self.short = count(self.short, r.room < r.demoted + HEADROOM);
        self.demoted = count(self.demoted, r.demoted > 0);
        self.plenty = count(self.plenty, r.room >= r.demoted + PLENTY);
        let least = size / 2;
        let in_use = used.clamp(least, size);

        if self.demoted >= DEMOTED_FOR
            && let Some(by) = self.missing(now, used, r)
        {
            let from = self.cap.map_or(in_use, |c| c.min(in_use));
            let to = from.saturating_sub(by).max(least);
            if to < from {
                let coming = self.coming(now);
                self.cut = Some((now, coming + (from - to)));
                self.cap = Some(to);
                return Did::Cut(from - to);
            }
        }
        if self.short >= SHORT_FOR && self.cap.is_none_or(|c| c > in_use + SLACK) && in_use < size {
            self.cap = Some(in_use);
            return Did::Held;
        }
        if self.plenty >= PLENTY_FOR
            && let Some(cap) = self.cap
        {
            self.cap = Some(cap + RISE).filter(|c| *c < size);
            return if self.cap.is_none() {
                self.cut = None;
                Did::Ended
            } else {
                Did::Raised
            };
        }
        Did::Nothing
    }

    /// What was cut and may still be on the card.
    fn coming(&self, now: u64) -> u64 {
        self.cut
            .filter(|(at, _)| now.saturating_sub(*at) < SETTLE_MS)
            .map_or(0, |(_, bytes)| bytes)
    }

    /// What the card lacks beyond that, if it is time to ask for it.
    fn missing(&self, now: u64, used: u64, r: Reading) -> Option<u64> {
        let coming = self.coming(now);
        // The title has not got to the last cap (it gives back only when it
        // wants something else): another cut would say nothing new.
        if coming == 0 && self.cut.is_some() && self.cap.is_some_and(|c| used > c + SLACK) {
            return None;
        }
        (r.demoted + HEADROOM)
            .checked_sub(r.room)?
            .checked_sub(coming)
            .filter(|b| *b >= CUT_MIN)
    }

    fn withheld(&self, size: u64) -> u64 {
        self.cap.map_or(0, |c| size.saturating_sub(c))
    }
}

/// The used bytes as the title is told, for a reader that takes `size - used`
/// as signed.
fn raised(used: u64, withheld: u64) -> u64 {
    used.saturating_add(withheld)
}

/// The same for a reader to whom less than nothing would be a lot.
fn raised_within(size: u64, used: u64, withheld: u64) -> u64 {
    raised(used, withheld).min(size)
}

static BUDGET: Mutex<Budget> = Mutex::new(Budget {
    cap: None,
    short: 0,
    demoted: 0,
    plenty: 0,
    cut: None,
});
/// What the title's readers are told on top of the used bytes.
static WITHHELD: AtomicU64 = AtomicU64::new(0);
/// Readings, holds, cuts, rises after a hold or a cut, holds or cuts after a
/// rise (a cap that flaps shows here), and the most withheld.
static SEEN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// The cap's last move was up.
static ROSE: AtomicBool = AtomicBool::new(false);

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    d.relies_on("streaming pool size", SIZE_FN.0, &SIZE_FN.1)?;
    d.relies_on("streaming pool use", USED_FN.0, &USED_FN.1)?;
    d.relies_on("after the streaming trap", TRAP + 1, &AFTER_TRAP)?;
    let (told, within) = (
        used_raised as *const () as usize,
        used_within_size as *const () as usize,
    );
    d.retarget("streaming: what to give back", EVICTS.0, EVICTS.1, told)?;
    d.retarget("streaming: what may load", LOADS.0, LOADS.1, within)?;
    d.retarget("streaming: what is left", LEFT.0, LEFT.1, within)?;
    d.code("streaming: over budget in a load", TRAP, &[0xCC], &[0x90])?;
    Ok("follows the card's memory".into())
}

fn title_u64(at: usize) -> u64 {
    // SAFETY: an aligned word of the title's data, which stays mapped.
    unsafe { (*(title(at) as *const AtomicU64)).load(Relaxed) }
}

/// Whether the title waits for a load now.
fn loading() -> bool {
    let byte = |at| {
        // SAFETY: a byte of the title's data, which stays mapped.
        unsafe { (*(title(at) as *const AtomicU8)).load(Relaxed) }
    };
    waits(byte(LOADING[0]), byte(LOADING[1]))
}

fn waits(blocking: u8, screens: u8) -> bool {
    blocking & 1 != 0 || screens > 1
}

fn withheld_now() -> u64 {
    let w = WITHHELD.load(Relaxed);
    if w == 0 || !LIVE.load(Relaxed) || loading() {
        0
    } else {
        w
    }
}

extern "win64" fn used_raised() -> u64 {
    raised(title_u64(USED), withheld_now())
}

extern "win64" fn used_within_size() -> u64 {
    raised_within(title_u64(SIZE), title_u64(USED), withheld_now())
}

/// Whether the hook is in and wants readings.
pub fn wanted() -> bool {
    super::installed().contains(&HOOK.name)
}

/// The card's memory as it is now, four times a second from one thread of
/// QFV's (`None`: it could not be read).
pub fn reading(r: Option<Reading>) {
    if !wanted() {
        return;
    }
    static BEGAN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let now = BEGAN
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64;
    let (size, used) = (title_u64(SIZE), title_u64(USED));
    if size == 0 {
        return; // The title has not set its pool up.
    }
    let mut b = BUDGET.lock().unwrap_or_else(|e| e.into_inner());
    let did = b.step(now, size, used, r);
    let withheld = b.withheld(size);
    drop(b);
    WITHHELD.store(withheld, Relaxed);
    SEEN[0].fetch_add(1, Relaxed);
    SEEN[5].fetch_max(withheld, Relaxed);
    let rose = matches!(did, Did::Raised | Did::Ended);
    if did == Did::Nothing {
        return;
    }
    let turned = ROSE.swap(rose, Relaxed) != rose;
    match did {
        Did::Held => SEEN[1].fetch_add(1, Relaxed),
        Did::Cut(_) => SEEN[2].fetch_add(1, Relaxed),
        _ => 0,
    };
    if turned {
        SEEN[if rose { 3 } else { 4 }].fetch_add(1, Relaxed);
    }
    if turned || !rose || did == Did::Ended {
        let r = r.unwrap_or_default();
        tracing::info!(
            ?did,
            withheld_mb = withheld / MB,
            used_mb = used / MB,
            size_mb = size / MB,
            demoted_mb = r.demoted / MB,
            room_mb = r.room / MB,
            "vram budget: the cap on the title's streamed textures moved"
        );
    }
}

fn report() -> String {
    let n = |i: usize| SEEN[i].load(Relaxed);
    if n(0) == 0 {
        return "no figures of the card's memory yet".into();
    }
    format!(
        "withheld_mb={} of size_mb={} used_mb={} most_mb={} holds={} cuts={} rises={} turned_back={} loading={}",
        WITHHELD.load(Relaxed) / MB,
        title_u64(SIZE) / MB,
        title_u64(USED) / MB,
        n(5) / MB,
        n(1),
        n(2),
        n(3),
        n(4),
        u8::from(loading()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    const SIZE: u64 = 6_236 * MB;

    fn r(demoted: u64, room: u64) -> Option<Reading> {
        Some(Reading {
            demoted: demoted * MB,
            room: room * MB,
        })
    }

    /// `n` readings, 250 ms apart from `from` on; what the cap did.
    fn steps(b: &mut Budget, from: u64, n: u64, used: u64, r: Option<Reading>) -> Vec<Did> {
        (0..n)
            .map(|i| b.step(from + i * 250, SIZE, used * MB, r))
            .filter(|d| *d != Did::Nothing)
            .collect()
    }

    #[test]
    fn less_than_nothing_is_nothing_for_an_unsigned_reader() {
        assert_eq!(raised_within(100, 40, 0), 40);
        assert_eq!(raised_within(100, 40, 50), 90);
        assert_eq!(raised_within(100, 40, 70), 100);
        assert_eq!(raised_within(100, 40, u64::MAX), 100);
        for (used, withheld) in [(0, 0), (99, 1), (99, 2), (100, 100), (u64::MAX, 5)] {
            // What the title makes of it: never a wrap.
            assert!(
                100u64
                    .checked_sub(raised_within(100, used, withheld))
                    .is_some()
            );
        }
        // The signed reader gets the debt: 40 used of a cap of 30.
        assert_eq!(100i64 - raised(40, 70) as i64, -10);
        assert_eq!(raised(u64::MAX, 1), u64::MAX);
    }

    #[test]
    fn a_load_that_is_waited_for_gets_the_whole_pool() {
        assert!(!waits(0, 0) && !waits(0, 1));
        assert!(waits(1, 0) && waits(0, 2) && waits(3, 3));
    }

    #[test]
    fn a_card_with_room_changes_nothing() {
        let mut b = Budget::default();
        assert_eq!(steps(&mut b, 0, 400, 5_000, r(0, 1_500)), []);
        // Nor one with little, as long as it is enough; nor no figures.
        assert_eq!(steps(&mut b, 100_000, 400, 5_000, r(0, 200)), []);
        assert_eq!(steps(&mut b, 200_000, 400, 5_000, None), []);
        assert_eq!(b.withheld(SIZE), 0);
    }

    #[test]
    fn one_short_reading_is_not_enough_and_two_stop_growth() {
        let mut b = Budget::default();
        assert_eq!(steps(&mut b, 0, 1, 5_000, r(0, 100)), []);
        assert_eq!(steps(&mut b, 250, 1, 5_000, r(0, 300)), []);
        assert_eq!(steps(&mut b, 500, 40, 5_000, r(0, 100)), [Did::Held]);
        assert_eq!(b.cap, Some(5_000 * MB));
        // The title swaps mips: the cap does not follow every dip down.
        assert_eq!(steps(&mut b, 20_000, 40, 4_800, r(0, 100)), []);
        // Under half the pool it never goes.
        let mut b = Budget::default();
        steps(&mut b, 0, 4, 200, r(0, 0));
        assert_eq!(b.cap, Some(SIZE / 2));
    }

    #[test]
    fn a_demotion_is_cut_once_until_the_memory_had_time_to_leave() {
        let mut b = Budget::default();
        let did = steps(&mut b, 0, 100, 5_000, r(500, 0));
        assert_eq!(did, [Did::Held, Did::Cut(692 * MB)]);
        assert_eq!(b.cap, Some((5_000 - 692) * MB));
        // Done as asked, but the card is still as full: what the first cut
        // was for is due now, and a second one follows.
        let did = steps(&mut b, 40_000, 100, 4_308, r(500, 0));
        assert_eq!(did, [Did::Cut(692 * MB)]);
        // Less left than a cut is worth.
        let mut b = Budget::default();
        steps(&mut b, 0, 100, 5_000, r(500, 0));
        assert_eq!(steps(&mut b, 40_000, 100, 4_308, r(40, 180)), []);
    }

    #[test]
    fn more_going_missing_meanwhile_is_cut_at_once() {
        let mut b = Budget::default();
        steps(&mut b, 0, 10, 5_000, r(500, 0));
        let did = steps(&mut b, 2_500, 8, 5_000, r(900, 0));
        assert_eq!(did, [Did::Cut(400 * MB)]);
        assert_eq!(b.cap, Some((5_000 - 1_092) * MB));
    }

    #[test]
    fn a_title_that_gives_nothing_back_is_not_asked_for_more() {
        let mut b = Budget::default();
        // In use stays over the cap (nothing new is wanted) for ten minutes.
        let did = steps(&mut b, 0, 2_400, 5_000, r(500, 0));
        assert_eq!(did, [Did::Held, Did::Cut(692 * MB)]);
    }

    #[test]
    fn the_cap_never_goes_under_half_the_pool() {
        let mut b = Budget::default();
        let mut used = 5_000;
        for i in 0..20 {
            steps(&mut b, i * 60_000, 200, used, r(4_000, 0));
            used = b.cap.unwrap() / MB;
        }
        assert_eq!(b.cap, Some(SIZE / 2));
    }

    #[test]
    fn the_cap_rises_slowly_and_only_with_plenty_of_room() {
        let mut b = Budget::default();
        steps(&mut b, 0, 10, 5_000, r(500, 0));
        let cap = b.cap.unwrap();
        // Enough room is not plenty: it stays where it is.
        assert_eq!(steps(&mut b, 60_000, 1_000, 4_308, r(0, 700)), []);
        assert_eq!(steps(&mut b, 400_000, 19, 4_308, r(0, 800)), []);
        let up = steps(&mut b, 405_000, 4, 4_308, r(0, 800));
        assert_eq!(up, [Did::Raised; 4]);
        assert_eq!(b.cap, Some(cap + 4 * RISE));
        let up = steps(&mut b, 406_000, 1_000, 4_308, r(0, 2_000));
        assert_eq!(up.last(), Some(&Did::Ended));
        assert_eq!((b.cap, b.withheld(SIZE)), (None, 0));
    }

    /// A card, a title that streams as asked, and QFV's hold on freed images.
    struct World {
        b: Budget,
        now: u64,
        card: u64,
        /// Everything on the card but the title's textures.
        others: u64,
        wants: u64,
        used: u64,
        /// Given up, by reading: leaves the card after 30 s.
        held: VecDeque<u64>,
        moves: Vec<Did>,
    }

    impl World {
        fn new(card: u64, others: u64, wants: u64) -> World {
            World {
                b: Budget::default(),
                now: 0,
                card,
                others,
                wants,
                used: 3_500,
                held: VecDeque::from(vec![0; 120]),
                moves: Vec::new(),
            }
        }

        /// Seconds pass; returns the most memory that was off the card.
        fn run(&mut self, seconds: u64) -> u64 {
            let mut most = 0;
            for _ in 0..seconds * 4 {
                self.now += 250;
                let pool = (SIZE - self.b.withheld(SIZE)) / MB;
                let to = self.wants.min(pool);
                let gone = self.used.saturating_sub(to).min(150);
                self.used = self.used - gone + to.saturating_sub(self.used).min(80);
                self.held.push_back(gone);
                self.held.pop_front();
                let on = self.others + self.used + self.held.iter().sum::<u64>();
                let demoted = on.saturating_sub(self.card);
                most = most.max(demoted);
                let reading = r(demoted, self.card.saturating_sub(on));
                let did = self.b.step(self.now, SIZE, self.used * MB, reading);
                if did != Did::Nothing {
                    self.moves.push(did);
                }
            }
            most
        }

        /// How often the cap changed direction.
        fn turns(&self) -> usize {
            let up: Vec<bool> = self
                .moves
                .iter()
                .map(|d| matches!(d, Did::Raised | Did::Ended))
                .collect();
            up.windows(2).filter(|w| w[0] != w[1]).count()
        }
    }

    #[test]
    fn a_card_that_stays_too_small_settles_and_stays_still() {
        for others in (9_000..13_500).step_by(250) {
            let mut w = World::new(15_900, others, 6_000);
            w.run(300);
            assert!(w.turns() <= 1, "{others}: {} turns", w.turns());
            let (moves, used) = (w.moves.len(), w.used);
            // A quarter of an hour without one mip moving, and none of our
            // memory off the card unless half the pool is too much for it.
            let most = w.run(900);
            assert_eq!((w.moves.len(), w.used), (moves, used), "{others}");
            assert!(most == 0 || w.used <= SIZE / 2 / MB, "{others}: {most}");
        }
    }

    #[test]
    fn a_spike_costs_textures_once_and_they_come_back() {
        let mut w = World::new(15_900, 9_300, 5_500);
        w.run(60);
        assert_eq!((w.moves.len(), w.used), (0, 5_500));
        // 2 GB for two minutes, as `VICTORY_VK_SPIKE_TEST=60:2048:120` makes.
        w.others += 2_048;
        w.run(120);
        assert!(w.used < 5_500);
        assert_eq!(w.turns(), 0, "{:?}", w.moves);
        w.others -= 2_048;
        w.run(120);
        assert_eq!((w.used, w.b.cap, w.turns()), (5_500, None, 1));
        let moves = w.moves.len();
        w.run(600);
        assert_eq!(w.moves.len(), moves);
    }

    #[test]
    fn room_that_wavers_around_the_line_moves_nothing_after_the_first_time() {
        let mut b = Budget::default();
        let mut moves = Vec::new();
        for i in 0..4_000u64 {
            let room = if (i / 3) % 2 == 0 { 150 } else { 260 };
            moves.extend(steps(&mut b, i * 250, 1, 5_000 - i % 100, r(0, room)));
        }
        assert_eq!(moves, [Did::Held]);
    }
}
