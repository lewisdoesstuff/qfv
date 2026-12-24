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
//! | has had 384 MB of ours moved off it for ten seconds | lower by what is missing |
//! | holds again what it lost, or has plenty of room, for five seconds | rises by 128 MB a second |
//! | has had next to nothing moved off it for five minutes | the same |
//!
//! **Why ten seconds.** QFV gives up what nothing draws first, and most small
//! spills are over with that. In the city a full card moves 30 to 300 MB back
//! and forth all the time, at no cost that shows (run 2699).
//!
//! **Why mips do not come and go.** The shortage is taken once, as a cap, not
//! added anew each frame. QFV holds an image's memory for 30 s after the title
//! gave it up, so what was asked for counts as on its way for [`SETTLE_MS`],
//! and the next step waits until the title has reached the cap.
//!
//! **What lets go of the cap.** Room alone does not say it: QFV fills the
//! card with textures that nothing draws now, so after a spike 200 to 600 MB
//! were free and no more, and a cap that waited for [`PLENTY`] stayed for good
//! (run 2698). What the card holds of ours when it is full
//! ([`Reading::capacity`]) does say it: it falls when others take memory and
//! rises when they give it back, whatever we do. Where our own growth made
//! the spill, neither may ever come, so there time does it ([`PATIENCE`]).
//! It takes twice as long after each time that this turned out too early.
//!
//! **How low.** A quarter of what was in use, all cuts together ([`KEPT`]). In
//! the city the title uses half of its pool (3.1 of 6.2 GB): with half the
//! pool as the least there was nothing to give back (run 2698), and with a
//! quarter of the pool roads lost their markings and houses their detail, and
//! it took two minutes to come back (run 2703).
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
/// What should be left on the card after a cut (`mem::wddm::SHORT_ROOM`).
const HEADROOM: u64 = 192 * MB;
/// The room from which the cap may rise.
const PLENTY: u64 = 768 * MB;
/// Less than this off the card is left to QFV's own means.
const SPILLED: u64 = 384 * MB;
/// Readings in a row (four a second) before the cap is lowered, raised.
const SPILLED_FOR: u32 = 40;
const FREE_FOR: u32 = 20;
/// And before it is raised with no sign but that nothing is spilled.
const PATIENCE: u32 = 5 * 60 * 4;
/// How long what the title gave up may take to leave the card: QFV's hold of
/// 30 s and some more.
const SETTLE_MS: u64 = 35_000;
/// The least cap: this much of four parts of what was in use at the first cut.
const KEPT: u64 = 3;
/// How much the cap rises with a reading.
const RISE: u64 = 32 * MB;
/// A smaller shortage is not worth a cut.
const CUT_MIN: u64 = 64 * MB;
/// The title is at the cap when it is over it by less than this.
const SLACK: u64 = 256 * MB;

/// What the card's memory looks like.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reading {
    /// Card memory of ours that is in the PC's memory, bytes.
    pub demoted: u64,
    /// What still fits on the card, bytes.
    pub room: u64,
    /// What the card holds of ours when it is full, bytes.
    pub capacity: u64,
}

/// What a reading did to the cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Did {
    Nothing,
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
    spilled: u32,
    free: u32,
    calm: u32,
    /// The last cut.
    cut: Option<Cut>,
    /// How often the cap rose with nothing but time to say so, and was cut
    /// again.
    early: u32,
    /// Nothing but time let go of the last cap.
    by_time: bool,
}

#[derive(Clone, Copy, Debug)]
struct Cut {
    at: u64,
    /// What may not have left the card yet.
    coming: u64,
    /// All that was cut since the cap was set.
    all: u64,
    /// The least that the cap may be.
    least: u64,
    /// [`Reading::capacity`] then.
    capacity: u64,
}

impl Budget {
    /// Takes one reading at `now` (ms); `None` when there was no figure, which
    /// is nothing to hold memory back for.
    fn step(&mut self, now: u64, size: u64, used: u64, r: Option<Reading>) -> Did {
        let r = r.unwrap_or(Reading {
            demoted: 0,
            room: u64::MAX / 2,
            capacity: 0,
        });
        let count = |n: u32, more: bool| if more { n.saturating_add(1) } else { 0 };
        let back = self
            .cut
            .is_some_and(|c| r.capacity >= c.capacity + c.all + HEADROOM);
        self.spilled = count(self.spilled, r.demoted >= SPILLED);
        self.free = count(self.free, back || r.room >= r.demoted + PLENTY);
        self.calm = count(self.calm, r.demoted < SPILLED);

        if self.spilled >= SPILLED_FOR
            && let Some(by) = self.missing(now, used, r)
        {
            let in_use = used.min(size);
            let least = self.cut.map_or(in_use / 4 * KEPT, |c| c.least);
            let from = self.cap.map_or(in_use, |c| c.min(in_use));
            let to = from.saturating_sub(by).max(least);
            if to < from {
                self.early += u32::from(std::mem::take(&mut self.by_time));
                self.cut = Some(Cut {
                    at: now,
                    coming: self.coming(now) + (from - to),
                    all: self.cut.map_or(0, |c| c.all) + (from - to),
                    least,
                    capacity: r.capacity,
                });
                self.cap = Some(to);
                return Did::Cut(from - to);
            }
        }
        let Some(cap) = self.cap else {
            return Did::Nothing;
        };
        let free = self.free >= FREE_FOR;
        if !free && self.calm < PATIENCE << self.early.min(4) {
            return Did::Nothing;
        }
        self.by_time = !free;
        self.cap = Some(cap + RISE).filter(|c| *c < size);
        if self.cap.is_none() {
            self.cut = None;
            return Did::Ended;
        }
        Did::Raised
    }

    /// What was cut and may still be on the card.
    fn coming(&self, now: u64) -> u64 {
        self.cut
            .filter(|c| now.saturating_sub(c.at) < SETTLE_MS)
            .map_or(0, |c| c.coming)
    }

    /// What the card lacks beyond that, if it is time to ask for it.
    fn missing(&self, now: u64, used: u64, r: Reading) -> Option<u64> {
        let coming = self.coming(now);
        // The title has not got to the last cap (it gives back only when it
        // wants something else): another cut would say nothing new.
        if coming == 0 && self.cap.is_some_and(|c| used > c + SLACK) {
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
    spilled: 0,
    free: 0,
    calm: 0,
    cut: None,
    early: 0,
    by_time: false,
});
/// What the title's readers are told on top of the used bytes.
static WITHHELD: AtomicU64 = AtomicU64::new(0);
/// Readings, cuts, rises after a cut, cuts after a rise (a cap that flaps
/// shows here), and the most withheld.
static SEEN: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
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
    SEEN[4].fetch_max(withheld, Relaxed);
    let rose = matches!(did, Did::Raised | Did::Ended);
    if did == Did::Nothing {
        return;
    }
    let turned = ROSE.swap(rose, Relaxed) != rose;
    if !rose {
        SEEN[1].fetch_add(1, Relaxed);
    }
    if turned {
        SEEN[if rose { 2 } else { 3 }].fetch_add(1, Relaxed);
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
            capacity_mb = r.capacity / MB,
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
        "withheld_mb={} of size_mb={} used_mb={} most_mb={} cuts={} rises={} turned_back={} loading={}",
        WITHHELD.load(Relaxed) / MB,
        title_u64(SIZE) / MB,
        title_u64(USED) / MB,
        n(4) / MB,
        n(1),
        n(2),
        n(3),
        u8::from(loading()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    const SIZE: u64 = 6_236 * MB;

    /// A reading of a card that holds 15,000 MB of ours, and one of any.
    fn r(demoted: u64, room: u64) -> Option<Reading> {
        on(demoted, room, 15_000)
    }

    fn on(demoted: u64, room: u64, capacity: u64) -> Option<Reading> {
        Some(Reading {
            demoted: demoted * MB,
            room: room * MB,
            capacity: capacity * MB,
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
    fn a_card_that_is_full_but_spills_little_changes_nothing() {
        let mut b = Budget::default();
        for (i, r) in [r(0, 1_500), r(0, 0), r(300, 150), None]
            .into_iter()
            .enumerate()
        {
            assert_eq!(steps(&mut b, i as u64 * 100_000, 400, 3_100, r), []);
        }
        assert_eq!(b.withheld(SIZE), 0);
    }

    #[test]
    fn a_spill_is_left_to_us_for_ten_seconds() {
        let mut b = Budget::default();
        assert_eq!(steps(&mut b, 0, 39, 5_000, r(500, 0)), []);
        // Over for a moment: the count begins again.
        assert_eq!(steps(&mut b, 9_750, 1, 5_000, r(100, 0)), []);
        assert_eq!(steps(&mut b, 10_000, 39, 5_000, r(500, 0)), []);
        let did = steps(&mut b, 19_750, 1, 5_000, r(500, 0));
        assert_eq!(did, [Did::Cut(692 * MB)]);
    }

    #[test]
    fn a_spill_is_cut_once_until_the_memory_had_time_to_leave() {
        let mut b = Budget::default();
        let did = steps(&mut b, 0, 100, 5_000, r(500, 0));
        assert_eq!(did, [Did::Cut(692 * MB)]);
        assert_eq!(b.cap, Some((5_000 - 692) * MB));
        // Done as asked, but the card is still as full: what the first cut
        // was for is due now, and a second one follows, as far as it may.
        let did = steps(&mut b, 50_000, 100, 4_308, r(500, 0));
        assert_eq!(did, [Did::Cut(558 * MB)]);
        // Less left than is worth it.
        let mut b = Budget::default();
        steps(&mut b, 0, 100, 5_000, r(500, 0));
        assert_eq!(steps(&mut b, 50_000, 100, 4_308, r(300, 0)), []);
    }

    #[test]
    fn more_going_missing_meanwhile_is_cut_at_once() {
        let mut b = Budget::default();
        steps(&mut b, 0, 40, 5_000, r(500, 0));
        let did = steps(&mut b, 10_000, 8, 5_000, r(900, 0));
        assert_eq!(did, [Did::Cut(400 * MB)]);
        assert_eq!(b.cap, Some((5_000 - 1_092) * MB));
    }

    #[test]
    fn a_title_that_gives_nothing_back_is_not_asked_for_more() {
        let mut b = Budget::default();
        // In use stays over the cap (nothing new is wanted) for ten minutes.
        let did = steps(&mut b, 0, 2_400, 5_000, r(500, 0));
        assert_eq!(did, [Did::Cut(692 * MB)]);
    }

    #[test]
    fn three_quarters_of_what_was_in_use_stay_whatever_is_missing() {
        let mut b = Budget::default();
        let mut used = 5_000;
        for i in 0..20 {
            steps(&mut b, i * 60_000, 200, used, r(4_000, 0));
            used = b.cap.unwrap() / MB;
        }
        assert_eq!(b.cap, Some(3_750 * MB));
        // The next cap, after this one ended, counts anew.
        steps(&mut b, 2_000_000, 400, 3_000, r(0, 5_000));
        assert_eq!(b.cap, None);
        steps(&mut b, 3_000_000, 200, 3_000, r(4_000, 0));
        assert_eq!(b.cap, Some(2_250 * MB));
    }

    /// Run 2698: after the spike the card is as full as before, with ours.
    #[test]
    fn a_card_that_holds_again_what_it_lost_ends_the_cap_without_room() {
        let mut b = Budget::default();
        let did = steps(&mut b, 0, 400, 3_000, on(2_136, 256, 11_496));
        assert_eq!((did.len(), b.cap), (1, Some(2_250 * MB)));
        // Some of it back is not enough to refill what was cut.
        assert_eq!(steps(&mut b, 100_000, 400, 2_250, on(0, 300, 12_400)), []);
        let up = steps(&mut b, 200_000, 400, 3_000, on(0, 300, 15_020));
        assert_eq!(up.last(), Some(&Did::Ended));
        assert_eq!((b.cap, b.withheld(SIZE)), (None, 0));
        // 128 MB a second, five seconds after.
        assert_eq!(up.len() as u64, (SIZE - 2_250 * MB).div_ceil(RISE));
    }

    #[test]
    fn the_cap_rises_slowly_and_only_with_plenty_of_room() {
        let mut b = Budget::default();
        steps(&mut b, 0, 41, 5_000, r(500, 0));
        let cap = b.cap.unwrap();
        // Enough room is not plenty: it stays where it is, for minutes.
        assert_eq!(steps(&mut b, 60_000, 1_100, 4_308, r(0, 700)), []);
        assert_eq!(steps(&mut b, 400_000, 19, 4_308, r(0, 800)), []);
        let up = steps(&mut b, 405_000, 4, 4_308, r(0, 800));
        assert_eq!(up, [Did::Raised; 4]);
        assert_eq!(b.cap, Some(cap + 4 * RISE));
    }

    #[test]
    fn with_nothing_spilled_time_ends_the_cap_and_later_each_time() {
        let mut b = Budget::default();
        let mut now = 0;
        let mut waits = Vec::new();
        for _ in 0..3 {
            let mut run = |b: &mut Budget, r, until: fn(Did) -> bool| {
                let from = now;
                loop {
                    now += 250;
                    if until(b.step(now, SIZE, 5_000 * MB, r)) {
                        return (now - from) / 1000;
                    }
                }
            };
            run(&mut b, r(500, 0), |d| matches!(d, Did::Cut(_)));
            waits.push(run(&mut b, r(100, 200), |d| d == Did::Raised));
            run(&mut b, r(100, 200), |d| d == Did::Ended);
        }
        assert_eq!(waits, [300, 600, 1_200]);
    }

    /// A card, a title that streams as asked, and QFV's hold on freed images.
    struct World {
        b: Budget,
        now: u64,
        /// What the card holds of ours.
        card: u64,
        /// All of ours but the title's textures.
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
                used: 3_100,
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
                let ours = self.others + self.used + self.held.iter().sum::<u64>();
                let demoted = ours.saturating_sub(self.card);
                most = most.max(demoted);
                let reading = on(demoted, self.card.saturating_sub(ours), self.card);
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
    fn a_card_that_stays_too_small_settles_and_is_seldom_tried_again() {
        for others in (9_000..13_500).step_by(250) {
            let mut w = World::new(15_900, others, 6_000);
            w.run(300);
            assert_eq!(w.turns(), 0, "{others}: {:?}", w.moves);
            // Five minutes, then ten, then twenty: no more than that in an
            // hour, each up and down.
            w.run(3_300);
            assert!(w.turns() <= 7, "{others}: {} turns", w.turns());
        }
    }

    #[test]
    fn a_spike_costs_textures_once_and_they_come_back() {
        // As `VICTORY_VK_SPIKE_TEST=60:3584:240h` makes, on a card with 1.3 GB
        // of room, and one of 2 GB.
        for (mb, hold) in [(3_584, 240), (2_048, 120)] {
            let mut w = World::new(15_000, 10_600, 3_100);
            w.run(60);
            assert_eq!((w.moves.len(), w.used), (0, 3_100));
            w.card -= mb;
            let most = w.run(hold);
            assert!(w.used < 3_100 && most >= mb - 1_300, "{most}");
            assert_eq!(w.turns(), 0, "{:?}", w.moves);
            // It is all back in a minute, though nothing makes room.
            w.card += mb;
            w.others += 900;
            w.run(60);
            assert_eq!((w.used, w.b.cap, w.turns()), (3_100, None, 1));
            let moves = w.moves.len();
            w.run(600);
            assert_eq!(w.moves.len(), moves);
        }
    }
}
