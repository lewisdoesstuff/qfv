//! S4 step 0 (inplace/S4.md): lazy copy-back by ownership.
//!
//! What a flight's shaders write to title memory the title never reads
//! (class D, STRUCTURAL.md §11.1) does not come back after each flight.
//! The pages are **claimed** by the card copy the flight writes ([`claim`]):
//! the card holds their only current bytes, and the CPU's access to them
//! is taken away at every address that shows them. The first CPU touch,
//! by whoever makes it, **releases** them ([`release`]): it waits for the
//! claiming flight, fetches the pages from the card, writes them into
//! title memory through the section (not the view), gives the access back
//! and tells the pages' consumers they were written. A wrong guess costs
//! a stall, never correctness; a range the title keeps touching goes back
//! to eager copy-back ([`DEMOTE`]).
//!
//! Each page has an owner word: CPU-current, owned by a copy (a slot of the
//! owner slab) since a submission, or being released. The word is read
//! with one atomic load, so the fault handler and every CPU-side path can
//! ask it ([`owned`]).
//!
//! Rules from S1 (inplace/S1.md §1.7):
//! - [`release`] never runs with the guards', the journal's or the
//!   remapping lock held: callers collect pages and release after dropping
//!   them. The fetcher does not take `title_memory_reading`; the writer
//!   writes through the section.
//! - The write guard paths and S1's re-arm skip owned pages ([`owned`]),
//!   or they would turn no-access into read-only.
//! - A range whose arming is refused (an alias that refuses no-access,
//!   too many views) is not claimed: it goes back the eager way.
//!
//! Self-contained until S1's drain lands: the card fetch, the fence wait,
//! the section writer, the arming and the delivery come in as [`Hooks`].
//! On by default since base30 (run 281 against 278: copy-back 59 -> 42 ms,
//! 56.5 -> 32.8 MB a frame); `VICTORY_LAZY_BACK=0` turns it off (nothing is
//! claimed). Off in tests unless a test forces it.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};

/// A copy that can own pages (`Shadow::id`).
pub(crate) type ConsumerId = u64;
/// Ownership is per guard block (64 KiB).
pub(crate) const PAGE: usize = crate::watch::PAGE;

/// Pages per leaf of the owner table (4 GiB of title addresses).
const LEAF: usize = 1 << 16;
/// Leaves: title addresses up to 2^47.
const LEAVES: usize = 1 << 15;

/// Releases by title fault or by our own access after which a page is
/// never claimed again.
pub(crate) const DEMOTE: u32 = 4;

/// Whether lazy copy-back runs (on unless `VICTORY_LAZY_BACK=0`; off in tests).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    if FORCE.load(Ordering::Relaxed) {
        return true;
    }
    *ON.get_or_init(|| match std::env::var("VICTORY_LAZY_BACK").as_deref() {
        Ok("0") => false,
        Ok(_) => true,
        Err(_) => !cfg!(test),
    })
}

#[cfg(test)]
static FORCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tests that set the hooks run one at a time.
#[cfg(test)]
pub(crate) static TEST_SERIAL: Mutex<()> = Mutex::new(());

/// Tests: demotions forgotten (tests reuse addresses).
#[cfg(test)]
pub(crate) fn forget_demotions() {
    *FAULTED.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

#[cfg(test)]
pub(crate) fn force_on() {
    FORCE.store(true, Ordering::Relaxed);
}

/// Who holds the only current bytes of a claimed page: the card copy, and
/// the submission that claimed it last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Owner {
    pub copy: ConsumerId,
    pub submission: u64,
}

/// A page's owner word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum State {
    /// Title memory holds the page's current bytes.
    Cpu,
    /// The card copy does; the CPU's access is taken away.
    Owned(Owner),
    /// A release is fetching it.
    Releasing(Owner),
}

/// Why pages were released (S4.md §4, R1-R9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Release {
    /// R1: the title read or wrote one.
    TitleFault,
    /// R2: another consumer took the range (S1's take; without S1 other
    /// copies read through our copy primitives, R4).
    #[cfg_attr(not(test), allow(dead_code))]
    OtherConsumer,
    /// R3: a kernel call or DirectStorage reads or writes it.
    KernelCall,
    /// R4: our own CPU read or write (copies, fills, heaps, textures).
    OurCopy,
    /// R5: a title copy held past its flight (#2810) reads or writes it.
    /// (Wired: held copies copy through `copy_mapped`, counted as R4.)
    #[allow(dead_code)]
    HeldCopy,
    /// R6: the runtime is about to unmap or remap it.
    Remap,
    /// R7: the owning card copy is let go.
    CopyDropped,
    /// R8: a new copy is made over it. (Wired: its first refresh reads
    /// through `copy_mapped`, counted as R4.)
    #[allow(dead_code)]
    NewCopy,
    /// R9: saves, suspend, exit. (Not wired: the title's own kernel
    /// reads of its memory are not seen; nothing owned has been read so.)
    #[allow(dead_code)]
    Shutdown,
    /// Private memory claimed for a flight that the title wrote after its
    /// copy last took it (`VICTORY_LAZY_PRIVATE`): given back before the
    /// flight runs, nothing fetched ([`settle`]).
    Stale,
}

const RELEASES: usize = 10;

/// What S4 needs from the rest: given once S1's drain and the card side
/// are wired; tests give fakes.
#[derive(Clone, Copy)]
pub(crate) struct Hooks {
    /// Waits until submission `.0` has run on the card.
    pub wait: fn(u64),
    /// Fetches `[at, at + out.len())` from the owner's card copy.
    pub fetch: fn(Owner, usize, &mut [u8]) -> bool,
    /// Writes title memory at `at` through the section, with the view's
    /// access still taken away.
    pub write: fn(usize, &[u8]),
    /// Takes the CPU's access to `[at, at + len)` away at every address
    /// that shows it; false if one refuses (nothing is left taken).
    pub arm: fn(usize, usize) -> bool,
    /// Gives it back.
    pub disarm: fn(usize, usize),
    /// `[at, at + len)` was written: its consumers are told.
    pub written: fn(usize, usize),
}

static HOOKS: RwLock<Option<Hooks>> = RwLock::new(None);

/// Gives S4 what it needs ([`Hooks`]); claims are refused before.
pub(crate) fn set_hooks(hooks: Hooks) {
    *HOOKS.write().unwrap_or_else(|e| e.into_inner()) = Some(hooks);
}

fn hooks() -> Option<Hooks> {
    *HOOKS.read().unwrap_or_else(|e| e.into_inner())
}

// The owner word: state in the top two bits, the owner slab's slot in the
// next 22, the submission in the low 40. Owned 01, being released 11, held
// 10 (claimed by [`claim_held`], not settled yet: waited for like a page
// being released).
const OWNED: u64 = 1 << 62;
const RELEASING: u64 = 2 << 62;
const SLOT_SHIFT: u32 = 40;
const SLOT_MASK: u64 = (1 << 22) - 1;
const SUBMISSION_MASK: u64 = (1 << SLOT_SHIFT) - 1;

static WORDS: [AtomicPtr<Box<[AtomicU64]>>; LEAVES] =
    [const { AtomicPtr::new(std::ptr::null_mut()) }; LEAVES];

/// The word of `page`, its leaf made if `make`.
fn word(page: usize, make: bool) -> Option<&'static AtomicU64> {
    let slot = WORDS.get(page / LEAF)?;
    let mut at = slot.load(Ordering::Acquire);
    if at.is_null() {
        if !make {
            return None;
        }
        let made = Box::into_raw(Box::new(
            (0..LEAF)
                .map(|_| AtomicU64::new(0))
                .collect::<Box<[AtomicU64]>>(),
        ));
        match slot.compare_exchange(
            std::ptr::null_mut(),
            made,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => at = made,
            Err(theirs) => {
                // SAFETY: ours, never shared.
                drop(unsafe { Box::from_raw(made) });
                at = theirs;
            }
        }
    }
    // SAFETY: leaves are never freed.
    Some(&unsafe { &*at }[page % LEAF])
}

/// The owner slab: card copies by slot, and the pages each owns.
#[derive(Default)]
struct Slab {
    slot_of: HashMap<ConsumerId, u64>,
    copies: Vec<ConsumerId>,
    pages: HashMap<ConsumerId, BTreeSet<usize>>,
}

static SLAB: Mutex<Option<Slab>> = Mutex::new(None);

fn slab<R>(f: impl FnOnce(&mut Slab) -> R) -> R {
    let mut g = SLAB.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Slab::default))
}

fn slot_of(copy: ConsumerId) -> u64 {
    slab(|s| {
        if let Some(&slot) = s.slot_of.get(&copy) {
            return slot;
        }
        let slot = s.copies.len() as u64;
        assert!(slot <= SLOT_MASK, "owner slab full");
        s.copies.push(copy);
        s.slot_of.insert(copy, slot);
        slot
    })
}

fn copy_at(slot: u64) -> ConsumerId {
    slab(|s| s.copies[slot as usize])
}

fn pack(state: u64, slot: u64, submission: u64) -> u64 {
    state | (slot & SLOT_MASK) << SLOT_SHIFT | (submission & SUBMISSION_MASK)
}

#[cfg_attr(not(test), allow(dead_code))]
fn unpack(w: u64) -> State {
    if w == 0 {
        return State::Cpu;
    }
    let owner = Owner {
        copy: copy_at(w >> SLOT_SHIFT & SLOT_MASK),
        submission: w & SUBMISSION_MASK,
    };
    if w & RELEASING != 0 {
        State::Releasing(owner)
    } else {
        State::Owned(owner)
    }
}

/// `page`'s owner word.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn state(page: usize) -> State {
    word(page, false).map_or(State::Cpu, |w| unpack(w.load(Ordering::Acquire)))
}

/// Whether `page` is not CPU-current (owned or being released, or showing
/// such a page at another address): one atomic load when nothing is
/// aliased, for the fault handler, the guards and our copy primitives.
#[inline]
pub(crate) fn owned(page: usize) -> bool {
    word(page, false).is_some_and(|w| w.load(Ordering::Acquire) != 0) || alias_of(page).is_some()
}

/// Pages that show an owned page at another address (the same physical
/// pages mapped twice): alias page -> owned page. The arming adds them
/// before it takes their access away, the disarming removes them.
static ALIASES: RwLock<Option<HashMap<usize, usize>>> = RwLock::new(None);
static ALIASED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `alias` shows owned page `page` from now on.
pub(crate) fn add_alias(alias: usize, page: usize) {
    let mut a = ALIASES.write().unwrap_or_else(|e| e.into_inner());
    if a.get_or_insert_with(HashMap::new)
        .insert(alias, page)
        .is_none()
    {
        ALIASED.fetch_add(1, Ordering::AcqRel);
    }
}

/// The aliases of owned page `page` are forgotten.
pub(crate) fn remove_aliases_of(page: usize) {
    if ALIASED.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut a = ALIASES.write().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = a.as_mut() {
        let before = m.len();
        m.retain(|_, p| *p != page);
        ALIASED.fetch_sub(before - m.len(), Ordering::AcqRel);
    }
}

/// The owned page `page` shows, if it is an alias of one.
#[inline]
fn alias_of(page: usize) -> Option<usize> {
    if ALIASED.load(Ordering::Acquire) == 0 {
        return None;
    }
    ALIASES
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()?
        .get(&page)
        .copied()
}

/// Whether any page of `[at, at + len)` is not CPU-current.
pub(crate) fn owned_in(at: usize, len: usize) -> bool {
    len != 0 && (at / PAGE..at.saturating_add(len).div_ceil(PAGE)).any(owned)
}

/// The runs of `[at, at + len)` that are not CPU-current, cut to the
/// range: what a send from the owner's CPU side must leave out (the card
/// holds newer bytes there).
pub(crate) fn owned_runs(at: usize, len: usize) -> Vec<(usize, usize)> {
    let end = at.saturating_add(len);
    let mut out: Vec<(usize, usize)> = Vec::new();
    for page in at / PAGE..end.div_ceil(PAGE) {
        if !owned(page) {
            continue;
        }
        let (a, b) = ((page * PAGE).max(at), ((page + 1) * PAGE).min(end));
        match out.last_mut() {
            Some(last) if last.1 == a => last.1 = b,
            _ => out.push((a, b)),
        }
    }
    out
}

/// Releases by title fault, per page (demotion).
static FAULTED: Mutex<Option<HashMap<usize, u32>>> = Mutex::new(None);

/// Whether `page` was released by the title often enough to stay eager.
pub(crate) fn demoted(page: usize) -> bool {
    FAULTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&page))
        .is_some_and(|&n| n >= DEMOTE)
}

/// What a [`claim`] did.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Claimed {
    /// Pages newly claimed.
    pub pages: usize,
    /// Pages the same copy owned already: moved to the new submission,
    /// nothing fetched.
    pub reclaimed: usize,
    /// Runs left to eager copy-back: off, refused arming, owned by another
    /// copy, being released, or demoted.
    pub eager: Vec<(usize, usize)>,
    /// With [`claim_held`]: the pages newly claimed, held until [`settle`].
    pub held: Vec<usize>,
}

/// The pages of `[at, at + len)` (whole pages: the caller declares whole
/// pages of view memory) are written by `owner.submission`'s shaders into
/// `owner.copy`'s card copy, which keeps them: nothing comes back.
pub(crate) fn claim(at: usize, len: usize, owner: Owner) -> Claimed {
    claim_as(at, len, owner, false)
}

/// [`claim`], the pages newly claimed held: a release of one (a title
/// fault, our copy, a kernel call) waits until the claimer [`settle`]s it,
/// kept or given back. For class C, whose title writes between the copy's
/// take and the arming are found only after the arming: a fault fetching
/// the card's bytes before then would overwrite them.
pub(crate) fn claim_held(at: usize, len: usize, owner: Owner) -> Claimed {
    claim_as(at, len, owner, true)
}

/// `VICTORY_CLAIM_QUICK` (toggled!, on; `=0` off; run 973: wall -0.3 +-1.0, ~78 ranges a frame in one pass): `Host::card_before`'s claims of a
/// range its copy owns whole already go in one pass ([`reclaim_owned`]).
pub(crate) fn claim_quick() -> bool {
    crate::toggled!("VICTORY_CLAIM_QUICK", on)
}

/// Since the last line: ranges claimed again in one pass, their pages; and
/// ranges looked at that were not (claimed as before), by why: not inside
/// one lazy kind, a page not the copy's, an alias, a demoted page.
static QUICK: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// [`claim`] of `[at, at + len)` (whole pages) when the copy owns every page
/// of it already: none being released, none demoted, none another address
/// of an owned page. Each page moves to `owner.submission` as [`claim`]
/// moves it, after one look at the alias and fault tables for the whole
/// range instead of one a page, and without the class's and the watch's
/// asking a block (cpath, run 961: the claims in `Host::card_before` were
/// 1.45 ms a frame of the submitting thread, with 8.5k pages a frame
/// claimed again and nothing new).
///
/// Only for a range wholly inside one lazy kind (`crate::watch`'s
/// `lazy_kind_covers`), so never broader than the claim it replaces: owned
/// pages whose kind is gone are memory the title freed and reserved again
/// unseen, and claims there must stop (inplace's review, 12-01).
///
/// `None`, nothing changed, if a page is not such: the caller claims the
/// range as before. A page a release takes between the look and the move
/// goes the eager way, as [`claim`] sends a page being released.
pub(crate) fn reclaim_owned(at: usize, len: usize, owner: Owner) -> Option<Claimed> {
    if len == 0 || hooks().filter(|_| on()).is_none() {
        return None;
    }
    let not_quick = |why: usize| {
        QUICK[why].fetch_add(1, Ordering::Relaxed);
        None
    };
    let end = at.saturating_add(len);
    if !crate::watch::lazy_kind_covers(at, end) {
        return not_quick(2);
    }
    let (first, last) = (at / PAGE, end.div_ceil(PAGE));
    let slot = slot_of(owner.copy);
    let ours =
        |cur: u64| cur & (OWNED | RELEASING) == OWNED && cur >> SLOT_SHIFT & SLOT_MASK == slot;
    if !(first..last).all(|page| word(page, false).is_some_and(|w| ours(w.load(Ordering::Acquire))))
    {
        return not_quick(3);
    }
    if ALIASED.load(Ordering::Acquire) != 0 {
        let aliases = ALIASES.read().unwrap_or_else(|e| e.into_inner());
        if aliases
            .as_ref()
            .is_some_and(|m| (first..last).any(|page| m.contains_key(&page)))
        {
            return not_quick(4);
        }
    }
    {
        let faulted = FAULTED.lock().unwrap_or_else(|e| e.into_inner());
        if faulted
            .as_ref()
            .is_some_and(|m| (first..last).any(|page| m.get(&page).is_some_and(|&n| n >= DEMOTE)))
        {
            return not_quick(5);
        }
    }
    // As a claim: a walk of the write watch meanwhile marks nothing.
    CLAIMING.fetch_add(1, Ordering::AcqRel);
    CLAIMS.fetch_add(1, Ordering::AcqRel);
    let mine = pack(OWNED, slot, owner.submission);
    let mut done = Claimed::default();
    for page in first..last {
        let moved = word(page, false).is_some_and(|w| {
            let cur = w.load(Ordering::Acquire);
            ours(cur)
                && w.compare_exchange(cur, mine, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
        });
        if moved {
            done.reclaimed += 1;
        } else {
            // Released meanwhile: this flight's writes come back the eager
            // way once.
            let (a, b) = (page * PAGE, (page + 1) * PAGE);
            match done.eager.last_mut() {
                Some(e) if e.1 == a => e.1 = b,
                _ => done.eager.push((a, b)),
            }
            COUNTS.eager.fetch_add(1, Ordering::Relaxed);
        }
    }
    CLAIMING.fetch_sub(1, Ordering::AcqRel);
    COUNTS
        .reclaimed
        .fetch_add(done.reclaimed as u64, Ordering::Relaxed);
    COUNTS
        .claimed_bytes
        .fetch_add((done.reclaimed * PAGE) as u64, Ordering::Relaxed);
    QUICK[0].fetch_add(1, Ordering::Relaxed);
    QUICK[1].fetch_add(done.reclaimed as u64, Ordering::Relaxed);
    Some(done)
}

fn claim_as(at: usize, len: usize, owner: Owner, hold: bool) -> Claimed {
    let done = Claimed::default();
    if len == 0 {
        return done;
    }
    // A walk of the write watch meanwhile marks nothing ([`walk_begin`]):
    // a page owned but not yet armed can still be written unseen.
    CLAIMING.fetch_add(1, Ordering::AcqRel);
    CLAIMS.fetch_add(1, Ordering::AcqRel);
    let done = claim_inner(at, len, owner, hold, done);
    CLAIMING.fetch_sub(1, Ordering::AcqRel);
    done
}

/// Claims under way, and claims begun since the start (for [`walk_begin`]).
static CLAIMING: AtomicU64 = AtomicU64::new(0);
static CLAIMS: AtomicU64 = AtomicU64::new(0);

/// Per page, the owner word a walk of the write watch saw when it walked
/// the page owned and armed (`crate::watch`'s `VICTORY_WATCH_SKIP_OWNED`):
/// while the page's word is still that one, the CPU cannot have written it
/// without a fault (it has no access since before that walk, which took
/// what came before), so later walks leave it out.
static MARKS: [AtomicPtr<Box<[AtomicU64]>>; LEAVES] =
    [const { AtomicPtr::new(std::ptr::null_mut()) }; LEAVES];

fn mark_word(page: usize, make: bool) -> Option<&'static AtomicU64> {
    let slot = MARKS.get(page / LEAF)?;
    let mut at = slot.load(Ordering::Acquire);
    if at.is_null() {
        if !make {
            return None;
        }
        // Only where owner words are (a page never owned is never marked).
        word(page, false)?;
        let made = Box::into_raw(Box::new(
            (0..LEAF)
                .map(|_| AtomicU64::new(0))
                .collect::<Box<[AtomicU64]>>(),
        ));
        match slot.compare_exchange(
            std::ptr::null_mut(),
            made,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => at = made,
            Err(theirs) => {
                // SAFETY: ours, never shared.
                drop(unsafe { Box::from_raw(made) });
                at = theirs;
            }
        }
    }
    // SAFETY: leaves are never freed.
    Some(&unsafe { &*at }[page % LEAF])
}

/// Before a walk of the write watch: a token for [`walked`], `None` if a
/// claim is under way (then the walk marks nothing).
pub(crate) fn walk_begin() -> Option<u64> {
    let claims = CLAIMS.load(Ordering::Acquire);
    (CLAIMING.load(Ordering::Acquire) == 0).then_some(claims)
}

/// A walk begun with `token` walked pages `[first, last)`: each page owned
/// (not being released) is marked with its word, if no claim began or ran
/// during the walk.
pub(crate) fn walked(first: usize, last: usize, token: Option<u64>) {
    let Some(token) = token else { return };
    if CLAIMING.load(Ordering::Acquire) != 0 || CLAIMS.load(Ordering::Acquire) != token {
        return;
    }
    for page in first..last {
        let Some(w) = word(page, false) else { continue };
        let cur = w.load(Ordering::Acquire);
        if cur != 0 && cur & RELEASING == 0 {
            if let Some(m) = mark_word(page, true) {
                m.store(cur, Ordering::Release);
            }
        }
    }
}

/// Whether a walk may leave `page` out: owned, armed, not being released,
/// and walked owned under this same word since.
#[inline]
pub(crate) fn walk_skips(page: usize) -> bool {
    let Some(w) = word(page, false) else {
        return false;
    };
    let cur = w.load(Ordering::Acquire);
    cur != 0
        && cur & RELEASING == 0
        && mark_word(page, false).is_some_and(|m| m.load(Ordering::Acquire) == cur)
}

/// A walk found `page` written though it skipped it as owned: it is walked
/// again from now on.
pub(crate) fn walk_unmark(page: usize) {
    if let Some(m) = mark_word(page, false) {
        m.store(0, Ordering::Release);
    }
}

fn claim_inner(at: usize, len: usize, owner: Owner, hold: bool, mut done: Claimed) -> Claimed {
    let end = at.saturating_add(len);
    let first = at / PAGE;
    let last = end.div_ceil(PAGE);
    let eager = |done: &mut Claimed, page: usize| {
        let (a, b) = ((page * PAGE).max(at), ((page + 1) * PAGE).min(end));
        match done.eager.last_mut() {
            Some(e) if e.1 == a => e.1 = b,
            _ => done.eager.push((a, b)),
        }
    };
    let Some(h) = hooks().filter(|_| on()) else {
        for page in first..last {
            eager(&mut done, page);
        }
        COUNTS
            .eager
            .fetch_add((last - first) as u64, Ordering::Relaxed);
        return done;
    };
    let slot = slot_of(owner.copy);
    let mine = pack(OWNED, slot, owner.submission);
    let fresh = if hold {
        pack(RELEASING, slot, owner.submission)
    } else {
        mine
    };
    // Pages to arm, in runs; reverted to the CPU if arming is refused.
    let mut new: Vec<usize> = Vec::new();
    for page in first..last {
        // Stage 3's moved class (`crate::s31::in_class`): one owner for all
        // its copies (the tile), no demotion (there is no eager way back);
        // another address of a page this owner holds is its own.
        #[cfg(windows)]
        let class = crate::s31::in_class((page * PAGE) as u64);
        #[cfg(not(windows))]
        let class = false;
        if class && let Some(other) = alias_of(page) {
            let same = word(other, false).is_some_and(|w| {
                let cur = w.load(Ordering::Acquire);
                cur & RELEASING == 0 && cur >> SLOT_SHIFT & SLOT_MASK == slot
            });
            if same {
                done.reclaimed += 1;
            } else {
                eager(&mut done, page);
            }
            continue;
        }
        // Demoted, or another address of a page owned already.
        if !class && (demoted(page) || alias_of(page).is_some()) {
            eager(&mut done, page);
            continue;
        }
        let Some(w) = word(page, true) else {
            eager(&mut done, page);
            continue;
        };
        let cur = w.load(Ordering::Acquire);
        if cur == 0 {
            if w.compare_exchange(0, fresh, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                // A new claim: walked again before it is left out, even if
                // its word is the one a walk marked before a release.
                walk_unmark(page);
                new.push(page);
            } else {
                eager(&mut done, page);
            }
        } else if cur & RELEASING == 0
            && cur >> SLOT_SHIFT & SLOT_MASK == slot
            && w.compare_exchange(cur, mine, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            done.reclaimed += 1;
        } else {
            // Another copy's, or being released: this flight's writes come
            // back the eager way once.
            eager(&mut done, page);
        }
    }
    // Arm the new pages in runs.
    let mut i = 0;
    while i < new.len() {
        let mut j = i + 1;
        while j < new.len() && new[j] == new[j - 1] + 1 {
            j += 1;
        }
        let (a, n) = (new[i] * PAGE, (j - i) * PAGE);
        if (h.arm)(a, n) {
            done.pages += j - i;
            if hold {
                done.held.extend(new[i]..new[j - 1] + 1);
            }
            slab(|s| {
                s.pages
                    .entry(owner.copy)
                    .or_default()
                    .extend(new[i]..new[j - 1] + 1)
            });
        } else {
            for &page in &new[i..j] {
                if let Some(w) = word(page, false) {
                    let _ = w.compare_exchange(fresh, 0, Ordering::AcqRel, Ordering::Acquire);
                }
                eager(&mut done, page);
            }
            COUNTS.refused.fetch_add((j - i) as u64, Ordering::Relaxed);
        }
        i = j;
    }
    COUNTS
        .claimed
        .fetch_add(done.pages as u64, Ordering::Relaxed);
    COUNTS.claimed_bytes.fetch_add(
        ((done.pages + done.reclaimed) * PAGE) as u64,
        Ordering::Relaxed,
    );
    COUNTS
        .reclaimed
        .fetch_add(done.reclaimed as u64, Ordering::Relaxed);
    COUNTS.eager.fetch_add(
        done.eager
            .iter()
            .map(|e| e.1.div_ceil(PAGE) - e.0 / PAGE)
            .sum::<usize>() as u64,
        Ordering::Relaxed,
    );
    done
}

/// What a [`release`] did.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Released {
    pub pages: usize,
    /// Bytes fetched from the card (0 for pages dropped whole).
    pub fetched: usize,
}

/// Makes `[at, at + len)` CPU-current again, for `why`: for each page not
/// CPU-current, waits for the claiming submission, fetches the page from
/// the owner's card copy, writes it into title memory through the
/// section, gives the access back and tells the page's consumers. A page
/// another thread is releasing is waited for. Never called with the
/// guards', the journal's or the remapping lock held.
pub(crate) fn release(at: usize, len: usize, why: Release) -> Released {
    release_pages(at, len, why, false)
}

/// Ends the hold [`claim_held`] put on `page`: kept owned, or given back
/// with nothing fetched ([`Release::Stale`]: title memory there is newer
/// than what the card copy took). Releases waiting for it go on then. A
/// page not held is left alone.
pub(crate) fn settle(page: usize, keep: bool) {
    let Some(w) = word(page, false) else {
        return;
    };
    let cur = w.load(Ordering::Acquire);
    if cur & (OWNED | RELEASING) != RELEASING {
        return;
    }
    if keep {
        w.store(cur ^ RELEASING ^ OWNED, Ordering::Release);
        return;
    }
    let h = hooks().expect("pages held with no hooks");
    let copy = copy_at(cur >> SLOT_SHIFT & SLOT_MASK);
    let a = page * PAGE;
    (h.disarm)(a, PAGE);
    w.store(0, Ordering::Release);
    slab(|s| {
        if let Some(p) = s.pages.get_mut(&copy) {
            p.remove(&page);
        }
    });
    (h.written)(a, PAGE);
    COUNTS.releases[Release::Stale as usize].fetch_add(1, Ordering::Relaxed);
}

/// A kernel call (or DirectStorage) is about to write `[at, at + len)`:
/// pages it writes whole are given back with nothing fetched; pages it
/// writes in part are released (R3).
pub(crate) fn before_kernel_write(at: usize, len: usize) -> Released {
    before_write(at, len, Release::KernelCall)
}

/// [`before_kernel_write`] for `why`: pages written whole are given back
/// with nothing fetched, pages written in part are released.
fn before_write(at: usize, len: usize, why: Release) -> Released {
    let end = at.saturating_add(len);
    let (wa, wb) = (at.div_ceil(PAGE), end / PAGE);
    if wa >= wb {
        return release(at, len, why);
    }
    let mut r = release_pages(wa * PAGE, (wb - wa) * PAGE, why, true);
    for (a, b) in [(at, wa * PAGE), (wb * PAGE, end)] {
        if a < b {
            let p = release(a, b - a, why);
            r.pages += p.pages;
            r.fetched += p.fetched;
        }
    }
    r
}

/// Before our own CPU read of title memory `[at, at + len)` (R4: copies,
/// fills, refreshes, read-backs): its pages that are not CPU-current are
/// released. One load per page when nothing is owned.
#[inline]
#[track_caller]
pub(crate) fn before_our_read(at: usize, len: usize) {
    if on() && owned_in(at, len) {
        CALLER.set(Some(std::panic::Location::caller()));
        let _r = release(at, len, Release::OurCopy);
        CALLER.set(None);
        #[cfg(feature = "diagnostics")]
        crate::hints::fetched(at, _r.pages * PAGE, false, true);
    }
}

/// Before our own CPU write into title memory `[at, at + len)` (R4): pages
/// it writes whole are given back with nothing fetched, the rest released.
#[inline]
#[track_caller]
pub(crate) fn before_our_write(at: usize, len: usize) {
    if on() && owned_in(at, len) {
        CALLER.set(Some(std::panic::Location::caller()));
        let _r = before_write(at, len, Release::OurCopy);
        CALLER.set(None);
        #[cfg(feature = "diagnostics")]
        crate::hints::fetched(at, _r.pages * PAGE, true, true);
    }
}

/// Before `consumer` takes `[from, to)` (S1's `take`): pages another copy
/// owns are released first (R2); its own are current on its card.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn before_take(consumer: ConsumerId, from: usize, to: usize) -> Released {
    let mut r = Released::default();
    for page in from / PAGE..to.div_ceil(PAGE) {
        match state(page) {
            State::Owned(o) | State::Releasing(o) if o.copy != consumer => {
                let p = release(page * PAGE, PAGE, Release::OtherConsumer);
                r.pages += p.pages;
                r.fetched += p.fetched;
            }
            _ => {}
        }
    }
    r
}

/// The fault handler's question (R1), asked first for reads and writes:
/// whether `at` faulted because its page is not CPU-current. If so the
/// page is released and the access may be retried.
pub(crate) fn on_fault(at: usize) -> bool {
    let page = at / PAGE;
    if !owned(page) {
        return false;
    }
    release(page * PAGE, PAGE, Release::TitleFault);
    true
}

/// Releases every page `copy` owns, before its card copy is let go (R7).
pub(crate) fn release_all_of(copy: ConsumerId, why: Release) -> Released {
    let pages: Vec<usize> = slab(|s| {
        s.pages
            .get(&copy)
            .map(|p| p.iter().copied().collect())
            .unwrap_or_default()
    });
    let mut r = Released::default();
    for page in pages {
        let p = release(page * PAGE, PAGE, why);
        r.pages += p.pages;
        r.fetched += p.fetched;
    }
    r
}

thread_local! {
    /// The call site of ours behind an [`Release::OurCopy`] release
    /// ([`before_our_read`], [`before_our_write`]), for [`crate::s31::reader`].
    static CALLER: std::cell::Cell<Option<&'static std::panic::Location<'static>>> =
        const { std::cell::Cell::new(None) };
}

/// Microseconds in releases by why, since the last line (release builds
/// too): waiting (for the claiming flight or another thread's fetch), and
/// fetching and writing back.
static WAIT_US: [AtomicU64; RELEASES] = [const { AtomicU64::new(0) }; RELEASES];
static FETCH_US: [AtomicU64; RELEASES] = [const { AtomicU64::new(0) }; RELEASES];

fn release_pages(at: usize, len: usize, why: Release, whole: bool) -> Released {
    if len == 0 {
        return Released::default();
    }
    let began = std::time::Instant::now();
    let mut fetch_us = 0u64;
    let r = release_timed(at, len, why, whole, &mut fetch_us);
    if r.pages > 0 {
        let all = began.elapsed().as_micros() as u64;
        let wait = all.saturating_sub(fetch_us);
        WAIT_US[why as usize].fetch_add(wait, Ordering::Relaxed);
        FETCH_US[why as usize].fetch_add(fetch_us, Ordering::Relaxed);
        if let Some(site) = CALLER.get() {
            crate::s31::reader(
                site,
                crate::s31::in_class(at as u64),
                r.pages,
                wait,
                fetch_us,
            );
        }
    }
    r
}

/// The per-why release times and pages per frame (release builds too).
pub(crate) fn stall_line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    const NAMES: [&str; RELEASES] = [
        "title fault",
        "other consumer",
        "kernel",
        "our copy",
        "held copy",
        "remap",
        "copy let go",
        "new copy",
        "shutdown",
        "stale private",
    ];
    let t = |a: &AtomicU64| a.swap(0, Ordering::Relaxed) as f64 / frames / 1000.0;
    let parts: Vec<String> = (0..RELEASES)
        .filter_map(|i| {
            let (w, f) = (t(&WAIT_US[i]), t(&FETCH_US[i]));
            (w + f > 0.0).then(|| format!("{} {w:.2} waiting + {f:.2} fetching", NAMES[i]))
        })
        .collect();
    tracing::info!(
        "lazy copy-back stalls per frame, ms of the releasing threads: {}",
        if parts.is_empty() {
            "none".to_string()
        } else {
            parts.join(", ")
        }
    );
}

fn release_timed(at: usize, len: usize, why: Release, whole: bool, fetch_us: &mut u64) -> Released {
    let mut r = Released::default();
    let end = at.saturating_add(len);
    // Pages asked for at another address of theirs: their owned page.
    let mut pages: Vec<usize> = (at / PAGE..end.div_ceil(PAGE))
        .map(|p| alias_of(p).unwrap_or(p))
        .collect();
    pages.sort_unstable();
    pages.dedup();
    // Take each page this thread releases: Owned -> Releasing.
    let mut mine: Vec<(usize, u64)> = Vec::new();
    for page in pages {
        let Some(w) = word(page, false) else {
            continue;
        };
        loop {
            let cur = w.load(Ordering::Acquire);
            if cur == 0 {
                break;
            }
            if cur & RELEASING != 0 {
                // Another thread fetches it: wait until it is current.
                std::thread::yield_now();
                continue;
            }
            if w.compare_exchange(cur, cur | RELEASING, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                mine.push((page, cur));
                break;
            }
        }
    }
    if mine.is_empty() {
        return r;
    }
    let h = hooks().expect("pages owned with no hooks");
    // In runs of consecutive pages with the same owner word.
    let mut i = 0;
    while i < mine.len() {
        let mut j = i + 1;
        while j < mine.len() && mine[j].0 == mine[j - 1].0 + 1 && mine[j].1 == mine[i].1 {
            j += 1;
        }
        let (a, n) = (mine[i].0 * PAGE, (j - i) * PAGE);
        let w = mine[i].1;
        let owner = Owner {
            copy: copy_at(w >> SLOT_SHIFT & SLOT_MASK),
            submission: w & SUBMISSION_MASK,
        };
        if !whole {
            #[cfg(feature = "diagnostics")]
            let began = std::time::Instant::now();
            (h.wait)(owner.submission);
            #[cfg(feature = "diagnostics")]
            if matches!(why, Release::TitleFault) {
                COUNTS
                    .title_wait_us
                    .fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            let fetching = std::time::Instant::now();
            let mut buf = vec![0u8; n];
            let got = (h.fetch)(owner, a, &mut buf);
            if got {
                (h.write)(a, &buf);
            }
            *fetch_us += fetching.elapsed().as_micros() as u64;
            if got {
                r.fetched += n;
            } else {
                COUNTS
                    .fetch_failed
                    .fetch_add((j - i) as u64, Ordering::Relaxed);
                tracing::error!(
                    at = a,
                    len = n,
                    copy = owner.copy,
                    "lazy copy-back: the card copy's bytes could not be fetched; title memory there is stale"
                );
            }
        }
        (h.disarm)(a, n);
        for &(page, _) in &mine[i..j] {
            if let Some(word) = word(page, false) {
                word.store(0, Ordering::Release);
            }
            walk_unmark(page);
        }
        slab(|s| {
            if let Some(p) = s.pages.get_mut(&owner.copy) {
                for &(page, _) in &mine[i..j] {
                    p.remove(&page);
                }
            }
        });
        (h.written)(a, n);
        i = j;
    }
    r.pages = mine.len();
    // A page the title, or a copy of ours, keeps reading is not a page
    // nobody reads: after [`DEMOTE`] such releases it stays eager (run 276:
    // ~140 blocks a frame our refreshes read, released and claimed again
    // at every submission, each a fence wait and a fetch).
    if matches!(why, Release::TitleFault | Release::OurCopy) {
        let mut f = FAULTED.lock().unwrap_or_else(|e| e.into_inner());
        let m = f.get_or_insert_with(HashMap::new);
        for &(page, _) in &mine {
            let n = m.entry(page).or_insert(0);
            *n += 1;
            if *n == DEMOTE {
                COUNTS.demoted.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    COUNTS.releases[why as usize].fetch_add(r.pages as u64, Ordering::Relaxed);
    COUNTS.fetched[why as usize].fetch_add(r.fetched as u64, Ordering::Relaxed);
    r
}

struct Counts {
    claimed: AtomicU64,
    claimed_bytes: AtomicU64,
    reclaimed: AtomicU64,
    eager: AtomicU64,
    refused: AtomicU64,
    demoted: AtomicU64,
    fetch_failed: AtomicU64,
    /// Microseconds title threads waited for a claiming flight in their
    /// faults' releases.
    title_wait_us: AtomicU64,
    releases: [AtomicU64; RELEASES],
    fetched: [AtomicU64; RELEASES],
}

static COUNTS: Counts = Counts {
    claimed: AtomicU64::new(0),
    claimed_bytes: AtomicU64::new(0),
    reclaimed: AtomicU64::new(0),
    eager: AtomicU64::new(0),
    refused: AtomicU64::new(0),
    demoted: AtomicU64::new(0),
    fetch_failed: AtomicU64::new(0),
    title_wait_us: AtomicU64::new(0),
    releases: [const { AtomicU64::new(0) }; RELEASES],
    fetched: [const { AtomicU64::new(0) }; RELEASES],
};

/// The frame report's line, per frame over `frames` (counts taken).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let t = |a: &AtomicU64| a.swap(0, Ordering::Relaxed) as f64 / frames;
    const NAMES: [&str; RELEASES] = [
        "title fault",
        "other consumer",
        "kernel",
        "our copy",
        "held copy",
        "remap",
        "copy let go",
        "new copy",
        "shutdown",
        "stale private",
    ];
    let releases = NAMES
        .iter()
        .enumerate()
        .map(|(i, n)| {
            format!(
                "{n} {:.1} ({:.2} MB)",
                t(&COUNTS.releases[i]),
                t(&COUNTS.fetched[i]) / 1048576.0
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let owned = slab(|s| s.pages.values().map(BTreeSet::len).sum::<usize>());
    let quick = if claim_quick() {
        let q = QUICK
            .each_ref()
            .map(|q| q.swap(0, Ordering::Relaxed) as f64 / frames);
        format!(
            "; VICTORY_CLAIM_QUICK: {:.1} ranges claimed again in one pass ({:.1} pages); not: {:.1} outside one lazy kind, {:.1} a page not the copy's, {:.1} an alias, {:.1} demoted",
            q[0], q[1], q[2], q[3], q[4], q[5]
        )
    } else {
        String::new()
    };
    tracing::info!(
        "lazy copy-back per frame (VICTORY_LAZY_BACK): {:.1} pages claimed, {:.1} claimed again with nothing fetched ({:.2} MB not copied back), {:.1} left eager ({:.1} refused arming); released: {releases}; title threads waited {:.2} ms for claiming flights; {:.2} MB of sends left out for owned pages; {owned} pages owned now ({:.1} MB), {} pages demoted, {} fetches failed since the start{quick}",
        t(&COUNTS.claimed),
        t(&COUNTS.reclaimed),
        // Every page claimed or claimed again is a page not copied back.
        (COUNTS.claimed_bytes.swap(0, Ordering::Relaxed) as f64 / frames) / 1048576.0,
        t(&COUNTS.eager),
        t(&COUNTS.refused),
        t(&COUNTS.title_wait_us) / 1000.0,
        (crate::shadow::SENDS_SKIPPED.swap(0, Ordering::Relaxed) as f64 / frames) / 1048576.0,
        (owned * PAGE) as f64 / 1048576.0,
        COUNTS.demoted.load(Ordering::Relaxed),
        COUNTS.fetch_failed.load(Ordering::Relaxed),
    );
}

#[cfg(test)]
mod tests;
