//! Texture residency **policy** (WP-20, Sonnet under vk-mem): which levels a
//! texture should hold and which levels to drop under budget pressure. The
//! Vulkan mechanism (make or promote the image, null the views, retire)
//! stays in victory-vk `mem/residency.rs` and acts on these answers
//! (proposal S8 in `vk/mem-signatures-2026-12-02.md`).
//!
//! - **Levels on demand** (L6, L31): a texture holds only the levels whose
//!   title bytes are present, as one unbroken run from some level down to
//!   the mip tail; the tail (levels `tail_first..`) is all or nothing.
//!   With every level eager, run 361 took +3.6 GB and broke the picture.
//! - **Use stamps:** a submission that names a texture's view stamps it with
//!   the frame. Stamping is batched (one lock per submission, not per
//!   view). **A stamp means "last named", not "last sampled"**: a slot write,
//!   a re-write seen unchanged, a list hold, a title map of the texture's
//!   pages. A bindless slot written once and sampled for hundreds of frames
//!   keeps an old stamp, so a stamp says little about what is hot, only that
//!   a texture never named for a long time is cold. Nothing here orders by
//!   age alone because of that.
//! - **Eviction:** drops the finest resident levels of textures not named
//!   within `min_age` frames, never the tail, until enough bytes are freed:
//!   the texture a shrink frees the most from first, equal sizes oldest
//!   first, one shrink per texture ([`ResidencyPolicy::pick_evictions`]). A
//!   texture with dropped levels grows back when it is named again
//!   ([`ResidencyPolicy::to_grow_among`]).
//! - **Slots:** the backend knows which textures a descriptor slot names, however
//!   long ago it was written. It asks about those of
//!   [`ResidencyPolicy::slot_questions`], stamps the short ones anew and says
//!   which no eviction may take ([`ResidencyPolicy::set_slotted`]).
//!
//! Internal mutex; every method `&self`.
//!
//! **Frame clock:** frames are `u32` and wrap. Every age is
//! `now.wrapping_sub(last)`; a stamp "ahead" of `now` (age above
//! `i32::MAX`) counts as just used. `to_grow` has no `now`, so the policy
//! keeps the newest frame it was stamped with (`clock`) and measures
//! `since` and each texture's last use against it. A `since` ahead of the
//! clock matches nothing.
//!
//! **Tail:** a texture whose `tail_first` equals its level count has no
//! tail; its last level then stands in for one, so it is never evicted and
//! `wanted` needs it present. A texture with no levels is never wanted.
//!
//! **Untracked ids and bad arguments** are ignored, never a panic:
//! `set_present*`/`set_resident`/`forget`/`stamp` of an id that is not tracked
//! do nothing, a level out of range is ignored, `set_resident(Some(first))`
//! with `first` past the last level counts as `None`, and `track` of an id
//! that is already tracked starts it over (nothing present, nothing
//! resident).

use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::TextureId;
use crate::dense::{self, DenseAtomic};

/// What a texture holds now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resident {
    /// Finest level held (0 = all).
    pub first_level: u32,
    /// Bytes of the levels held.
    pub bytes: u64,
    pub last_used_frame: u32,
}

/// One eviction step for the backend to carry out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Eviction {
    pub texture: TextureId,
    /// The texture keeps levels `new_first..` only.
    pub new_first: u32,
    /// Bytes this frees.
    pub freed: u64,
}

/// One tracked texture.
struct Tex {
    level_bytes: Vec<u64>,
    /// First level of the tail, clamped to `0..=len`.
    tail_first: u32,
    /// `present[i]`: the title's bytes of level `i` are there.
    present: Vec<bool>,
    /// Finest level the backend holds; `None` = nothing.
    resident_first: Option<u32>,
    /// Bytes of `resident_first..` (kept in step with it).
    resident_bytes: u64,
    last_used: u32,
    /// `false` until the first stamp (then `last_used` means nothing).
    stamped: bool,
}

impl Tex {
    fn levels(&self) -> u32 {
        self.level_bytes.len() as u32
    }

    /// First level of what is never evicted and must be present to hold
    /// anything: the tail, or the last level when there is no tail.
    fn floor(&self) -> u32 {
        floor_level(self.levels(), self.tail_first)
    }

    fn bytes_from(&self, first: u32) -> u64 {
        self.level_bytes
            .get(first as usize..)
            .map_or(0, |s| s.iter().sum())
    }

    fn wanted(&self) -> Option<u32> {
        wanted_first(&self.present, self.tail_first)
    }

    fn target(&self) -> u32 {
        self.wanted().unwrap_or_else(|| self.floor())
    }
}

/// The first level of what is never evicted and must be present to hold
/// anything, for a texture of `levels` levels whose tail starts at
/// `tail_first`: the tail, or the last level when there is none (a
/// `tail_first` past the end is clamped to it). 0 for no levels.
pub fn floor_level(levels: u32, tail_first: u32) -> u32 {
    tail_first.min(levels.saturating_sub(1))
}

/// The finest level a texture should hold given which levels' bytes are
/// `present`: the start of the unbroken present run that reaches the end of
/// the chain from the tail's first level. `None` while any level of the tail
/// is missing, or with no levels. The policy's `wanted` and
/// `victory_vk::tex::create_present` (which needs the answer before the
/// policy knows the texture) are this function.
pub fn wanted_first(present: &[bool], tail_first: u32) -> Option<u32> {
    let floor = floor_level(present.len() as u32, tail_first) as usize;
    if present.is_empty() || !present[floor..].iter().all(|&p| p) {
        return None;
    }
    let mut l = floor;
    while l > 0 && present[l - 1] {
        l -= 1;
    }
    Some(l as u32)
}

#[derive(Default)]
struct Inner {
    textures: HashMap<TextureId, Tex>,
    /// Sum of every `resident_bytes`.
    total: u64,
    /// The newest frame any stamp named (wrapping order).
    clock: u32,
    any_stamp: bool,
    /// The tracked textures an eviction can shrink (resident levels above
    /// the floor), kept in step with `resident_first` by `track`, `forget`
    /// and `set_resident`. `pick_evictions` walks only these: run 1624 had
    /// ~227k tracked textures, most of them already at their floor (held
    /// small superseded ones), and the full walk under this lock was the
    /// residency step's largest part (`ev`, ~500 ms per 10 s on the title
    /// thread).
    ///
    /// vk-audit-spike-killer (run 1773: `ev` 113-158 ms per 10 s): each
    /// entry carries what the pick reads of the texture (the bytes one shrink
    /// frees and the locked stamp), so the walk reads this map only, not a
    /// `Tex` and its level vector per texture (two to three cache misses
    /// each, under the policy's lock).
    shrinkable: HashMap<TextureId, Shrink>,
    /// The tracked textures that hold some levels but not the finest, kept in
    /// step as `shrinkable` is: what may have to grow.
    short: HashSet<TextureId>,
    /// The textures no eviction takes, because a slot names them.
    slotted: HashSet<TextureId>,
}

/// A shrinkable texture's figures for [`ResidencyPolicy::pick_evictions`],
/// kept in step with its [`Tex`] by `sync_shrinkable` and `stamp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shrink {
    /// What one shrink frees at most: the bytes of the levels held above the
    /// floor (`level_bytes[resident_first..floor]`).
    freeable: u64,
    /// The locked stamp (`tex.stamped.then_some(tex.last_used)`).
    slow: Option<u32>,
}

/// `shrinkable` after `tex`'s `resident_first` changed.
fn sync_shrinkable(shrinkable: &mut HashMap<TextureId, Shrink>, t: TextureId, tex: &Tex) {
    match tex.resident_first {
        Some(f) if f < tex.floor() => {
            let freeable = tex.level_bytes[f as usize..tex.floor() as usize]
                .iter()
                .sum();
            shrinkable.insert(
                t,
                Shrink {
                    freeable,
                    slow: tex.stamped.then_some(tex.last_used),
                },
            );
        }
        _ => {
            shrinkable.remove(&t);
        }
    }
}

/// [`ResidencyPolicy::set_resident`] under the held lock.
fn set_resident_locked(g: &mut Inner, t: TextureId, first: Option<u32>) {
    let Inner {
        textures,
        total,
        shrinkable,
        short,
        ..
    } = g;
    let Some(tex) = textures.get_mut(&t) else {
        return;
    };
    let first = first.filter(|&f| f < tex.levels());
    let bytes = first.map_or(0, |f| tex.bytes_from(f));
    *total = *total - tex.resident_bytes + bytes;
    tex.resident_first = first;
    tex.resident_bytes = bytes;
    sync_shrinkable(shrinkable, t, tex);
    if first.is_some_and(|f| f > 0) {
        short.insert(t);
    } else {
        short.remove(&t);
    }
}

/// Slots of the lock-free use table for ids past [`dense::CAP`] (WP-M17's
/// hashed table, kept as the fallback): a power of two.
const USE_SLOTS: usize = 1 << 12;

/// A dense use stamp: the frame, 0 = never stamped. Frame 0 is stored as
/// `u32::MAX` (it then reads one frame older, the safe side: never younger).
#[inline]
fn stamp_word(frame: u32) -> u32 {
    if frame == 0 { u32::MAX } else { frame }
}

pub struct ResidencyPolicy {
    inner: Mutex<Inner>,
    /// Textures `to_grow_among` has examined, all-time. A counter, not a
    /// log: the test of "no full scan" reads the difference around a call.
    grow_visited: AtomicU64,
    /// **The lock-free use stamps** ([`ResidencyPolicy::note_use`], WP-M17;
    /// dense since vk-note-use-lockfree): one `u32` per texture id, indexed
    /// by the id itself ([`DenseAtomic`]), the frame of its newest use (0 =
    /// never; see [`stamp_word`]). The recorder stamps a texture per
    /// descriptor written, on every title thread, so a store must not take
    /// `inner`. Exact per id: the old 64K-slot hashed table lost the stamps
    /// of ids that shared a slot (runs reach ~230k ids, ~53k live), which
    /// made those textures look never used to the eviction.
    dense: DenseAtomic<AtomicU32>,
    /// Ids at or past [`dense::CAP`]: the old hashed table, one word per
    /// slot, `frame << 32 | texture id`, the slot being the id's low bits. A
    /// slot belongs to the id it names: a reader for another id finds it
    /// "not stamped here" (the locked stamp, if any, is what remains). A
    /// collision only makes the evicted-first side older, never a texture
    /// look newer than it is. 0 = empty.
    uses: Box<[AtomicU64]>,
    /// The newest frame `note_use` named, with bit 32 set once it has named
    /// one (the lock-free half of `Inner::clock`).
    fast_clock: AtomicU64,
}

/// Is `a` the same frame as `b` or later, on the wrapping clock?
fn at_or_after(a: u32, b: u32) -> bool {
    a.wrapping_sub(b) <= i32::MAX as u32
}

/// The later of two frames on the wrapping clock.
fn later(a: u32, b: u32) -> u32 {
    if at_or_after(a, b) { a } else { b }
}

fn use_slot(t: TextureId) -> usize {
    t.0 as usize & (USE_SLOTS - 1)
}

impl ResidencyPolicy {
    pub fn new() -> ResidencyPolicy {
        ResidencyPolicy {
            inner: Mutex::new(Inner::default()),
            grow_visited: AtomicU64::new(0),
            dense: DenseAtomic::new(),
            uses: (0..USE_SLOTS).map(|_| AtomicU64::new(0)).collect(),
            fast_clock: AtomicU64::new(0),
        }
    }

    /// The frame `note_use` last named for `t`, if any (for an id past the
    /// dense table: if its hashed slot still has it).
    fn fast_use(&self, t: TextureId) -> Option<u32> {
        if u64::from(t.0) < dense::CAP {
            let w = self.dense.get(u64::from(t.0))?.load(Ordering::Relaxed);
            return (w != 0).then_some(w);
        }
        let w = self.uses[use_slot(t)].load(Ordering::Relaxed);
        (w != 0 && w as u32 == t.0).then_some((w >> 32) as u32)
    }

    /// `t`'s last use: the later of the locked stamp and the lock-free one.
    fn last_use(&self, t: TextureId, tex: &Tex) -> Option<u32> {
        self.last_use_with(t, tex.stamped.then_some(tex.last_used))
    }

    /// [`Self::last_use`] given the locked stamp `slow`.
    #[inline]
    fn last_use_with(&self, t: TextureId, slow: Option<u32>) -> Option<u32> {
        match (slow, self.fast_use(t)) {
            (Some(a), Some(b)) => Some(later(a, b)),
            (a, b) => a.or(b),
        }
    }

    /// The newest frame either kind of stamp named, if any.
    fn clock_of(&self, g: &Inner) -> Option<u32> {
        let w = self.fast_clock.load(Ordering::Relaxed);
        let fast = (w >> 32 != 0).then_some(w as u32);
        match (g.any_stamp.then_some(g.clock), fast) {
            (Some(a), Some(b)) => Some(later(a, b)),
            (a, b) => a.or(b),
        }
    }

    /// The newest frame any stamp named (what `to_grow` and the backend's
    /// residency step measure ages against); 0 before the first stamp.
    pub fn clock(&self) -> u32 {
        let g = self.lock();
        self.clock_of(&g).unwrap_or(0)
    }

    /// Textures [`ResidencyPolicy::to_grow_among`] has examined since the
    /// policy was made (WP-20b: a call must cost the candidates, never every
    /// tracked texture).
    pub fn grow_visited(&self) -> u64 {
        self.grow_visited.load(Ordering::Relaxed)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        // The state has no invariant a panic elsewhere can leave half-made
        // across the lock (every method finishes its edit before it can
        // panic), so a poisoned lock is still good.
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Starts tracking `t`: `level_bytes[i]` is level `i`'s size; levels
    /// `tail_first..` are the mip tail (`tail_first <= level_bytes.len()`).
    /// No level is present yet; nothing is resident.
    pub fn track(&self, t: TextureId, level_bytes: &[u64], tail_first: u32) {
        let tex = Tex {
            level_bytes: level_bytes.to_vec(),
            tail_first: tail_first.min(level_bytes.len() as u32),
            present: vec![false; level_bytes.len()],
            resident_first: None,
            resident_bytes: 0,
            last_used: 0,
            stamped: false,
        };
        let mut g = self.lock();
        if let Some(old) = g.textures.insert(t, tex) {
            g.total -= old.resident_bytes;
        }
        // Nothing resident yet: not shrinkable, not short of a level. A slot
        // that named the id named another texture.
        g.shrinkable.remove(&t);
        g.short.remove(&t);
        g.slotted.remove(&t);
    }

    /// Stops tracking `t` (destroyed).
    pub fn forget(&self, t: TextureId) {
        let mut g = self.lock();
        if let Some(old) = g.textures.remove(&t) {
            g.total -= old.resident_bytes;
        }
        g.shrinkable.remove(&t);
        g.short.remove(&t);
        g.slotted.remove(&t);
    }

    /// The textures for which it matters whether a slot names them: those
    /// that hold fewer levels than wanted and, with `shrinkable`, those an
    /// eviction could take levels from. By id.
    pub fn slot_questions(&self, shrinkable: bool) -> Vec<TextureId> {
        let g = self.lock();
        let short = g.short.iter().filter(|t| {
            let tex = g.textures.get(t);
            tex.is_some_and(|tex| tex.wanted() < tex.resident_first && tex.wanted().is_some())
        });
        let more = shrinkable.then(|| g.shrinkable.keys());
        let mut ids: Vec<TextureId> = short.chain(more.into_iter().flatten()).copied().collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// The textures [`Self::pick_evictions`] leaves alone from now on, in
    /// place of the last call's: a slot names each, so it is in use whatever
    /// its stamp says.
    pub fn set_slotted(&self, ids: Vec<TextureId>) {
        let ids = ids.into_iter().collect();
        self.lock().slotted = ids;
    }

    /// The title's bytes of `level` are now present (mapped and written) or
    /// gone (unmapped).
    pub fn set_present(&self, t: TextureId, level: u32, present: bool) {
        if let Some(tex) = self.lock().textures.get_mut(&t) {
            if let Some(p) = tex.present.get_mut(level as usize) {
                *p = present;
            }
        }
    }

    /// [`Self::set_present`] for levels `0..present.len()` of `t` under
    /// **one** lock, and [`Self::target`] just before and just after. `None`:
    /// not tracked.
    pub fn set_present_levels(&self, t: TextureId, present: &[bool]) -> Option<(u32, u32)> {
        let mut g = self.lock();
        let tex = g.textures.get_mut(&t)?;
        let before = tex.target();
        for (p, &there) in tex.present.iter_mut().zip(present) {
            *p = there;
        }
        Some((before, tex.target()))
    }

    /// The finest level `t` should hold: the smallest `l` such that every
    /// level from `l` to the end is present. `None` while any tail level is
    /// missing (then the texture holds nothing and views read a null).
    pub fn wanted(&self, t: TextureId) -> Option<u32> {
        self.lock().textures.get(&t).and_then(Tex::wanted)
    }

    /// The backend made `t` hold levels `first..` (`None`: nothing).
    pub fn set_resident(&self, t: TextureId, first: Option<u32>) {
        set_resident_locked(&mut self.lock(), t, first);
    }

    /// [`Self::set_resident`] for each of `items`, in order, under **one**
    /// lock (vk-audit-spike-killer: a residency step's phase 2 finishes up to
    /// 32 swaps at once and took the policy's lock once per swap).
    pub fn set_resident_many(&self, items: &[(TextureId, Option<u32>)]) {
        if items.is_empty() {
            return;
        }
        let mut g = self.lock();
        for &(t, first) in items {
            set_resident_locked(&mut g, t, first);
        }
    }

    pub fn resident(&self, t: TextureId) -> Option<Resident> {
        let g = self.lock();
        let tex = g.textures.get(&t)?;
        Some(Resident {
            first_level: tex.resident_first?,
            bytes: tex.resident_bytes,
            last_used_frame: self.last_use(t, tex).unwrap_or(tex.last_used),
        })
    }

    /// A use of `t` in `frame`, from any thread, **without a lock** (loads
    /// and stores only; vk-lead's condition for the recorder's and the
    /// descriptor writer's per-texture call). Same meaning as [`stamp`]: an
    /// older frame never moves the last use back, an untracked id is ignored
    /// when read. Races between two threads can lose one of two stamps that
    /// name nearly the same frame, which only makes a use look a frame older.
    ///
    /// [`stamp`]: ResidencyPolicy::stamp
    pub fn note_use(&self, t: TextureId, frame: u32) {
        self.store_use(t, frame, None);
    }

    /// [`note_use`](ResidencyPolicy::note_use) at most once per epoch of
    /// `1 << shift` frames per texture (vk-note-use-lockfree; the descriptor
    /// sync's ~30k+ unchanged slots a frame): stores only when `t`'s stamp
    /// is from an earlier epoch (or there is none), so a texture named every
    /// frame keeps the first frame of the current epoch, as the per-thread
    /// cache that this replaces kept it at best. Returns whether it stored:
    /// the caller's once-an-epoch work follows a `true`. Ids past
    /// [`dense::CAP`] stamp as `note_use` does and return whether that
    /// stored. The clock still follows every frame.
    #[inline]
    pub fn note_use_epoch(&self, t: TextureId, frame: u32, shift: u32) -> bool {
        self.store_use(t, frame, Some(shift))
    }

    #[inline]
    fn store_use(&self, t: TextureId, frame: u32, epoch_shift: Option<u32>) -> bool {
        if t.0 == 0 {
            return false;
        }
        let stored = if let Some(slot) = self.dense.entry(u64::from(t.0)) {
            let cur = slot.load(Ordering::Relaxed);
            let w = stamp_word(frame);
            // Never stamped, or a newer frame (of a later epoch, when
            // throttled). The same frame again, or an older one: nothing.
            let newer = cur == 0
                || (w != cur
                    && at_or_after(frame, cur)
                    && epoch_shift.is_none_or(|s| cur >> s != frame >> s));
            if newer {
                slot.store(w, Ordering::Relaxed);
            }
            newer
        } else {
            let slot = &self.uses[use_slot(t)];
            let cur = slot.load(Ordering::Relaxed);
            // Same texture, same or a newer frame already there: nothing to
            // store (the common case: the same texture named again within a
            // frame).
            let newer = cur as u32 != t.0
                || (frame != (cur >> 32) as u32 && at_or_after(frame, (cur >> 32) as u32));
            if newer {
                slot.store((u64::from(frame) << 32) | u64::from(t.0), Ordering::Relaxed);
            }
            newer
        };
        let c = self.fast_clock.load(Ordering::Relaxed);
        if c >> 32 == 0 || (frame != c as u32 && at_or_after(frame, c as u32)) {
            self.fast_clock
                .store((1 << 32) | u64::from(frame), Ordering::Relaxed);
        }
        stored
    }

    /// The level `t`'s image should be made at (or swapped to) given what the
    /// title has present: [`wanted`](ResidencyPolicy::wanted), or the tail's
    /// first level while the tail is not whole (the image holds at least the
    /// tail, whatever the title has mapped). `None`: not tracked.
    pub fn target(&self, t: TextureId) -> Option<u32> {
        self.lock().textures.get(&t).map(Tex::target)
    }

    /// Bytes of levels `first..` of `t` (`None`: not tracked). What a grow to
    /// `first` costs is `bytes_from(first) - bytes_from(held)`.
    pub fn bytes_from(&self, t: TextureId, first: u32) -> Option<u64> {
        self.lock()
            .textures
            .get(&t)
            .map(|tex| tex.bytes_from(first))
    }

    /// A submission in `frame` named these textures' views.
    pub fn stamp(&self, ts: &[TextureId], frame: u32) {
        let mut g = self.lock();
        if !g.any_stamp || !at_or_after(g.clock, frame) {
            g.clock = frame;
            g.any_stamp = true;
        }
        let Inner {
            textures,
            shrinkable,
            ..
        } = &mut *g;
        for t in ts {
            if let Some(tex) = textures.get_mut(t) {
                // A late, older stamp never moves the last use back.
                if !tex.stamped || at_or_after(frame, tex.last_used) {
                    tex.last_used = frame;
                    tex.stamped = true;
                    // The pick's copy of the locked stamp.
                    if let Some(s) = shrinkable.get_mut(t) {
                        s.slow = Some(frame);
                    }
                }
            }
        }
    }

    /// WP-M25 (read only): the last use of each of `ids`, in order: the later
    /// of the locked stamp and the lock-free one, `None` for an id never
    /// stamped (or whose use slot a later id took). One lock for the whole
    /// call; an id the policy does not track still has its lock-free stamp.
    /// The audit's age figures read it.
    pub fn last_uses(&self, ids: &[TextureId]) -> Vec<Option<u32>> {
        let g = self.lock();
        ids.iter()
            .map(|&t| match g.textures.get(&t) {
                Some(tex) => self.last_use(t, tex),
                None => self.fast_use(t),
            })
            .collect()
    }

    /// Which of `candidates` should grow (WP-20b, vk-lead's call 6; this
    /// replaced the scan over every tracked texture). `candidates` are the
    /// textures the recorder noted as used while not fully resident. Returns
    /// those used since `since` (wrapping frame clock) that hold coarser
    /// levels than `wanted` (or nothing while something is wanted): `(t,
    /// wanted first level)`, up to `limit`, most recently used first (then
    /// id). An id twice in `candidates` counts once; one that is not
    /// tracked, never stamped, used before `since`, with nothing wanted, or
    /// already holding what is wanted is left out.
    ///
    /// Examines only the candidates (each distinct one bumps
    /// [`ResidencyPolicy::grow_visited`] once): the cost is the set's size,
    /// whatever is tracked.
    pub fn to_grow_among(
        &self,
        since: u32,
        limit: usize,
        candidates: &[TextureId],
    ) -> Vec<(TextureId, u32)> {
        let g = self.lock();
        let Some(clock) = self.clock_of(&g) else {
            return Vec::new();
        };
        if limit == 0 || !at_or_after(clock, since) {
            return Vec::new();
        }
        let window = clock.wrapping_sub(since);
        let mut seen = std::collections::HashSet::with_capacity(candidates.len());
        let mut hits: Vec<(u32, TextureId, u32)> = Vec::new();
        for &id in candidates {
            if !seen.insert(id) {
                continue;
            }
            self.grow_visited.fetch_add(1, Ordering::Relaxed);
            let Some(tex) = g.textures.get(&id) else {
                continue;
            };
            let Some(last_used) = self.last_use(id, tex) else {
                continue; // never stamped
            };
            let age = clock.wrapping_sub(last_used);
            if age > window {
                continue; // last used before `since`
            }
            let Some(want) = tex.wanted() else { continue };
            if tex.resident_first.is_none_or(|have| have > want) {
                hits.push((age, id, want));
            }
        }
        hits.sort_unstable_by_key(|&(age, id, _)| (age, id));
        hits.truncate(limit);
        hits.into_iter().map(|(_, id, want)| (id, want)).collect()
    }

    /// Picks drops that free at least `bytes` (or everything allowed):
    /// textures not used within `min_age` frames of `now`, and not named by a
    /// slot as far as [`Self::set_slotted`] was told; from each, its
    /// finest levels one at a time down to (not including) the tail. Does not
    /// change state: the backend calls `set_resident` as it carries each out.
    ///
    /// **Order (WP-M17).** A stamp is only "last named" (see the module doc),
    /// so age alone must not decide: a slot written once and sampled for
    /// hundreds of frames looks old. Among the textures older than `min_age`,
    /// the one a shrink frees the most from (its resident bytes above the
    /// tail) goes first; equal sizes go oldest first (a never-stamped texture
    /// is the oldest), then by id. Each texture appears once, in a run of
    /// consecutive evictions (its levels), so the backend makes one shrink of
    /// it, to the coarsest level named.
    pub fn pick_evictions(&self, now: u32, min_age: u32, bytes: u64) -> Vec<Eviction> {
        let mut out = Vec::new();
        if bytes == 0 {
            return out;
        }
        let g = self.lock();
        // (freeable bytes, age, id), as a max-heap in the order below:
        // never-stamped textures are the oldest of all. Only the shrinkable
        // set is walked (the others hold nothing above their floor), and the
        // heap is built in O(n) and popped only until `bytes` is reached, in
        // place of a full sort: the same evictions, in the same order.
        //
        // vk-audit-spike-killer: the walk reads the shrinkable map's own
        // figures (`Shrink`: the freeable bytes and the locked stamp, kept in
        // step by `set_resident`, `track`, `forget` and `stamp`) and the
        // lock-free stamp; no `Tex` is looked up until the heap is popped.
        let mut eligible: Vec<(u64, u64, std::cmp::Reverse<TextureId>)> =
            Vec::with_capacity(g.shrinkable.len());
        for (&id, s) in &g.shrinkable {
            if g.slotted.contains(&id) {
                continue;
            }
            let age = if let Some(last_used) = self.last_use_with(id, s.slow) {
                let age = now.wrapping_sub(last_used);
                if age < min_age || age > i32::MAX as u32 {
                    continue; // used lately (or stamped ahead of `now`)
                }
                u64::from(age)
            } else {
                u64::MAX
            };
            eligible.push((s.freeable, age, std::cmp::Reverse(id)));
        }
        let mut heap = std::collections::BinaryHeap::from(eligible);
        let mut freed = 0u64;
        'textures: while let Some((_, _, std::cmp::Reverse(id))) = heap.pop() {
            let Some(tex) = g.textures.get(&id) else {
                continue;
            };
            let first = tex.resident_first.unwrap_or(0);
            for level in first..tex.floor() {
                let b = tex.level_bytes[level as usize];
                out.push(Eviction {
                    texture: id,
                    new_first: level + 1,
                    freed: b,
                });
                freed = freed.saturating_add(b);
                if freed >= bytes {
                    break 'textures;
                }
            }
        }
        out
    }

    /// Bytes held by every tracked texture.
    pub fn resident_bytes(&self) -> u64 {
        self.lock().total
    }
}

impl Default for ResidencyPolicy {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: TextureId = TextureId(1);
    const U: TextureId = TextureId(2);
    // 4 levels: 64, 16, 4 bytes, then a 2-level tail (1 + 1).
    const LEVELS: [u64; 5] = [64, 16, 4, 1, 1];

    fn tracked(p: &ResidencyPolicy, t: TextureId) {
        p.track(t, &LEVELS, 3);
    }

    /// What the old scan answered, for the two textures these tests use:
    /// every one of them is a candidate.
    fn grow(p: &ResidencyPolicy, since: u32, limit: usize) -> Vec<(TextureId, u32)> {
        p.to_grow_among(since, limit, &[T, U])
    }

    /// A texture a slot names is no eviction's, however old its stamp, until
    /// the next answer, a new texture under its id or its end.
    #[test]
    fn what_a_slot_names_is_not_evicted() {
        let p = ResidencyPolicy::new();
        for t in [T, U] {
            tracked(&p, t);
            p.set_resident(t, Some(0));
        }
        p.stamp(&[T, U], 1);
        let picked = || {
            let all = p.pick_evictions(1000, 120, u64::MAX);
            let mut ids: Vec<_> = all.into_iter().map(|e| e.texture).collect();
            ids.dedup();
            ids.sort_unstable();
            ids
        };
        assert_eq!(picked(), [T, U]);
        p.set_slotted(vec![T]);
        assert_eq!(picked(), [U]);
        p.set_slotted(vec![U]);
        assert_eq!(picked(), [T]);
        p.forget(U);
        tracked(&p, U);
        p.set_resident(U, Some(0));
        assert_eq!(picked(), [T, U]);
    }

    /// What the backend asks its slots about: what is short of levels the
    /// title has, and what could be shrunk.
    #[test]
    fn slot_questions_name_the_short_and_the_shrinkable() {
        let p = ResidencyPolicy::new();
        let ids = [1, 2, 3, 4, 5].map(TextureId);
        let [whole, short, partly, tail, gone] = ids;
        for t in ids {
            tracked(&p, t);
            p.set_present_levels(t, &[true; 5]);
        }
        p.set_resident(whole, Some(0));
        p.set_resident(short, Some(1));
        // The title has only the tail of this one: nothing to grow into.
        p.set_present_levels(tail, &[false, false, false, true, true]);
        p.set_resident(tail, Some(3));
        p.set_resident(partly, Some(3));
        p.set_resident(gone, Some(2));
        p.forget(gone);
        assert_eq!(p.slot_questions(false), [short, partly]);
        assert_eq!(p.slot_questions(true), [whole, short, partly]);
        p.set_resident(partly, Some(0));
        p.set_resident(short, None);
        assert_eq!(p.slot_questions(false), []);
    }

    /// [`ResidencyPolicy::set_present_levels`] is `target`, `set_present`
    /// for each level and `target` again, for any tail and any number of
    /// levels given (fewer than the texture's, more, none).
    #[test]
    fn setting_every_level_at_once_is_setting_each() {
        let (one, each) = (ResidencyPolicy::new(), ResidencyPolicy::new());
        let mut seed = 0x7e57_ab1e_5eed_0001u64;
        let mut rnd = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        assert_eq!(one.set_present_levels(T, &[true]), None, "not tracked");
        for levels in 0..7u64 {
            let bytes: Vec<u64> = (0..levels).map(|l| 1 << (2 * (levels - l))).collect();
            for tail in 0..=levels as u32 {
                one.track(T, &bytes, tail);
                each.track(T, &bytes, tail);
                for _ in 0..40 {
                    let mut present: Vec<bool> = (0..rnd(9)).map(|_| rnd(4) != 0).collect();
                    if rnd(3) == 0 {
                        present.iter_mut().for_each(|p| *p = true);
                    }
                    let before = each.target(T).unwrap();
                    for (l, &there) in present.iter().enumerate() {
                        each.set_present(T, l as u32, there);
                    }
                    let after = each.target(T).unwrap();
                    assert_eq!(
                        one.set_present_levels(T, &present),
                        Some((before, after)),
                        "{levels} levels, tail {tail}, {present:?}"
                    );
                    assert_eq!(one.wanted(T), each.wanted(T));
                }
            }
        }
    }

    #[test]
    fn wanted_is_the_unbroken_run_down_to_a_whole_tail() {
        let p = ResidencyPolicy::new();
        tracked(&p, T);
        assert_eq!(p.wanted(T), None);
        p.set_present(T, 3, true);
        assert_eq!(p.wanted(T), None); // half a tail is nothing
        p.set_present(T, 4, true);
        assert_eq!(p.wanted(T), Some(3));
        p.set_present(T, 0, true); // level 0 without 1 and 2: a broken run
        assert_eq!(p.wanted(T), Some(3));
        p.set_present(T, 1, true);
        p.set_present(T, 2, true);
        assert_eq!(p.wanted(T), Some(0));
        p.set_present(T, 1, false);
        assert_eq!(p.wanted(T), Some(2));
    }

    #[test]
    fn resident_bytes_follow_set_resident() {
        let p = ResidencyPolicy::new();
        tracked(&p, T);
        tracked(&p, U);
        p.set_resident(T, Some(1)); // 16 + 4 + 1 + 1
        p.set_resident(U, Some(3)); // tail only
        assert_eq!(p.resident(T).unwrap().bytes, 22);
        assert_eq!(p.resident_bytes(), 24);
        p.set_resident(T, None);
        assert_eq!(p.resident(T), None);
        p.forget(U);
        assert_eq!(p.resident_bytes(), 0);
    }

    #[test]
    fn evictions_take_the_coldest_finest_levels_and_never_the_tail() {
        let p = ResidencyPolicy::new();
        for t in [T, U] {
            tracked(&p, t);
            for l in 0..5 {
                p.set_present(t, l, true);
            }
            p.set_resident(t, Some(0));
        }
        p.stamp(&[T], 10);
        p.stamp(&[U], 50);
        // U was used 10 frames ago: protected by min_age 20. T gives level 0.
        assert_eq!(
            p.pick_evictions(60, 20, 50),
            vec![Eviction {
                texture: T,
                new_first: 1,
                freed: 64
            }]
        );
        // Ask for more than T can give: T down to its tail, nothing of U.
        let e = p.pick_evictions(60, 20, 1000);
        assert_eq!(e.iter().map(|e| e.freed).sum::<u64>(), 84);
        assert!(e.iter().all(|e| e.texture == T && e.new_first <= 3));
        // Both cold: the least recently used goes first.
        let e = p.pick_evictions(200, 20, 70);
        assert_eq!(e[0].texture, T);
        assert_eq!(e[1].texture, T);
    }

    #[test]
    fn a_used_texture_below_its_wanted_levels_grows_back() {
        let p = ResidencyPolicy::new();
        tracked(&p, T);
        for l in 0..5 {
            p.set_present(T, l, true);
        }
        p.set_resident(T, Some(2)); // evicted earlier
        assert!(grow(&p, 5, 10).is_empty()); // not used since frame 5
        p.stamp(&[T], 7);
        assert_eq!(grow(&p, 5, 10), vec![(T, 0)]);
        p.set_resident(T, Some(0));
        assert!(grow(&p, 5, 10).is_empty());
    }

    fn all_present_and_resident(p: &ResidencyPolicy, t: TextureId) {
        tracked(p, t);
        for l in 0..5 {
            p.set_present(t, l, true);
        }
        p.set_resident(t, Some(0));
    }

    #[test]
    fn frame_clock_wraps_near_u32_max() {
        let p = ResidencyPolicy::new();
        all_present_and_resident(&p, T);
        all_present_and_resident(&p, U);
        // T used at MAX-5, U at 3 (8 frames later, after the wrap).
        p.stamp(&[T], u32::MAX - 5);
        p.stamp(&[U], 3);
        assert_eq!(p.resident(U).unwrap().last_used_frame, 3);
        // At now = 10: T is 16 old, U is 7 old. min_age 10 protects U only.
        let e = p.pick_evictions(10, 10, 1);
        assert_eq!(e.len(), 1);
        assert_eq!(e[0].texture, T);
        // min_age 20 protects both.
        assert!(p.pick_evictions(10, 20, 1000).is_empty());
        // Both cold: T (older across the wrap) goes first.
        let e = p.pick_evictions(100, 10, 70);
        assert_eq!((e[0].texture, e[1].texture), (T, T));
        let e = p.pick_evictions(100, 10, 1000);
        assert_eq!(e.iter().filter(|e| e.texture == T).count(), 3);
        assert_eq!(e[3].texture, U);
        // A stamp ahead of `now` (a submission in flight) is just used.
        p.stamp(&[T], 20);
        assert!(p.pick_evictions(10, 5, 1000).iter().all(|e| e.texture == U));
        assert_eq!(p.pick_evictions(10, 5, 1000).len(), 3);
        // Grow-back across the wrap: `since` before it, stamps on both sides.
        let p = ResidencyPolicy::new();
        for t in [T, U] {
            tracked(&p, t);
            for l in 0..5 {
                p.set_present(t, l, true);
            }
            p.set_resident(t, Some(3));
        }
        p.stamp(&[T], u32::MAX - 1);
        p.stamp(&[U], 2);
        assert_eq!(grow(&p, u32::MAX - 3, 10), vec![(U, 0), (T, 0)]);
        assert_eq!(grow(&p, 0, 10), vec![(U, 0)]);
        assert_eq!(grow(&p, u32::MAX - 3, 1), vec![(U, 0)]);
        // `since` ahead of the clock matches nothing.
        assert!(grow(&p, 3, 10).is_empty());
        // An older stamp arriving late does not move the last use back.
        p.stamp(&[U], u32::MAX - 100);
        assert_eq!(p.resident(U).unwrap().last_used_frame, 2);
    }

    #[test]
    fn forget_and_track_of_the_same_id() {
        let p = ResidencyPolicy::new();
        all_present_and_resident(&p, T);
        p.stamp(&[T], 9);
        assert_eq!(p.resident_bytes(), 86);
        // Tracking again starts over: nothing present, resident or used.
        tracked(&p, T);
        assert_eq!(p.wanted(T), None);
        assert_eq!(p.resident(T), None);
        assert_eq!(p.resident_bytes(), 0);
        assert!(grow(&p, 0, 10).is_empty());
        // Forget, then the same id again: fresh, and the old state is gone.
        all_present_and_resident(&p, T);
        p.forget(T);
        p.forget(T); // twice is fine
        assert_eq!(p.resident(T), None);
        assert_eq!(p.wanted(T), None);
        assert_eq!(p.resident_bytes(), 0);
        assert!(p.pick_evictions(1000, 0, 1000).is_empty());
        p.set_present(T, 0, true); // untracked: ignored
        p.set_resident(T, Some(0));
        p.stamp(&[T], 3);
        assert_eq!(p.resident_bytes(), 0);
        tracked(&p, T);
        assert_eq!(p.wanted(T), None);
        assert_eq!(p.resident(T), None);
        assert!(grow(&p, 0, 10).is_empty());
    }

    #[test]
    fn totals_stay_in_step_and_bad_arguments_are_ignored() {
        let p = ResidencyPolicy::new();
        tracked(&p, T);
        tracked(&p, U);
        p.set_resident(T, Some(0));
        p.set_resident(U, Some(2));
        assert_eq!(p.resident_bytes(), 86 + 6);
        p.set_resident(T, Some(0)); // same again: no double count
        assert_eq!(p.resident_bytes(), 92);
        p.set_resident(T, Some(9)); // past the last level: nothing
        assert_eq!(p.resident(T), None);
        assert_eq!(p.resident_bytes(), 6);
        tracked(&p, U); // re-track drops U's bytes
        assert_eq!(p.resident_bytes(), 0);
        p.set_present(T, 99, true); // out of range
        assert_eq!(p.wanted(T), None);
        // Nothing to give: zero bytes asked, or only tails held.
        p.set_resident(T, Some(3));
        assert!(p.pick_evictions(1000, 0, 0).is_empty());
        assert!(p.pick_evictions(1000, 0, 1000).is_empty());
    }

    #[test]
    fn no_tail_and_no_levels() {
        let p = ResidencyPolicy::new();
        // Three levels, no tail: the last level stands in for one.
        p.track(T, &[8, 4, 2], 3);
        assert_eq!(p.wanted(T), None);
        p.set_present(T, 2, true);
        assert_eq!(p.wanted(T), Some(2));
        p.set_present(T, 1, true);
        assert_eq!(p.wanted(T), Some(1));
        p.set_resident(T, Some(0));
        let e = p.pick_evictions(100, 0, 1000);
        assert_eq!(e.iter().map(|e| e.freed).sum::<u64>(), 12); // never level 2
        assert_eq!(e.last().unwrap().new_first, 2);
        // A tail_first past the end is clamped; no levels at all is fine.
        p.track(U, &[], 7);
        assert_eq!(p.wanted(U), None);
        p.set_resident(U, Some(0));
        assert_eq!(p.resident(U), None);
        p.stamp(&[U], 1);
        assert!(grow(&p, 0, 10).is_empty());
    }

    #[test]
    fn never_stamped_textures_are_the_first_to_go_and_never_grow() {
        let p = ResidencyPolicy::new();
        all_present_and_resident(&p, T);
        all_present_and_resident(&p, U);
        p.stamp(&[U], 100);
        let e = p.pick_evictions(150, 10, 1);
        assert_eq!(e[0].texture, T);
        p.set_resident(T, Some(2));
        assert!(grow(&p, 0, 10).is_empty()); // T was never used
    }

    // ---- WP-20b: the grow candidate set (ignored until the body) ----

    /// `n` textures, all present, resident from level 2 (so each wants a
    /// grow), ids `10..10 + n`, stamped at frame `10 + i`.
    fn evicted_ones(p: &ResidencyPolicy, n: u32) -> Vec<TextureId> {
        (0..n)
            .map(|i| {
                let t = TextureId(10 + i);
                tracked(p, t);
                for l in 0..5 {
                    p.set_present(t, l, true);
                }
                p.set_resident(t, Some(2));
                p.stamp(&[t], 10 + i);
                t
            })
            .collect()
    }

    #[test]
    fn to_grow_among_answers_for_the_candidates_only() {
        let p = ResidencyPolicy::new();
        let all = evicted_ones(&p, 6);
        let cand = [all[1], all[4], all[2]];
        // Most recently used first (4, 2, 1), whatever order they were noted.
        assert_eq!(
            p.to_grow_among(0, 10, &cand),
            vec![(all[4], 0), (all[2], 0), (all[1], 0)]
        );
        // `limit` cuts that list.
        assert_eq!(p.to_grow_among(0, 2, &cand), vec![(all[4], 0), (all[2], 0)]);
        assert!(p.to_grow_among(0, 0, &cand).is_empty());
        assert!(p.to_grow_among(0, 10, &[]).is_empty());
    }

    #[test]
    fn to_grow_among_skips_those_that_hold_what_is_wanted_and_the_unused() {
        // Stamps 10..17; since 12 keeps all[2..8].
        let p = ResidencyPolicy::new();
        let all = evicted_ones(&p, 8);
        p.set_resident(all[3], Some(0)); // holds all it wants: no grow
        p.set_present(all[5], 1, false); // wants only level 2: already there
        p.set_present(all[5], 0, false);
        assert_eq!(
            p.to_grow_among(12, 100, &all),
            vec![(all[7], 0), (all[6], 0), (all[4], 0), (all[2], 0)]
        );
    }

    #[test]
    fn to_grow_among_leaves_out_what_it_should() {
        let p = ResidencyPolicy::new();
        let all = evicted_ones(&p, 3);
        let unstamped = TextureId(50);
        tracked(&p, unstamped);
        for l in 0..5 {
            p.set_present(unstamped, l, true);
        }
        let unknown = TextureId(99);
        let cand = [all[0], unstamped, unknown, all[1], all[1]];
        // `since` 11: all[0] (stamped 10) is older; the unstamped and the
        // untracked have no use; all[1] twice counts once.
        assert_eq!(p.to_grow_among(11, 10, &cand), vec![(all[1], 0)]);
        // A candidate that already holds what is wanted is left out.
        p.set_resident(all[1], Some(0));
        assert!(p.to_grow_among(11, 10, &cand).is_empty());
    }

    #[test]
    fn to_grow_among_costs_the_candidates_not_the_tracked_set() {
        // The "no full scan" check without a clock: how many textures the
        // call examined, with a small and with a large tracked set.
        for tracked_n in [8u32, 20_000] {
            let p = ResidencyPolicy::new();
            let all = evicted_ones(&p, tracked_n);
            let cand = [all[0], all[3], all[7]];
            let before = p.grow_visited();
            let got = p.to_grow_among(0, 100, &cand);
            assert_eq!(got.len(), 3);
            assert_eq!(
                p.grow_visited() - before,
                3,
                "{tracked_n} tracked: examined the candidates only"
            );
            // A repeated id is examined once.
            let before = p.grow_visited();
            p.to_grow_among(0, 100, &[all[0], all[0], all[0]]);
            assert_eq!(p.grow_visited() - before, 1);
            // No candidates, nothing examined.
            let before = p.grow_visited();
            assert!(p.to_grow_among(0, 100, &[]).is_empty());
            assert_eq!(p.grow_visited(), before);
        }
    }

    // ---- WP-M17: the lock-free use stamp, the target, the bytes ----

    /// Runs `f` on another thread while this one holds the policy's lock:
    /// it returns only if `f` takes no lock the policy holds.
    fn while_locked(
        p: &std::sync::Arc<ResidencyPolicy>,
        f: impl FnOnce(&ResidencyPolicy) + Send + 'static,
    ) {
        let guard = p.lock();
        let (tx, rx) = std::sync::mpsc::channel();
        let q = p.clone();
        let h = std::thread::spawn(move || {
            f(&q);
            let _ = tx.send(());
        });
        let got = rx.recv_timeout(std::time::Duration::from_secs(5));
        drop(guard);
        h.join().unwrap();
        got.expect("note_use blocked on the policy's lock");
    }

    #[test]
    fn note_use_takes_no_lock_and_stamps() {
        let p = std::sync::Arc::new(ResidencyPolicy::new());
        all_present_and_resident(&p, T);
        while_locked(&p, |p| p.note_use(T, 40));
        assert_eq!(p.resident(T).unwrap().last_used_frame, 40);
        assert_eq!(p.clock(), 40);
        // An older stamp never moves the use back; a newer one does.
        p.note_use(T, 30);
        assert_eq!(p.resident(T).unwrap().last_used_frame, 40);
        p.note_use(T, 45);
        assert_eq!(p.resident(T).unwrap().last_used_frame, 45);
        assert_eq!(p.clock(), 45);
        // Mixed with the locked stamp: the later of the two.
        p.stamp(&[T], 50);
        assert_eq!(p.resident(T).unwrap().last_used_frame, 50);
        p.note_use(T, 48);
        assert_eq!(p.resident(T).unwrap().last_used_frame, 50);
        // An untracked id and id 0 are ignored, never a panic.
        p.note_use(TextureId(777), 60);
        p.note_use(TextureId(0), 60);
        assert_eq!(p.resident(TextureId(777)), None);
    }

    #[test]
    fn last_uses_reads_both_kinds_of_stamp_and_changes_nothing() {
        let p = ResidencyPolicy::new();
        let (tracked_only, fast_only, both, never) =
            (TextureId(5), TextureId(6), TextureId(7), TextureId(8));
        // A tracked texture stamped under the lock, one noted lock-free, one
        // with both (the later wins), one tracked but never stamped, and an id
        // the policy does not track at all (only the lock-free stamp counts).
        for t in [tracked_only, both, never] {
            all_present_and_resident(&p, t);
        }
        p.stamp(&[tracked_only, both], 30);
        p.note_use(fast_only, 12);
        p.note_use(both, 44);
        let ids = [tracked_only, fast_only, both, never, TextureId(999)];
        assert_eq!(
            p.last_uses(&ids),
            vec![Some(30), Some(12), Some(44), None, None]
        );
        assert_eq!(p.last_uses(&[]), Vec::<Option<u32>>::new());
        // Reading moves nothing.
        assert_eq!(p.clock(), 44);
        assert_eq!(p.resident(tracked_only).unwrap().last_used_frame, 30);
    }

    #[test]
    fn noted_uses_decide_the_eviction_order() {
        let p = ResidencyPolicy::new();
        let (v, w) = (TextureId(3), TextureId(4));
        for t in [T, U, v, w] {
            all_present_and_resident(&p, t);
        }
        p.note_use(U, 50);
        p.note_use(T, 10);
        p.note_use(v, 30);
        // `w` was never used: the oldest of all, then T (10), v (30), U (50).
        let order: Vec<TextureId> = p
            .pick_evictions(200, 20, 1000)
            .into_iter()
            .map(|e| e.texture)
            .fold(Vec::new(), |mut acc, t| {
                if acc.last() != Some(&t) {
                    acc.push(t);
                }
                acc
            });
        assert_eq!(order, vec![w, T, v, U]);
        // A fresh use protects: U at 190 is younger than min_age 20 at now 200.
        p.note_use(T, 190);
        let hit: Vec<TextureId> = p
            .pick_evictions(200, 20, 1000)
            .into_iter()
            .map(|e| e.texture)
            .collect();
        assert!(!hit.contains(&T));
    }

    #[test]
    fn a_big_old_texture_goes_before_a_small_older_one() {
        // A stamp is "last named": the small texture named long ago may be the
        // hot one a slot has sampled ever since. The shrink that frees more
        // comes first; equal sizes keep the oldest first.
        let p = ResidencyPolicy::new();
        let (big, small, twin) = (TextureId(5), TextureId(6), TextureId(7));
        all_present_and_resident(&p, big); // freeable 64 + 16 + 4 = 84
        p.track(small, &[8, 4, 2, 1, 1], 3); // freeable 14
        p.track(twin, &[8, 4, 2, 1, 1], 3); // freeable 14
        for t in [small, twin] {
            for l in 0..5 {
                p.set_present(t, l, true);
            }
            p.set_resident(t, Some(0));
        }
        p.note_use(small, 10);
        p.note_use(twin, 20);
        p.note_use(big, 50);
        p.note_use(TextureId(900), 500);
        // Enough to need more than the big one: big, then the two small ones
        // oldest first; each texture is one run of consecutive evictions.
        let e = p.pick_evictions(500, 20, 1000);
        let order: Vec<TextureId> = e.iter().map(|e| e.texture).collect();
        let mut runs = order.clone();
        runs.dedup();
        assert_eq!(runs, vec![big, small, twin], "{order:?}");
        assert_eq!(order.iter().filter(|&&t| t == big).count(), 3);
        // Needing little: the big one alone, whatever the small one's age.
        let e = p.pick_evictions(500, 20, 10);
        assert_eq!(e.iter().map(|e| e.texture).collect::<Vec<_>>(), vec![big]);
        // The small texture's stamp does not matter more than the size.
        p.note_use(small, 5);
        let e = p.pick_evictions(500, 20, 100);
        let first = e[0].texture;
        assert_eq!(first, big);
    }

    #[test]
    fn noted_uses_make_a_grow_candidate_fresh() {
        let p = ResidencyPolicy::new();
        let all = evicted_ones(&p, 2); // stamped 10, 11; resident from 2
        assert!(p.to_grow_among(20, 10, &all).is_empty());
        p.note_use(all[0], 25);
        assert_eq!(p.to_grow_among(20, 10, &all), vec![(all[0], 0)]);
        assert_eq!(p.clock(), 25);
    }

    #[test]
    fn two_ids_in_one_slot_never_borrow_each_others_stamp() {
        let p = ResidencyPolicy::new();
        // The old hashed table's same slot: the dense table keeps both.
        let far = TextureId(T.0 + (1 << 16));
        all_present_and_resident(&p, T);
        all_present_and_resident(&p, far);
        p.note_use(T, 10);
        p.note_use(far, 90);
        assert_eq!(p.resident(far).unwrap().last_used_frame, 90);
        assert_eq!(p.resident(T).unwrap().last_used_frame, 10);
        p.stamp(&[T], 12);
        assert_eq!(p.resident(T).unwrap().last_used_frame, 12);
        // Past the dense table: the hashed fallback, where a collision loses
        // the earlier id's use but never lends it the later one's.
        let a = TextureId(dense::CAP as u32 + 1);
        let b = TextureId(a.0 + USE_SLOTS as u32);
        all_present_and_resident(&p, a);
        all_present_and_resident(&p, b);
        p.note_use(a, 20);
        assert_eq!(p.resident(a).unwrap().last_used_frame, 20);
        p.note_use(b, 95);
        assert_eq!(p.resident(b).unwrap().last_used_frame, 95);
        assert_ne!(p.resident(a).unwrap().last_used_frame, 95);
        assert_eq!(p.clock(), 95);
    }

    /// vk-note-use-lockfree: ~260k ids, each its own exact stamp (the old
    /// 64K-slot table kept only one id per slot), read back by the eviction.
    #[test]
    fn dense_stamps_are_exact_for_high_ids() {
        let p = ResidencyPolicy::new();
        let ids: Vec<TextureId> = (1..=262_200u32).step_by(997).map(TextureId).collect();
        for (k, &t) in ids.iter().enumerate() {
            p.note_use(t, 1000 + k as u32);
        }
        let got = p.last_uses(&ids);
        for (k, g) in got.iter().enumerate() {
            assert_eq!(*g, Some(1000 + k as u32), "id {}", ids[k].0);
        }
        // An id never noted reads none, in an allocated chunk or not.
        assert_eq!(
            p.last_uses(&[TextureId(2), TextureId(3_000_000)]),
            vec![None, None]
        );
        // Frame 0 is a stamp (one frame older at most, never younger).
        p.note_use(TextureId(9), 0);
        let f = p.last_uses(&[TextureId(9)])[0].unwrap();
        assert!(f == 0 || f == u32::MAX, "{f}");
        p.note_use(TextureId(9), 1);
        assert_eq!(p.last_uses(&[TextureId(9)]), vec![Some(1)]);
    }

    /// `note_use_epoch` stores once an epoch per texture (the first frame of
    /// it), never moves a stamp back, and keeps the clock on every frame.
    #[test]
    fn note_use_epoch_stores_once_an_epoch() {
        let p = ResidencyPolicy::new();
        all_present_and_resident(&p, T);
        assert!(p.note_use_epoch(T, 16, 3), "first use");
        for f in 17..24 {
            assert!(!p.note_use_epoch(T, f, 3), "frame {f}: the same epoch");
            assert_eq!(p.clock(), f, "the clock follows every frame");
        }
        assert_eq!(p.resident(T).unwrap().last_used_frame, 16);
        assert!(p.note_use_epoch(T, 24, 3), "the next epoch");
        assert_eq!(p.resident(T).unwrap().last_used_frame, 24);
        // A lagging thread's older frame (an earlier epoch): nothing.
        assert!(!p.note_use_epoch(T, 23, 3));
        assert_eq!(p.resident(T).unwrap().last_used_frame, 24);
        // The exact stamp still moves within an epoch.
        p.note_use(T, 26);
        assert_eq!(p.resident(T).unwrap().last_used_frame, 26);
        assert!(!p.note_use_epoch(T, 27, 3));
        // Across the wrap: MAX-1 is epoch (MAX >> 3), 2 is epoch 0: stores.
        let p = ResidencyPolicy::new();
        assert!(p.note_use_epoch(U, u32::MAX - 1, 3));
        assert!(!p.note_use_epoch(U, u32::MAX, 3));
        assert!(p.note_use_epoch(U, 2, 3));
        assert_eq!(p.last_uses(&[U]), vec![Some(2)]);
        assert_eq!(p.clock(), 2);
        // Id 0 is never stamped.
        assert!(!p.note_use_epoch(TextureId(0), 50, 3));
        // Past the dense table: stamps as `note_use` does.
        let far = TextureId(dense::CAP as u32 + 7);
        assert!(p.note_use_epoch(far, 40, 3));
        assert!(!p.note_use_epoch(far, 40, 3));
        assert!(p.note_use_epoch(far, 41, 3));
        assert_eq!(p.last_uses(&[far]), vec![Some(41)]);
    }

    /// Epoch stamps order the eviction and the grow window as the exact
    /// stamps of the same frames would, up to the epoch's first frame.
    #[test]
    fn epoch_stamps_drive_eviction_and_grow() {
        let p = ResidencyPolicy::new();
        let (v, w) = (TextureId(3), TextureId(4));
        for t in [T, U, v, w] {
            all_present_and_resident(&p, t);
        }
        // T used in frames 8..16 (stamp 8), U 48..56 (48), v at 30 (stamp 30).
        for f in 8..16 {
            p.note_use_epoch(T, f, 3);
        }
        for f in 48..56 {
            p.note_use_epoch(U, f, 3);
        }
        p.note_use_epoch(v, 30, 3);
        let order: Vec<TextureId> = p
            .pick_evictions(200, 20, 1000)
            .into_iter()
            .map(|e| e.texture)
            .fold(Vec::new(), |mut acc, t| {
                if acc.last() != Some(&t) {
                    acc.push(t);
                }
                acc
            });
        assert_eq!(order, vec![w, T, v, U]);
        // min_age protects U (stamp 48) at now 60, not T (8).
        let hit: Vec<TextureId> = p
            .pick_evictions(60, 20, 1000)
            .iter()
            .map(|e| e.texture)
            .collect();
        assert!(hit.contains(&T) && !hit.contains(&U));
        // Grow window: U shrunk and named in the latest epoch grows back.
        p.set_resident(U, Some(2));
        assert_eq!(
            p.to_grow_among(55u32.wrapping_sub(8), 10, &[U]),
            vec![(U, 0)]
        );
        assert!(
            p.to_grow_among(50, 10, &[U]).is_empty(),
            "stamp 48 is before 50"
        );
    }

    #[test]
    fn note_use_wraps_with_the_frame_clock() {
        let p = ResidencyPolicy::new();
        all_present_and_resident(&p, T);
        all_present_and_resident(&p, U);
        p.note_use(T, u32::MAX - 5);
        p.note_use(U, 3);
        assert_eq!(p.clock(), 3);
        let e = p.pick_evictions(10, 10, 1);
        assert_eq!(e[0].texture, T, "older across the wrap goes first");
    }

    #[test]
    fn the_target_is_the_wanted_run_or_the_tail() {
        let p = ResidencyPolicy::new();
        assert_eq!(p.target(T), None, "untracked");
        tracked(&p, T); // levels 0..5, tail from 3
        assert_eq!(p.target(T), Some(3), "nothing present: the tail floor");
        p.set_present(T, 3, true);
        assert_eq!(p.target(T), Some(3), "half a tail: still only the tail");
        p.set_present(T, 4, true);
        assert_eq!(p.target(T), Some(3));
        p.set_present(T, 2, true);
        assert_eq!(p.target(T), Some(2));
        p.set_present(T, 0, true); // broken run
        assert_eq!(p.target(T), Some(2));
        p.set_present(T, 1, true);
        assert_eq!(p.target(T), Some(0));
        // No tail: the last level stands in for one.
        p.track(U, &[8, 4, 2], 3);
        assert_eq!(p.target(U), Some(2));
    }

    #[test]
    fn the_free_run_functions_agree_with_the_policy() {
        assert_eq!(wanted_first(&[], 0), None);
        assert_eq!(wanted_first(&[true, true, false, true, true], 3), Some(3));
        assert_eq!(wanted_first(&[true, true, true, true, true], 3), Some(0));
        assert_eq!(wanted_first(&[false, true, true, true, false], 3), None);
        assert_eq!(floor_level(5, 3), 3);
        assert_eq!(floor_level(3, 3), 2, "no tail: the last level");
        assert_eq!(floor_level(3, 9), 2, "a tail past the end is clamped");
        assert_eq!(floor_level(0, 0), 0);
    }

    #[test]
    fn bytes_from_sums_the_levels_held_from_a_level() {
        let p = ResidencyPolicy::new();
        tracked(&p, T); // 64, 16, 4, 1, 1
        assert_eq!(p.bytes_from(T, 0), Some(86));
        assert_eq!(p.bytes_from(T, 2), Some(6));
        assert_eq!(p.bytes_from(T, 5), Some(0));
        assert_eq!(p.bytes_from(U, 0), None, "untracked");
    }

    #[test]
    fn clock_is_the_newest_stamp() {
        let p = ResidencyPolicy::new();
        assert_eq!(p.clock(), 0);
        let all = evicted_ones(&p, 3); // stamped 10, 11, 12
        assert_eq!(p.clock(), 12);
        p.stamp(&[all[0]], 5); // a late, older stamp
        assert_eq!(p.clock(), 12);
    }

    /// The shrinkable index and the heap pick give exactly what the old full
    /// walk and full sort gave, over a mix of textures at their floor, held
    /// whole, untouched, forgotten and re-tracked.
    #[test]
    fn pick_evictions_matches_the_full_sort() {
        // The old pick, from `resident` reads of every id.
        fn reference(
            p: &ResidencyPolicy,
            ids: &[TextureId],
            levels: &[Vec<u64>],
            tails: &[u32],
            now: u32,
            min_age: u32,
            bytes: u64,
        ) -> Vec<Eviction> {
            let mut el: Vec<(u64, TextureId, usize, u64, u32)> = Vec::new();
            for (k, &id) in ids.iter().enumerate() {
                let g = p.lock();
                let Some(tex) = g.textures.get(&id) else {
                    continue;
                };
                let Some(first) = tex.resident_first else {
                    continue;
                };
                let floor = floor_level(levels[k].len() as u32, tails[k]);
                if first >= floor {
                    continue;
                }
                let age = match p.last_use(id, tex) {
                    Some(l) => {
                        let a = now.wrapping_sub(l);
                        if a < min_age || a > i32::MAX as u32 {
                            continue;
                        }
                        u64::from(a)
                    }
                    None => u64::MAX,
                };
                let free: u64 = levels[k][first as usize..floor as usize].iter().sum();
                el.push((age, id, k, free, first));
            }
            el.sort_unstable_by_key(|&(age, id, _, f, _)| {
                (std::cmp::Reverse(f), std::cmp::Reverse(age), id)
            });
            let mut out = Vec::new();
            let mut freed = 0u64;
            't: for (_, id, k, _, first) in el {
                let floor = floor_level(levels[k].len() as u32, tails[k]);
                for l in first..floor {
                    let b = levels[k][l as usize];
                    out.push(Eviction {
                        texture: id,
                        new_first: l + 1,
                        freed: b,
                    });
                    freed += b;
                    if freed >= bytes {
                        break 't;
                    }
                }
            }
            out
        }
        let p = ResidencyPolicy::new();
        let mut seed = 0x9e37_79b9_u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let n = 400;
        let ids: Vec<TextureId> = (1..=n).map(TextureId).collect();
        let mut levels = Vec::new();
        let mut tails = Vec::new();
        for &id in &ids {
            let count = 1 + rnd() % 6;
            // Few distinct sizes, so the age and id tie-breaks are exercised.
            let lv: Vec<u64> = (0..count)
                .map(|l| 1u64 << (2 * (count - l) + rnd() % 2))
                .collect();
            let tail = rnd() % (count + 1);
            p.track(id, &lv, tail);
            match rnd() % 5 {
                0 => {}
                1 => p.set_resident(id, Some(0)),
                2 => p.set_resident(id, Some(floor_level(count, tail))),
                _ => p.set_resident(id, Some(rnd() % count)),
            }
            match rnd() % 4 {
                0 => {}
                1 => p.note_use(id, rnd() % 200),
                _ => p.stamp(&[id], rnd() % 200),
            }
            levels.push(lv);
            tails.push(tail);
        }
        // Some forgotten, some tracked again (nothing resident after).
        for k in (0..n as usize).step_by(37) {
            p.forget(ids[k]);
        }
        for k in (5..n as usize).step_by(41) {
            p.track(ids[k], &levels[k].clone(), tails[k]);
        }
        let cases = [
            (200, 20, 1),
            (200, 20, 5000),
            (250, 0, u64::MAX),
            (210, 120, 700),
        ];
        for (now, min_age, bytes) in cases {
            assert_eq!(
                p.pick_evictions(now, min_age, bytes),
                reference(&p, &ids, &levels, &tails, now, min_age, bytes),
                "now {now} min_age {min_age} bytes {bytes}"
            );
        }
        shrinkable_in_step(&p);
        // vk-audit-spike-killer: the pick's copies (`Shrink`) after locked
        // stamps of textures already shrinkable (late and older ones too),
        // lock-free stamps, and residency changes made one at a time and in
        // one `set_resident_many`.
        for _ in 0..3 {
            for &id in &ids {
                match rnd() % 6 {
                    0 => p.stamp(&[id], rnd() % 260),
                    1 => p.note_use(id, rnd() % 260),
                    2 => p.set_resident(id, Some(rnd() % 6)),
                    _ => {}
                }
            }
            let mut many: Vec<(TextureId, Option<u32>)> = Vec::new();
            for &id in &ids {
                if rnd() % 3 == 0 {
                    let f = rnd() % 7;
                    many.push((id, (f < 6).then_some(f)));
                }
            }
            p.set_resident_many(&many);
            shrinkable_in_step(&p);
            for (now, min_age, bytes) in cases {
                assert_eq!(
                    p.pick_evictions(now, min_age, bytes),
                    reference(&p, &ids, &levels, &tails, now, min_age, bytes),
                    "now {now} min_age {min_age} bytes {bytes}"
                );
            }
        }
    }

    /// Every tracked texture with levels held above its floor is in
    /// `shrinkable` with the figures its `Tex` gives, and nothing else is.
    fn shrinkable_in_step(p: &ResidencyPolicy) {
        let g = p.lock();
        let mut want = 0;
        for (&id, tex) in &g.textures {
            match tex.resident_first {
                Some(f) if f < tex.floor() => {
                    want += 1;
                    let s = g.shrinkable.get(&id).expect("shrinkable");
                    assert_eq!(
                        *s,
                        Shrink {
                            freeable: tex.level_bytes[f as usize..tex.floor() as usize]
                                .iter()
                                .sum(),
                            slow: tex.stamped.then_some(tex.last_used),
                        },
                        "texture {id:?}"
                    );
                }
                _ => assert!(!g.shrinkable.contains_key(&id), "texture {id:?}"),
            }
        }
        assert_eq!(g.shrinkable.len(), want);
    }

    #[test]
    fn set_resident_many_is_set_resident_in_order() {
        let a = ResidencyPolicy::new();
        let b = ResidencyPolicy::new();
        for p in [&a, &b] {
            tracked(p, T);
            tracked(p, U);
        }
        let items = [
            (T, Some(0)),
            (U, Some(2)),
            (T, Some(1)),
            (TextureId(77), Some(0)), // not tracked: nothing
            (U, None),
            (U, Some(9)), // past the last level: None
        ];
        for &(t, f) in &items {
            a.set_resident(t, f);
        }
        b.set_resident_many(&items);
        for t in [T, U] {
            assert_eq!(a.resident(t), b.resident(t));
        }
        assert_eq!(a.resident_bytes(), b.resident_bytes());
        assert_eq!(b.resident(T).unwrap().first_level, 1);
        assert_eq!(b.resident(U), None);
        shrinkable_in_step(&a);
        shrinkable_in_step(&b);
        b.set_resident_many(&[]);
        assert_eq!(a.resident_bytes(), b.resident_bytes());
    }
}
