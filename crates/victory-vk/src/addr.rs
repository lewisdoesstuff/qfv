//! The address table: title GPU address → the Vulkan object that is its
//! home (buffer + offset + device address), built on victory-mem's
//! [`RangeTable`](victory_mem::RangeTable) (which owns "one home per
//! address" and the counters) plus what Vulkan needs per arena.
//!
//! Every title address the card reads by record (root views, index and
//! vertex buffers, descriptors naming buffers, copy sources) is translated
//! here, once, at record time. A translation never straddles two arenas
//! (victory-mem rule 1): a range that would is refused and reported.
//!
//! Recording threads read an immutable snapshot (`Arc<AddrTable>`,
//! republished only when an arena or placeholder is made or goes); no lock
//! and no shared counter per lookup (review G1). Class B pages are
//! translated by virtual offset in the pool buffer, stable across page maps.
//!
//! The range table is the engine's (S1): `engine.ranges()` gives the
//! current `Arc<RangeTable>`, and edits go through `engine.edit_ranges`.
//! An `AddrTable` is cheap to clone (two `Arc`s); the backend makes a new
//! one with [`AddrTable::set_ranges`] when the engine's snapshot changes.
//!
//! **Bounds** past a home's end: open item D3 (WORK-PACKAGES "Carried
//! items"). [`Resolved::room`] reports the bytes to the home's end; no
//! guard is assumed past it.
//!
//! Package: WP-02 (CPU only, t3-OK).

use std::sync::Arc;

use ash::vk;
use victory_mem::fxhash::FxHashMap;
use victory_mem::{ArenaId, Range, RangeTable};

use crate::error::Result;

/// The Vulkan side of one arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaVk {
    pub buffer: vk::Buffer,
    /// The buffer's device address (BDA) at arena offset 0.
    pub address: vk::DeviceAddress,
    pub size: u64,
}

/// A translated range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resolved {
    pub arena: ArenaId,
    pub class: victory_mem::Class,
    pub buffer: vk::Buffer,
    /// Offset of the title address inside `buffer`.
    pub offset: u64,
    /// The device address of the title address.
    pub address: vk::DeviceAddress,
    /// Bytes from the title address to the end of its home.
    pub room: u64,
}

/// Why a translation failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Miss {
    /// No home at this address.
    Homeless(u64),
    /// The range runs past its home into another arena (or none).
    Straddles(Range),
    /// A home exists but its arena has no Vulkan object yet (class A is
    /// imported lazily, main 12-02: [`crate::backend::Backend::resolve`]
    /// asks the arena glue's hook, then retries).
    Unbound(ArenaId, u64),
}

/// XLAT-2 (T2.1): which title address regions changed their translation,
/// and when. Every [`AddrTable`] carries a sequence number ([`AddrTable::seq`]);
/// a change of the mapping (a home unmapped, remapped or of another class,
/// an arena's object replaced or forgotten) takes a new number and stamps it
/// on the 64 KiB regions (and 16 MiB super-regions) it touches, before the
/// table is published. A translation made in a table of sequence `ver` still
/// holds while every region of its title span has a stamp `<= ver`
/// ([`span_unchanged`]), so a translation cache need not drop everything on
/// every new snapshot (only the regions that moved).
///
/// Stamps live in hashed slots: two regions sharing one only make a
/// translation of either fail early (never pass when it shouldn't).
///
/// Invariant: tables whose mapping changes form one line (the backend's,
/// changed under its lock and published after the change). A clone that
/// only *binds* an arena that was missing ([`Resolver::resolve`]'s hook)
/// keeps its number: it resolves what the original missed, and nothing the
/// original resolved differently.
pub mod epoch {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    /// Fine regions: 64 KiB.
    pub const FINE_SHIFT: u32 = 16;
    /// Super-regions: 16 MiB (spans too wide for the fine ones).
    pub const COARSE_SHIFT: u32 = 24;
    const FINE_BITS: u32 = 15;
    const COARSE_BITS: u32 = 12;
    const FINE_SLOTS: usize = 1 << FINE_BITS;
    const COARSE_SLOTS: usize = 1 << COARSE_BITS;
    /// A span is checked on at most this many fine regions, else on at most
    /// this many super-regions (128 MiB); wider spans can't be told valid.
    pub const MAX_CHECKED: u64 = 8;

    /// Change stamps per hashed region, and the floor below which nothing
    /// holds (a new table line, or the tracker turned on).
    pub struct Epochs {
        fine: [AtomicU64; FINE_SLOTS],
        coarse: [AtomicU64; COARSE_SLOTS],
        floor: AtomicU64,
    }

    impl Default for Epochs {
        fn default() -> Self {
            Self::new()
        }
    }

    #[inline]
    fn slot(region: u64, bits: u32) -> usize {
        (region.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - bits)) as usize
    }

    /// Stamps `seq` on the regions `[lo, hi]` of `slots` (all of them when
    /// the run is at least as long as the table).
    fn stamp(slots: &[AtomicU64], bits: u32, lo: u64, hi: u64, seq: u64) {
        if hi - lo >= slots.len() as u64 {
            for s in slots {
                s.fetch_max(seq, Ordering::AcqRel);
            }
        } else {
            for r in lo..=hi {
                slots[slot(r, bits)].fetch_max(seq, Ordering::AcqRel);
            }
        }
    }

    impl Epochs {
        pub const fn new() -> Self {
            Self {
                fine: [const { AtomicU64::new(0) }; FINE_SLOTS],
                coarse: [const { AtomicU64::new(0) }; COARSE_SLOTS],
                floor: AtomicU64::new(0),
            }
        }

        /// The title range `[start, end)` changed its translation at `seq`.
        pub fn bump(&self, start: u64, end: u64, seq: u64) {
            if end <= start {
                return;
            }
            let last = end - 1;
            stamp(
                &self.fine,
                FINE_BITS,
                start >> FINE_SHIFT,
                last >> FINE_SHIFT,
                seq,
            );
            stamp(
                &self.coarse,
                COARSE_BITS,
                start >> COARSE_SHIFT,
                last >> COARSE_SHIFT,
                seq,
            );
        }

        /// Nothing made before `seq` holds any more.
        pub fn raise_floor(&self, seq: u64) {
            self.floor.fetch_max(seq, Ordering::AcqRel);
        }

        /// Whether a span of `len` bytes at `start` can be checked at all.
        pub fn trackable(start: u64, len: u64) -> bool {
            let Some(last) = start.checked_add(len.max(1) - 1) else {
                return false;
            };
            (last >> FINE_SHIFT) - (start >> FINE_SHIFT) < MAX_CHECKED
                || (last >> COARSE_SHIFT) - (start >> COARSE_SHIFT) < MAX_CHECKED
        }

        /// Whether a translation of `[start, start + len)` made in a table of
        /// sequence `ver` still holds: no region of the span changed after it.
        #[inline]
        pub fn unchanged(&self, start: u64, len: u64, ver: u64) -> bool {
            if ver < self.floor.load(Ordering::Acquire) {
                return false;
            }
            let Some(last) = start.checked_add(len.max(1) - 1) else {
                return false;
            };
            let (lo, hi) = (start >> FINE_SHIFT, last >> FINE_SHIFT);
            if hi - lo < MAX_CHECKED {
                return (lo..=hi)
                    .all(|r| self.fine[slot(r, FINE_BITS)].load(Ordering::Acquire) <= ver);
            }
            let (lo, hi) = (start >> COARSE_SHIFT, last >> COARSE_SHIFT);
            hi - lo < MAX_CHECKED
                && (lo..=hi)
                    .all(|r| self.coarse[slot(r, COARSE_BITS)].load(Ordering::Acquire) <= ver)
        }

        /// Stamps every home that is in one of `old`/`new` but not the same
        /// (range and home) in the other: both sorted by start, disjoint.
        pub fn bump_diff(
            &self,
            old: &[(super::Range, victory_mem::Home)],
            new: &[(super::Range, victory_mem::Home)],
            seq: u64,
        ) {
            let (mut i, mut j) = (0, 0);
            while i < old.len() && j < new.len() {
                let (a, b) = (&old[i], &new[j]);
                if a == b {
                    i += 1;
                    j += 1;
                } else if a.0.start < b.0.start {
                    self.bump(a.0.start, a.0.end, seq);
                    i += 1;
                } else if b.0.start < a.0.start {
                    self.bump(b.0.start, b.0.end, seq);
                    j += 1;
                } else {
                    self.bump(a.0.start, a.0.end, seq);
                    self.bump(b.0.start, b.0.end, seq);
                    i += 1;
                    j += 1;
                }
            }
            for (r, _) in old[i..].iter().chain(&new[j..]) {
                self.bump(r.start, r.end, seq);
            }
        }
    }

    /// The process's stamps (what [`super::AddrTable`]'s changes write).
    pub static CHANGES: Epochs = Epochs::new();
    static SEQ: AtomicU64 = AtomicU64::new(1);
    static ON: AtomicBool = AtomicBool::new(false);

    /// A new table sequence number.
    pub fn next_seq() -> u64 {
        SEQ.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// Whether changes are stamped (a cache that reads them turned it on).
    pub fn on() -> bool {
        ON.load(Ordering::SeqCst)
    }

    /// Turns the stamps on. The floor moves to the last number given out:
    /// that table holds every change up to it (one line), while older ones
    /// may miss a change made before the stamps were on. A change whose
    /// number came before the switch but that read it off unstamped has a
    /// number at most that last one (SeqCst: its `next_seq` and `on` came
    /// before the swap, which came before the load), so only tables made
    /// with or after it pass.
    pub fn enable() {
        if !ON.swap(true, Ordering::SeqCst) {
            CHANGES.raise_floor(SEQ.load(Ordering::SeqCst));
        }
    }

    /// [`Epochs::unchanged`] on the process's stamps (false while off).
    #[inline]
    pub fn span_unchanged(start: u64, len: u64, ver: u64) -> bool {
        on() && CHANGES.unchanged(start, len, ver)
    }
}

#[derive(Clone)]
pub struct AddrTable {
    /// The engine's range snapshot (shared, never edited here).
    ranges: Arc<RangeTable>,
    /// Vulkan objects by arena; copied on write when an arena is added or
    /// removed, so clones stay cheap and lookups never allocate (Wave 11:
    /// FxHashMap instead of SipHash on the 4M+/10s descriptor sync path).
    arenas: Arc<FxHashMap<ArenaId, ArenaVk>>,
    /// XLAT-2: the table's sequence number ([`epoch`]).
    seq: u64,
}

impl AddrTable {
    /// A table over the engine's range snapshot, with no arenas yet.
    pub fn new(ranges: std::sync::Arc<victory_mem::RangeTable>) -> AddrTable {
        // A new line of tables: nothing made in another one holds.
        let seq = epoch::next_seq();
        epoch::CHANGES.raise_floor(seq);
        AddrTable {
            ranges,
            arenas: Arc::new(FxHashMap::default()),
            seq,
        }
    }

    /// XLAT-2: the table's sequence number; a translation made in it holds
    /// while [`epoch::span_unchanged`] says so for its title span.
    pub fn seq(&self) -> u64 {
        self.seq
    }

    /// Stamps every home of arena `id` (its translation changed) at a new
    /// sequence number, which the table takes.
    fn arena_changed(&mut self, id: ArenaId) {
        let seq = epoch::next_seq();
        if epoch::on() {
            for (r, h) in self.ranges.entries() {
                if h.arena == id {
                    epoch::CHANGES.bump(r.start, r.end, seq);
                }
            }
        }
        self.seq = seq;
    }

    /// Registers an arena's Vulkan object.
    pub fn add_arena(&mut self, id: ArenaId, vk: ArenaVk) {
        let old = Arc::make_mut(&mut self.arenas).insert(id, vk);
        // Binding a missing arena changes nothing that resolved before;
        // another object for a bound one does.
        if old.is_some_and(|o| o != vk) {
            self.arena_changed(id);
        }
    }

    /// The Vulkan object of `id`, if it has one.
    pub fn arena_vk(&self, id: ArenaId) -> Option<ArenaVk> {
        self.arenas.get(&id).copied()
    }

    /// Forgets an arena (its homes must already be gone from the ranges).
    pub fn remove_arena(&mut self, id: ArenaId) -> Result<()> {
        if Arc::make_mut(&mut self.arenas).remove(&id).is_some() {
            self.arena_changed(id);
            Ok(())
        } else {
            Err(crate::error::Error::Other(format!(
                "remove_arena: no Vulkan object for arena {}",
                id.0
            )))
        }
    }

    /// The title address range → home table (the engine's snapshot).
    /// Every home of the range table, as (title range, arena, offset of the
    /// range's start in the arena): the memory path's directory
    /// (`mempath::fill`).
    pub fn homes(&self) -> Vec<(Range, ArenaId, u64)> {
        self.ranges
            .overlapping(Range {
                start: 0,
                end: u64::MAX,
            })
            .into_iter()
            .map(|(r, h)| (r, h.arena, h.offset))
            .collect()
    }

    /// The size of `arena`'s buffer, if it has its Vulkan object.
    pub fn arena_size(&self, arena: ArenaId) -> Option<u64> {
        self.arenas.get(&arena).map(|a| a.size)
    }

    pub fn ranges(&self) -> &victory_mem::RangeTable {
        self.ranges.as_ref()
    }

    /// Takes the engine's newer range snapshot.
    pub fn set_ranges(&mut self, ranges: std::sync::Arc<victory_mem::RangeTable>) {
        if Arc::ptr_eq(&self.ranges, &ranges) {
            return;
        }
        // XLAT-2: only the homes that differ are stamped (unmapped,
        // remapped, another class or arena), before the table is published.
        let seq = epoch::next_seq();
        if epoch::on() {
            epoch::CHANGES.bump_diff(self.ranges.entries(), ranges.entries(), seq);
        }
        self.seq = seq;
        self.ranges = ranges;
    }

    /// Translates `[addr, addr + len)`: one arena, or a [`Miss`]. Never
    /// called under the submitter's lock (`Resolver::resolve` may run the
    /// arena glue's hook, which imports memory: tens of ms).
    pub fn resolve(&self, addr: u64, len: u64) -> std::result::Result<Resolved, Miss> {
        let (r, home) = self.ranges.lookup(addr).ok_or(Miss::Homeless(addr))?;
        self.resolve_in(r, home, addr, len)
    }

    /// [`resolve`](Self::resolve) of `[addr, addr + len)` once its home `(r,
    /// home)` was looked up (H23: [`resolve_open`](Self::resolve_open) looked
    /// the range table up twice, once for the length and once here).
    fn resolve_in(
        &self,
        r: Range,
        home: victory_mem::Home,
        addr: u64,
        len: u64,
    ) -> std::result::Result<Resolved, Miss> {
        let end = addr.saturating_add(len);
        if end > r.end {
            return Err(Miss::Straddles(Range { start: addr, end }));
        }
        // No Vulkan object for the home's arena yet: a miss, not a panic.
        let arena = self
            .arenas
            .get(&home.arena)
            .ok_or(Miss::Unbound(home.arena, addr))?;
        let offset = home
            .offset
            .checked_add(addr - r.start)
            .ok_or(Miss::Homeless(addr))?;
        // The arena's object may cover less than its homes (lazy class A
        // imports only the committed run, vk-mem 12-02): past its end is a
        // straddle, never an address outside the buffer.
        if offset.saturating_add(len) > arena.size {
            return Err(Miss::Straddles(Range { start: addr, end }));
        }
        let address = arena
            .address
            .checked_add(offset)
            .ok_or(Miss::Homeless(addr))?;
        Ok(Resolved {
            arena: home.arena,
            class: home.class,
            buffer: arena.buffer,
            offset,
            address,
            room: (r.end - addr).min(arena.size - offset),
        })
    }

    /// Wave 32: like [`resolve`](Self::resolve), also returning
    /// `(valid_lo, valid_hi, base_card_addr)` for the entire contiguous
    /// home+arena run so callers can cache hits in 2 integer compares.
    pub fn resolve_with_bounds(
        &self,
        addr: u64,
        len: u64,
    ) -> std::result::Result<(Resolved, u64, u64, u64), Miss> {
        let (r, home) = self.ranges.lookup(addr).ok_or(Miss::Homeless(addr))?;
        let end = addr.saturating_add(len);
        if end > r.end {
            return Err(Miss::Straddles(Range { start: addr, end }));
        }
        let arena = self
            .arenas
            .get(&home.arena)
            .ok_or(Miss::Unbound(home.arena, addr))?;
        let offset = home
            .offset
            .checked_add(addr - r.start)
            .ok_or(Miss::Homeless(addr))?;
        if offset.saturating_add(len) > arena.size {
            return Err(Miss::Straddles(Range { start: addr, end }));
        }
        let address = arena
            .address
            .checked_add(offset)
            .ok_or(Miss::Homeless(addr))?;
        let base_card = arena
            .address
            .checked_add(home.offset)
            .ok_or(Miss::Homeless(addr))?;
        let valid_hi = r.end.min(
            r.start
                .saturating_add(arena.size.saturating_sub(home.offset)),
        );
        let res = Resolved {
            arena: home.arena,
            class: home.class,
            buffer: arena.buffer,
            offset,
            address,
            room: (r.end - addr).min(arena.size - offset),
        };
        Ok((res, r.start, valid_hi, base_card))
    }

    /// Translates a root view / descriptor address whose length the title
    /// did not give (D3D12 root views have none): the room to the end of
    /// its home or of the arena's object, whichever comes first, is the
    /// length (D3's bound).
    pub fn resolve_open(&self, addr: u64) -> std::result::Result<Resolved, Miss> {
        let (r, home) = self.ranges.lookup(addr).ok_or(Miss::Homeless(addr))?;
        let mut len = r.end - addr;
        if let Some(arena) = self.arenas.get(&home.arena)
            && let Some(offset) = home.offset.checked_add(addr - r.start)
        {
            len = len.min(arena.size.saturating_sub(offset));
            if len == 0 {
                return Err(Miss::Straddles(Range {
                    start: addr,
                    end: addr + 1,
                }));
            }
        }
        // (The home of `addr` is the one found above: one lookup, H23.)
        self.resolve_in(r, home, addr, len)
    }
}

/// The arena glue's hook for [`Miss::Unbound`] (vk-mem, WP-M10): makes the
/// arena's Vulkan object (class A's lazy host import), publishes it with
/// `Backend::add_arena`, and returns it; `None` if it can't. Called on the
/// recording thread; must be idempotent (two threads can miss one arena at
/// once: the second gets the first's object).
pub type UnboundHook = Box<dyn Fn(ArenaId) -> Option<ArenaVk> + Send + Sync>;

/// Card-handed addresses that resolved to nothing (Q5, rung 2: zero, or
/// every one explained).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResolveStats {
    /// No home at the address.
    pub homeless: u64,
    /// The range ran out of its home.
    pub straddles: u64,
    /// A home whose arena the hook couldn't bind (or no hook).
    pub unbound: u64,
    /// Arenas the hook bound.
    pub bound: u64,
}

impl ResolveStats {
    /// Misses of every kind (what rung 2 checks).
    pub fn missed(&self) -> u64 {
        self.homeless + self.straddles + self.unbound
    }
}

/// Logged misses, at most (then counted only).
const LOGGED_MISSES: u64 = 16;

/// The resolve path every card-handed address takes (descriptors, root
/// views, indirect arguments): [`AddrTable::resolve`] on the caller's
/// snapshot, the unbound hook and one retry, and the miss counters.
#[derive(Default)]
pub struct Resolver {
    hook: std::sync::OnceLock<UnboundHook>,
    homeless: std::sync::atomic::AtomicU64,
    straddles: std::sync::atomic::AtomicU64,
    unbound: std::sync::atomic::AtomicU64,
    bound: std::sync::atomic::AtomicU64,
}

impl Resolver {
    /// Installs the arena glue's hook (once; `false` if one was already set).
    pub fn set_hook(&self, hook: UnboundHook) -> bool {
        self.hook.set(hook).is_ok()
    }

    /// `[addr, addr + len)` in `snap` (`len` `None`: open, as a root view).
    /// On [`Miss::Unbound`] the hook binds the arena, which is put into
    /// `snap` (copy on write) before one retry. Misses are counted, and the
    /// first [`LOGGED_MISSES`] logged with the address's 4 GiB band.
    pub fn resolve(
        &self,
        snap: &mut Arc<AddrTable>,
        addr: u64,
        len: Option<u64>,
    ) -> std::result::Result<Resolved, Miss> {
        use std::sync::atomic::Ordering::Relaxed;
        let look = |t: &AddrTable| match len {
            Some(n) => t.resolve(addr, n),
            None => t.resolve_open(addr),
        };
        let mut got = look(snap);
        if let Err(Miss::Unbound(id, _)) = got
            && let Some(vk) = self.hook.get().and_then(|h| h(id))
        {
            self.bound.fetch_add(1, Relaxed);
            Arc::make_mut(snap).add_arena(id, vk);
            got = look(snap);
        }
        if let Err(m) = got {
            let n = match m {
                Miss::Homeless(_) => &self.homeless,
                Miss::Straddles(_) => &self.straddles,
                Miss::Unbound(..) => &self.unbound,
            };
            n.fetch_add(1, Relaxed);
            let s = self.stats();
            if s.missed() <= LOGGED_MISSES {
                eprintln!(
                    "victory-vk: card address {addr:#x} (band {:#x}) resolved to nothing: {m:?}",
                    addr >> 32
                );
            }
        }
        got
    }

    pub fn stats(&self) -> ResolveStats {
        use std::sync::atomic::Ordering::Relaxed;
        ResolveStats {
            homeless: self.homeless.load(Relaxed),
            straddles: self.straddles.load(Relaxed),
            unbound: self.unbound.load(Relaxed),
            bound: self.bound.load(Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn vk_cpu_the_resolver_binds_unbound_arenas_once_and_counts_misses() {
        // vk-mem's lazy class A (main 12-02) and the homeless counter (Q5).
        let mut ranges = victory_mem::RangeTable::new();
        let home = |id| Home {
            class: Class::Section,
            kind: Kind::CardOnly,
            arena: ArenaId(id),
            offset: 0,
        };
        ranges
            .insert(Range::new(0x1_0000_0000, 0x1000), home(7))
            .unwrap();
        ranges
            .insert(Range::new(0x2_0000_0000, 0x1000), home(8))
            .unwrap();
        let mut snap = Arc::new(AddrTable::new(Arc::new(ranges)));
        let r = Resolver::default();
        // No hook: unbound counts as a miss.
        assert_eq!(
            r.resolve(&mut snap, 0x1_0000_0010, Some(4)),
            Err(Miss::Unbound(ArenaId(7), 0x1_0000_0010))
        );
        let calls = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let c = calls.clone();
        assert!(r.set_hook(Box::new(move |id| {
            c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            (id == ArenaId(7)).then_some(ArenaVk {
                buffer: vk::Buffer::from_raw(7),
                address: 0x70_0000,
                size: 0x1000,
            })
        })));
        assert!(!r.set_hook(Box::new(|_| None)), "one hook");
        let before = snap.clone();
        let got = r.resolve(&mut snap, 0x1_0000_0010, None).unwrap();
        assert_eq!((got.address, got.room), (0x70_0010, 0x1000 - 0x10));
        // The caller's snapshot took the arena; other snapshots didn't.
        assert!(r.resolve(&mut snap, 0x1_0000_0020, Some(4)).is_ok());
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert!(before.resolve(0x1_0000_0010, 4).is_err());
        // The hook can't bind 8; nothing at 3; 7's range runs out.
        assert!(r.resolve(&mut snap, 0x2_0000_0000, Some(4)).is_err());
        assert!(r.resolve(&mut snap, 0x3_0000_0000, None).is_err());
        assert!(r.resolve(&mut snap, 0x1_0000_0FF0, Some(0x20)).is_err());
        assert_eq!(
            r.stats(),
            ResolveStats {
                homeless: 1,
                straddles: 1,
                unbound: 2,
                bound: 1
            }
        );
        assert_eq!(r.stats().missed(), 4);
    }

    use victory_mem::{Class, Home, Kind};

    fn table() -> AddrTable {
        let mut ranges = victory_mem::RangeTable::default();
        for (id, base) in [(1u32, 0x1000_0000u64), (2, 0x1010_0000)] {
            let home = Home {
                class: Class::Section,
                kind: Kind::CardOnly,
                arena: ArenaId(id),
                offset: 0,
            };
            ranges.insert(Range::new(base, 0x10_0000), home).unwrap();
        }
        let mut t = AddrTable::new(std::sync::Arc::new(ranges));
        for id in [1u32, 2] {
            t.add_arena(
                ArenaId(id),
                ArenaVk {
                    buffer: vk::Buffer::from_raw(id as u64),
                    address: 0xAA00_0000 * id as u64,
                    size: 0x10_0000,
                },
            );
        }
        t
    }

    #[test]
    fn vk_cpu_resolve_gives_buffer_offset_and_address() {
        let t = table();
        let r = t.resolve(0x1000_1000, 0x100).unwrap();
        assert_eq!(
            (r.arena, r.offset, r.address),
            (ArenaId(1), 0x1000, 0xAA00_0000 + 0x1000)
        );
        assert_eq!(r.room, 0x10_0000 - 0x1000);
    }

    #[test]
    fn vk_cpu_open_roots_pool_offsets_clones_and_snapshots() {
        let t = table();
        // A root view has no length: the home's room is the length.
        let r = t.resolve_open(0x1010_0010).unwrap();
        assert_eq!(
            (r.arena, r.offset, r.room),
            (ArenaId(2), 0x10, 0x10_0000 - 0x10)
        );
        assert_eq!(r.address, 0xAA00_0000 * 2 + 0x10);
        assert_eq!(
            t.resolve_open(0x3000_0000),
            Err(Miss::Homeless(0x3000_0000))
        );
        // A home at a virtual offset of its arena (class B: its place in the
        // pool buffer).
        let home = Home {
            class: Class::Section,
            kind: Kind::CardOnly,
            arena: ArenaId(5),
            offset: 0x40_0000,
        };
        let mut ranges = victory_mem::RangeTable::new();
        ranges
            .insert(Range::new(0x5_0000_0000, 0x2_0000), home)
            .unwrap();
        let mut b = AddrTable::new(std::sync::Arc::new(ranges));
        b.add_arena(
            ArenaId(5),
            ArenaVk {
                buffer: vk::Buffer::from_raw(5),
                address: 0x1_0000_0000,
                size: 1 << 37,
            },
        );
        let r = b.resolve(0x5_0000_8000, 0x100).unwrap();
        assert_eq!(
            (r.arena, r.offset, r.address, r.room),
            (ArenaId(5), 0x40_8000, 0x1_0040_8000, 0x1_8000)
        );
        // Up to the home's end fits; one byte more runs out of it.
        assert!(b.resolve(0x5_0001_FF00, 0x100).is_ok());
        assert!(matches!(
            b.resolve(0x5_0001_FF00, 0x101),
            Err(Miss::Straddles(_))
        ));
        // Clones are independent snapshots.
        let mut c = b.clone();
        c.remove_arena(ArenaId(5)).unwrap();
        assert_eq!(
            c.resolve(0x5_0000_8000, 4),
            Err(Miss::Unbound(ArenaId(5), 0x5_0000_8000)),
            "a home without a Vulkan object: unbound, not homeless"
        );
        assert!(b.resolve(0x5_0000_8000, 4).is_ok());
        assert!(c.remove_arena(ArenaId(5)).is_err(), "removed twice");
        // A newer range snapshot from the engine.
        let mut ranges2 = victory_mem::RangeTable::new();
        ranges2
            .insert(
                Range::new(0x6_0000_0000, 0x1000),
                Home { offset: 0, ..home },
            )
            .unwrap();
        b.set_ranges(std::sync::Arc::new(ranges2));
        assert!(b.resolve(0x5_0000_8000, 4).is_err());
        assert_eq!(b.resolve(0x6_0000_0010, 4).unwrap().offset, 0x10);
        // Zero length is a valid lookup of one address.
        assert!(b.resolve(0x6_0000_0010, 0).is_ok());
    }

    #[test]
    fn vk_cpu_a_range_past_the_arenas_object_is_a_straddle() {
        // vk-mem 12-02 (WP-M10): a lazily imported class A arena covers its
        // committed run only; a home address past it must miss, not resolve
        // outside the buffer.
        let mut ranges = victory_mem::RangeTable::new();
        let home = Home {
            class: Class::Section,
            kind: Kind::CardOnly,
            arena: ArenaId(9),
            offset: 0,
        };
        ranges
            .insert(Range::new(0x7_0000_0000, 0x40_0000), home)
            .unwrap();
        let mut t = AddrTable::new(std::sync::Arc::new(ranges));
        t.add_arena(
            ArenaId(9),
            ArenaVk {
                buffer: vk::Buffer::from_raw(9),
                address: 0x9000_0000,
                size: 0x10_0000,
            },
        );
        assert!(
            t.resolve(0x7_0000_0000, 0x10_0000).is_ok(),
            "exactly the import"
        );
        assert!(matches!(
            t.resolve(0x7_000F_FF00, 0x200),
            Err(Miss::Straddles(_))
        ));
        assert!(matches!(
            t.resolve_open(0x7_0020_0000),
            Err(Miss::Straddles(_))
        ));
        // An open view inside the import ends where the import does.
        let r = t.resolve_open(0x7_000F_0000).unwrap();
        assert_eq!((r.offset, r.room), (0xF_0000, 0x1_0000));
    }

    // H23: `resolve_open` looks the range table up once; it answers exactly
    // as the two-lookup form it replaced (the length from the home and the
    // arena, then `resolve`) for every kind of address: inside, at the end
    // of a lazily imported arena, past it, homeless, and unbound.
    #[test]
    fn vk_cpu_h23_open_resolve_with_one_lookup_matches_the_two_lookup_form() {
        fn two_lookups(t: &AddrTable, addr: u64) -> std::result::Result<Resolved, Miss> {
            let (r, home) = t.ranges.lookup(addr).ok_or(Miss::Homeless(addr))?;
            let mut len = r.end - addr;
            if let Some(arena) = t.arenas.get(&home.arena)
                && let Some(offset) = home.offset.checked_add(addr - r.start)
            {
                len = len.min(arena.size.saturating_sub(offset));
                if len == 0 {
                    return Err(Miss::Straddles(Range {
                        start: addr,
                        end: addr + 1,
                    }));
                }
            }
            t.resolve(addr, len)
        }
        let home = |arena, offset| Home {
            class: Class::Section,
            kind: Kind::CardOnly,
            arena: ArenaId(arena),
            offset,
        };
        let mut ranges = victory_mem::RangeTable::new();
        ranges
            .insert(Range::new(0x7_0000_0000, 0x40_0000), home(9, 0))
            .unwrap();
        ranges
            .insert(Range::new(0x7_0040_0000, 0x2_0000), home(5, 0x40_0000))
            .unwrap();
        // No Vulkan object for arena 6: unbound.
        ranges
            .insert(Range::new(0x8_0000_0000, 0x1000), home(6, 0))
            .unwrap();
        let mut t = AddrTable::new(std::sync::Arc::new(ranges));
        t.add_arena(
            ArenaId(9),
            ArenaVk {
                buffer: vk::Buffer::from_raw(9),
                address: 0x9000_0000,
                size: 0x10_0000,
            },
        );
        t.add_arena(
            ArenaId(5),
            ArenaVk {
                buffer: vk::Buffer::from_raw(5),
                address: 0x1_0000_0000,
                size: 1 << 37,
            },
        );
        let addrs = [
            0x6_FFFF_FFFF,
            0x7_0000_0000,
            0x7_0000_0010,
            0x7_000F_0000,
            0x7_000F_FFFF,
            0x7_0010_0000,
            0x7_0020_0000,
            0x7_003F_FFFF,
            0x7_0040_0000,
            0x7_0041_0003,
            0x7_0041_FFFF,
            0x7_0042_0000,
            0x8_0000_0000,
            0x8_0000_0FFF,
            0x8_0000_1000,
            u64::MAX,
        ];
        for a in addrs {
            assert_eq!(t.resolve_open(a), two_lookups(&t, a), "address {a:#x}");
        }
    }

    // H23 bench (`--ignored`, release): `resolve_open` against the two-lookup form over a
    // table of 64k homes (the title's homes are tens of thousands), random root-view addresses.
    #[test]
    #[ignore]
    fn vk_cpu_h23_bench_open_resolve() {
        fn two_lookups(t: &AddrTable, addr: u64) -> std::result::Result<Resolved, Miss> {
            let (r, home) = t.ranges.lookup(addr).ok_or(Miss::Homeless(addr))?;
            let mut len = r.end - addr;
            if let Some(arena) = t.arenas.get(&home.arena)
                && let Some(offset) = home.offset.checked_add(addr - r.start)
            {
                len = len.min(arena.size.saturating_sub(offset));
            }
            t.resolve(addr, len)
        }
        const HOMES: u64 = 1 << 16;
        let mut ranges = victory_mem::RangeTable::new();
        for i in 0..HOMES {
            let home = Home {
                class: Class::Section,
                kind: Kind::CardOnly,
                arena: ArenaId((i % 64) as u32),
                offset: (i / 64) * 0x10_0000,
            };
            ranges
                .insert(Range::new(0x1_0000_0000 + i * 0x10_0000, 0x10_0000), home)
                .unwrap();
        }
        let mut t = AddrTable::new(std::sync::Arc::new(ranges));
        for a in 0..64u32 {
            t.add_arena(
                ArenaId(a),
                ArenaVk {
                    buffer: vk::Buffer::from_raw(u64::from(a) + 1),
                    address: 0x10_0000_0000 * (u64::from(a) + 1),
                    size: 1 << 36,
                },
            );
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let addrs: Vec<u64> = (0..1 << 20)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                0x1_0000_0000 + (seed % (HOMES * 0x10_0000)) / 16 * 16
            })
            .collect();
        // Best of 9 rounds each (a shared build server), the two forms alternating; random
        // addresses (cold) and one address again and again (the binary search's lines hot).
        let n = addrs.len() as f64;
        for (what, hot) in [("random", false), ("same address", true)] {
            let (mut best_two, mut best_one) = (f64::MAX, f64::MAX);
            for _ in 0..9 {
                let pick = |i: usize| if hot { addrs[0] } else { addrs[i] };
                let t0 = std::time::Instant::now();
                let mut acc = 0u64;
                for i in 0..addrs.len() {
                    let a = std::hint::black_box(pick(i));
                    acc = acc.wrapping_add(two_lookups(&t, a).map_or(0, |r| r.address));
                }
                best_two = best_two.min(t0.elapsed().as_nanos() as f64 / n);
                let t1 = std::time::Instant::now();
                let mut acc2 = 0u64;
                for i in 0..addrs.len() {
                    let a = std::hint::black_box(pick(i));
                    acc2 = acc2.wrapping_add(t.resolve_open(a).map_or(0, |r| r.address));
                }
                best_one = best_one.min(t1.elapsed().as_nanos() as f64 / n);
                assert_eq!(acc, acc2);
            }
            eprintln!(
                "h23 bench {what}: two lookups {best_two:.1} ns/op, one lookup {best_one:.1} ns/op (best of 9)"
            );
        }
    }

    // XLAT-2: a snapshot diff stamps only the homes that moved (unmapped,
    // remapped, another class); spans elsewhere stay valid.
    #[test]
    fn vk_cpu_epoch_diff_stamps_only_changed_homes() {
        let e = Box::new(epoch::Epochs::new());
        let home = |arena, offset| Home {
            class: Class::Section,
            kind: Kind::CardOnly,
            arena: ArenaId(arena),
            offset,
        };
        let mut a = victory_mem::RangeTable::new();
        a.insert(Range::new(0x1_0000_0000, 0x2_0000), home(1, 0))
            .unwrap();
        a.insert(Range::new(0x2_0000_0000, 0x1_0000), home(2, 0))
            .unwrap();
        a.insert(Range::new(0x3_0000_0000, 0x1_0000), home(3, 0))
            .unwrap();
        let mut b = a.clone();
        // 2 is remapped (another offset), 3 unmapped, 4 mapped; 1 is left.
        b.remove(Range::new(0x2_0000_0000, 0x1_0000));
        b.insert(Range::new(0x2_0000_0000, 0x1_0000), home(2, 0x1000))
            .unwrap();
        b.remove(Range::new(0x3_0000_0000, 0x1_0000));
        b.insert(Range::new(0x4_0000_0000, 0x1_0000), home(4, 0))
            .unwrap();
        // Made at 5; the diff lands at 6.
        e.bump_diff(a.entries(), b.entries(), 6);
        assert!(e.unchanged(0x1_0000_0100, 0x100, 5), "left alone");
        assert!(
            e.unchanged(0x1_0000_0000, 0x2_0000, 5),
            "two regions, both alone"
        );
        for at in [0x2_0000_0010u64, 0x3_0000_0010, 0x4_0000_0010] {
            assert!(!e.unchanged(at, 4, 5), "{at:#x} moved");
            assert!(e.unchanged(at, 4, 6), "{at:#x} made after the move");
        }
        // Another class of the same range is a change too.
        let mut c = b.clone();
        c.remove(Range::new(0x1_0000_0000, 0x2_0000));
        c.insert(
            Range::new(0x1_0000_0000, 0x2_0000),
            Home {
                class: Class::InPlace,
                ..home(1, 0)
            },
        )
        .unwrap();
        e.bump_diff(b.entries(), c.entries(), 7);
        assert!(!e.unchanged(0x1_0000_0100, 0x100, 6));
        assert!(e.unchanged(0x2_0000_0010, 4, 6), "2 stays at 6");
        // Wide spans are checked on 16 MiB super-regions, wider not at all.
        assert!(e.unchanged(0x8_0000_0000, 32 << 20, 7));
        assert!(epoch::Epochs::trackable(0x8_0000_0000, 32 << 20));
        assert!(!epoch::Epochs::trackable(0x8_0000_0000, 1 << 30));
        assert!(!e.unchanged(0x8_0000_0000, 1 << 30, 7));
        e.bump(0x8_0100_0000, 0x8_0100_0001, 8);
        assert!(!e.unchanged(0x8_0000_0000, 32 << 20, 7));
        assert!(e.unchanged(0x8_0000_0000, 32 << 20, 8));
        // A floor drops what was made before it.
        e.raise_floor(9);
        assert!(!e.unchanged(0x1_0000_0100, 0x100, 8));
        assert!(e.unchanged(0x1_0000_0100, 0x100, 9));
    }

    // XLAT-2: which table changes take a new sequence number (and stamp),
    // and which keep it (binding a missing arena, a clone).
    #[test]
    fn vk_cpu_table_changes_take_new_sequence_numbers() {
        epoch::enable();
        let mut t = table();
        let s0 = t.seq();
        assert_eq!(t.clone().seq(), s0, "a clone keeps it");
        // Binding a missing arena changes nothing resolved before.
        let vk = ArenaVk {
            buffer: vk::Buffer::from_raw(3),
            address: 0xCC00_0000,
            size: 0x1000,
        };
        t.add_arena(ArenaId(3), vk);
        assert_eq!(t.seq(), s0);
        t.add_arena(ArenaId(3), vk);
        assert_eq!(t.seq(), s0, "the same object again");
        // Another object for arena 1: its homes are stamped.
        let mut moved = t.arena_vk(ArenaId(1)).unwrap();
        moved.address += 0x10_0000;
        t.add_arena(ArenaId(1), moved);
        let s1 = t.seq();
        assert!(s1 > s0);
        assert!(!epoch::span_unchanged(0x1000_1000, 0x100, s0));
        // Forgetting arena 2 stamps its homes.
        t.remove_arena(ArenaId(2)).unwrap();
        let s2 = t.seq();
        assert!(s2 > s1);
        assert!(!epoch::span_unchanged(0x1010_0010, 4, s1));
        // The same range snapshot again is no change.
        let ranges = std::sync::Arc::new(t.ranges().clone());
        t.set_ranges(ranges.clone());
        let s3 = t.seq();
        assert!(s3 > s2, "another snapshot (even if equal) is a new table");
        t.set_ranges(ranges);
        assert_eq!(t.seq(), s3, "the same snapshot");
    }

    #[test]
    fn vk_cpu_a_range_across_two_arenas_is_refused() {
        let t = table();
        assert!(matches!(
            t.resolve(0x100F_F000, 0x2000),
            Err(Miss::Straddles(_))
        ));
        assert_eq!(t.resolve(0x2000_0000, 4), Err(Miss::Homeless(0x2000_0000)));
    }
}
