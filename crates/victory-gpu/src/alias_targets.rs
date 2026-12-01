//! `VICTORY_ALIAS_TARGETS` (launch time, on; `=0` off): host copies of the title's
//! render targets share the card's memory where the title's do (aliasing,
//! stage 2; gpu/card-cuts-house-2026-12-01.md, main 12-01).
//!
//! The console fits its transient targets in one pool of physical pages
//! (~710 MiB), each mapped at several addresses: targets whose passes do
//! not overlap in time share pages. The host made each copy a committed
//! texture of its own. Run 975 (stage 1's count): 513 copies over physical
//! pages, 2,860 MB of host copies over 669 MB of distinct pages.
//!
//! Here such a copy is a reserved texture (`CreateReservedResource`) whose
//! tiles are mapped into one heap of ours: host tile `i` to the pool's tile
//! for the physical page under the title's page `i` of the texture's
//! memory, so two copies share a tile of the card only where the title's
//! two textures share a physical page; host tiles past the title's pages
//! get tiles of their own. Sharing on the host is never more than on the
//! console, so the title's own order (its passes, barriers and clears) is
//! what keeps the two apart, as there.
//!
//! - Only copies of one level and one layer, two-dimensional, one sample,
//!   not planar (one subresource, no packed levels), whose memory starts on
//!   a 64 KiB page and is all on physical pages when the copy is made.
//!   Everything else is made as before.
//! - The pool is one heap, made at the first such copy, of
//!   `VICTORY_ALIAS_TARGETS_MB` (default 1024); a copy that does not fit is
//!   made as before. The heap is never given back: a slot that still holds
//!   a dropped copy reads another copy's tiles, never memory the card took
//!   back (tiles.rs `keep_on`'s faults).
//! - Mapped on the queue when the copy is made, so ahead of every list
//!   that names it.
//! - Readers go private (alias5, run 992: in-list handovers were none and
//!   the blocks stayed; 9.5 takeovers a frame began with a read). A copy
//!   whose tiles another copy took, and whose next use reads them (not a
//!   target, depth or unordered-access write, nor a copy into it), is the
//!   title reading one target's bytes through another texture at another
//!   address over the same physical pages; our layouts differ, so it read
//!   garbage. Such a copy leaves the shared tiles for good ([`go_private`]):
//!   tiles of its own from the pool, mapped on the queue before its list
//!   runs, as before the pool (it reads what it last wrote itself).
//! - Inside a list (alias4, run 987: the blocks stayed; control 989 with
//!   the pool off was clean): the title hands pages from one target to
//!   another between passes of one list. Each host list keeps which copy
//!   last used each pool tile ([`InList`]); a use of a copy whose tiles
//!   another copy of the same list used since gets, right there in the
//!   list, the aliasing barrier and a discard (`host.rs`
//!   `HostList::transition`). The prelude claims across lists only the
//!   copies not handed over inside the list, in the order the list first
//!   used them, and then leaves each tile to its last user in the list.
//!   Depth textures shaders also write (a colour twin, copied in the
//!   prelude) stay off the pool.
//! - Ownership (alias3, run 984: blocks of garbage in the water with a
//!   barrier on every use and no initialisation): the prelude claims each
//!   pool tile a copy has for it, in submission order ([`claim`]). Only when
//!   another copy (or none) had any of them does the copy get the aliasing
//!   barrier, and then `DiscardResource` once it is in a writable state:
//!   Direct3D asks a target or depth texture that takes over memory to be
//!   initialised (clear, copy or discard) before it is used, or its
//!   compression data is another's. A copy used list after list keeps its
//!   contents and gets neither. Changes between two copies whose title
//!   memory overlaps by address (the title reading the same pages as two
//!   formats: there a discard loses what it means to read) are counted
//!   apart. `VICTORY_ALIAS_TARGETS_VA=0` (launch time) leaves a copy off
//!   the pool when its title memory overlaps a pooled copy's by address.
//! - An aliasing barrier of our own (nothing before, the copy after) for
//!   every copy on the pool a list uses, in the list's state prelude
//!   (`host.rs` `HostList::prelude`), which runs on the queue right ahead
//!   of the list, in submission order: the card then has the copy's tiles
//!   as this copy's before the list touches them (`VICTORY_ALIAS_TARGETS_BARRIERS`,
//!   on with the pool, `=0` off: the title's own aliasing barriers alone,
//!   passed on by `list.rs` `host_barrier` and counted here). After
//!   foxhound 2b78b8f5c (read, not ported): their texture blocks needed an
//!   aliasing barrier at a reused piece's first upload, and the runtime
//!   refuses one on a texture with an allocation of its own (only placed
//!   or reserved ones: here only copies on the pool get one).
//! - shortcut: no discards: the title calls none (run 975: no list method
//!   it calls is missing), and a target it reuses is cleared or written by
//!   it, as on the console. The picture run says whether that holds.
//! - shortcut: a copy keeps its tiles if the title maps other pages at its
//!   memory later, or unmaps it. Looked for every 5 s ([`moved`]): the
//!   line counts copies whose pages are no longer those they were made
//!   over (main 12-01: non-zero means stale mappings, to be handled before
//!   a release run).

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

/// The card's tile and the title's page: 64 KiB.
const TILE: u64 = 64 << 10;

/// A physical page: the section and the page in it (xmem's key).
pub(crate) type Key = (usize, usize);

/// Whether copies of targets are made on the pool: the switch
/// (`VICTORY_ALIAS_TARGETS`, launch time, on; `=0` off), and a card that maps
/// tiles of textures (tiled resources tier 2) into a heap that holds any
/// texture (resource heap tier 2). On by default since the house pair
/// 1004/1008 (PGO): ~1 GB less card memory, wall not worse (48.6 / 49.0 ms,
/// noise), picture clean; 1001 (WPR): paging DMA 4.2 -> 2.7 ms a frame.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if std::env::var_os("VICTORY_ALIAS_TARGETS").is_some_and(|v| v == "0") {
            return false;
        }
        let Some(host) = crate::host::host() else {
            return false;
        };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: a plain query into a struct of its own size.
        let asked = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        };
        let tiled = options.TiledResourcesTier.0;
        let heap = options.ResourceHeapTier.0;
        let on = asked.is_ok() && tiled >= 2 && heap >= 2;
        tracing::info!(
            tiled,
            heap,
            on,
            mb = u64::from(capacity()) * TILE >> 20,
            "host copies of targets on physical pages share the card's memory as the title's pages do (VICTORY_ALIAS_TARGETS)"
        );
        on
    })
}

/// The pool's tiles: `VICTORY_ALIAS_TARGETS_MB`, default 1280 (the house
/// filled 1,018 of 1,024 MB in run 998; 970-1,066 of 1,280 in 1001/1008).
fn capacity() -> u32 {
    static TILES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *TILES.get_or_init(|| {
        let mb = std::env::var("VICTORY_ALIAS_TARGETS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1280)
            .clamp(64, 4096);
        (mb * (1 << 20) / TILE) as u32
    })
}

/// Since the line before (per frame there) or now: copies made on the
/// pool; refused: memory not all on physical pages, not starting on a
/// page, a shape this does not map (subresources, packed levels), the pool
/// full, the card's refusal; copies alive; their tiles; of those, tiles
/// shared with the title's page (keyed) and tiles of their own (private);
/// the title's aliasing barriers.
pub(crate) static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const MADE: usize = 0;
const NOT_PHYSICAL: usize = 1;
const NOT_ALIGNED: usize = 2;
const SHAPE: usize = 3;
const FULL: usize = 4;
const REFUSED: usize = 5;
const ALIVE: usize = 6;
const TILES: usize = 7;
const KEYED: usize = 8;
const PRIVATE: usize = 9;
const TITLE_ALIASING: usize = 10;
const VA: usize = 11;

/// The pool's bookkeeping: tiles by physical page, with how many host
/// tiles are mapped to each, and the free ones. Plain numbers, so the
/// tests run without a card.
#[derive(Default)]
pub(crate) struct Pool {
    capacity: u32,
    /// Tiles never handed out start here.
    next: u32,
    free: Vec<u32>,
    keyed: HashMap<Key, (u32, u32)>,
}

impl Pool {
    pub(crate) fn new(capacity: u32) -> Pool {
        Pool {
            capacity,
            ..Pool::default()
        }
    }

    /// Tiles in use now.
    pub(crate) fn used(&self) -> u32 {
        self.next - self.free.len() as u32
    }

    fn fresh(&mut self) -> Option<u32> {
        self.free.pop().or_else(|| {
            (self.next < self.capacity).then(|| {
                self.next += 1;
                self.next - 1
            })
        })
    }

    /// The pool's tile for each of `total` host tiles: the first follow
    /// `keys` (the title's pages, in order), the rest are tiles of their
    /// own. `None`, with nothing taken, if the pool has too few free.
    pub(crate) fn take(&mut self, keys: &[Key], total: u32) -> Option<Vec<u32>> {
        let keyed = keys.len().min(total as usize);
        let mut new_keys: Vec<Key> = keys[..keyed]
            .iter()
            .filter(|k| !self.keyed.contains_key(k))
            .copied()
            .collect();
        new_keys.sort_unstable();
        new_keys.dedup();
        let wanted = new_keys.len() as u64 + u64::from(total) - keyed as u64;
        let room = u64::from(self.capacity - self.next) + self.free.len() as u64;
        if wanted > room {
            return None;
        }
        let mut tiles = Vec::with_capacity(total as usize);
        for key in &keys[..keyed] {
            let entry = match self.keyed.get_mut(key) {
                Some(entry) => entry,
                None => {
                    let tile = self.fresh()?;
                    self.keyed.entry(*key).or_insert((tile, 0))
                }
            };
            entry.1 += 1;
            tiles.push(entry.0);
        }
        for _ in keyed..total as usize {
            tiles.push(self.fresh()?);
        }
        Some(tiles)
    }

    /// Gives back what [`Pool::take`] gave for `keys` (as taken: the
    /// first of `tiles` follow them).
    pub(crate) fn give(&mut self, keys: &[Key], tiles: &[u32]) {
        let keyed = keys.len().min(tiles.len());
        for key in &keys[..keyed] {
            if let Some(entry) = self.keyed.get_mut(key) {
                entry.1 -= 1;
                if entry.1 == 0 {
                    self.free.push(entry.0);
                    self.keyed.remove(key);
                }
            }
        }
        self.free.extend_from_slice(&tiles[keyed..]);
    }
}

/// The pool and its heap (made at the first copy).
static POOL: Mutex<Option<(ID3D12Heap, Pool)>> = Mutex::new(None);

/// A copy's tiles of the pool, given back when it is dropped (with its
/// host texture, once the submissions that name it have run).
pub(crate) struct Pooled {
    /// The title pages it follows, and its tiles of the pool (the first
    /// follow the pages); no pages once it went private.
    held: Mutex<(Vec<Key>, Vec<u32>)>,
    /// Its number in [`LIVE`].
    id: u64,
    /// Its title memory.
    start: u64,
    len: u64,
}

impl Pooled {
    /// Its number (the owners' key).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Its tiles of the pool now.
    fn tiles(&self) -> Vec<u32> {
        self.held
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .1
            .clone()
    }
}

/// Since the start: copies that went private ([`go_private`]) and their
/// bytes.
static PRIVATE_NOW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy on the pool whose takeover began with a read: it leaves the
/// shared tiles for good, for tiles of its own (`texture` is its reserved
/// texture). On the queue now, so ahead of the list whose prelude found it.
/// Nothing if it is private already or the pool has no room (counted with
/// the refusals).
pub(crate) fn go_private(p: &Pooled, texture: &ID3D12Resource) {
    let Some(host) = crate::host::host() else {
        return;
    };
    // (The pool's lock first, as `Pooled::drop` takes them.)
    let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let mut held = p.held.lock().unwrap_or_else(|e| e.into_inner());
    if held.0.is_empty() {
        return;
    }
    let total = held.1.len() as u32;
    let Some((heap, pool)) = guard.as_mut() else {
        return;
    };
    let Some(fresh) = pool.take(&[], total) else {
        STATS[FULL].fetch_add(1, Relaxed);
        return;
    };
    let (starts, counts) = runs(&fresh);
    let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; starts.len()];
    let at = D3D12_TILED_RESOURCE_COORDINATE::default();
    let size = D3D12_TILE_REGION_SIZE {
        NumTiles: total,
        ..Default::default()
    };
    // SAFETY: as in `pool`: its reserved texture, our heap, one region of
    // all its tiles on runs that add up to them.
    unsafe {
        host.queue().UpdateTileMappings(
            texture,
            1,
            Some(&raw const at),
            Some(&raw const size),
            &*heap,
            starts.len() as u32,
            Some(flags.as_ptr()),
            Some(starts.as_ptr()),
            Some(counts.as_ptr()),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
    }
    let keyed = held.0.len().min(held.1.len()) as u64;
    pool.give(&held.0, &held.1);
    *held = (Vec::new(), fresh);
    STATS[KEYED].fetch_sub(keyed, Relaxed);
    STATS[PRIVATE].fetch_add(keyed, Relaxed);
    PRIVATE_NOW[0].fetch_add(1, Relaxed);
    PRIVATE_NOW[1].fetch_add(u64::from(total) * TILE, Relaxed);
}

/// Runs of consecutive tiles: their first tiles and lengths.
fn runs(tiles: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut starts: Vec<u32> = Vec::new();
    let mut counts: Vec<u32> = Vec::new();
    for &tile in tiles {
        match (starts.last(), counts.last_mut()) {
            (Some(&s), Some(c)) if s + *c == tile => *c += 1,
            _ => {
                starts.push(tile);
                counts.push(1);
            }
        }
    }
    (starts, counts)
}

/// Whether a takeover in host state `state` reads what is there (not a
/// target, depth or unordered-access write, nor a copy into it).
pub(crate) fn reads(state: u32) -> bool {
    const RENDER_TARGET: u32 = 0x4;
    const UNORDERED: u32 = 0x8;
    const DEPTH_WRITE: u32 = 0x10;
    const COPY_DEST: u32 = 0x400;
    !matches!(state, RENDER_TARGET | UNORDERED | DEPTH_WRITE | COPY_DEST)
}

/// A host list's uses of copies on the pool, as recorded: which copy last
/// used each tile, a count of handovers (a copy's tiles are looked at again
/// only after one), the count each copy was last looked at under, and the
/// copies in the order of their first use, with whether that first use
/// took tiles over from another of the list's copies.
#[derive(Default)]
pub(crate) struct InList {
    handovers: u64,
    tiles: std::collections::HashMap<u32, u64>,
    seen: std::collections::HashMap<u64, u64>,
    pub(crate) order: Vec<(std::sync::Arc<crate::resource::HostTexture>, bool)>,
}

impl InList {
    pub(crate) fn clear(&mut self) {
        *self = InList::default();
    }

    /// A use of `copy` (on the pool, `p`) recorded in the list: whether it
    /// takes tiles over from another copy the list used since its own last
    /// use (then the caller records the aliasing barrier and discard).
    pub(crate) fn used(
        &mut self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        p: &Pooled,
    ) -> bool {
        let id = p.id;
        let first = match self.seen.get(&id) {
            Some(&at) if at == self.handovers => return false,
            Some(_) => false,
            None => true,
        };
        let mut from = None;
        for t in p.tiles() {
            if let Some(o) = self.tiles.insert(t, id)
                && o != id
                && from.is_none()
            {
                from = Some(o);
            }
        }
        if let Some(o) = from {
            self.handovers += 1;
            IN_LIST[0].fetch_add(1, Relaxed);
            let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
            let end = p.start + p.len;
            if live
                .get(&o)
                .is_some_and(|&(s, l, _, _)| s < end && p.start < s + l)
            {
                IN_LIST[1].fetch_add(1, Relaxed);
            }
        }
        self.seen.insert(id, self.handovers);
        if first {
            self.order.push((copy.clone(), from.is_some()));
        }
        from.is_some()
    }
}

/// Since the line: handovers inside lists, and of them between copies over
/// the same title addresses.
static IN_LIST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// After a list's prelude: each tile the list used is its last user's.
pub(crate) fn leave_owners(list: &InList) {
    if list.tiles.is_empty() {
        return;
    }
    let mut owners = OWNERS.lock().unwrap_or_else(|e| e.into_inner());
    if owners.is_empty() {
        owners.resize(capacity() as usize, 0);
    }
    for (&t, &id) in &list.tiles {
        if let Some(o) = owners.get_mut(t as usize) {
            *o = id + 1;
        }
    }
}

/// The owner of each pool tile: the number of the copy that last claimed
/// it, plus one (0: none yet).
static OWNERS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Since the line before: claims that took tiles from another copy (or
/// none), of them from a copy whose title memory overlaps by address,
/// discards recorded, and claims whose copy was not in a state a discard
/// takes.
static CLAIMS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// At a list's state prelude, in submission order: the pool tiles of
/// `p` are its own from here. Whether any of them was another copy's (or
/// nobody's) since `p` last claimed them: then the copy needs the aliasing
/// barrier and initialising.
pub(crate) fn claim(p: &Pooled) -> bool {
    let me = p.id + 1;
    let mut before: Vec<u64> = Vec::new();
    {
        let mut owners = OWNERS.lock().unwrap_or_else(|e| e.into_inner());
        if owners.is_empty() {
            owners.resize(capacity() as usize, 0);
        }
        for t in p.tiles() {
            let Some(o) = owners.get_mut(t as usize) else {
                continue;
            };
            if *o != me {
                if *o != 0 && !before.contains(o) {
                    before.push(*o);
                }
                *o = me;
            }
        }
    }
    // A first claim initialises the copy whoever had its tiles.
    let changed =
        !before.is_empty() || FIRST.lock().unwrap_or_else(|e| e.into_inner()).insert(p.id);
    if changed {
        CLAIMS[0].fetch_add(1, Relaxed);
        if !before.is_empty() {
            let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
            let end = p.start + p.len;
            if before.iter().any(|o| {
                live.get(&(o - 1))
                    .is_some_and(|&(s, l, _, _)| s < end && p.start < s + l)
            }) {
                CLAIMS[1].fetch_add(1, Relaxed);
            }
        }
    }
    changed
}

/// Copies that have claimed their tiles at least once (their first claim
/// initialises them, whoever had the tiles).
static FIRST: Mutex<std::collections::BTreeSet<u64>> =
    Mutex::new(std::collections::BTreeSet::new());

/// Whether a discard takes a copy in host state `state`: render target,
/// depth write, unordered access.
pub(crate) fn discard_takes(state: u32) -> bool {
    const RENDER_TARGET: u32 = 0x4;
    const UNORDERED: u32 = 0x8;
    const DEPTH_WRITE: u32 = 0x10;
    let ok = state == RENDER_TARGET || state == UNORDERED || state == DEPTH_WRITE;
    CLAIMS[if ok { 2 } else { 3 }].fetch_add(1, Relaxed);
    ok
}

/// The copies on the pool by number: their title memory and the pages it
/// showed when they were made, and whether they were counted as moved.
static LIVE: Mutex<std::collections::BTreeMap<u64, (u64, u64, Vec<Key>, bool)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// Numbers for [`LIVE`].
static IDS: AtomicU64 = AtomicU64::new(0);

/// Since the start: copies on the pool found over other pages than they
/// were made over, and of them those whose memory is no longer all mapped.
pub(crate) static MOVED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Looks at every copy on the pool: whether its title memory still shows
/// the pages it was made over (outside [`LIVE`]'s lock while asking xmem).
fn moved() {
    let live: Vec<(u64, u64, u64, Vec<Key>)> = LIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|(_, v)| !v.3)
        .map(|(&id, v)| (id, v.0, v.1, v.2.clone()))
        .collect();
    let mut found = Vec::new();
    for (id, start, len, keys) in live {
        let now = crate::resource::physical_pages(start, len);
        if now != keys {
            MOVED[0].fetch_add(1, Relaxed);
            if now.len() < keys.len() {
                MOVED[1].fetch_add(1, Relaxed);
            }
            found.push(id);
        }
    }
    if !found.is_empty() {
        let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        for id in found {
            if let Some(v) = live.get_mut(&id) {
                v.3 = true;
            }
        }
    }
}

impl Drop for Pooled {
    fn drop(&mut self) {
        LIVE.lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.id);
        FIRST
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.id);
        if let Some((_, pool)) = POOL.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            let held = self.held.lock().unwrap_or_else(|e| e.into_inner());
            pool.give(&held.0, &held.1);
        }
        let held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        let keyed = held.0.len().min(held.1.len()) as u64;
        STATS[ALIVE].fetch_sub(1, Relaxed);
        STATS[TILES].fetch_sub(held.1.len() as u64, Relaxed);
        STATS[KEYED].fetch_sub(keyed, Relaxed);
        STATS[PRIVATE].fetch_sub(held.1.len() as u64 - keyed, Relaxed);
    }
}

/// Whether a title texture of this description may have its copy on the
/// pool (the shape; the memory is looked at in [`pool`]).
pub(crate) fn shape_fits(dimension: u32, levels: u16, layers: u16, samples: u32) -> bool {
    const TEXTURE_2D: u32 = 3;
    dimension == TEXTURE_2D && levels == 1 && layers == 1 && samples <= 1
}

/// A refusal of [`pool`], counted.
fn refuse(why: usize) -> Option<Pooled> {
    STATS[why].fetch_add(1, Relaxed);
    None
}

/// For `texture`, just made reserved for a title target over
/// `[start, start + len)`: its tiles mapped on the pool. `None` (counted)
/// if it cannot be; the caller then makes the copy as before.
pub(crate) fn pool(texture: &ID3D12Resource, start: u64, len: u64) -> Option<Pooled> {
    if start % TILE != 0 {
        return refuse(NOT_ALIGNED);
    }
    if !va_shared_ok() {
        let end = start + len;
        let overlaps = LIVE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .any(|&(s, l, _, _)| s < end && start < s + l);
        if overlaps {
            return refuse(VA);
        }
    }
    let pages = len.div_ceil(TILE) as usize;
    let keys = crate::resource::physical_pages(start, len);
    if pages == 0 || keys.len() != pages {
        return refuse(NOT_PHYSICAL);
    }
    let host = crate::host::host()?;
    let mut total = 0u32;
    let mut packed = D3D12_PACKED_MIP_INFO::default();
    let mut shape = D3D12_TILE_SHAPE::default();
    let mut count = 1u32;
    let mut tiling = D3D12_SUBRESOURCE_TILING::default();
    // SAFETY: outputs of our own, one tiling.
    unsafe {
        host.device.GetResourceTiling(
            texture,
            Some(&raw mut total),
            Some(&raw mut packed),
            Some(&raw mut shape),
            Some(&raw mut count),
            0,
            &raw mut tiling,
        );
    }
    let standard = u32::from(tiling.WidthInTiles)
        .saturating_mul(u32::from(tiling.HeightInTiles))
        .saturating_mul(u32::from(tiling.DepthInTiles));
    if count != 1
        || packed.NumPackedMips != 0
        || total == 0
        || standard != total
        || tiling.StartTileIndexInOverallResource != 0
    {
        return refuse(SHAPE);
    }
    let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: u64::from(capacity()) * TILE,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: 0,
            // Any texture (resource heap tier 2): targets, depth and
            // unordered access ones share pages on the console.
            Flags: D3D12_HEAP_FLAG_NONE,
        };
        let mut made: Option<ID3D12Heap> = None;
        // SAFETY: plain creation; the out pointer is ours.
        if let Err(e) = unsafe {
            host.device
                .CreateHeap::<ID3D12Heap>(&raw const desc, &raw mut made)
        } {
            tracing::warn!(error = %e, "no heap for targets on physical pages: copies made as before");
        }
        let heap = made?;
        crate::host::name(&heap, || "alias targets pool".to_owned());
        *guard = Some((heap, Pool::new(capacity())));
        HEAP_MADE.store(true, Relaxed);
    }
    let (heap, pool) = guard.as_mut()?;
    let Some(tiles) = pool.take(&keys, total) else {
        return refuse(FULL);
    };
    // One region, the texture's tiles in order, on runs of the heap.
    let mut starts: Vec<u32> = Vec::new();
    let mut counts: Vec<u32> = Vec::new();
    for &tile in &tiles {
        match (starts.last(), counts.last_mut()) {
            (Some(&s), Some(c)) if s + *c == tile => *c += 1,
            _ => {
                starts.push(tile);
                counts.push(1);
            }
        }
    }
    let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; starts.len()];
    let at = D3D12_TILED_RESOURCE_COORDINATE::default();
    let size = D3D12_TILE_REGION_SIZE {
        NumTiles: total,
        ..Default::default()
    };
    // SAFETY: a live reserved texture of one subresource and a live heap
    // of ours; one region of `total` tiles from its first; `starts.len()`
    // ranges whose counts add up to `total`, in three arrays of that
    // length that live through the call. On the queue the lists run on,
    // before any list that names the texture is submitted.
    unsafe {
        host.queue().UpdateTileMappings(
            texture,
            1,
            Some(&raw const at),
            Some(&raw const size),
            &*heap,
            starts.len() as u32,
            Some(flags.as_ptr()),
            Some(starts.as_ptr()),
            Some(counts.as_ptr()),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
    }
    drop(guard);
    let keyed = keys.len().min(tiles.len()) as u64;
    STATS[MADE].fetch_add(1, Relaxed);
    STATS[ALIVE].fetch_add(1, Relaxed);
    STATS[TILES].fetch_add(tiles.len() as u64, Relaxed);
    STATS[KEYED].fetch_add(keyed, Relaxed);
    STATS[PRIVATE].fetch_add(tiles.len() as u64 - keyed, Relaxed);
    let id = IDS.fetch_add(1, Relaxed);
    LIVE.lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(id, (start, len, keys.clone(), false));
    Some(Pooled {
        held: Mutex::new((keys, tiles)),
        id,
        start,
        len,
    })
}

/// The bytes of the pool's heap once made (0 before): the card's memory
/// the copies on it hold (`resource.rs` `targets_room_kept`).
pub(crate) fn heap_bytes() -> u64 {
    if HEAP_MADE.load(Relaxed) {
        u64::from(capacity()) * TILE
    } else {
        0
    }
}

/// Whether the pool's heap is made.
static HEAP_MADE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the state prelude gives copies on the pool an aliasing barrier
/// of their own (with the pool; `VICTORY_ALIAS_TARGETS_BARRIERS=0` off).
pub(crate) fn barriers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        on() && !std::env::var_os("VICTORY_ALIAS_TARGETS_BARRIERS").is_some_and(|v| v == "0")
    })
}

/// Our aliasing barriers recorded since the line (per frame there).
static OURS: AtomicU64 = AtomicU64::new(0);

/// An aliasing barrier with nothing before and `copy` (on the pool) after,
/// counted.
pub(crate) fn aliasing(copy: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    OURS.fetch_add(1, Relaxed);
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: std::mem::ManuallyDrop::new(None),
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResourceAfter: std::mem::ManuallyDrop::new(Some(unsafe {
                    std::mem::transmute_copy(copy)
                })),
            }),
        },
    }
}

/// Whether a copy whose title memory overlaps a pooled copy's by address
/// may go on the pool too (`VICTORY_ALIAS_TARGETS_VA`, launch time, on;
/// `=0` leaves it off).
fn va_shared_ok() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_ALIAS_TARGETS_VA").is_some_and(|v| v == "0"))
}

/// The card refused the reserved texture: counted.
pub(crate) fn refused() {
    STATS[REFUSED].fetch_add(1, Relaxed);
}

/// The title passed an aliasing barrier on (`list.rs` `host_barrier`).
pub(crate) fn title_aliasing() {
    STATS[TITLE_ALIASING].fetch_add(1, Relaxed);
}

/// With the frame lines, once a second.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    static LINES: AtomicU64 = AtomicU64::new(0);
    if LINES.fetch_add(1, Relaxed) % 5 == 0 {
        moved();
    }
    let per = |i: usize| STATS[i].swap(0, Relaxed) as f64 / frames;
    let (made, not_physical, not_aligned, shape, full, refused) = (
        per(MADE),
        per(NOT_PHYSICAL),
        per(NOT_ALIGNED),
        per(SHAPE),
        per(FULL),
        per(REFUSED),
    );
    let aliasing = per(TITLE_ALIASING);
    let ours = OURS.swap(0, Relaxed) as f64 / frames;
    let va = per(VA);
    let claims: [f64; 4] = std::array::from_fn(|i| CLAIMS[i].swap(0, Relaxed) as f64 / frames);
    let in_list: [f64; 2] = std::array::from_fn(|i| IN_LIST[i].swap(0, Relaxed) as f64 / frames);
    let now = |i: usize| STATS[i].load(Relaxed);
    let used = POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |(_, p)| u64::from(p.used()));
    let mb = |tiles: u64| tiles * TILE >> 20;
    tracing::info!(
        "alias targets (VICTORY_ALIAS_TARGETS) per frame: {made:.1} copies made on the pool; refused {not_physical:.1} not all on physical pages, {not_aligned:.1} not on a page, {shape:.1} shape, {full:.1} pool full, {refused:.1} by the card; {va:.1} overlapping a pooled copy by address (VICTORY_ALIAS_TARGETS_VA=0); {aliasing:.1} title aliasing barriers, {ours:.1} of ours in preludes; copies taking tiles over {:.1} ({:.1} from a copy over the same title addresses), discarded {:.1}, not in a state a discard takes {:.1}; handovers inside lists {:.1} ({:.1} between copies over the same title addresses); since the start, copies gone private after a takeover that read {} ({} MB). Now: {} copies on the pool, {} MB of their tiles ({} MB on the title's pages, {} MB their own) on {} MB of the pool's {} MB; since the start, copies found over other pages than they were made over {} (of them no longer all mapped {})",
        claims[0],
        claims[1],
        claims[2],
        claims[3],
        in_list[0],
        in_list[1],
        PRIVATE_NOW[0].load(Relaxed),
        PRIVATE_NOW[1].load(Relaxed) >> 20,
        now(ALIVE),
        mb(now(TILES)),
        mb(now(KEYED)),
        mb(now(PRIVATE)),
        mb(used),
        mb(u64::from(capacity())),
        MOVED[0].load(Relaxed),
        MOVED[1].load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::Pool;

    /// Host tiles over the same physical page share a tile; tiles past the
    /// title's pages are each a copy's own; a tile goes back when its last
    /// user does, and a take that does not fit takes nothing.
    #[test]
    fn copies_share_tiles_only_where_the_title_shares_pages() {
        let s = 0x1000usize;
        let mut pool = Pool::new(6);
        // A: pages 0 and 1, and a third host tile of its own.
        let a = pool.take(&[(s, 0), (s, 1)], 3).unwrap();
        // B: pages 1 and 2: shares page 1's tile with A.
        let b = pool.take(&[(s, 1), (s, 2)], 2).unwrap();
        assert_eq!(a[1], b[0]);
        assert_ne!(a[0], b[1]);
        assert_eq!(pool.used(), 4);
        // C would need 3 fresh tiles; only 2 are left: nothing taken.
        assert!(pool.take(&[(s, 7), (s, 8), (s, 9)], 3).is_none());
        assert_eq!(pool.used(), 4);
        // Fewer host tiles than pages: only the first pages are used.
        let d = pool.take(&[(s, 2), (s, 5)], 1).unwrap();
        assert_eq!(d, vec![b[1]]);
        pool.give(&[(s, 0), (s, 1)], &a);
        // Page 1 is still B's: A's page 0 and its own tile went back.
        assert_eq!(pool.used(), 2);
        pool.give(&[(s, 1), (s, 2)], &b);
        pool.give(&[(s, 2), (s, 5)], &d);
        assert_eq!(pool.used(), 0);
        // Everything is free again: the full pool can be taken.
        assert!(pool.take(&[], 6).is_some());
    }
}
