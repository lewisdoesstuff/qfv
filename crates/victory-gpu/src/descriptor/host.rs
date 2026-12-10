//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_alive, view_at};

pub(crate) mod bits;
pub(crate) mod entries;
#[cfg(all(windows, test))]
mod fill_bench;
pub(crate) mod fill_index;
pub(crate) mod homes;
#[cfg(feature = "diagnostics")]
pub(crate) mod mirror_meter;
pub(crate) mod null_kind;
pub(crate) mod record_map;
#[cfg(all(windows, test))]
mod record_map_card_tests;
pub(crate) mod record_views;
#[cfg(all(windows, test))]
mod record_views_tests;

/// Unsigned twins of 16-bit buffer views (`VICTORY_HALVES_AS_BITS`).
mod halves;
#[cfg(feature = "diagnostics")]
pub(crate) use halves::note as half_note;
pub(crate) use halves::{half_inexact, half_view};
mod slots;
pub(crate) mod table_views;

/// Whether a write of a view that is no placed texture leaves `placed`'s
/// lock alone when the slot is not in its spans (on by default since
/// base30, after run 269: frame about 124 ms against 134-136, list calls per
/// recording thread 62-77 ms against 67-85; `VICTORY_SPANS_QUICK=0`: not). Run 265's profile: the recording threads waited 13.8 ms
/// a frame in `note_buffer`, at that lock, which every view's write took
/// to forget the slot there. The idea is AvatarManz a284ca74's (their run
/// heapsync-ab3: 13,300 of 13,500 such writes a frame left it alone).
pub(crate) fn spans_quick() -> bool {
    #[cfg(test)]
    if FORCE_QUICK.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPANS_QUICK").is_none_or(|v| v != "0"))
}

/// Tests: [`spans_quick`] as if set.
#[cfg(test)]
static FORCE_QUICK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Since the last frame line: writes that left `placed`'s lock alone
/// ([`spans_quick`]), writes that took it.
pub(crate) static SPANS_QUICK: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Parts of [`HostHeap`]'s `buffers` and `changed`, by slot number: as many
/// as the heap pass's sixteenths (`draw::State::heap_buffers`), so that its
/// sweep reads one part.
const PARTS: usize = 16;

/// Parts of [`HostHeap`]'s `kept`, each under a lock of its own (the
/// locks taken without [`slots::words`]).
const KEPT_STRIPES: usize = 256;
use crate::host::host;
#[cfg(test)]
pub(crate) use slots::FORCE_LATER;
#[cfg(feature = "diagnostics")]
pub(crate) use slots::{NEW_LATER, show_new_later};

/// [`HostHeap`]'s slot keys, with the heap-wide lock held if
/// [`HostHeap::keys`] took it.
pub(super) struct Keys<'a> {
    keys: &'a [std::sync::atomic::AtomicU64],
    _lock: Option<std::sync::MutexGuard<'a, ()>>,
}

impl Keys<'_> {
    pub(super) fn get(&self, i: usize) -> Option<u64> {
        self.keys
            .get(i)
            .map(|k| k.load(std::sync::atomic::Ordering::Acquire))
    }

    pub(super) fn at(&self, i: usize) -> u64 {
        self.keys[i].load(std::sync::atomic::Ordering::Acquire)
    }

    pub(super) fn set(&self, i: usize, key: u64) {
        if let Some(k) = self.keys.get(i) {
            k.store(key, std::sync::atomic::Ordering::Release);
        }
    }

    pub(super) fn take(&self, i: usize) -> Option<u64> {
        self.keys
            .get(i)
            .map(|k| k.swap(0, std::sync::atomic::Ordering::AcqRel))
    }
}

impl Drop for HostHeap {
    fn drop(&mut self) {
        // The run of slots `crate::memory` keeps in it is gone with it.
        crate::memory::heap_gone(self.id);
        // The references the slots kept (as `Vec<Option<ID3D12Resource>>`
        // dropped them before the lock audit's words).
        for slot in &self.kept {
            let old = slot.swap(std::ptr::null_mut(), std::sync::atomic::Ordering::AcqRel);
            if !old.is_null() {
                // SAFETY: the slot owned the reference it held.
                drop(unsafe { <ID3D12Resource as windows::core::Interface>::from_raw(old) });
            }
        }
    }
}

pub(crate) struct HostHeap {
    pub(crate) heap: ID3D12DescriptorHeap,
    /// Which host heap this is, never reused ([`HostHeap::release`]).
    pub(crate) id: u64,
    cpu: usize,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// The title slots mirrored: `count`, or with entries every title slot
    /// (past the host's cap too, NVIDIA's 1,000,000 views: their entries
    /// are host slots below `count`, the table names them by title slot).
    slots: u32,
    /// Dynamic slots past `count`: [`dynamic_reserve`] in view heaps (at
    /// least [`DYNAMIC`]), none in sampler heaps. (Upstream falls back to 2^16 on a capped host heap;
    /// ours keeps 2^18 there: 2^16 and 2^17 both ran out in this title.)
    dynamic: u32,
    sampler: bool,
    /// The record (view index and generation) each slot was last made from
    /// (read and written through [`HostHeap::keys`]).
    made: Box<[std::sync::atomic::AtomicU64]>,
    /// The heap-wide lock `made` was under: taken around every key read or
    /// write unless [`slots::words`] (and always without slot locks, where
    /// `mirror` holds it while it makes a slot).
    made_lock: Mutex<()>,
    /// Per title slot, the kind of the view it was last made from (a null
    /// of that kind if the view goes: `null_kind`).
    kinds: Box<[std::sync::atomic::AtomicU16]>,
    /// Unless `VICTORY_SLOT_LOCKS=0`: the slot locks ([`slots`]) a slot is
    /// made under; `made` is then held only to read or write a key.
    stripes: Box<[Mutex<()>]>,
    /// A fingerprint of the record each slot held when the pass over
    /// records copied in as bytes last looked at it
    /// ([`HostHeap::mirror_copied`]; 0: never looked at). Made on first use.
    copied: Mutex<Vec<u64>>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    ///
    /// In [`KEPT_STRIPES`] parts, slot `i` in part `i % KEPT_STRIPES` at
    /// `i / KEPT_STRIPES`: one lock for the heap was 7 % of the recording
    /// threads' `State::bind` and 9 ms a frame of their waiting (profile
    /// base30f-prof, run 265).
    /// Lock audit (`VICTORY_SLOT_WORDS`): one word per slot, the owned
    /// COM pointer (null: nothing), swapped; the stripe locks below are
    /// taken around it only without the switch.
    kept: Box<[std::sync::atomic::AtomicPtr<std::ffi::c_void>]>,
    kept_locks: Box<[Mutex<()>]>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset).
    next: Mutex<(u32, Vec<bool>)>,
    /// `VICTORY_SHOW_NEW_LATER`: slots held on what they showed, until the
    /// submissions begun before their new texture was made have run: per
    /// slot, the title record's handle, its key, and the submission count
    /// to wait for ([`slots`]).
    flips: Mutex<std::collections::HashMap<u32, (u64, u64, u64)>>,
    /// A bit per slot: whether it may be in `placed`'s spans (set when it
    /// is noted there, cleared when it is forgotten there; a slot the spans
    /// drop themselves keeps its bit, which only means the lock is taken).
    /// With [`spans_quick`], a write of any other view to a slot whose bit
    /// is clear leaves `placed`'s lock alone.
    spanned: Box<[std::sync::atomic::AtomicU64]>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a table needs, the search is not made. Once the world
    /// had taken them all, every later table of the frame searched every
    /// slot before it was refused.
    free: std::sync::atomic::AtomicU32,
    /// The shortest table that found no run of free slots since slots were
    /// last given back (changed under `next`'s lock; `u32::MAX`: none).
    /// Until something is given back the free runs only shrink, so a table
    /// of that length or longer is refused without the search. Enough
    /// slots were free, but in pieces, and every such table walked the
    /// whole ring before it was refused: 0.33 ms each with 131,072 slots,
    /// 1.0 s of the recording threads in a frame that refused 3,143 (run
    /// 45), under the lock all of them need. (A free run that lies across
    /// the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
    /// Signalled under `next`'s lock when slots are given back, with the
    /// count of givings: a table that found no room waits on it
    /// ([`slots_wait`]).
    given_back: std::sync::Condvar,
    givings: std::sync::atomic::AtomicU64,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`victory_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping. After
    /// them (`SLOT_ADDRESSES_AT`), two dwords per slot: the title address of
    /// the buffer view there.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// `VICTORY_RECORD_BUFFERS`: the windows' eight strides dwords, once
    /// made (`crate::record_windows`).
    pub(crate) record_windows: std::sync::OnceLock<[u32; 8]>,
    /// `VICTORY_PORT_CBV=aligned` (`crate::port_cbv::aligned`), view heaps:
    /// a dword per slot, the 16-byte rows the constant buffer view there
    /// starts before the title's bytes (`t<SLOT_CBV_ROWS>`), in upload
    /// memory: the buffer, its GPU address and its mapping.
    cbv_rows: Option<(ID3D12Resource, u64, usize)>,
    /// [`HostHeap::cbv_rows`]' dwords as last written, in cached memory:
    /// with `VICTORY_KEEP_QUIET` a dword is written to the upload mapping
    /// only when it changes (re-audit 11-29: a write-combined store
    /// followed by `keep`'s locked instruction costs ~210 ns a slot).
    cbv_rows_seen: Vec<std::sync::atomic::AtomicU8>,
    /// `VICTORY_SLOT_VIEW=1` (view heaps): the host slots below `count`
    /// are entries, one per distinct record ([`entries`]).
    entries: Option<Mutex<entries::Entries>>,
    /// `VICTORY_RECORD_VIEWS=1` (with entries): the record map's upload
    /// buffer (`t<SLOT_RECORD_MAP>`: the map, then the keys by host index)
    /// and its GPU address.
    record_map: Option<(ID3D12Resource, u64)>,
    /// With entries: per title slot, the entry the heap sync named there and
    /// the record it named it for, for draws to read without a lock
    /// (`VICTORY_SLOT_READONLY`, [`entries::SlotWord`]); empty without.
    slot_words: Box<[entries::SlotWord]>,
    /// With entries: per entry, a bit: made for draws from its record
    /// (`VICTORY_SLOT_READONLY`), cleared when the entry takes another
    /// record or is freed.
    ready: Box<[std::sync::atomic::AtomicU64]>,
    /// With entries: where the table's region naming the dynamic slots as
    /// they are starts (dynamic slot `count + j` at `ident + j`); a table
    /// made in dynamic slots is given its offset there ([`HostHeap::table_offset`]).
    ident: u32,
    /// With entries: per entry, whether it was made null since it was last
    /// made ([`HostHeap::unmake`]: a view of other memory written over
    /// it), so the next write of its record makes it again, as that write
    /// made the title slot again before entries. Atomic: set under the
    /// `made` lock, which the entries' lock is never taken inside.
    unmade: Box<[std::sync::atomic::AtomicU64]>,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    /// In [`PARTS`] parts by slot number, each under a lock of its own
    /// (one lock was 10.6 ms a frame of the recording threads' waits in
    /// `note_buffer`, profile s4d-prof, run 283); part `p` holds the slots
    /// whose number is `p` mod 16, the heap pass's sixteenth.
    buffers: Box<[Mutex<std::collections::BTreeSet<u32>>]>,
    /// The same slots as `buffers`, a bit each, kept up to date whatever
    /// the switch: with `VICTORY_BUFFER_BITS` the heap pass reads these,
    /// and writes leave `buffers` alone and set `buffers_stale`.
    buffer_bits: Box<[std::sync::atomic::AtomicU64]>,
    /// `buffers` missed writes made with `VICTORY_BUFFER_BITS` on: made
    /// again from `buffer_bits` before it is read with the switch off.
    buffers_stale: std::sync::atomic::AtomicBool,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them (in parts as `buffers`).
    changed: Box<[Mutex<crate::heap_spans::Set<u32>>]>,
    /// Title slots holding a view of a texture the title may fill itself (a
    /// placed texture, a texture object), with the frame from which they
    /// are due: such a texture is uploaded when a draw reads it through a
    /// table; one a shader picks by a computed index is brought up to date
    /// from here ([`HostHeap::texture_slots_due`]).
    textures: Mutex<TextureQueue>,
    /// The queue's slots, a bit each ([`TextureQueue::put`]).
    queued: std::sync::Arc<[std::sync::atomic::AtomicU64]>,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through a table, or made a table it lies in (with
    /// [`TABLED_READ`] set if the draw read it). The draw that
    /// reads such a slot brings its texture up to date itself and the slot
    /// then leaves `textures`; a write of a slot that was a table's within
    /// the last [`TABLED_FRAMES`] frames is due only [`TABLED_GRACE`]
    /// frames later, by when its draw has read it. A title that builds a
    /// table per draw writes thousands of texture views a frame into slots
    /// only tables read (the title: some 2,500 a frame in its
    /// opening cutscene, a few hundred textures over and over), and every
    /// one of them stood in the queue of textures picked by index, ahead
    /// of or behind the ones shaders do pick by index.
    tabled: Vec<std::sync::atomic::AtomicU32>,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read a buffer or constant view of it through a table
    /// (`VICTORY_TABLE_BUFFERS=1`: [`HostHeap::buffer_slot_tabled`]).
    tabled_buffers: Vec<std::sync::atomic::AtomicU32>,
    /// The title memory each placed texture view of this heap describes,
    /// by slot and by address ([`Spans`]): which slots a newer view of
    /// other memory there makes stale, and which to look at again when the
    /// runtime maps, unmaps or writes memory ([`remapped`]).
    placed: std::sync::Arc<Mutex<Spans>>,
}

/// The spans of every view heap made ([`HostHeap::placed`]), for the
/// texture code, which has no heap at hand ([`next_start`],
/// [`first_viewed`]).
static PLACED_SPANS: Mutex<Vec<std::sync::Weak<Mutex<Spans>>>> = Mutex::new(Vec::new());

/// Where the next texture placed inside `[start, end)` starts, past the
/// first bytes of the one at `start` ([`HEAD`]): what is there of the
/// texture at `start` ends there, whatever its full size. `None`: no view
/// in a slot shaders pick by index describes memory in that range.
pub(crate) fn next_start(start: u64, end: u64) -> Option<u64> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| {
            spans
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .next_start(start, end)
        })
        .min()
}

/// The lowest level that a view of the placed texture at `start` shows,
/// over the slots shaders pick by index that hold one now. The title
/// views a texture from the first level it holds. `None`: no such slot.
pub(crate) fn first_viewed(start: u64) -> Option<u32> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| {
            spans
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .first_viewed(start)
        })
        .min()
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose first level with memory changed since a texture pass last took
/// them ([`HostHeap::texture_views_remade`]).
static RESHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The first level with memory of the placed texture at `start` changed:
/// its slots are made again at the next texture pass.
pub(crate) fn levels_changed(start: u64) {
    // `VICTORY_RECORD_TEXTURES`: its entries too.
    crate::record_textures::reshown(start);
    RESHOWN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(start);
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose last upload left a held level without tiles (the card had no
/// room, or no heap could be had), and when (`crate::host::moment`). A
/// texture pass makes their slots due again once the card has room
/// ([`HostHeap::texture_slots_waiting`]).
static WAITING: Mutex<std::collections::BTreeMap<u64, u64>> =
    Mutex::new(std::collections::BTreeMap::new());

/// The last upload of the placed texture at `start` left a held level
/// without tiles. A texture picked by index is uploaded once and then
/// only when its memory is found changed, and its staging buffer goes
/// with the upload: without this the level stayed empty (the texture
/// blurred, or black if no level had tiles) for as long as the title left
/// its memory alone, where a texture refused for want of room is tried
/// again.
pub(crate) fn levels_waiting(start: u64) {
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(start, crate::host::moment());
}

/// Title memory by the placed texture views that describe it: per span of
/// memory (its start, its end at full size) the title slots holding a
/// view of a texture that takes exactly that span. A console title need
/// not clear a descriptor when it streams a texture out, so a newer view
/// that cannot be there together with an older one is all that says the
/// older one is stale ([`Rule`] says when that is). Views of one span with
/// different descriptions (the formats of one family, say) are one
/// texture's.
///
/// Spans may overlap: a texture's smallest levels lie at the start of its
/// memory, and a title that holds only those puts the next texture where
/// the larger ones would be (the title: three 512x256 textures
/// of 0x2c000 bytes each whose starts are 0x2000 and 0x4000 apart, all
/// three read by the same frame's draws, run 188). What is there of a
/// texture ends where the next one starts.
/// No host heap is needed, so it is tested without one.
#[derive(Default)]
pub(crate) struct Spans {
    /// When a newer view makes an older one stale.
    rule: Rule,
    by_start: std::collections::BTreeMap<u64, (u64, std::collections::BTreeSet<u32>)>,
    by_slot: std::collections::HashMap<u32, u64>,
    /// The level each slot's view starts at ([`Spans::shows`]).
    first: std::collections::HashMap<u32, u32>,
    /// The bytes a placed texture takes, by resource description: worked
    /// out once for each (a title writes the views of a few thousand
    /// descriptions, thousands of times a frame).
    sizes: std::collections::HashMap<[u32; 14], Option<u64>>,
}

/// When a view the title writes makes an older view of other memory stale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rule {
    /// When it starts where the older one starts: at the same address
    /// with another length, or within the older one's first [`HEAD`]
    /// bytes (or the older within its own). No two textures share the
    /// block of their smallest levels. A view that only reaches into the
    /// address range of an older texture's larger levels says nothing.
    #[default]
    Start,
    /// Whenever their spans at full size overlap (the rule until run
    /// 188, where it made null the slots of textures packed as above:
    /// each view written took its neighbours out of the queue and off the
    /// card, for good). `VICTORY_STALE_TEXTURES=overlap`.
    Overlap,
    /// Never; a view that would be stale under [`Rule::Overlap`] is left
    /// out of the spans instead. `VICTORY_STALE_TEXTURES=0`, as before.
    Never,
}

/// The first bytes of a placed texture that are its own under
/// [`Rule::Start`]: the 4 KiB block its smallest levels share. (Of 129
/// pairs of overlapping neighbours in the listings of runs 188 and 189,
/// none starts closer than 0x2000 to the one before it.)
const HEAD: u64 = 4096;

impl Spans {
    /// The bytes of title memory a placed texture with the resource
    /// description `desc` takes (`crate::resource::placed_bytes`).
    fn bytes(&mut self, desc: &[u32; 14]) -> Option<u64> {
        if let Some(&known) = self.sizes.get(desc) {
            return known;
        }
        let bytes = crate::resource::placed_bytes(desc);
        self.sizes.insert(*desc, bytes);
        bytes
    }

    /// The starts of the spans that overlap `[start, end)`, each taken to
    /// end where the next one starts: the last span that starts before
    /// `start`, if it reaches past it at full size, and every span that
    /// starts inside.
    fn overlapping(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .by_start
            .range(..start)
            .next_back()
            .filter(|(_, span)| span.0 > start)
            .map(|(at, _)| *at);
        before
            .into_iter()
            .chain(self.by_start.range(start..end).map(|(at, _)| *at))
            .collect()
    }

    /// Slot `index` holds a view of a texture in `[start, end)`. `newer`:
    /// the title wrote it now, so the slots whose views cannot be there
    /// with it ([`Rule`]) are stale: they are returned, and forgotten.
    /// Otherwise (a draw made the slot from what it held), and under
    /// [`Rule::Never`], a view that clashes with other spans is left out.
    fn note(&mut self, index: u32, start: u64, end: u64, newer: bool) -> Vec<u32> {
        let same = |span: Option<&(u64, std::collections::BTreeSet<u32>)>| {
            span.is_some_and(|s| s.0 == end)
        };
        if self.by_slot.get(&index) == Some(&start) && same(self.by_start.get(&start)) {
            return Vec::new();
        }
        self.forget(index);
        if end <= start {
            return Vec::new();
        }
        let rule = self.rule;
        // The spans the view cannot be there with.
        let clashing: Vec<u64> = match rule {
            Rule::Start => self
                .by_start
                .range(start.saturating_sub(HEAD - 1)..start.saturating_add(HEAD))
                .map(|(at, _)| *at)
                .collect(),
            Rule::Overlap | Rule::Never => self.overlapping(start, end),
        };
        let mut stale = Vec::new();
        for at in clashing {
            if at == start && same(self.by_start.get(&at)) {
                continue;
            }
            if !newer || rule == Rule::Never {
                return stale;
            }
            if let Some((old_end, slots)) = self.by_start.remove(&at) {
                // The first of them are said with both spans, to tell a
                // replacement from a neighbour in one launch's log.
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
                    tracing::info!(
                        slot = index,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        stale_start = format_args!("{at:#x}"),
                        stale_end = format_args!("{old_end:#x}"),
                        stale_slots = slots.len(),
                        rule = ?rule,
                        "a placed texture view makes older views of other memory stale"
                    );
                }
                for slot in slots {
                    self.by_slot.remove(&slot);
                    stale.push(slot);
                }
            }
        }
        self.by_start
            .entry(start)
            .or_insert_with(|| (end, Default::default()))
            .1
            .insert(index);
        self.by_slot.insert(index, start);
        stale
    }

    /// The view in slot `index` starts at level `first` of its texture.
    fn shows(&mut self, index: u32, first: u32) {
        self.first.insert(index, first);
    }

    /// The lowest level a view of the texture at `start` starts at.
    fn first_viewed(&self, start: u64) -> Option<u32> {
        self.by_start
            .get(&start)?
            .1
            .iter()
            .filter_map(|slot| self.first.get(slot))
            .min()
            .copied()
    }

    /// The first span that starts inside `[start, end)` past the first
    /// [`HEAD`] bytes of it.
    fn next_start(&self, start: u64, end: u64) -> Option<u64> {
        self.by_start
            .range(start.saturating_add(HEAD)..end)
            .next()
            .map(|(at, _)| *at)
    }

    /// The slots that hold a view of the texture at `start`.
    fn slots_at(&self, start: u64) -> Vec<u32> {
        self.by_start
            .get(&start)
            .map(|span| span.1.iter().copied().collect())
            .unwrap_or_default()
    }

    /// Slot `index` holds no placed texture view any more.
    fn forget(&mut self, index: u32) {
        self.first.remove(&index);
        let Some(start) = self.by_slot.remove(&index) else {
            return;
        };
        if let Some(span) = self.by_start.get_mut(&start) {
            span.1.remove(&index);
            if span.1.is_empty() {
                self.by_start.remove(&start);
            }
        }
    }

    /// The slots whose texture's memory overlaps `[start, end)`.
    fn slots_in(&self, start: u64, end: u64) -> Vec<u32> {
        self.overlapping(start, end)
            .iter()
            .filter_map(|at| self.by_start.get(at))
            .flat_map(|span| span.1.iter().copied())
            .collect()
    }

    /// The slots of the textures that hold bytes of `[start, end)`, for a
    /// write there: as [`Spans::slots_in`], but when a texture starts at
    /// `start` itself the one before it is left out (it ends where that
    /// one starts, and a request that fills a texture begins at its first
    /// byte: `slots_in` would name its neighbour with every such write).
    fn slots_holding(&self, start: u64, end: u64) -> Vec<u32> {
        if end <= start {
            return Vec::new();
        }
        let before = if self.by_start.contains_key(&start) {
            None
        } else {
            self.by_start
                .range(..start)
                .next_back()
                .filter(|(_, span)| span.0 > start)
                .map(|(_, span)| span)
        };
        before
            .into_iter()
            .chain(self.by_start.range(start..end).map(|(_, span)| span))
            .flat_map(|span| span.1.iter().copied())
            .collect()
    }
}

/// Title memory written behind the guards' back whose bytes are there
/// (DirectStorage's reads into physical pages, at the addresses the title
/// has them mapped; `crate::watch::title_memory_written`), since a texture
/// pass last took the ranges ([`page_written`]). Kept apart from
/// [`REMAPPED`] so that what such writes do is counted by itself.
static PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Since the start: such ranges kept for a pass; ranges dropped because no
/// pass took them; slots of placed textures that held bytes of them when a
/// pass took them; of those, the slots whose texture had been uploaded
/// before the write (out of the queue, or in it after an upload): they are
/// the ones that kept the bytes from before, and the ones made due when
/// `VICTORY_PAGE_WRITES` asks for it.
pub(crate) static PAGE_WRITES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Frames from the pass that takes a written range to the look at its
/// slots: the levels of one texture arrive in a few requests, and a look
/// two frames on takes those of the next frame with it.
const PAGE_WRITE_AFTER: u64 = 2;

/// The bytes of a write the guards do not see are in title memory `[at,
/// at + len)`: the placed textures there changed with no descriptor
/// written and nothing mapped. Kept for the next texture pass
/// ([`HostHeap::texture_slots_page_written`]), as [`remapped`] keeps its
/// ranges; locks one mutex and calls nothing.
pub(crate) fn page_written(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    PAGE_WRITES[0].fetch_add(1, Relaxed);
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        PAGE_WRITES[1].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Title memory the runtime mapped, unmapped or is about to write since a
/// texture pass last took the ranges ([`remapped`]).
static REMAPPED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// The lowest start and the highest end of any span of [`Spans`] so far
/// (the start is `u64::MAX` until there is one): what the runtime does to
/// memory outside is none of the texture pass's business.
static SPANNED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

/// Since the start: slots whose view a newer view of other memory there
/// made stale; ranges of memory noted as mapped, unmapped or written;
/// ranges dropped because no pass took them; slots made due by such
/// ranges; and made slots whose memory was found unmapped (made null).
pub(crate) static STALE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// When a view the title writes makes older views of other memory stale
/// ([`Rule`]): where it starts in the block of their smallest levels, by
/// default; `VICTORY_STALE_TEXTURES=0`: never, as before;
/// `VICTORY_STALE_TEXTURES=overlap`: wherever their spans overlap, the rule
/// until run 188.
fn stale_rule() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(
        || match std::env::var("VICTORY_STALE_TEXTURES").as_deref() {
            Ok("0") => Rule::Never,
            Ok("overlap") => Rule::Overlap,
            _ => Rule::Start,
        },
    )
}

/// The runtime mapped or unmapped title memory `[at, at + len)`, or is
/// about to write it through the kernel (`crate::watch`): the placed
/// textures there may have arrived, gone, or changed with no descriptor
/// written. The range is kept for the next texture pass
/// ([`HostHeap::texture_slots_remapped`]). Called with the runtime's own
/// locks held: this locks one mutex of its own and calls nothing.
pub(crate) fn remapped(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    // (Pages found absent there are asked about again: a leaf lock.)
    crate::texture::absent_forget(at, len);
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
    STALE[1].fetch_add(1, Relaxed);
    // Pages are mapped one after the other.
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        // No pass runs (no shader that picks textures by index is bound):
        // the slots there are looked at when they are due, as before.
        STALE[2].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Frames for which a slot a draw read through a table counts as a table's
/// slot ([`HostHeap::tabled`]).
const TABLED_FRAMES: u64 = 240;

/// Frames a write of a table's slot waits in the queue for the draw that
/// reads it, before the slot is taken for one shaders pick by index.
/// Frames as `crate::frame::current` counts them: in its opening cutscene
/// The title begins two or three of them per frame it presents
/// (435 begun in the 353 s of run 52's, for some 140 presented).
const TABLED_GRACE: u64 = 8;

/// In [`HostHeap::tabled`]: a draw read the slot in that frame.
const TABLED_READ: u32 = 1 << 31;

/// Since the start: writes of texture views into slots that count as a
/// table's (due later), and slots that left the queue because a draw read
/// them through a table.
pub(crate) static TABLED_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether slots draws read through tables leave the queue of textures
/// picked by index; `VICTORY_TABLED_TEXTURES=1` keeps them in it as
/// before.
fn tabled_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_TEXTURES").is_none_or(|v| v != "1"))
}

/// What the queue of textures picked by index knows of a title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    /// The frame from which the slot is due.
    due: u64,
    /// The frame it was written in.
    written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    write: u64,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    looks: u8,
    /// Bytes of its memory that were mapped when it was last uploaded
    /// without all of it there; 0: not uploaded yet.
    mapped: u64,
    /// For a slot uploaded whole and looked at again
    /// ([`TextureQueue::recheck`]): where its memory is (address, bytes),
    /// the fingerprint it had at the upload, how many looks found it
    /// unchanged, and the frame of the upload. A fingerprint of 0: none.
    checked: (u64, u64, u64, u8, u64),
    /// For a slot uploaded without all of its memory there, with
    /// `crate::draw::keep_looking`: the memory's wide fingerprint at that
    /// upload (0: none).
    partial: u64,
}

thread_local! {
    /// This thread is inside [`HostHeap::publish`].
    static PUBLISHING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
#[derive(Default)]
pub(crate) struct TextureQueue {
    slots: std::collections::BTreeMap<u32, Waiting>,
    writes: u64,
    /// Slots held back because the card had no room for the host copy
    /// they need ([`TextureQueue::hold`]), each with the write it was
    /// held as.
    held: std::collections::BTreeMap<u32, u64>,
    /// A bit per title slot, set while `slots` holds it (changed with it,
    /// under the queue's lock, only by [`TextureQueue::put`] and
    /// [`TextureQueue::take`]): read without the lock by
    /// [`HostHeap::queue_texture`] (`VICTORY_TEXTURE_QUICK`). `None` in
    /// tests that make a queue alone.
    queued: Option<std::sync::Arc<[std::sync::atomic::AtomicU64]>>,
}

impl TextureQueue {
    /// A queue whose slots are also kept in `queued`.
    fn with_bits(queued: std::sync::Arc<[std::sync::atomic::AtomicU64]>) -> Self {
        Self {
            queued: Some(queued),
            ..Self::default()
        }
    }

    /// Puts slot `index` in the queue as `waiting` (or replaces its entry).
    fn put(&mut self, index: u32, waiting: Waiting) {
        self.slots.insert(index, waiting);
        if let Some(queued) = &self.queued {
            bits::put(queued, index, true);
        }
    }

    /// Takes slot `index` out of the queue; its entry, if it was there.
    fn take(&mut self, index: u32) -> Option<Waiting> {
        let was = self.slots.remove(&index);
        if let Some(queued) = &self.queued {
            bits::put(queued, index, false);
        }
        was
    }

    /// A texture view was written into slot `index` in `frame`, due from
    /// frame `due`. `seen`: it was not written, a draw or the pass made
    /// the host slot from a view the queue may hold already, which then
    /// stays as it is.
    fn written(&mut self, index: u32, frame: u64, due: u64, seen: bool) {
        if seen && self.slots.contains_key(&index) {
            return;
        }
        self.writes += 1;
        let write = self.writes;
        self.put(
            index,
            Waiting {
                due,
                written: frame,
                write,
                looks: 0,
                mapped: 0,
                checked: (0, 0, 0, 0, 0),
                partial: 0,
            },
        );
    }

    fn remove(&mut self, index: u32) {
        self.take(index);
    }

    /// Up to `max` slots due at `frame`, each with its write number, in
    /// the order to serve them:
    /// - first the ones looked at before (their memory was not mapped, or
    ///   only part of it): the look is a query, and memory that has
    ///   arrived since is what the title streamed in last;
    /// - then the others, the newest write first and the oldest next, in
    ///   turns: slot order served the low slots of a backlog of
    ///   25,000-40,000 while the textures of the shot on screen waited
    ///   (run 52: 98% of the drawn pixels had no colour texture in the
    ///   first 3D frames).
    fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        let mut again: Vec<(u64, u32, u64)> = Vec::new();
        let mut fresh: Vec<(u64, u32, u64)> = Vec::new();
        for (&index, w) in self.slots.iter().filter(|(_, w)| w.due <= frame) {
            let class = if w.looks > 0 || w.mapped > 0 {
                &mut again
            } else {
                &mut fresh
            };
            class.push((w.written, index, w.write));
        }
        // By the number of the write, counted over the run.
        let newest_first = |a: &(u64, u32, u64), b: &(u64, u32, u64)| b.2.cmp(&a.2);
        again.sort_unstable_by(newest_first);
        fresh.sort_unstable_by(newest_first);
        let mut order: Vec<(u32, u64)> = again
            .iter()
            .map(|&(_, index, write)| (index, write))
            .collect();
        let (mut new, mut old) = (0, fresh.len());
        while new < old && order.len() < max {
            order.push((fresh[new].1, fresh[new].2));
            new += 1;
            if new < old && order.len() < max {
                old -= 1;
                order.push((fresh[old].1, fresh[old].2));
            }
        }
        order.truncate(max);
        order
    }

    /// The entry of `index` if it is still the write the pass was handed.
    fn same(&mut self, index: u32, write: u64) -> Option<&mut Waiting> {
        self.slots.get_mut(&index).filter(|w| w.write == write)
    }

    /// Slot `index` is up to date: out of the queue until written again.
    fn done(&mut self, index: u32, write: u64) {
        if self.same(index, write).is_some() {
            self.take(index);
        }
    }

    /// Nothing to upload at slot `index` now: looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = frame + (1u64 << w.looks.min(16)).min(most.max(1));
            w.looks = w.looks.saturating_add(1);
        }
    }

    /// The card has no room for the host copy slot `index` needs: it is
    /// not handed out again before frame `due`, or before the card has
    /// room again ([`TextureQueue::room`]). Nothing else of it changes: it
    /// is not a slot "waiting for its memory", and when it is due it has
    /// its old place among the slots never looked at. (It stayed due, so
    /// every pass on a full card looked at the same few hundred slots
    /// again and stopped there, and the slots behind them were never
    /// reached: the ones whose host copy exists and only wants bringing up
    /// to date, and the ones whose memory went, which is what lets host
    /// copies go and makes room.)
    fn hold(&mut self, index: u32, write: u64, due: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = w.due.max(due);
            self.held.insert(index, write);
        }
    }

    /// The card has room again at `frame`: the slots held back for lack of
    /// it are due now, as if they had never been held. Returns how many.
    fn room(&mut self, frame: u64) -> usize {
        let held = std::mem::take(&mut self.held);
        let mut back = 0;
        for (index, write) in held {
            if let Some(w) = self.same(index, write) {
                w.due = w.due.min(frame);
                back += 1;
            }
        }
        back
    }

    /// Slot `index` was uploaded with `mapped` bytes of its memory there,
    /// not all of it: looked at again from frame `due`.
    fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 0, mapped.max(1));
        }
    }

    /// Slot `index` was uploaded whole from memory `at` (address, bytes)
    /// with fingerprint `print`: looked at again from frame `due`, for a
    /// title that fills a texture's memory after it wrote the view (the
    /// `looks`-th such look; `uploaded` is the upload's frame).
    #[allow(clippy::too_many_arguments)]
    fn recheck(
        &mut self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 1, 0);
            w.checked = (at.0, at.1, print, looks, uploaded);
        }
    }

    /// What [`TextureQueue::recheck`] noted of slot `index`, if it is
    /// waiting for such a look.
    fn checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.slots
            .get(&index)
            .map(|w| w.checked)
            .filter(|c| c.2 != 0)
    }

    /// The memory slot `index`'s texture lies in was mapped, unmapped or
    /// written in `frame`: the slot is looked at from frame `due` as one
    /// written now, whatever was known of it (a pass at work on it does
    /// not take it out).
    fn changed(&mut self, index: u32, frame: u64, due: u64) {
        self.writes += 1;
        let write = self.writes;
        let due = self.slots.get(&index).map_or(due, |w| w.due.min(due));
        self.put(
            index,
            Waiting {
                due,
                written: frame,
                write,
                looks: 0,
                mapped: 0,
                checked: (0, 0, 0, 0, 0),
                partial: 0,
            },
        );
    }

    /// Bytes of slot `index`'s memory that were mapped at its last upload
    /// (0: not uploaded, or all of it was).
    fn mapped(&self, index: u32) -> u64 {
        self.slots.get(&index).map_or(0, |w| w.mapped)
    }

    /// Slot `index` (as handed out with `write`), uploaded in part, had
    /// memory with the wide fingerprint `print` then.
    fn partial_print(&mut self, index: u32, write: u64, print: u64) {
        if let Some(w) = self.same(index, write) {
            w.partial = print;
        }
    }

    /// What [`TextureQueue::partial_print`] noted of slot `index` (0:
    /// nothing).
    fn partial(&self, index: u32) -> u64 {
        self.slots.get(&index).map_or(0, |w| w.partial)
    }

    /// For the frame line: slots in the queue; of them due at `frame`;
    /// waiting for their memory (looked at, never uploaded); uploaded in
    /// part; and the frames the oldest due one has waited since its write.
    fn census(&self, frame: u64) -> [u64; 5] {
        let mut c = [self.slots.len() as u64, 0, 0, 0, 0];
        for w in self.slots.values() {
            if w.mapped > 0 {
                c[3] += 1;
            } else if w.looks > 0 {
                c[2] += 1;
            }
            if w.due <= frame {
                c[1] += 1;
                c[4] = c[4].max(frame.saturating_sub(w.written));
            }
        }
        c
    }
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    // `VICTORY_QUIET_SYSCALLS`: `GetDeviceRemovedReason` is a graphics-
    // kernel call (1.7 ms a frame from heap passes and every bind, run 961):
    // asked at most once a millisecond process-wide, and once gone, gone
    // (the reason kept). The relay's landing checks still catch a removal
    // within one landing.
    static GONE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    static LAST_MS: AtomicU64 = AtomicU64::new(u64::MAX);
    let quiet = crate::quiet_syscalls();
    if quiet {
        if let Some(why) = GONE.get() {
            return Some(why.clone());
        }
        let now = crate::host::now_ms();
        let last = LAST_MS.load(Relaxed);
        if last != u64::MAX && now.saturating_sub(last) < 1 {
            return None;
        }
        if LAST_MS
            .compare_exchange(last, now, Relaxed, Relaxed)
            .is_err()
        {
            return None;
        }
    }
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    let why = reason.err().map(|e| e.to_string());
    if quiet && let Some(why) = &why {
        let _ = GONE.set(why.clone());
    }
    why
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Bytes per element of a buffer view, as the console's descriptor holds
/// them for indexed reads (structured: the stride; raw: 1, the index is the
/// byte; typed: the format's); `None` if `view` is not a buffer view.
fn view_stride(view: &View) -> Option<u32> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    let (stride, raw, format) = unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (
                b.StructureByteStride,
                b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0,
                d.Format,
            )
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (
                b.StructureByteStride,
                b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0,
                d.Format,
            )
        }
    };
    Some(if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes as u32)
    })
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!(
                "{:#x} past its end (slot {})",
                va - start - bytes,
                (va - start) / step
            )
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus [`DYNAMIC`] fits with room to spare, and
/// the last slot is the null slot every view index at or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // r1u (static pass 12-03, runs 1133-1141): under vk there is no
        // D3D12 host, so this returned here and vk's shaders were translated
        // with no view clamp at all; d126, fcee6129, 89d08e5 and 17af read
        // view indices from data (a 27-bit field in d126), and an index past
        // the heap read past the descriptor buffer.
        if let Some(null_slot) = vk_view_limit(crate::backend::selected()) {
            tracing::info!(
                null_slot,
                "vk view heap: view indices are clamped to the null slot past the title's from the first shader on"
            );
            victory_shader::emit::set_view_heap_limit(null_slot);
            // vk's memory path (vk-lead 12-03): the copies' views are the run
            // past the null slot, clamped to its last slot.
            #[cfg(all(windows, feature = "vk"))]
            if crate::vk_mempath::on() {
                victory_shader::emit::set_memory_view_limit(crate::vk_mempath::last_slot());
            }
            return;
        }
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        let views = if fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            "host view heaps hold {views} views; view indices are clamped to the null slot at the end from the first shader on"
        );
        victory_shader::emit::set_view_heap_limit(views - 1);
    });
}

/// The null slot vk's translated shaders clamp view indices to: the vk view
/// heap's slot past the title's (`None` for the D3D12 backend, which probes
/// its host instead).
fn vk_view_limit(backend: crate::backend::Backend) -> Option<u32> {
    #[cfg(feature = "vk")]
    if backend == crate::backend::Backend::Vk {
        return Some(victory_vk::desc::NULL_VIEW_SLOT);
    }
    let _ = backend;
    None
}

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out in the world ("no free dynamic descriptor slots", run 11;
/// upstream PR #336 takes 2^18). On a host heap capped at 1,000,000 views
/// (NVIDIA) these come out of the title's slots, whose highest seen is
/// about 720,000: 2^17 left 868,000 of them, and ran out in the opening
/// cutscene (a frame asks for up to 16,000 tables while the frame before
/// still holds its own; a draw refused its table read slots never made
/// for it, and the card stopped within frames). 2^18 leaves 737,000; a
/// table past them is made afresh in these slots like any other.
pub(crate) const DYNAMIC: u32 = 1 << 18;

/// The dynamic slots of a view heap on a host that caps view heaps at
/// [`PORTABLE_VIEWS`] (NVIDIA): 360_000, leaving the title 640,000 of the
/// 1,000,000 (reaudit 12-02). With [`DYNAMIC`] (2^18) the bench's city lot
/// held all 262,144 slots at once and its tables waited 400-670 ms a frame
/// for slots (run 1085: 564 tables refused in one second); 360,000 (run
/// 1090): lot p50 -95 to -115 ms in every segment, the moving headline p50
/// 104 -> 60 ms, p99 237 -> 136, frames over 125 ms 160 -> 19 a minute.
/// The title stayed under 640,000 slots on the bench route and in the
/// opening cutscene (no "title slot past the host heap", runs 1090, 1093,
/// 1100), where 2^18's comment had it near 720,000 (an older build's
/// count; nothing logged it since). A title slot past the host heap is
/// still logged with its index.
const DYNAMIC_CAPPED: u32 = 360_000;

/// The most dynamic slots a view heap takes on a host whose heaps are not
/// capped (Belobug 2aad398: on AMD a world frame of some 7,000 draws held
/// over 400,000 of 2^19, and tables that no longer fit were dropped).
const DYNAMIC_MOST: u32 = 1 << 20;

/// The dynamic slots of a view heap of `count` title slots whose null slot
/// is `null` (0: no cap). On a host that takes [`UNCAPPED_VIEWS`] the heap
/// has that many slots whatever is used, so the room after the title's
/// slots, up to [`DYNAMIC_MOST`], costs nothing but bookkeeping; on a
/// capped host (NVIDIA: 1,000,000) more would come out of the title's
/// slots, which keep [`DYNAMIC`]. `VICTORY_DYNAMIC_SLOTS=<n>` asks for `n`
/// (2^16 to 2^22) on any host, at the title's slots' cost if need be.
fn dynamic_reserve(count: u32, null: u32) -> u32 {
    static SET: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let set = *SET.get_or_init(|| {
        std::env::var("VICTORY_DYNAMIC_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map(|n| n.clamp(1 << 16, 1 << 22))
    });
    if let Some(n) = set {
        // A capped heap keeps half its slots for the title's at least.
        return if null == 0 { n } else { n.min(null / 2) };
    }
    if null + 1 >= UNCAPPED_VIEWS {
        null.saturating_sub(count).clamp(DYNAMIC, DYNAMIC_MOST)
    } else if null == 0 {
        DYNAMIC
    } else {
        DYNAMIC_CAPPED.min(null / 2)
    }
}

/// Whether a table that finds no free dynamic slots waits for some to be
/// given back instead of being refused (`VICTORY_SLOTS_WAIT`, toggled!, on;
/// `=0` refuses at once, as before). Main 12-01: run 983 (a machine stall
/// in the settle) refused a table of 191 slots and 977 one of 185; a refused
/// table drops its draw, which is never right. Slots come back when the
/// lists that hold them are sent (`crate::list::tables_done`), on other
/// threads; a wait that could only end by this thread's own progress (the
/// submission it records for holds them) ends at [`slots_wait_ms`], and
/// after such a timeout the rest of the frame's tables wait only briefly ([`slots_wait_after_ms`]).
fn slots_wait() -> bool {
    crate::toggled!("VICTORY_SLOTS_WAIT", on)
}

/// The longest a table waits for slots: `VICTORY_SLOTS_WAIT_MS`, 250.
fn slots_wait_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_SLOTS_WAIT_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(250)
            .min(5_000)
    })
}

/// The wait for slots after one timed out in the frame:
/// `VICTORY_SLOTS_WAIT_AFTER_MS`, 25.
fn slots_wait_after_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_SLOTS_WAIT_AFTER_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(25)
            .min(1_000)
    })
}

/// Whether a table made afresh leaves out the slots before the first entry
/// shaders read (`VICTORY_TABLES_TRIM`, toggled!, on; `=0` the whole table
/// from slot 0, as before): its GPU handle points that many slots before
/// the run it takes, which shaders never read below (an array starts at
/// its first entry). Upstream #2475's idea (read only, not ported). Run 992:
/// 9,600 of 98,000 fresh-table slots a frame at the house were before the
/// first entry read.
pub(crate) fn tables_trim() -> bool {
    crate::toggled!("VICTORY_TABLES_TRIM", on)
}

/// Since the line: tables trimmed and the slots they left out.
pub(crate) static TRIMMED: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the line before: tables that waited for slots, the microseconds
/// they waited, those that got slots by waiting, those that timed out, and
/// tables refused (with or without a wait); and since the start, the most
/// dynamic view slots held at once (all heaps).
pub(crate) static SLOT_WAITS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Tables whose title records changed while they waited for slots, since
/// the line before ([`waited`]).
static CHANGED_IN_WAIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// Whether this thread's last [`HostHeap::dynamic`] waited for slots.
    static WAITED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread's last [`HostHeap::dynamic`] waited for slots
/// ([`slots_wait`]): the title may have written the table's slots since
/// its caller read them.
pub(crate) fn waited() -> bool {
    WAITED.get()
}

/// A table whose records changed while it waited for slots (counted).
pub(crate) fn changed_in_wait() {
    CHANGED_IN_WAIT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The frame a wait for slots last timed out in: later tables of that
/// frame are refused without one.
static SLOTS_TIMED_OUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// With the frame lines, once a second: said when tables waited for slots
/// or were refused since the last line.
pub(crate) fn slots_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let s: [u64; 5] = std::array::from_fn(|i| SLOT_WAITS[i].swap(0, Relaxed));
    let trimmed = [0, 1].map(|i| TRIMMED[i].swap(0, Relaxed));
    if trimmed[0] > 0 {
        tracing::info!(
            "fresh descriptor tables trimmed to their first entry read (VICTORY_TABLES_TRIM): {:.0} a frame, {:.0} slots a frame left out",
            trimmed[0] as f64 / frames.max(1.0),
            trimmed[1] as f64 / frames.max(1.0),
        );
    }
    if s[0] == 0 && s[4] == 0 {
        return;
    }
    let changed = CHANGED_IN_WAIT.swap(0, Relaxed);
    tracing::warn!(
        "dynamic descriptor slots (VICTORY_SLOTS_WAIT): {} tables waited for slots ({:.2} ms in all, {:.2} ms a frame), {} got them ({} with records the title changed meanwhile: not kept), {} timed out; {} tables refused (their draws dropped); most slots held at once {} of {}",
        s[0],
        s[1] as f64 / 1000.0,
        s[1] as f64 / 1000.0 / frames.max(1.0),
        s[2],
        changed,
        s[3],
        s[4],
        SLOT_WAITS[5].load(Relaxed),
        DYNAMIC_IN_USE[1].load(Relaxed),
    );
}

/// `VICTORY_DYNAMIC_WALKS=<n>`: after `n` searches for free dynamic slots
/// that walked them all and failed in a frame, later ones in that frame are
/// refused without a walk (Belobug 788ea46: once slots ran out, releases
/// allowed a walk again each time, and a heavy place took 7 to 11 seconds a
/// frame). 0 or unset: no such limit ([`HostHeap::too_long`] and
/// [`HostHeap::free`] already spare most walks). It refuses tables that
/// might have fit after a release, so it is off until a run needs it.
fn failed_walks_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_DYNAMIC_WALKS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

/// Dynamic view slots held now, over every view heap, and the most a view
/// heap has: what the flights' list cap follows with `VICTORY_LATE_SLOTS`
/// (`crate::host`).
pub(crate) static DYNAMIC_IN_USE: [std::sync::atomic::AtomicU32; 2] =
    [const { std::sync::atomic::AtomicU32::new(0) }; 2];

/// Diagnostics: the most dynamic view slots held at once since the last
/// report, and how many a view heap has.
#[cfg(feature = "diagnostics")]
pub(crate) static DYNAMIC_HELD: [std::sync::atomic::AtomicU32; 2] =
    [const { std::sync::atomic::AtomicU32::new(0) }; 2];

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        // The title's slot count (`count` becomes the host's below).
        let title_count = count;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the dynamic ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            victory_shader::emit::view_heap_limit()
        };
        let extra = if sampler {
            0
        } else {
            dynamic_reserve(count, null)
        };
        #[cfg(feature = "diagnostics")]
        if !sampler {
            DYNAMIC_HELD[1].store(extra, std::sync::atomic::Ordering::Relaxed);
        }
        if !sampler && extra != DYNAMIC && extra != DYNAMIC_CAPPED {
            tracing::info!(extra, count, "dynamic descriptor slots");
        }
        let (heap, count, size) = if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else {
            let size = null + 1;
            let fitted = if count + extra <= null {
                count
            } else {
                // shortcut: descriptors past the host's limit are left out; a title that reaches
                // them needs remapping. They read the null slot instead.
                tracing::warn!(
                    count,
                    "host view heap capped at {size}; views past it read a null slot"
                );
                null - extra
            };
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "no host view heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let strides = (!sampler)
            .then(|| {
                // strides, then address pairs (`SLOT_ADDRESSES_AT`), then
                // with entries the entry of each title slot (`SLOT_VIEW_AT`)
                // and with C2's records the generation of each entry
                // (`RECORD_GEN_AT`)
                let records = entries::records_on() || crate::record_roots::on();
                let dwords = match (entries::on(), records) {
                    (true, true) => 20,
                    (true, false) => 16,
                    _ => 12,
                };
                let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_COUNT) * dwords;
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "element strides by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let cbv_rows = (!sampler && crate::port_cbv::aligned())
            .then(|| {
                let bytes = u64::from(victory_shader::emit::SLOT_CBV_ROWS_COUNT) * 4;
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || {
                    "constant buffer rows by view heap slot".to_owned()
                });
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        // The queue of textures' slots, a bit each (`TextureQueue::put`).
        let queued: std::sync::Arc<[std::sync::atomic::AtomicU64]> =
            bits::bits(if sampler { 0 } else { count + extra }).into();
        // With entries, the dynamic slots are named as they are at the end
        // of the table, past every title slot.
        let ident = victory_shader::emit::SLOT_STRIDES_COUNT.saturating_sub(extra);
        let identity = !sampler && entries::on() && entries::identity();
        if identity && let Some((_, _, data)) = &strides {
            let at = victory_shader::emit::SLOT_VIEW_AT as usize / 4;
            for j in 0..victory_shader::emit::SLOT_STRIDES_COUNT {
                // SAFETY: inside the mapping (4 x SLOT_STRIDES_COUNT dwords).
                unsafe { (*data as *mut u32).add(at + j as usize).write(j) };
            }
        }
        let entries_here = !sampler
            && !identity
            && entries::on()
            && strides.is_some()
            && if ident >= title_count {
                true
            } else {
                tracing::warn!(
                    title_count,
                    extra,
                    "VICTORY_SLOT_VIEW: no room in the table for the dynamic slots; this heap goes without entries"
                );
                false
            };
        if entries_here && let Some((_, _, data)) = &strides {
            let at = victory_shader::emit::SLOT_VIEW_AT as usize / 4 + ident as usize;
            for j in 0..extra {
                // SAFETY: inside the mapping (4 x SLOT_STRIDES_COUNT dwords).
                unsafe { (*data as *mut u32).add(at + j as usize).write(count + j) };
            }
        }
        let gen_table = strides
            .as_ref()
            .filter(|_| entries_here && entries::records_on())
            .map_or(0, |s| s.2 + victory_shader::emit::RECORD_GEN_AT as usize);
        // `VICTORY_RECORD_VIEWS=1`: the record map, cleared (the entries
        // keep it from here on).
        let record_map = (entries_here && record_views::on())
            .then(|| {
                let bytes = u64::from(victory_shader::emit::RECORD_MAP_BUFFER_BYTES);
                let (buffer, data) = host.upload_buffer(bytes)?;
                crate::host::name(&buffer, || "record map (VICTORY_RECORD_VIEWS)".to_owned());
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        static IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let h = HostHeap {
            heap,
            id: IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            cpu,
            step,
            count,
            slots: if entries_here && entries::past_cap() {
                title_count
            } else {
                count
            },
            dynamic: extra,
            record_windows: std::sync::OnceLock::new(),
            sampler,
            made: (0..count)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            made_lock: Mutex::new(()),
            kinds: null_kind::kinds(count),
            copied: Mutex::new(Vec::new()),
            kept: (0..count + extra)
                .map(|_| std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()))
                .collect(),
            kept_locks: (0..KEPT_STRIPES).map(|_| Mutex::new(())).collect(),
            stripes: slots::stripes(),
            next: Mutex::new((0, vec![false; extra as usize])),
            flips: Mutex::default(),
            spanned: (0..(count + extra).div_ceil(64))
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            free: {
                DYNAMIC_IN_USE[1].fetch_max(extra, std::sync::atomic::Ordering::Relaxed);
                std::sync::atomic::AtomicU32::new(extra)
            },
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            given_back: std::sync::Condvar::new(),
            givings: std::sync::atomic::AtomicU64::new(0),
            strides,
            cbv_rows_seen: (0..if cbv_rows.is_some() {
                victory_shader::emit::SLOT_CBV_ROWS_COUNT
            } else {
                0
            })
                .map(|_| std::sync::atomic::AtomicU8::new(0))
                .collect(),
            cbv_rows,
            slot_words: entries::slot_words(if !entries_here {
                0
            } else if entries::past_cap() {
                title_count
            } else {
                count
            }),
            ready: (0..if entries_here { count.div_ceil(64) } else { 0 })
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            entries: entries_here.then(|| {
                let mut en = entries::Entries::new(
                    count,
                    victory_shader::emit::SLOT_STRIDES_COUNT,
                    gen_table,
                );
                if let Some((_, _, data)) = &record_map {
                    // SAFETY: the record map's mapping, which the heap holds
                    // as long as its entries (RECORD_MAP_BUFFER_BYTES).
                    unsafe { en.set_map(*data as *mut u32) };
                }
                Mutex::new(en)
            }),
            record_map: record_map.map(|(buffer, gpu, _)| (buffer, gpu)),
            ident,
            unmade: (0..if entries_here { count.div_ceil(64) } else { 0 })
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            buffers: (0..PARTS).map(|_| Mutex::default()).collect(),
            buffer_bits: bits::bits(if sampler { 0 } else { count + extra }),
            buffers_stale: std::sync::atomic::AtomicBool::new(false),
            changed: (0..PARTS).map(|_| Mutex::default()).collect(),
            textures: Mutex::new(TextureQueue::with_bits(queued.clone())),
            queued,
            // By title slot.
            tabled: (0..if sampler {
                0
            } else if entries_here && entries::past_cap() {
                title_count
            } else {
                count
            })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            tabled_buffers: (0..if sampler || !table_buffers() {
                0
            } else if entries_here && entries::past_cap() {
                title_count
            } else {
                count
            })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            placed: {
                let spans = std::sync::Arc::<Mutex<Spans>>::default();
                if !sampler {
                    PLACED_SPANS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&spans));
                }
                spans
            },
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        }
        tracing::debug!(
            ms = started.elapsed().as_millis(),
            "host descriptor heap made null"
        );
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: BLOCK,
                        ..Default::default()
                    })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            if self.sampler {
                null_sampler(start);
            } else {
                null_view(start);
            }
            let mut filled = 1;
            while filled < BLOCK {
                let n = filled.min(BLOCK - filled);
                host.device
                    .CopyDescriptorsSimple(n, at(filled), start, kind);
                filled += n;
            }
            let mut done = 0;
            while done < total {
                let n = BLOCK.min(total - done);
                host.device
                    .CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                done += n;
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.cpu(index));
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index. With [`slots_wait`], a
    /// table that finds none waits for slots to be given back, up to
    /// [`slots_wait_ms`].
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        // (Not in unit tests, which ask for slots they know are not there:
        // the waiting itself is tested through `dynamic_waiting`.)
        // After a timeout in this frame a table waits a little only
        // (`VICTORY_SLOTS_WAIT_AFTER_MS`, 25): run 995 refused 9,710 tables
        // in the frame after one timed out at the world's start, while
        // slots came back as flights landed.
        let timed_out =
            SLOTS_TIMED_OUT.load(std::sync::atomic::Ordering::Relaxed) == crate::frame::current();
        let wait = (slots_wait() && !cfg!(test)).then(|| {
            std::time::Duration::from_millis(if timed_out {
                slots_wait_after_ms()
            } else {
                slots_wait_ms()
            })
        });
        self.dynamic_waiting(n, wait)
    }

    /// [`HostHeap::dynamic`], waiting up to `wait` (none: not at all).
    pub(crate) fn dynamic_waiting(&self, n: u32, wait: Option<std::time::Duration>) -> Option<u32> {
        use std::sync::atomic::Ordering::Relaxed;
        WAITED.set(false);
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        let seen = self.givings.load(Relaxed);
        if let Some(first) = self.dynamic_once(n) {
            return Some(first);
        }
        let Some(wait) = wait else {
            return self.refused(n);
        };
        WAITED.set(true);
        let started = std::time::Instant::now();
        let deadline = started + wait;
        SLOT_WAITS[0].fetch_add(1, Relaxed);
        let mut seen = seen;
        let got = loop {
            {
                let guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
                // Given back since the last look: look again at once.
                if self.givings.load(Relaxed) == seen {
                    let left = deadline.saturating_duration_since(std::time::Instant::now());
                    if left.is_zero() {
                        break None;
                    }
                    let _unused = self
                        .given_back
                        .wait_timeout(guard, left)
                        .unwrap_or_else(|e| e.into_inner());
                }
            }
            seen = self.givings.load(Relaxed);
            if let Some(first) = self.dynamic_once(n) {
                break Some(first);
            }
            if std::time::Instant::now() >= deadline {
                break None;
            }
        };
        SLOT_WAITS[1].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        match got {
            Some(first) => {
                SLOT_WAITS[2].fetch_add(1, Relaxed);
                Some(first)
            }
            None => {
                SLOT_WAITS[3].fetch_add(1, Relaxed);
                SLOTS_TIMED_OUT.store(crate::frame::current(), Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!(
                        n,
                        ms = wait.as_millis() as u64,
                        "a table waited for free dynamic descriptor slots and timed out: it is not made"
                    )
                });
                self.refused(n)
            }
        }
    }

    /// A table of `n` slots refused: counted, said once.
    fn refused(&self, n: u32) -> Option<u32> {
        SLOT_WAITS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(n, "no free dynamic descriptor slots: a table is not made")
        });
        None
    }

    /// One look for `n` free dynamic slots ([`HostHeap::dynamic`]).
    fn dynamic_once(&self, n: u32) -> Option<u32> {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (next, taken) = &mut *guard;
        // A frame's failed walks past `VICTORY_DYNAMIC_WALKS` are not made.
        static FAILED: [std::sync::atomic::AtomicU64; 2] =
            [const { std::sync::atomic::AtomicU64::new(0) }; 2];
        let walks = failed_walks_most();
        if walks != 0 {
            let frame = crate::frame::current();
            if FAILED[0].swap(frame, std::sync::atomic::Ordering::Relaxed) != frame {
                FAILED[1].store(0, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let enough = self.free.load(std::sync::atomic::Ordering::Relaxed) >= n
            && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed)
            && (walks == 0 || FAILED[1].load(std::sync::atomic::Ordering::Relaxed) < walks);
        let n = n as usize;
        // Search from `next` on, then from the start and on past `next` by
        // n - 1 slots: a free run that lies across `next` is found only
        // there (the first part sees its end, the second its start; fork
        // 4d0c6345, upstream c1c32819e9). Without that such a table was
        // refused with room for it, and `too_long` then refused every table
        // as long until the next release.
        let (cursor, end) = (*next as usize, self.dynamic as usize);
        let starts = (cursor..end).chain(0..(cursor + n - 1).min(end));
        let mut run = 0;
        let mut found = None;
        let mut last = usize::MAX;
        for at in starts.take(if enough { usize::MAX } else { 0 }) {
            // A run cannot wrap past the end.
            if at != last.wrapping_add(1) {
                run = 0;
            }
            last = at;
            run = if taken[at] { 0 } else { run + 1 };
            if run == n {
                found = Some(at + 1 - n);
                break;
            }
        }
        let Some(first) = found else {
            if enough {
                self.too_long
                    .fetch_min(n as u32, std::sync::atomic::Ordering::Relaxed);
                FAILED[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::DynamicNs,
            started.elapsed().as_nanos() as u64,
        );
        taken[first..first + n].fill(true);
        let before = self
            .free
            .fetch_sub(n as u32, std::sync::atomic::Ordering::Relaxed);
        let held =
            DYNAMIC_IN_USE[0].fetch_add(n as u32, std::sync::atomic::Ordering::Relaxed) + n as u32;
        SLOT_WAITS[5].fetch_max(u64::from(held), std::sync::atomic::Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        DYNAMIC_HELD[0].fetch_max(
            self.dynamic - (before - n as u32),
            std::sync::atomic::Ordering::Relaxed,
        );
        let _ = before;
        *next = ((first + n) % self.dynamic as usize) as u32;
        Some(self.count + first as u32)
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The title slots this heap mirrors: [`HostHeap::count`], or with
    /// entries all of the title's (past the host's cap too).
    pub(crate) fn slots(&self) -> u32 {
        self.slots
    }

    /// The dynamic slots this heap has (none in sampler heaps).
    pub(crate) fn dynamic_slots(&self) -> u32 {
        self.dynamic
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// `VICTORY_RECORD_VIEWS=1`: the record map's GPU address and buffer.
    pub(crate) fn record_map(&self) -> Option<(u64, &ID3D12Resource)> {
        self.record_map.as_ref().map(|m| (m.1, &m.0))
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// `VICTORY_PORT_CBV=aligned`: the table of constant buffer rows by slot
    /// (`t<SLOT_CBV_ROWS>`), its GPU address and buffer.
    pub(crate) fn cbv_rows(&self) -> Option<(u64, &ID3D12Resource)> {
        self.cbv_rows.as_ref().map(|r| (r.1, &r.0))
    }

    /// `VICTORY_PORT_CBV=aligned`: slot `index`'s constant buffer view starts
    /// `rows` 16-byte rows before the bytes the title named (0: none, or not
    /// a constant buffer).
    pub(crate) fn set_cbv_rows(&self, index: u32, rows: u32) {
        if let Some((_, _, data)) = &self.cbv_rows
            && index < victory_shader::emit::SLOT_CBV_ROWS_COUNT
        {
            // `VICTORY_KEEP_QUIET`: the mapping holds the value already
            // (rows are 0-15; the mapping starts zeroed, as this does).
            if let Some(seen) = self.cbv_rows_seen.get(index as usize) {
                let rows8 = rows as u8;
                if keep_quiet() && seen.load(std::sync::atomic::Ordering::Relaxed) == rows8 {
                    return;
                }
                seen.store(rows8, std::sync::atomic::Ordering::Relaxed);
            }
            // SAFETY: inside the mapping. Dynamic slots are taken again only
            // once the lists that read them have run, as their views are.
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(rows) };
        }
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]), and the queue's counts
    /// ([`TextureQueue::census`]).
    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 5]) {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        (
            if max == 0 {
                Vec::new()
            } else {
                textures.due(frame, max)
            },
            textures.census(frame),
        )
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures
            .slots
            .iter()
            .filter(|(_, w)| w.due <= frame)
            .map(|(&index, w)| (index, w.mapped > 0 || w.checked.2 != 0))
            .collect()
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match again {
            Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
            None => textures.done(index, write),
        }
    }

    /// Title slot `index` was uploaded whole: see [`TextureQueue::recheck`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck(
        &self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.recheck(index, write, due, at, print, looks, uploaded);
    }

    /// See [`TextureQueue::checked`].
    pub(crate) fn texture_slot_checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .checked(index)
    }

    /// Nothing to upload at title slot `index` now (its memory is not
    /// mapped, or no more of it than before): looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, most: u64) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.later(index, write, frame, most);
    }

    /// See [`TextureQueue::hold`].
    pub(crate) fn texture_slot_held(&self, index: u32, write: u64, due: u64) {
        self.textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .hold(index, write, due);
    }

    /// See [`TextureQueue::room`].
    pub(crate) fn texture_slots_room(&self, frame: u64) -> usize {
        self.textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .room(frame)
    }

    /// See [`TextureQueue::partial_print`].
    pub(crate) fn texture_slot_partial_print(&self, index: u32, write: u64, print: u64) {
        self.textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .partial_print(index, write, print);
    }

    /// See [`TextureQueue::partial`].
    pub(crate) fn texture_slot_partial(&self, index: u32) -> u64 {
        self.textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .partial(index)
    }

    /// Bytes of title slot `index`'s memory that were mapped when it was
    /// last uploaded in part (0: not uploaded, or whole).
    pub(crate) fn texture_slot_mapped(&self, index: u32) -> u64 {
        self.textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .mapped(index)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. Returns how many slots it made due.
    /// shortcut: the ranges are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        self.texture_slots_page_written(frame);
        let ranges = std::mem::take(&mut *REMAPPED.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges
                .iter()
                .flat_map(|&(start, end)| placed.slots_in(start, end))
                .collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        slots.len()
    }

    /// Takes the ranges of title memory written behind the guards' back
    /// since the last call ([`page_written`]) and finds the slots whose
    /// placed texture holds bytes of them ([`Spans::slots_holding`]). A
    /// slot whose texture was uploaded before the write shows the bytes
    /// from before: with `VICTORY_PAGE_WRITES` (`crate::watch::page_writes`,
    /// bit 2) it is due again [`PAGE_WRITE_AFTER`] frames on, as memory
    /// mapped under it would make it ([`HostHeap::texture_slots_remapped`]);
    /// its host copy exists, so the upload needs no room on the card. A
    /// slot still waiting for its first upload is left as it is: that
    /// upload takes the bytes that are there by then. Slots tables read
    /// are left to their draws. Counted either way; returns how many slots
    /// it made due.
    fn texture_slots_page_written(&self, frame: u64) -> usize {
        let ranges = std::mem::take(&mut *PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        self.slots_written_under(&ranges, frame, crate::watch::page_writes() & 2 != 0)[2]
    }

    /// [`HostHeap::texture_slots_page_written`] for `ranges` (start, end):
    /// the slots that held bytes of them, those of them uploaded before,
    /// and those made due (the latter, if `due`).
    fn slots_written_under(&self, ranges: &[(u64, u64)], frame: u64, due: bool) -> [usize; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges
                .iter()
                .flat_map(|&(start, end)| placed.slots_holding(start, end))
                .collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let held = slots.len();
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        // Uploaded before: out of the queue, or in it after an upload (in
        // part, or whole and being looked at again).
        slots.retain(|slot| {
            textures
                .slots
                .get(slot)
                .is_none_or(|w| w.mapped > 0 || w.checked.2 != 0)
        });
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(slots.len() as u64, Relaxed);
        if !due {
            return [held, slots.len(), 0];
        }
        for &slot in &slots {
            textures.changed(slot, frame, frame + PAGE_WRITE_AFTER);
        }
        [held, slots.len(), slots.len()]
    }

    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now. Its host texture then exists (a slot keeps what
    /// it views), so bringing that texture up to date takes no memory of
    /// the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full. `made` first, then `kept`,
        // as `mirror` takes them.
        let made = self.keys();
        made.get(index as usize)
            .is_some_and(|made| made != 0 && made == key)
            && self
                .kept_in(index, |k| {
                    !k.load(std::sync::atomic::Ordering::Acquire).is_null()
                })
                .unwrap_or(false)
    }

    /// Levels on demand (`crate::tiles`): makes again the host slots of the
    /// placed textures whose first level with memory changed since the
    /// last call ([`levels_changed`]), each from the view it was made
    /// from, so that it shows the texture from that level ([`make`]). Only
    /// slots that are made; a slot draws read through a table is made by
    /// its draw. Returns how many it made.
    /// shortcut: the starts are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    /// Levels on demand (`crate::tiles`): the card has room, so the slots
    /// of up to [`Self::WAITING_A_PASS`] placed textures whose upload left
    /// a held level without tiles at least a second ago
    /// ([`levels_waiting`]) are due again from the next frame, as memory
    /// mapped under them would make them
    /// ([`HostHeap::texture_slots_remapped`]): the upload then gives the
    /// level its tiles. To be called only while the card has room: without
    /// it the upload would give nothing again. Slots tables read are left
    /// to their draws (`texture.rs` `upload` asks again for those). Returns
    /// how many slots it made due.
    /// shortcut: kept in one place for all heaps, as the starts below.
    pub(crate) fn texture_slots_waiting(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts: Vec<u64> = {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            if waiting.is_empty() {
                return 0;
            }
            let starts: Vec<u64> = waiting
                .iter()
                .filter(|&(_, &since)| crate::host::long_ago(since, 1000, 2))
                .map(|(&start, _)| start)
                .take(Self::WAITING_A_PASS)
                .collect();
            for start in &starts {
                waiting.remove(start);
            }
            starts
        };
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts
                .iter()
                .flat_map(|&start| placed.slots_at(start))
                .collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        crate::tiles::STATS[10].fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
        slots.len()
    }

    /// Textures a pass asks again for their levels
    /// ([`HostHeap::texture_slots_waiting`]): the first ones given tiles
    /// may take the room the others were asked for, and an upload that
    /// gives nothing is a whole texture staged and copied for nothing.
    const WAITING_A_PASS: usize = 128;

    pub(crate) fn texture_views_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        let starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
        if starts.is_empty() {
            return 0;
        }
        let slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts
                .iter()
                .flat_map(|&start| placed.slots_at(start))
                .collect()
        };
        if slots::on() {
            // Each slot under its own lock, its key read there.
            let mut remade = 0;
            for slot in slots {
                let _slot = self.slot_lock(slot);
                let key = self.keys().get(slot as usize);
                let Some(view) = key
                    .filter(|&key| key != 0)
                    .and_then(|key| view_at(key as u32, (key >> 32) as u32))
                else {
                    continue;
                };
                if let Some(kept) = make(&view, self.cpu(slot)) {
                    self.keep(slot, kept);
                    remade += 1;
                }
            }
            return remade;
        }
        let made = self.keys();
        let mut remade = 0;
        for slot in slots {
            let Some(key) = made.get(slot as usize) else {
                continue;
            };
            if key == 0 {
                continue;
            }
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            if let Some(kept) = make(&view, self.cpu(slot)) {
                self.keep(slot, kept);
                remade += 1;
            }
        }
        remade
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        let _slot = slots::on().then(|| self.slot_lock(index));
        let made = self.keys();
        if made.get(index as usize).is_none_or(|key| key == 0) {
            return false;
        }
        self.unmake(&made, index);
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Texture budget, stage B (`crate::resource::budget_unhold`): for the
    /// title slots of this heap that hold one of `wanted` (raw host
    /// textures), per texture whether each such slot is one only tables
    /// read, last read by a draw through its table at least `idle` frames
    /// before `frame` (`ok` stays true only if every one is), and how many.
    pub(crate) fn budget_holders(
        &self,
        wanted: &std::collections::HashSet<usize>,
        frame: u64,
        idle: u64,
        found: &mut std::collections::HashMap<usize, (u8, u32)>,
    ) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.sampler {
            return;
        }
        for index in 0..self.count.min(self.kept.len() as u32) {
            let Some(held) = self.kept_in(index, |slot| slot.load(Relaxed) as usize) else {
                continue;
            };
            if held == 0 || !wanted.contains(&held) {
                continue;
            }
            let stamp = self
                .tabled
                .get(index as usize)
                .map_or(0, |s| s.load(Relaxed));
            let read = u64::from((stamp & !TABLED_READ).wrapping_sub(1));
            let long = (frame as u32 as u64).wrapping_sub(read) & 0xFFFF_FFFF >= idle;
            // Why not (the worst of a texture's slots counts): 0 read
            // through a table, long ago; 1 in a table long ago, not read;
            // 2 in a table lately, not read; 3 read through a table lately;
            // 4 never in a table (picked by index only, or never read).
            let why = match (stamp, stamp & TABLED_READ != 0, long) {
                (0, ..) => 4,
                (_, true, true) => 0,
                (_, false, true) => 1,
                (_, false, false) => 2,
                (_, true, false) => 3,
            };
            let entry = found.entry(held).or_insert((0, 0));
            entry.0 = entry.0.max(why);
            entry.1 += 1;
        }
        // The dynamic slots past the title's (`record_textures`' entries,
        // tables made afresh): 6, held by one (the worst; run 931: ~2 GB
        // more host textures alive with T1's entries).
        let end = (self.count + self.dynamic).min(self.kept.len() as u32);
        for index in self.count..end {
            let Some(held) = self.kept_in(index, |slot| slot.load(Relaxed) as usize) else {
                continue;
            };
            if held == 0 || !wanted.contains(&held) {
                continue;
            }
            let entry = found.entry(held).or_insert((0, 0));
            entry.0 = 6;
            entry.1 += 1;
        }
    }

    /// Texture budget, stage B: the title slots of this heap that hold one
    /// of `textures` are made null again ([`HostHeap::unmake`]; a draw that
    /// reads one through its table makes it again, with the host copy);
    /// how many.
    pub(crate) fn budget_unhold(&self, textures: &std::collections::HashSet<usize>) -> u32 {
        use std::sync::atomic::Ordering::Relaxed;
        if self.sampler {
            return 0;
        }
        let mut n = 0;
        for index in 0..self.count.min(self.kept.len() as u32) {
            let held = self
                .kept_in(index, |slot| slot.load(Relaxed) as usize)
                .unwrap_or(0);
            if held != 0 && textures.contains(&held) && self.texture_slot_gone(index) {
                n += 1;
            }
        }
        n
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held.
    fn unmake(&self, made: &Keys<'_>, index: u32) {
        let Some(key) = made.take(index as usize) else {
            return;
        };
        if key == 0 {
            return;
        }
        self.note_unmade(index);
        match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => null_for(&view, self.cpu(index)),
            None => return self.null_gone(index, null_kind::Path::Unmake),
        }
        self.keep(index, None);
    }

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// A draw read a buffer or constant view of title slot `index` through
    /// a table and made it itself (`VICTORY_TABLE_BUFFERS=1`; myokex/
    /// victory-amd c3723f3 by way of VItoriaBr 8c0758dd).
    pub(crate) fn buffer_slot_tabled(&self, index: u32) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled_buffers.get(index as usize) else {
            return;
        };
        let now = (crate::frame::current() as u32).wrapping_add(1);
        if stamp.load(Relaxed) != now {
            stamp.store(now, Relaxed);
        }
    }

    /// Whether the pass over copied records leaves `record` of title slot
    /// `index` to the draws (`VICTORY_TABLE_BUFFERS=1`): a draw read a buffer
    /// view of the slot through a table in this frame or the last, and the
    /// record is a buffer view again. Such a record the pass made null only
    /// ("later": buffer views are made for draws); the draw that reads the
    /// slot makes it. Not marked seen, so it is looked at again.
    fn buffer_left_to_draws(&self, index: u32, record: &[u8], frame: u64) -> bool {
        let Some(stamp) = self.tabled_buffers.get(index as usize) else {
            return false;
        };
        let stamp = stamp.load(std::sync::atomic::Ordering::Relaxed);
        let now = (frame as u32).wrapping_add(1);
        if stamp == 0 || now.wrapping_sub(stamp) > 1 || record.len() < 12 {
            return false;
        }
        let word =
            |at: usize| u32::from_le_bytes(record[at..at + 4].try_into().unwrap_or_default());
        let left = word(0) == VIEW_TAG
            && view_at(word(4), word(8))
                .is_some_and(|v| crate::descriptor::is_buffer(&v) && !is_texture_view(&v));
        #[cfg(feature = "diagnostics")]
        if left {
            crate::copystat::add(crate::copystat::C::TableBuffersLeft, 1);
        }
        left
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let old = stamp.load(Relaxed);
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, Relaxed);
            if tabled_out() {
                // With entries, the queue holds the slot's entry.
                let queued = if self.entries.is_some() {
                    self.entry_of(index)
                } else {
                    index
                };
                let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                if textures.take(queued).is_some() {
                    TABLED_WRITES[1].fetch_add(1, Relaxed);
                }
            }
        }
    }

    /// Whether title slot `index` was a table's within the last
    /// [`TABLED_FRAMES`] frames before `frame` (never, if such slots are
    /// to be queued as any other).
    fn tabled_lately(&self, index: u32, frame: u64) -> bool {
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
    }

    /// [`HostHeap::tabled_lately`] of a title slot also with entries (where
    /// `index` elsewhere names an entry, which no table has).
    fn tabled_lately_title(&self, index: u32, frame: u64) -> bool {
        let stamp = self.tabled_stamp_title(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
    }

    /// What `tabled` holds for host slot `index` (0: never a table's, and
    /// always with entries: an entry is no title slot).
    fn tabled_stamp(&self, index: u32) -> u32 {
        if self.entries.is_some() {
            return 0;
        }
        self.tabled_stamp_title(index)
    }

    /// What `tabled` holds for title slot `index`; 0: never a table's.
    fn tabled_stamp_title(&self, index: u32) -> u32 {
        self.tabled
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The queue's part of a write of title slot `index` in `frame`:
    /// `texture`, whether it now holds a view of a texture the title may
    /// fill; `seen` as for [`HostHeap::note_buffer`].
    fn queue_texture(&self, index: u32, texture: bool, seen: bool, frame: u64) {
        if PUBLISHING.get() {
            return;
        }
        let stamp = if tabled_out() {
            self.tabled_stamp(index)
        } else {
            0
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // A table's slot lately: the draw that reads it uploads its
        // texture, so its write waits for that draw.
        let lately =
            stamp != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
        // Made now by a draw of this frame that read it through a table:
        // up to date.
        let read_now = seen && stamp == now | TABLED_READ;
        // `VICTORY_TEXTURE_QUICK`: a slot to take out of the queue that is
        // not in it leaves the queue's lock alone. (The bit changes under
        // that lock; a slot put in meanwhile is as if put in after this
        // write took it out.)
        if !(texture && !read_now)
            && bits::texture_quick()
            && bits::get(&self.queued, index) == Some(false)
        {
            bits::COUNTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        if texture && !read_now {
            let due = if lately && !seen {
                TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                frame + TABLED_GRACE
            } else {
                0
            };
            textures.written(index, frame, due, seen);
        } else {
            textures.remove(index);
        }
    }

    /// The title slots that hold buffer views.
    /// T2 (`VICTORY_T2_READERS`, the buffer-by-index sizing,
    /// gpu/buffer-index-sizing-2026-11-30.md): this heap's title slots that
    /// hold buffer views, by what their memory's host copy is
    /// (`Shadow::kind`: 0 the title's memory in place, 1 a card copy in the
    /// C4 table, 2 a card copy out of it, 3 a copy in the PC's memory; 4 no
    /// copy found; 5 the slot not made): counts, at even indices.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_slots_classes(&self) -> [u64; 12] {
        let mut c = [0u64; 12];
        let keys = self.keys();
        for index in self.buffer_slots() {
            let class = match keys.get(index as usize).filter(|&k| k != 0) {
                None => 5,
                Some(key) => match view_at(key as u32, (key >> 32) as u32)
                    .as_ref()
                    .and_then(buffer_range)
                {
                    None => 4,
                    Some((address, len)) => {
                        crate::shadow::find(address, len.max(1)).map_or(4, |s| s.kind())
                    }
                },
            };
            c[class * 2] += 1;
        }
        c
    }

    /// Per title range, this heap's buffer slots naming memory in it
    /// (`VICTORY_EI_DIAG`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_slots_reaching(&self, ranges: &[(u64, u64)]) -> Vec<u64> {
        let mut c = vec![0u64; ranges.len()];
        let keys = self.keys();
        for index in self.buffer_slots() {
            let Some(key) = keys.get(index as usize).filter(|&k| k != 0) else {
                continue;
            };
            let Some((address, len)) = view_at(key as u32, (key >> 32) as u32)
                .as_ref()
                .and_then(buffer_range)
            else {
                continue;
            };
            for (n, &(start, bytes)) in c.iter_mut().zip(ranges) {
                if address < start + bytes && start < address + len.max(1) {
                    *n += 1;
                }
            }
        }
        c
    }

    /// Diagnostics (`crate::ei_diag`): the title memory of every buffer
    /// slot holding an unordered-access view (start, end): what a shader
    /// storing through a buffer picked by computed index can reach.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn unordered_buffer_ranges(&self, out: &mut Vec<(u64, u64)>) {
        let keys = self.keys();
        for index in self.buffer_slots() {
            let Some(key) = keys.get(index as usize).filter(|&k| k != 0) else {
                continue;
            };
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            if !matches!(view, View::Unordered(..) | View::Placed(true, ..)) {
                continue;
            }
            if let Some((address, len)) = buffer_range(&view) {
                out.push((address, address + len.max(1)));
            }
        }
    }

    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        if bits::buffer_bits() {
            return bits::listed(&self.buffer_bits, None);
        }
        self.buffers_caught_up();
        let mut slots: Vec<u32> = Vec::new();
        for part in &self.buffers {
            slots.extend(part.lock().unwrap_or_else(|e| e.into_inner()).iter());
        }
        slots.sort_unstable();
        slots
    }

    /// [`HostHeap::buffer_slots`] whose number is `phase` mod 16 (the
    /// sweep's sixteenth: not all of them copied first).
    pub(crate) fn buffer_slots_in(&self, phase: u64) -> Vec<u32> {
        if bits::buffer_bits() {
            return bits::listed(&self.buffer_bits, Some(phase % PARTS as u64));
        }
        self.buffers_caught_up();
        let part = self.buffers[(phase % PARTS as u64) as usize]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        part.iter().copied().collect()
    }

    /// `buffers` made again from `buffer_bits` if writes with
    /// `VICTORY_BUFFER_BITS` on left it behind. Each part under its lock,
    /// where writes with the switch off change it and its bits together; a
    /// write with the switch on during this marks it behind again after its
    /// bit, so the next look makes it again.
    fn buffers_caught_up(&self) {
        if !self
            .buffers_stale
            .swap(false, std::sync::atomic::Ordering::SeqCst)
        {
            return;
        }
        bits::COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        for (p, part) in self.buffers.iter().enumerate() {
            let mut buffers = part.lock().unwrap_or_else(|e| e.into_inner());
            *buffers = bits::listed(&self.buffer_bits, Some(p as u64))
                .into_iter()
                .collect();
        }
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        let mut slots: Vec<u32> = Vec::new();
        for part in &self.changed {
            let mut changed = part.lock().unwrap_or_else(|e| e.into_inner());
            slots.extend(changed.drain());
        }
        slots
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]): out of the queue of textures already, their host
    /// slots are the caller's to make null (it holds `made`).
    fn note_buffer(&self, index: u32, view: Option<&View>, seen: bool) -> Vec<u32> {
        if self.sampler {
            return Vec::new();
        }
        // Measured for the texture side of the same gap (textures a shader
        // picks by a computed index are neither made, if placed, nor
        // uploaded): slots written with a placed texture view, and with a
        // view of a texture object.
        let texture = match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Some(View::Shader(r, _))
                if crate::resource::buffer_bytes(*r as crate::object::This).is_none() =>
            {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            _ => false,
        };
        self.queue_texture(index, texture, seen, crate::frame::current());
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says.
        let placed_view = match view {
            Some(View::Placed(false, resource, desc))
                if resource[0] != 1 && !self.tabled_lately(index, crate::frame::current()) =>
            {
                // (And the level the view starts at: word 4 of a texture
                // view's description, after format, dimension, mapping
                // and a pad.)
                Some((
                    resource,
                    u64::from(desc[10]) | u64::from(desc[11]) << 32,
                    desc[4],
                ))
            }
            _ => None,
        };
        // A streamed texture's handle (`vk_tex::mips`) is no memory: no
        // span to watch, and none to widen `SPANNED` to 2^62.
        #[cfg(feature = "vk")]
        let placed_view =
            placed_view.filter(|&(_, start, _)| !crate::vk_tex::mips::is_handle(start));
        // (A slot's bit changes only here, for that slot: under its slot
        // lock, or `made`'s lock without slot locks.)
        let word = self.spanned.get(index as usize / 64);
        let bit = 1u64 << (index % 64);
        let in_spans = word.is_none_or(|w| w.load(std::sync::atomic::Ordering::Acquire) & bit != 0);
        let stale = if placed_view.is_none() && !in_spans && spans_quick() {
            SPANS_QUICK[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Vec::new()
        } else {
            use std::sync::atomic::Ordering::{AcqRel, Relaxed};
            SPANS_QUICK[1].fetch_add(1, Relaxed);
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            let span = placed_view.and_then(|(resource, start, first)| {
                Some((start, start.saturating_add(placed.bytes(resource)?), first))
            });
            match span {
                Some((start, end, first)) => {
                    SPANNED[0].fetch_min(start, Relaxed);
                    SPANNED[1].fetch_max(end, Relaxed);
                    placed.rule = stale_rule();
                    let stale = placed.note(index, start, end, !seen);
                    placed.shows(index, first);
                    if let Some(w) = word {
                        w.fetch_or(bit, AcqRel);
                    }
                    stale
                }
                None => {
                    placed.forget(index);
                    if let Some(w) = word {
                        w.fetch_and(!bit, AcqRel);
                    }
                    Vec::new()
                }
            }
        };
        if !stale.is_empty() {
            STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for &slot in &stale {
                textures.remove(slot);
            }
        }
        let stride = view.and_then(view_stride);
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            // SAFETY: inside the mapping; shaders read it while we write (a
            // dword, either value is one the slot had).
            unsafe {
                (*data as *mut u32)
                    .add(index as usize)
                    .write_volatile(stride.unwrap_or(0))
            };
            // The view's title address (`SLOT_ADDRESSES_AT`).
            let address = view.and_then(buffer_range).map_or(0, |r| r.0);
            let at = victory_shader::emit::SLOT_STRIDES_COUNT as usize + 2 * index as usize;
            // SAFETY: inside the mapping (3 x SLOT_STRIDES_COUNT dwords). A shader may read
            // the two halves of different views while a slot changes.
            unsafe {
                (*data as *mut u32).add(at).write_volatile(address as u32);
                (*data as *mut u32)
                    .add(at + 1)
                    .write_volatile((address >> 32) as u32);
            }
        }
        let part = index as usize % PARTS;
        let holds = stride.is_some();
        // `VICTORY_BUFFER_BITS`: the bit alone, `buffers` marked as behind.
        let quick = bits::buffer_bits()
            .then(|| bits::put(&self.buffer_bits, index, holds))
            .flatten();
        let was = if let Some(before) = quick {
            if !self.buffers_stale.load(std::sync::atomic::Ordering::SeqCst) {
                self.buffers_stale
                    .store(true, std::sync::atomic::Ordering::SeqCst);
            }
            holds || before
        } else {
            let mut buffers = self.buffers[part].lock().unwrap_or_else(|e| e.into_inner());
            bits::put(&self.buffer_bits, index, holds);
            if holds {
                buffers.insert(index);
                true
            } else {
                buffers.remove(&index)
            }
        };
        if was {
            self.changed[part]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(index);
        }
        stale
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned), if `id` says this heap gave them: a list can outlive the
    /// title heap its slots came from, and a later heap can be made at the
    /// same address before the list is reset; its slots, which other lists
    /// hold, must not be freed (fxceless 52ac4ec0, #1324).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, id: u64, first: u32, n: u32) {
        if id != self.id {
            return;
        }
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let end = (at + n).min(self.dynamic) as usize;
        if let Some(slots) = guard.1.get_mut(at as usize..end) {
            let given = slots.iter().filter(|taken| **taken).count() as u32;
            self.free
                .fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            DYNAMIC_IN_USE[0].fetch_sub(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long
                .store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
            slots.fill(false);
            if given > 0 {
                self.givings
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.given_back.notify_all();
            }
        }
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    pub(crate) fn make_at(&self, index: u32, view: &View) {
        let kept = make(view, self.cpu(index));
        if kept.is_none() {
            null_for(view, self.cpu(index));
        }
        self.keep(index, kept.flatten());
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(self.cpu(index));
        }
        self.keep(index, None);
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        if self.entries.is_some() {
            entries::made_over(self.id, index);
        }
        // Whatever the slot was made as, its rows are 0 until a constant
        // view on 256 bytes below says otherwise (`constant_aligned`, after
        // this): an entry reused kept its last constant's rows (run 680).
        if self.cbv_rows.is_some() {
            self.set_cbv_rows(index, 0);
        }
        #[cfg(feature = "diagnostics")]
        keep_count(index >= self.count, resource.is_some());
        if index >= self.count && keep_by_list::kept(resource.as_ref()) {
            return;
        }
        let old = self
            .kept_in(index, |slot| {
                let new = resource.map_or(std::ptr::null_mut(), windows::core::Interface::into_raw);
                let old = slot.swap(new, std::sync::atomic::Ordering::AcqRel);
                // SAFETY: the slot owned the reference it held.
                (!old.is_null())
                    .then(|| unsafe { <ID3D12Resource as windows::core::Interface>::from_raw(old) })
            })
            .flatten();
        // A running submission may still read the old resource through
        // this slot.
        if let Some(old) = old {
            crate::host::retire(old);
        }
    }

    /// `f` on what slot `index` holds, under its part's lock (`None`: past
    /// the heap).
    fn kept_in<R>(
        &self,
        index: u32,
        f: impl FnOnce(&std::sync::atomic::AtomicPtr<std::ffi::c_void>) -> R,
    ) -> Option<R> {
        let i = index as usize;
        let _part = (!slots::words()).then(|| {
            self.kept_locks[i % KEPT_STRIPES]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        });
        self.kept.get(i).map(f)
    }

    /// The slot keys (`made`), under the heap-wide lock unless
    /// [`slots::words`] (with slot locks: every writer of a key holds the
    /// slot's lock, and a key is written last, after the slot is made).
    pub(super) fn keys(&self) -> Keys<'_> {
        let lock = !(slots::words() && slots::on());
        Keys {
            keys: &self.made,
            _lock: lock.then(|| self.made_lock.lock().unwrap_or_else(|e| e.into_inner())),
        }
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        crate::desc_cache::srv(&host.device, buffer, Some(&desc), self.cpu(index), true);
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.cpu(index));
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            )
        };
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw shader resource view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16), or of
    /// nothing (reads give zeros) without a buffer (`crate::record_windows`).
    pub(crate) fn raw_srv_at(
        &self,
        index: u32,
        buffer: Option<&ID3D12Resource>,
        offset: u64,
        len: u64,
    ) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, 1 << 27) as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range
        // (or none, which a description allows).
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), self.cpu(index))
        };
        self.keep(index, buffer.cloned());
    }

    /// Makes slot `index` (a dynamic one) the host descriptor of `view`
    /// (`crate::record_textures`' entries): whether it could.
    pub(crate) fn view_at(&self, index: u32, view: &View) -> bool {
        match make(view, self.cpu(index)) {
            Some(kept) => {
                self.keep(index, kept);
                true
            }
            None => false,
        }
    }

    /// Makes slot `index` (a dynamic one) a null view of `view`'s kind.
    pub(crate) fn null_view_at(&self, index: u32, view: &View) {
        null_for(view, self.cpu(index));
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a null shader resource view of
    /// D3D12 SRV dimension `dimension` (1 a buffer, 2-10 textures).
    pub(crate) fn null_srv_at(&self, index: u32, dimension: u32) {
        let at = self.cpu(index);
        if dimension == 1 {
            null_buffer_view(at);
        } else {
            let mut words = [0u32; 10];
            words[1] = dimension;
            null_like(&words, at);
        }
        self.keep(index, None);
    }

    /// Writes `words` at byte `at` of this heap's strides buffer (the
    /// shaders' `SLOT_STRIDES`), if it has one.
    pub(crate) fn strides_write(&self, at: u32, words: &[u32]) -> bool {
        let Some((_, _, data)) = &self.strides else {
            return false;
        };
        for (k, &w) in words.iter().enumerate() {
            // SAFETY: inside the mapping (the strides buffer's tables reach
            // past every fixed dword `victory_shader::emit` names).
            unsafe { (*data as *mut u32).add(at as usize / 4 + k).write(w) };
        }
        true
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        self.keep(index, None);
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            )
        };
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        // SAFETY: a live shader-visible heap.
        let start = unsafe { self.heap.GetGPUDescriptorHandleForHeapStart().ptr };
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + u64::from(index) * u64::from(self.step),
        }
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory (the list's own, which it holds).
    pub(crate) fn constant_at(&self, index: u32, gpu: u64, size: u32) {
        self.keep(index, None);
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: constant_view_size(size),
        };
        // SAFETY: a slot of our heap; the memory is the caller's.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), self.cpu(index))
        };
    }

    /// As [`HostHeap::constant_at`], for a view of `buffer` (a host copy
    /// read in place, `crate::cbv_in_place`): the slot keeps the buffer, so
    /// the copy is not let go while a draw may read it through the slot.
    pub(crate) fn constant_in(
        &self,
        index: u32,
        gpu: u64,
        size: u32,
        buffer: Option<ID3D12Resource>,
    ) {
        self.keep(index, buffer);
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: size.next_multiple_of(256).max(256),
        };
        // SAFETY: a slot of our heap; the view lies in the buffer
        // (`cbv_in_place::place`), which the slot keeps.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), self.cpu(index))
        };
    }

    /// Renderer port 5 (`crate::port_cbv`): makes slot `index` (a dynamic
    /// one) a raw view of the constant buffer of `size` bytes at GPU address
    /// `gpu` of `buffer` (on 16 bytes), which translated shaders read as raw
    /// bytes. `kept`: the slot keeps the buffer (a host copy read in place;
    /// a list's own upload memory is held by the list). A null raw view if
    /// the buffer has no bytes there.
    pub(crate) fn constant_raw(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        gpu: u64,
        size: u32,
        kept: bool,
    ) {
        self.keep(index, kept.then(|| buffer.clone()));
        let at = self.cpu(index);
        let Some(host) = host() else { return };
        let Some((offset, room)) = crate::port_cbv::offset_in(buffer, gpu) else {
            return null_buffer_view(at);
        };
        let bytes = crate::port_cbv::view_bytes(size, room);
        if bytes == 0 || !offset.is_multiple_of(16) {
            return null_buffer_view(at);
        }
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: (bytes / 4) as u32,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap; the range lies in the live buffer.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), at)
        };
    }

    /// `VICTORY_PORT_CBV=aligned` (`crate::port_cbv`): makes slot `index` (a
    /// dynamic one) a constant buffer view of the `size` bytes at `gpu` of
    /// `buffer` (a host copy read in place, which the slot keeps) that starts
    /// on 256 bytes below them, padded to take them all, and notes the rows it
    /// starts early by for the shader (`cbv_in_place::place` checked that the
    /// view fits).
    pub(crate) fn constant_aligned(
        &self,
        index: u32,
        gpu: u64,
        size: u32,
        buffer: Option<ID3D12Resource>,
    ) {
        let early = gpu & 255;
        let padded = crate::port_cbv::padded(early, size).unwrap_or(256);
        self.keep(index, buffer);
        self.set_cbv_rows(index, (early / 16) as u32);
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu - early,
            SizeInBytes: padded as u32,
        };
        // SAFETY: a slot of our heap; the view lies in the buffer, which the
        // slot keeps.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), self.cpu(index))
        };
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// For a slot on a page of the title's heap that changed with no call
    /// (`super::sync_heaps`: the title copies records into its heap as
    /// bytes): [`HostHeap::mirror`], if the `bytes` bytes of the record at
    /// `handle` are not the ones this last saw there. True if it did.
    ///
    /// The page says only that something on it was written, and `mirror`
    /// by itself would take every buffer or placed-texture record on it for
    /// newly written each time (it leaves such a slot unmade until a draw
    /// or a pass uses it): the texture queue's entry for the slot would
    /// start again, and the buffer pass would look at 2,048 slots for one
    /// that changed.
    /// `record`: the record's bytes as the caller read them (through the
    /// kernel, which fails on a page the title unmapped meanwhile where a
    /// read in place would fault: the title unmaps heap pages too).
    pub(crate) fn mirror_copied(&self, index: u32, handle: u64, record: &[u8]) -> bool {
        if index >= self.slots {
            return false;
        }
        // A slot draws read through a table lately is left to its draws,
        // as the passes over slots picked by index leave it
        // (`texture_slots_remapped`, `slots_written_under`): the title
        // writes its per-draw tables into the same heap every frame, and
        // each draw makes what its table shows in a slot of its own. Those
        // were most of the 26,000 to 43,000 records a frame this pass
        // mirrored in run 200 and in the play session after it, each then
        // made and brought up to date once more by the pass over buffer
        // views (some 50 ms a frame). `VICTORY_HEAP_SYNC_TABLES=1`: they
        // are mirrored too, as in run 200.
        // `VICTORY_RECORD_VIEWS` or `VICTORY_D1_LITE`: every record is made
        // by the sync (draws make none).
        let all = record_views::sync_makes();
        if !sync_tables() && !all && self.tabled_lately_title(index, crate::frame::current()) {
            COPIED_TABLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        if !all && self.buffer_left_to_draws(index, record, crate::frame::current()) {
            return false;
        }
        let n = record.len();
        // Never 0, which is "never looked at". (A multiply-and-fold over
        // the record's words: BLAKE3 here was most of the 35 to 42 ms a
        // frame this pass took over some 250,000 to 300,000 records, run
        // 200.)
        let print = record_print(record) | 1;
        {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            if copied.is_empty() {
                copied.resize(self.slots as usize, 0);
            }
            let Some(last) = copied.get_mut(index as usize) else {
                return false;
            };
            // A slot never looked at that holds nothing: as it was.
            if *last == print || (*last == 0 && record[..n].iter().all(|&b| b == 0)) {
                return false;
            }
            *last = print;
        }
        self.mirror_title(index, handle, false);
        true
    }

    /// [`HostHeap::mirror_copied`] for every record of one changed page of
    /// the title's heap (`super::sync_heaps`): title slots `slots`, the
    /// record of slot `i` at title address `start + i * step`, and `page`
    /// the bytes read from title address `from` on. Returns the records
    /// looked at and those mirrored.
    ///
    /// The same records are mirrored as one by one. What differs is the
    /// work for the others, which are nearly all of them (some 330,000
    /// looked at a frame for 14,000 mirrored, 16 ms, run 225): the lock of
    /// the fingerprints is taken once for the page and not once for each
    /// record, and a record whose fingerprint is the one last seen is done
    /// with before the question whether its slot was a table's lately. So
    /// the count of slots "left to the draws" is now of records that
    /// changed, not of every record on the page. The slots to mirror are
    /// made after the page's walk, in slot order as before.
    pub(crate) fn mirror_copied_page(
        &self,
        slots: std::ops::Range<u64>,
        (start, step): (u64, u64),
        from: usize,
        page: &[u8],
    ) -> (u64, u64) {
        let all = record_views::sync_makes();
        let (frame, tables) = (crate::frame::current(), sync_tables() || all);
        // The card reads the records in place (RECORD_INDEX or
        // RECORD_VIEWS): changed ones go up with the next push.
        let records = entries::records_on() || record_views::on()
            // `VICTORY_RECORD_TEXTURES`: the draw log's pass reads the heap
            // image too (run 842: never marked, all zeros on the card).
            || crate::record_textures::cards()
            // Stage 2a: the card reads records through the image's windows.
            || victory_shader::emit::record_buffers_on();
        let mut looked = 0u64;
        let mut due: Vec<(u32, u64)> = Vec::new();
        {
            budget!(SyncCompare);
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            if copied.is_empty() {
                copied.resize(self.slots as usize, 0);
            }
            for index in slots {
                let handle = start + index * step;
                // A record that straddles the range's ends is left to the
                // range that holds its first byte.
                let Some(at) = (handle as usize).checked_sub(from) else {
                    continue;
                };
                let Some(record) = page.get(at..at + step as usize) else {
                    continue;
                };
                looked += 1;
                // None past the host heap's slots, as `mirror_copied`.
                let Some(last) = copied.get_mut(index as usize) else {
                    continue;
                };
                // Never 0, which is "never looked at".
                let print = record_print(record) | 1;
                // The record last seen, or a slot never looked at that
                // holds nothing: as it was.
                if *last == print || (*last == 0 && record.iter().all(|&b| b == 0)) {
                    continue;
                }
                // `VICTORY_RECORD_INDEX=1`: the card reads the record where
                // it is; its page goes up with the next push, whatever this
                // pass does with it (`crate::c4push`).
                if records {
                    crate::c4push::mark(handle, step);
                }
                // A table's slot lately: left to its draws, and looked at
                // again next time.
                if !tables && self.tabled_lately_title(index as u32, frame) {
                    COPIED_TABLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    continue;
                }
                if !all && self.buffer_left_to_draws(index as u32, record, frame) {
                    continue;
                }
                *last = print;
                due.push((index as u32, handle));
            }
        }
        {
            budget!(SyncMirror);
            #[cfg(feature = "diagnostics")]
            IN_SYNC.set(true);
            #[cfg(feature = "diagnostics")]
            let metered = mirror_meter::on();
            for &(index, handle) in &due {
                #[cfg(feature = "diagnostics")]
                if metered {
                    let (kind, began) = (mirror_meter::kind(handle), std::time::Instant::now());
                    self.mirror_title(index, handle, false);
                    mirror_meter::add(
                        index,
                        kind,
                        began.elapsed().as_nanos() as u64,
                        kind.1 != 0 && self.made_key(index) == kind.1,
                    );
                    continue;
                }
                self.mirror_title(index, handle, false);
            }
            #[cfg(feature = "diagnostics")]
            IN_SYNC.set(false);
        }
        (looked, due.len() as u64)
    }

    /// Makes host slot `index` from the record at `handle` if it is still
    /// the one with `key`, whose texture's upload is in the queue now
    /// (`crate::heap_worker`). The slot's place in the queue of textures
    /// picked by index was settled when that upload was recorded, and stays
    /// as it is. False if the title wrote the slot again.
    pub(crate) fn publish(&self, index: u32, handle: u64, key: u64) -> bool {
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        if tag != VIEW_TAG || u64::from(generation) << 32 | u64::from(i) != key {
            return false;
        }
        PUBLISHING.set(true);
        let shown = self.mirror(index, handle, true).is_some();
        PUBLISHING.set(false);
        shown
    }

    /// The byte offset a table made in dynamic slots from `first` is given
    /// as its shaders' user data: of the slot itself, or with entries of
    /// the table's region naming the dynamic slots.
    pub(crate) fn table_offset(&self, first: u32) -> u32 {
        // `VICTORY_RECORD_VIEWS`: the shader takes a slot past the base as
        // the host slot it is.
        if self.entries.is_some() && record_views::on() {
            (victory_shader::emit::RECORD_DYNAMIC_BASE + first) * 32
        } else if self.entries.is_some() {
            (self.ident + first.saturating_sub(self.count)) * 32
        } else {
            first * 32
        }
    }

    /// The first slot shaders are given for a table made in dynamic slots
    /// ([`HostHeap::table_offset`] of the first dynamic slot, by 32): every
    /// table at or past it is no title table (`VICTORY_RECORD_BUFFERS`).
    pub(crate) fn dynamic_from(&self) -> u32 {
        self.table_offset(self.count) / 32
    }

    /// [`HostHeap::mirror`] for title slot `index`: with entries
    /// ([`entries`]), its entry found or made and the host's table told.
    pub(crate) fn mirror_title(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        // P3, vk-lead 12-02: under vk the title's records go to victory-vk's
        // heap (`vkdesc::mirror`, found by handle); this host heap makes
        // nothing.
        #[cfg(feature = "vk")]
        if crate::vkdesc::selected() {
            crate::vkdesc::mirror_handle(handle);
            return None;
        }
        if self.entries.is_some() {
            return self.entry_write(index, handle, for_draw);
        }
        self.mirror(index, handle, for_draw)
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        if slots::on() {
            return self.mirror_locked(index, handle, for_draw);
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        let made = self.keys();
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read; a null of the kind the
            // slot held (`null_kind`).
            if made.at(index as usize) != 0 {
                made.set(index as usize, 0);
                self.null_gone(index, null_kind::Path::Mirror);
                let _ = self.note_buffer(index, None, false);
            } else {
                self.null_left(index);
                if for_draw {
                    // Left for later and stale since: out of the sets and the stride table.
                    let _ = self.note_buffer(index, None, false);
                }
            }
            return None;
        };
        if made.at(index as usize) != key {
            // Views of other textures in the memory this one describes
            // are stale: their host slots read nothing from here on, and
            // let go of the host copies they held.
            for stale in self.note_buffer(index, Some(&view), for_draw) {
                if stale != index {
                    self.unmake(&made, stale);
                }
            }
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture is first used (`super::make_waiting`), or
            // here when a draw reads the slot through a table.
            let waiting = if for_draw {
                None
            } else {
                crate::descriptor::waiting_texture(&view)
            };
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
            }
            let later = !for_draw && (crate::descriptor::is_buffer(&view) || waiting.is_some());
            // Another view of the placed texture the slot shows already (a
            // title that streams a texture in writes its view again with
            // more mips each time some arrive): the slot goes on showing
            // the old view until a draw or the texture pass makes the new
            // one and uploads what it shows. Made null here, the texture
            // read as nothing for as long as it waited in the queue, every
            // time it got sharper.
            if later
                && keep_views()
                && view_at(
                    made.at(index as usize) as u32,
                    (made.at(index as usize) >> 32) as u32,
                )
                .is_some_and(|old| same_placed_texture(&old, &view))
            {
                KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Some(view);
            }
            made.set(index as usize, if later { 0 } else { key });
            let kept = if later {
                None
            } else {
                make(&view, self.cpu(index))
            };
            if kept.is_none() && !self.sampler {
                null_for(&view, self.cpu(index));
            }
            self.note_kind(index, &view);
            self.keep(index, kept.flatten());
        }
        Some(view)
    }

    /// Per slot, whether its host slot is made as `mirror` leaves it for a
    /// draw from the record given: a view's from its record (and the view's
    /// resource still alive, else `mirror` would make the slot null), any
    /// other not at all (`false` without a record, or past the host heap).
    /// The pass over buffer views passes over such slots when their record
    /// is the one it saw at their last look (`VICTORY_HEAP_SAME`).
    pub(crate) fn made_as(&self, slots: &[u32], records: &[Option<[u32; 3]>]) -> Vec<bool> {
        // `VICTORY_RECORD_LOCKS`: only the keys read under the lock, the
        // views looked up after it (no slot is made from what this says).
        if crate::record_locks::on() {
            let keys: Vec<Option<u64>> = {
                let made = self.keys();
                slots
                    .iter()
                    .map(|&index| made.get(index as usize))
                    .collect()
            };
            return keys
                .into_iter()
                .zip(records)
                .map(|(m, record)| {
                    let (Some([tag, i, generation]), Some(m)) = (*record, m) else {
                        return false;
                    };
                    if tag == VIEW_TAG {
                        m == u64::from(generation) << 32 | u64::from(i) && view_alive(i, generation)
                    } else {
                        m == 0
                    }
                })
                .collect();
        }
        let made = self.keys();
        slots
            .iter()
            .zip(records)
            .map(|(&index, record)| {
                let (Some([tag, i, generation]), Some(m)) = (*record, made.get(index as usize))
                else {
                    return false;
                };
                if tag == VIEW_TAG {
                    m == u64::from(generation) << 32 | u64::from(i) && view_alive(i, generation)
                } else {
                    m == 0
                }
            })
            .collect()
    }

    /// The record host slot `index` was last made from (0: none;
    /// diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn made_key(&self, index: u32) -> u64 {
        self.keys().get(index as usize).unwrap_or(0)
    }

    /// Whether slot `index` is backed by a made host descriptor (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.keys().get(index as usize).is_some_and(|key| key != 0)
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let shown = self.kept_in(index, |k| k.load(std::sync::atomic::Ordering::Acquire))?;
        (!shown.is_null()).then(|| shown == windows::core::Interface::as_raw(buffer))
    }

    /// What the queue of textures picked by index knows of title slot
    /// `index` at `frame`, in a few words (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slot_state(&self, index: u32, frame: u64) -> String {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match textures.slots.get(&index) {
            None => "not queued".into(),
            Some(w) => format!(
                "queued due={} written@{} looks={} part_mapped={} recheck={}",
                if w.due <= frame {
                    "now".to_string()
                } else {
                    format!("@{}", w.due)
                },
                w.written,
                w.looks,
                w.mapped,
                w.checked.2 != 0
            ),
        }
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.keys().get(index as usize)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let copy = crate::shadow::find(address, len.max(1));
            let host = copy.as_ref().map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
            #[cfg(feature = "diagnostics")]
            if let Some(copy) = copy {
                text.push_str(&format!(" ({})", copy.placement()));
            }
        }
        Some(text)
    }
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let words = victory_decode::view::srv_words(words);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let words = victory_decode::view::uav_words(words);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    // `element_size` of a format with none is 0 here: an empty range.
    let view = victory_decode::view::srv_buffer(words);
    let element = view.element_size().unwrap_or(0);
    Some((
        base + view.first_element * element,
        u64::from(view.num_elements) * element,
    ))
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => Some((
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
        )),
        _ => None,
    }
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
fn view_extent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(
    view: &View,
) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    // A view off its buffer's elements is made on a copy of its own bytes
    // (`own_bytes`): the same question `buffer_srv` and `buffer_uav` ask,
    // of the copy they find, so that the copy brought up to date is the
    // one the slot shows.
    if let Some((base, width)) = buffer_extent(view)
        && let Some((first, count, element, stride, unknown)) = buffer_fields(view)
        && let Some(whole) = crate::shadow::find(base, width)
        && let Some((start, bytes)) = own_bytes(
            whole.offset(base),
            base,
            first,
            count,
            element,
            stride,
            unknown,
        )
        && let Some(own) = crate::shadow::exact(start, bytes)
    {
        return Some((own, start, bytes));
    }
    if view_extent()
        && let Some((base, width)) = buffer_extent(view)
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::find(base, width)
    {
        return Some((shadow, address, len));
    }
    crate::shadow::find(address, len).map(|shadow| (shadow, address, len))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    victory_decode::view::uav_buffer(words).range(base)
}

/// The host resource a slot made by [`make`] views, if any.
type Kept = Option<ID3D12Resource>;

/// Whether the pass over records copied in as bytes leaves buffer and
/// constant views to the draws that read them through tables lately
/// (`VICTORY_TABLE_BUFFERS=1`; off by default: [`HostHeap::buffer_slot_tabled`]).
pub(crate) fn table_buffers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TABLE_BUFFERS").is_some_and(|v| v == "1");
        tracing::info!("VICTORY_TABLE_BUFFERS: {}", if on { "on" } else { "off" });
        on
    })
}

/// Whether the pass over records copied in as bytes also mirrors slots
/// that draws read through tables lately (`VICTORY_HEAP_SYNC_TABLES=1`;
/// off by default: [`HostHeap::mirror_copied`]).
fn sync_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC_TABLES").is_some_and(|v| v == "1"))
}

/// Since the last frame line: slots on changed heap pages that
/// [`HostHeap::mirror_copied`] left to their draws (tables' slots).
pub(crate) static COPIED_TABLED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// A 64-bit fingerprint of a descriptor record's bytes (16 or 32 of them):
/// equal records give equal prints, and two different records the same
/// print about once in 2^64. Not a hash anyone can attack: the records
/// are our own.
fn record_print(record: &[u8]) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut h = K ^ record.len() as u64;
    let mut words = record.chunks_exact(8);
    for word in &mut words {
        let w = u64::from_le_bytes(word.try_into().unwrap_or([0; 8]));
        h = (h ^ w).wrapping_mul(K);
        h ^= h >> 29;
    }
    for &b in words.remainder() {
        h = (h ^ u64::from(b)).wrapping_mul(K);
    }
    h ^ (h >> 32)
}

/// Whether a buffer view off its buffer's elements gets a copy of its own
/// bytes (`VICTORY_VIEW_OWN_COPY=0`: it is refused and reads zeros, as
/// before).
fn own_copy_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_OWN_COPY").is_none_or(|v| v != "0"))
}

/// The title memory (start, bytes) of a buffer view that cannot be made on
/// the host copy of its buffer: `count` elements of `element` bytes from
/// element `first` of the buffer at `base`, which lies `offset` bytes into
/// that copy, where `offset` is not a whole number of elements and the view
/// cannot be a raw view of the same bytes either ([`raw_window`]:
/// `unknown`, the view has no format, and `stride` is its structure's).
/// The host counts a view's first element from its buffer's start, so such
/// a view has no host view there; it is made on a copy of its own bytes
/// (`crate::shadow::exact`), where it starts at element 0. `None`: the
/// view is made on its buffer's copy, as every other.
fn own_bytes(
    offset: u64,
    base: u64,
    first: u64,
    count: u32,
    element: u64,
    stride: u32,
    unknown: bool,
) -> Option<(u64, u64)> {
    own_bytes_if(
        own_copy_on(),
        offset,
        base,
        first,
        count,
        element,
        stride,
        unknown,
    )
}

#[allow(clippy::too_many_arguments)]
fn own_bytes_if(
    on: bool,
    offset: u64,
    base: u64,
    first: u64,
    count: u32,
    element: u64,
    stride: u32,
    unknown: bool,
) -> Option<(u64, u64)> {
    if !on || element == 0 || count == 0 || offset.is_multiple_of(element) {
        return None;
    }
    if unknown && raw_window(offset, first, count, stride).is_some() {
        return None;
    }
    let start = base.checked_add(first.checked_mul(element)?)?;
    Some((start, u64::from(count) * element))
}

/// Of a buffer view: its first element, its elements, the bytes of one (a
/// raw view's: 4), its structure's stride, and whether it has no format.
/// As [`buffer_srv`] and [`buffer_uav`] read them from the same words.
/// A buffer view's structure stride (0 for none), or `None` for a view of
/// no buffer (`VICTORY_RECORD_BUFFERS`' inline records).
pub(crate) fn buffer_stride(view: &View) -> Option<u32> {
    buffer_fields(view).map(|f| f.3)
}

fn buffer_fields(view: &View) -> Option<(u64, u32, u64, u32, bool)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    if unordered {
        let d = uav_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { d.Anonymous.Buffer };
        let element = if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(d.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        };
        Some((
            b.FirstElement,
            b.NumElements,
            element,
            b.StructureByteStride,
            d.Format == DXGI_FORMAT_UNKNOWN,
        ))
    } else {
        let d = srv_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { d.Anonymous.Buffer };
        Some((
            b.FirstElement,
            b.NumElements,
            element_size(&d),
            b.StructureByteStride,
            d.Format == DXGI_FORMAT_UNKNOWN,
        ))
    }
}

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (reported upstream with PR #193; structured reads through raw
/// views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| {
            u32::try_from(bytes / 4)
                .ok()
                .map(|dwords| (start / 4, dwords))
        })
        .flatten()
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
fn buffer_view_ok(
    format: DXGI_FORMAT,
    first: u64,
    count: u32,
    stride: u32,
    raw: bool,
    width: u64,
) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

/// The host copy a buffer shader view of `len` bytes at `address` is made
/// on, as [`buffer_srv`] chooses it, and the view's offset in it: the copy
/// the memory's look-up finds, or off the elements of that copy, a copy of
/// its own bytes from its element 0 (`own_bytes`; the third: the latter).
fn buffer_home(
    address: u64,
    len: u64,
    desc: &D3D12_SHADER_RESOURCE_VIEW_DESC,
) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, bool)> {
    let shadow = crate::shadow::find(address, len)?;
    let offset = shadow.offset(address);
    // SAFETY: a buffer view's union member.
    let b = unsafe { desc.Anonymous.Buffer };
    let unknown = desc.Format == DXGI_FORMAT_UNKNOWN;
    match own_bytes(
        offset,
        address,
        b.FirstElement,
        b.NumElements,
        element_size(desc),
        b.StructureByteStride,
        unknown,
    )
    .and_then(|(start, bytes)| crate::shadow::exact(start, bytes))
    {
        Some(own) => Some((own, 0, true)),
        None => Some((shadow, offset, false)),
    }
}

/// The host buffer a shader view of a buffer (not unordered) is made on
/// now, as [`make`] would make it (`fill_index`'s check of a buffer entry
/// after the copies' tables changed).
pub(crate) fn srv_buffer_home(view: &View) -> Option<ID3D12Resource> {
    const BUFFER: u32 = 1;
    let (address, len, desc) = match view {
        View::Shader(r, Some(d)) => {
            if crate::resource::host_described(*r as crate::object::This).is_some() {
                return None;
            }
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            (data as u64, len, srv_desc(d))
        }
        View::Placed(false, resource, d) if resource[0] == BUFFER => {
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            if len == 0 {
                return None;
            }
            let words: &[u32; 10] = d[..10].try_into().ok()?;
            (
                u64::from(d[10]) | u64::from(d[11]) << 32,
                len,
                srv_desc(words),
            )
        }
        _ => return None,
    };
    buffer_home(address, len, &desc).map(|(s, ..)| s.buffer.clone())
}

/// The title memory a buffer view's host copy is found for, `[start, end)`,
/// as [`make`] asks for it (`table_views`' kept views with
/// `VICTORY_REPLAY_CACHE`): a view of a title buffer, or of placed buffer
/// memory. `None` for any other view.
pub(crate) fn buffer_view_span(view: &View) -> Option<(u64, u64)> {
    const BUFFER: u32 = 1;
    let (address, len) = match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let r = *r as crate::object::This;
            if crate::resource::host_described(r).is_some() {
                return None;
            }
            let (data, len) = crate::resource::buffer_bytes(r)?;
            (data as u64, len)
        }
        View::Placed(_, resource, d) if resource[0] == BUFFER => (
            u64::from(d[10]) | u64::from(d[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
        ),
        _ => return None,
    };
    (len > 0).then(|| (address, address.saturating_add(len)))
}

fn buffer_srv(
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    let _timed = crate::reuse_count::on().then(|| {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        note_buffer_view(
            address,
            len,
            desc.Format.0,
            [
                b.FirstElement,
                u64::from(b.NumElements) | u64::from(b.StructureByteStride) << 32,
                u64::from(b.Flags.0 as u32),
            ],
            0,
        )
    });
    let (shadow, offset, own) = buffer_home(address, len, &desc)?;
    if own {
        desc.Anonymous.Buffer.FirstElement = 0;
    }
    // A structured view as a raw view of the same bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| {
            raw_window(
                offset,
                structured.FirstElement,
                structured.NumElements,
                structured.StructureByteStride,
            )
        })
        .flatten();
    if let Some((first, count)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if window.is_none() {
        if element == 0 || offset % element != 0 {
            once!(
                offset,
                element,
                "buffer view not on an element of its host copy"
            );
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    let (first, count, stride) = (
        buffer.FirstElement,
        buffer.NumElements,
        buffer.StructureByteStride,
    );
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let width = crate::desc_cache::resource_desc!(&shadow.buffer, Some(&shadow.desc)).Width;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view the host would refuse left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    crate::desc_cache::srv(&host.device, &shadow.buffer, Some(&desc), at, true);
    Some(Some(shadow.buffer.clone()))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
/// Notes a host buffer view about to be made (`crate::reuse_count`): by
/// title address, bytes, format and elements (`kind`: 0 shader resource,
/// 1 unordered access).
fn note_buffer_view(
    address: u64,
    len: u64,
    format: i32,
    elements: [u64; 3],
    kind: u64,
) -> crate::reuse_count::Timed {
    let seen = crate::reuse_count::note(
        crate::reuse_count::Kind::BufferView,
        crate::reuse_count::key(&[
            address,
            len,
            format as u64,
            elements[0],
            elements[1],
            elements[2],
            kind,
        ]),
    );
    crate::reuse_count::Timed::new(crate::reuse_count::Class::BufferView, seen)
}

fn buffer_uav(
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    let _timed = crate::reuse_count::on().then(|| {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        note_buffer_view(
            address,
            len,
            desc.Format.0,
            [
                b.FirstElement,
                u64::from(b.NumElements) | u64::from(b.StructureByteStride) << 32,
                b.CounterOffsetInBytes ^ u64::from(b.Flags.0 as u32) << 48,
            ],
            1,
        )
    });
    let shadow = crate::shadow::find(address, len)?;
    // Off the elements of that copy: on a copy of its own bytes, from its
    // element 0 (`own_bytes`).
    let (shadow, own) = {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        let element = if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        };
        let unknown = desc.Format == DXGI_FORMAT_UNKNOWN;
        match own_bytes(
            shadow.offset(address),
            address,
            b.FirstElement,
            b.NumElements,
            element,
            b.StructureByteStride,
            unknown,
        )
        .and_then(|(start, bytes)| crate::shadow::exact(start, bytes))
        {
            Some(own) => {
                desc.Anonymous.Buffer.FirstElement = 0;
                (own, true)
            }
            None => (shadow, false),
        }
    };
    let flags = crate::desc_cache::resource_desc!(&shadow.buffer, Some(&shadow.desc)).Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = if own { 0 } else { shadow.offset(address) };
    // A structured view as a raw view of the same bytes (see `raw_window`).
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| {
            raw_window(
                offset,
                buffer.FirstElement,
                buffer.NumElements,
                buffer.StructureByteStride,
            )
        })
        .flatten();
    if let Some((first, count)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(
                offset,
                element,
                "unordered buffer view not on an element of its host copy"
            );
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let (first, count, stride) = (
        buffer.FirstElement,
        buffer.NumElements,
        buffer.StructureByteStride,
    );
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null, runs 15 and 16.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    let width = crate::desc_cache::resource_desc!(&shadow.buffer, Some(&shadow.desc)).Width;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view the host would refuse left null"
        );
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device.CreateUnorderedAccessView(
            &shadow.buffer,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
    Some(Some(shadow.buffer.clone()))
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view of a typed texture in another format of its
/// family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
fn fits(
    texture: &ID3D12Resource,
    stored: Option<&D3D12_RESOURCE_DESC>,
    mut format: Option<&mut DXGI_FORMAT>,
    unordered: bool,
) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    let d = crate::desc_cache::resource_desc!(&texture, stored);
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if family(view) != family(own) {
        once!(view, own, "view format of another family");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        *format = d.Format;
    }
    true
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    let d = crate::desc_cache::resource_desc!(&twin);
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The size of a constant buffer view the host takes: 256-byte steps, and
/// at most 4,096 vectors (65,536 bytes, `D3D12_REQ_CONSTANT_BUFFER_ELEMENT_COUNT`).
/// The title names constant views of more (one of 1,306,368 bytes, in the
/// world); `CreateConstantBufferView` with such a size is an invalid call,
/// and NVIDIA removes the device for it (`DXGI_ERROR_INVALID_CALL`), in
/// the frame the view is made. A shader reads at most 4,096 vectors through
/// a constant view, so nothing it can read is lost.
fn constant_view_size(size: u32) -> u32 {
    const MOST: u32 = 4096 * 16;
    // The cap before the rounding (fork pull request #1206): a size within
    // 255 of the largest number would round past it, to 0 in a release
    // build, and a view of no bytes be made with no line said.
    if size > MOST {
        once!(
            size,
            "a constant buffer view over 64 KiB, made 64 KiB (the host takes no more)"
        );
        return MOST;
    }
    // A view of no bytes stays one: a shader reads zeros through it, as on the
    // console. Rounded up from 1 it became 256 bytes of whatever lies at its
    // address in the host copy (the ring of per-draw constants among it), other
    // bytes every frame: a floor in the first rooms flickered (fork 619b2dc5).
    size.next_multiple_of(256)
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let gpu = shadow.gpu(address);
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_view_size(size),
            };
            // SAFETY: a slot of our heap; the range lies in the host copy.
            unsafe { device.CreateConstantBufferView(Some(&desc), at) };
            Some(Some(shadow.buffer.clone()))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            // `VICTORY_ALIAS_CAST`: a view placed as R9G9B9E5 over a texture
            // the host writes reads that texture's host copy, cast (no copy
            // of its own; `draw` moves the source's state).
            if let Some(words) = desc
                && let Some((_held, source)) = crate::resource::cast_source(resource)
            {
                let mut d = srv_desc(words);
                d.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
                crate::desc_cache::srv(device, &source, Some(&d), at, false);
                crate::resource::CASTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Some(Some(source));
            }
            if let Some((texture, stored)) = crate::resource::host_described(resource) {
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    let own = crate::desc_cache::resource_desc!(&texture, Some(stored))
                        .Format
                        .0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::info!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                if !fits(
                    texture,
                    Some(stored),
                    desc.as_mut().map(|d| &mut d.Format),
                    false,
                ) {
                    return None;
                }
                // Levels on demand (`crate::tiles`): a texture made level by
                // level is shown from the first level that is the title's
                // and has memory, if the title's view starts before it (a
                // level without memory reads zeros: a black texture). The
                // title's own view mostly starts there already.
                if let Some(first) = crate::resource::first_shown(resource)
                    && first > 0
                {
                    let own = crate::desc_cache::resource_desc!(&texture, Some(stored));
                    // The texture's own view (the title gave none): all of it.
                    let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: own.Format,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: 5768,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: u32::MAX,
                                PlaneSlice: 0,
                                ResourceMinLODClamp: 0.0,
                            },
                        },
                    };
                    crate::tiles::show_from(
                        desc.get_or_insert(whole),
                        first,
                        u32::from(own.MipLevels),
                    );
                }
                crate::desc_cache::srv(device, texture, desc.as_ref(), at, false);
                Some(Some(texture.clone()))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some((texture, stored)) = crate::resource::host_described(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at)
                    }
                    _ => None,
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::info!(
                        ?resource,
                        view = ?desc,
                        "unordered access view of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let (texture, stored) = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    (twin, None)
                }
                None => (texture, Some(stored)),
            };
            if !fits(texture, stored, desc.as_mut().map(|d| &mut d.Format), true) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some(Some(texture.clone()))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make(&view, at);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                // shortcut: unordered access to a texture the title placed
                // itself is not mirrored; give it a resource as shader
                // views of such textures get when a dispatch writes one.
                once!(
                    dimension = resource[0],
                    "placed unordered texture view not mirrored"
                );
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            // An empty title buffer: nothing to view, and no host copy to
            // look for (#70: such views were in flight at device removals).
            if len == 0 {
                return None;
            }
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at)
            } else {
                buffer_srv(address, len, srv_desc(words), at)
            }
        }
    }
}

/// Writes of a slot with another view of the placed texture it showed,
/// since the start: the slot kept showing the old view.
pub(crate) static KEPT_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// Diagnostics: whether this thread mirrors the heap sync's records now
// (`mirror_copied_page`), for the "sync mirror:" spans and [`MIRROR_PATHS`].
#[cfg(feature = "diagnostics")]
thread_local! {
    pub(super) static IN_SYNC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Diagnostics, since the last sync line: of the heap sync's records
/// mirrored, by the way `mirror_locked` went: not a view (null), the key
/// made already, a texture waiting (wait_for), left to draws (later, not
/// made), an older view of the same placed texture kept, made, made and
/// failed (null for it), held to show later; and the stale slots unmade;
/// and of those left to draws, the null of their kind there already
/// (`VICTORY_NULL_SAME` skips them; counted with it off too).
#[cfg(feature = "diagnostics")]
pub(crate) static MIRROR_PATHS: [std::sync::atomic::AtomicU64; 10] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// [`MIRROR_PATHS`]: counts path `i` if this thread mirrors for the sync.
#[cfg(feature = "diagnostics")]
pub(super) fn sync_path(i: usize) {
    if IN_SYNC.get() {
        MIRROR_PATHS[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// `VICTORY_KEEP_QUIET` (on by default, `=0` off; flips in a run; run 713:
/// wait for recordings −4.9 ±2.9, run in −17 ±12 summed; re-audit 11-29,
/// `fill_bench`): a slot write ([`HostHeap::keep`]) takes no shared lock
/// when R2.4 made no constant in its heap (`entries::made_over`), and
/// writes the PORT_CBV=aligned rows dword to the upload mapping only when
/// it changes. Run 710 against 692: +3.5 us a table fill from these two.
pub(crate) fn keep_quiet() -> bool {
    crate::toggled!("VICTORY_KEEP_QUIET", on)
}

/// Whether a slot written with another view of the placed texture it
/// shows keeps showing the old one until the new is made;
/// `VICTORY_KEEP_VIEWS=0` makes it null at once, as before.
fn keep_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_VIEWS").is_none_or(|v| v != "0"))
}

/// Whether both are shader views of one texture the title placed in
/// memory: the same address and the same resource description, whatever
/// part of it each shows.
fn same_placed_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Placed(false, resource, desc), View::Placed(false, other, other_desc)) => {
            resource[0] != 1 && resource == other && desc[10..12] == other_desc[10..12]
        }
        _ => false,
    }
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    if resource[0] == BUFFER {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource)?;
    Some(View::Shader(texture as usize, desc[..10].try_into().ok()))
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => return null_view(at),
    };
    // Raw unless the host view would be typed (`null_kind`).
    if buffer {
        return null_kind::null_buffer_uav(null_kind::typed_uav(view), at);
    }
    let desc = null_uav_desc(dimension);
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "vk")]
    #[test]
    fn vk_cpu_vk_shaders_clamp_view_indices_to_the_null_slot_past_the_titles() {
        // r1u (static pass 12-03): the view limit came only from probing the D3D12
        // host, which a vk run has none of, so vk shaders were translated with no
        // view clamp; d126/fcee6129/89d08e5/17af read view indices from data.
        use crate::backend::Backend;
        use victory_vk::desc::{HOST_VIEW_SLOTS, NULL_VIEW_SLOT, TITLE_SLOTS};
        assert_eq!(vk_view_limit(Backend::Vk), Some(NULL_VIEW_SLOT));
        assert_eq!(vk_view_limit(Backend::D3d12), None, "D3D12 probes its host");
        // The null slot is past every title slot and inside the host heap.
        assert_eq!(NULL_VIEW_SLOT, TITLE_SLOTS);
        // vk-lead 12-03: the memory path's run of copy views follows it.
        assert_eq!(HOST_VIEW_SLOTS, NULL_VIEW_SLOT + victory_vk::mempath::RUN);
        // The mirror's table covers the title's slots only: it never writes the null.
        assert_eq!(crate::vkdesc::kind_at(NULL_VIEW_SLOT), None);
    }

    /// Lock audit (lock-audit-2026-11-28): the recorders' per-record steps
    /// on shared heap and texture state, ns per op, on 1, 4 and 6 threads at
    /// once (4: the working defer pool). Ignored: run by hand, once as is
    /// (the switches on, their default) and once with `VICTORY_SLOT_WORDS=0
    /// VICTORY_HOSTED_BORROW=0 VICTORY_HOT_COUNTS=0` (read once per process
    /// outside diagnostics): `lock_bench --ignored --nocapture --test-threads=1`.
    #[test]
    #[ignore]
    fn gpu_lock_bench() {
        const TABLES: usize = 4096;
        const N: usize = 8;
        const SLOTS: usize = TABLES * N;
        const OPS: usize = 200_000;
        let Some(heap) = HostHeap::new(false, SLOTS as u32 + 64) else {
            return; // no host GPU
        };
        let Some((upload, _)) = host().and_then(|h| h.upload_buffer(1 << 16)) else {
            return;
        };
        let memory: Vec<[u64; 4]> = vec![[0; 4]; SLOTS];
        let at = |s: usize| memory.as_ptr() as u64 + s as u64 * 32;
        let textures: Vec<usize> = (0..256)
            .map(|i| crate::resource::test_texture(4 + (i % 4) as u64, 4) as usize)
            .collect();
        let null = std::ptr::null();
        for s in 0..SLOTS {
            crate::descriptor::create_srv(null, textures[s % 256] as _, std::ptr::null(), at(s));
        }
        // Every slot made once, as the first draws would.
        for s in 0..SLOTS {
            heap.mirror(s as u32, at(s), true);
        }
        type Step<'a> = (&'a str, Box<dyn Fn(usize, usize) -> u64 + Sync + 'a>);
        // The slot of op `k` on thread `t`: tables of 8, picked at random;
        // `t` is unused (all threads read the same tables, as lists that
        // draw the same things do).
        let slot = |k: usize, t: usize| {
            let table = (k / N).wrapping_mul(0x9e37_79b9).wrapping_add(t * 7919) % TABLES;
            table * N + k % N
        };
        let steps: Vec<Step> = vec![
            (
                "a slot's key (key_of)",
                Box::new(|k, t| heap.keys().get(slot(k, t)).unwrap_or(0)),
            ),
            (
                "mirror for a draw, slot made already (the hit path)",
                Box::new(|k, t| {
                    let s = slot(k, t);
                    u64::from(heap.mirror(s as u32, at(s), true).is_some())
                }),
            ),
            (
                "keep nothing (a slot made null)",
                Box::new(|k, t| {
                    heap.keep(slot(k, t) as u32, None);
                    0
                }),
            ),
            (
                "keep a clone of one shared buffer (dynamic slots: raw_at, buffer views)",
                Box::new(|k, t| {
                    heap.keep(slot(k, t) as u32, Some(upload.clone()));
                    0
                }),
            ),
            (
                "resource::host_resource (hosted)",
                Box::new(|k, t| {
                    u64::from(
                        crate::resource::host_resource(textures[slot(k, t) % 256] as _).is_some(),
                    )
                }),
            ),
            (
                "resource::host_described (hosted)",
                Box::new(|k, t| {
                    u64::from(
                        crate::resource::host_described(textures[slot(k, t) % 256] as _).is_some(),
                    )
                }),
            ),
        ];
        println!(
            "lock_bench (VICTORY_SLOT_WORDS={} VICTORY_HOSTED_BORROW={} VICTORY_HOT_COUNTS={}): ns per op, slowest thread, median of 3",
            u8::from(slots::words()),
            u8::from(std::env::var_os("VICTORY_HOSTED_BORROW").is_none_or(|v| v != "0")),
            u8::from(crate::hot_count::on()),
        );
        for (name, step) in &steps {
            let mut row = Vec::new();
            for threads in [1usize, 4, 6] {
                let mut runs: Vec<f64> = (0..3)
                    .map(|_| {
                        let barrier = std::sync::Barrier::new(threads);
                        std::thread::scope(|sc| {
                            let hs: Vec<_> = (0..threads)
                                .map(|t| {
                                    let barrier = &barrier;
                                    sc.spawn(move || {
                                        let mut acc = 0u64;
                                        for k in 0..OPS / 8 {
                                            acc = acc.wrapping_add(step(k, t));
                                        }
                                        barrier.wait();
                                        let began = std::time::Instant::now();
                                        for k in 0..OPS {
                                            acc = acc.wrapping_add(step(k, t));
                                        }
                                        std::hint::black_box(acc);
                                        began.elapsed().as_nanos() as f64 / OPS as f64
                                    })
                                })
                                .collect();
                            hs.into_iter()
                                .map(|h| h.join().unwrap())
                                .fold(0.0, f64::max)
                        })
                    })
                    .collect();
                runs.sort_by(f64::total_cmp);
                row.push(runs[1]);
            }
            println!(
                "  {name:<72} {:>8.1} {:>8.1} {:>8.1}",
                row[0], row[1], row[2]
            );
        }
        // What the slots keep goes before the heap does.
        for s in 0..SLOTS {
            heap.keep(s as u32, None);
        }
    }

    /// A constant view is made in 256-byte steps and at most 64 KiB, the
    /// most the host takes (a larger size removes the device on NVIDIA).
    #[test]
    fn constant_views_are_at_most_64_kib() {
        assert_eq!(constant_view_size(0), 0);
        assert_eq!(constant_view_size(1), 256);
        assert_eq!(constant_view_size(16), 256);
        assert_eq!(constant_view_size(256), 256);
        assert_eq!(constant_view_size(65_536), 65_536);
        assert_eq!(constant_view_size(1_306_368), 65_536);
        assert_eq!(constant_view_size(65_537), 65_536);
        assert_eq!(constant_view_size(u32::MAX), 65_536);
        assert_eq!(constant_view_size(u32::MAX - 100), 65_536);
    }

    /// A null texture UAV keeps the title's dimension (3D for the world's
    /// wind field), and is 2D when the title names none.
    #[test]
    fn null_uavs_keep_the_titles_dimension() {
        let d = null_uav_desc(Some(8));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
        let d = null_uav_desc(Some(5));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
        let dimension = |d| null_uav_desc(d).ViewDimension;
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
    }

    /// What the texture code asks of the spans (levels on demand): where
    /// the next texture starts inside a span, the lowest level a view of a
    /// texture shows, and a texture's slots.
    #[test]
    fn spans_say_the_next_start_and_the_lowest_level_viewed() {
        let mut spans = Spans::default();
        // A 512x512 texture of 0x56000 bytes viewed from levels 3 and 1,
        // and the next one 0x6000 after it (run 188).
        spans.note(1, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(1, 3);
        spans.note(2, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(2, 1);
        spans.note(3, 0x1_6000, 0x1_6000 + 0x5_6000, true);
        assert_eq!(
            spans.next_start(0x1_0000, 0x1_0000 + 0x5_6000),
            Some(0x1_6000)
        );
        assert_eq!(spans.next_start(0x1_6000, 0x1_6000 + 0x5_6000), None);
        assert_eq!(spans.first_viewed(0x1_0000), Some(1));
        assert_eq!(spans.first_viewed(0x1_6000), None);
        assert_eq!(spans.slots_at(0x1_0000), vec![1, 2]);
        // The view from level 1 goes: the texture is viewed from level 3.
        spans.forget(2);
        assert_eq!(spans.first_viewed(0x1_0000), Some(3));
    }

    /// Views of one placed texture are told from views of others by the
    /// address and the resource description, not by what they show.
    #[test]
    fn views_of_one_placed_texture_are_told_by_address_and_description() {
        let texture = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], first_mip: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[4], desc[5], desc[10], desc[11]) =
                (98, 4, first_mip, 8 - first_mip, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let low = view(texture, 3, 0x1000_0000);
        // more mips of the same texture
        assert!(same_placed_texture(&low, &view(texture, 0, 0x1000_0000)));
        // another address, another description, a buffer, an unordered view
        assert!(!same_placed_texture(&low, &view(texture, 3, 0x2000_0000)));
        let mut wider = texture;
        wider[4] = 1024;
        assert!(!same_placed_texture(&low, &view(wider, 3, 0x1000_0000)));
        let mut buffer = texture;
        buffer[0] = 1;
        assert!(!same_placed_texture(
            &view(buffer, 3, 0x1000_0000),
            &view(buffer, 3, 0x1000_0000)
        ));
        let View::Placed(_, resource, desc) = low.clone() else {
            unreachable!()
        };
        assert!(!same_placed_texture(
            &low,
            &View::Placed(true, resource, desc)
        ));
        assert!(!same_placed_texture(&low, &View::Shader(0, None)));
    }

    /// `VICTORY_SPANS_QUICK`: a slot noted in the placed spans has its bit
    /// set; a write of another view takes the lock, forgets it there and
    /// clears the bit; writes after that leave the lock alone.
    #[test]
    fn gpu_writes_of_other_views_leave_the_spans_alone_once_the_slot_is_out() {
        let Some(heap) = HostHeap::new(false, 64) else {
            return;
        };
        let texture = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[4], desc[5], desc[10], desc[11]) = (98, 4, 0, 8, 0x1000_0000, 0xb);
        let placed = View::Placed(false, texture, desc);
        let bit = |i: u32| {
            heap.spanned[i as usize / 64].load(std::sync::atomic::Ordering::Relaxed) >> (i % 64) & 1
        };
        use std::sync::atomic::Ordering::Relaxed;
        FORCE_QUICK.store(true, Relaxed);
        let _ = heap.note_buffer(9, Some(&placed), false);
        let noted = bit(9);
        let before = SPANS_QUICK.each_ref().map(|c| c.load(Relaxed));
        let constant = View::Constant(0x1_0000_1000, 256);
        let _ = heap.note_buffer(9, Some(&constant), false);
        let after_one = SPANS_QUICK.each_ref().map(|c| c.load(Relaxed));
        let _ = heap.note_buffer(9, Some(&constant), false);
        let after_two = SPANS_QUICK.each_ref().map(|c| c.load(Relaxed));
        FORCE_QUICK.store(false, Relaxed);
        assert_eq!(noted, 1, "noted in the spans");
        assert_eq!(bit(9), 0, "forgotten there");
        assert_eq!(
            (after_one[1] - before[1], after_one[0] - before[0]),
            (1, 0),
            "first write takes the lock"
        );
        assert_eq!(
            (after_two[0] - after_one[0], after_two[1] - after_one[1]),
            (1, 0),
            "then it is left alone"
        );
    }

    /// `VICTORY_TEXTURE_QUICK`: the queue's bit for a slot is set exactly
    /// while the queue holds the slot, through every way in and out
    /// (written, changed, done for the write or for an older one, remove,
    /// held, take), whatever the order.
    #[test]
    fn the_texture_queue_bits_follow_its_slots() {
        let queued: std::sync::Arc<[std::sync::atomic::AtomicU64]> = bits::bits(130).into();
        let mut q = TextureQueue::with_bits(queued.clone());
        let check = |q: &TextureQueue, step: usize| {
            for i in 0..130u32 {
                assert_eq!(
                    bits::get(&queued, i),
                    Some(q.slots.contains_key(&i)),
                    "slot {i} after step {step}"
                );
            }
        };
        // A fixed pseudo-random walk over a few slots in two words.
        let mut x = 0x2545_f491_4f6c_dd1du64;
        for step in 0..4000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let index = [0u32, 1, 63, 64, 65, 127, 129][(x % 7) as usize];
            let frame = step as u64;
            match (x >> 8) % 7 {
                0 => q.written(index, frame, 0, false),
                1 => q.written(index, frame, frame + 2, true),
                2 => q.changed(index, frame, frame + 1),
                3 => q.remove(index),
                4 => {
                    // Done for the write the pass was handed, or an older one.
                    let write = q.slots.get(&index).map_or(0, |w| w.write);
                    let write = if (x >> 16) & 1 == 0 {
                        write
                    } else {
                        write.saturating_sub(1)
                    };
                    q.done(index, write);
                }
                5 => {
                    let write = q.slots.get(&index).map_or(0, |w| w.write);
                    q.later(index, write, frame, 4);
                    q.hold(index, write, frame + 1);
                    q.room(frame);
                }
                _ => {
                    let _ = q.take(index);
                }
            }
            check(&q, step);
        }
    }

    /// `VICTORY_BUFFER_BITS`: the bitset holds the slots `note_buffer`
    /// says hold buffer views, by sixteenth as the locked sets do, and the
    /// sets made again from it after writes that left them behind match.
    #[test]
    fn gpu_buffer_bits_hold_the_buffer_slots_and_the_sets_catch_up() {
        let Some(heap) = HostHeap::new(false, 64) else {
            return;
        };
        // Writes as either switch would make them: bits always, the sets
        // only from the locked path.
        for i in [1u32, 17, 33, 40, 63] {
            bits::put(&heap.buffer_bits, i, true);
        }
        heap.buffers_stale
            .store(true, std::sync::atomic::Ordering::SeqCst);
        heap.buffers_caught_up();
        let from_sets =
            |p: usize| -> Vec<u32> { heap.buffers[p].lock().unwrap().iter().copied().collect() };
        assert_eq!(from_sets(1), vec![1, 17, 33]);
        assert_eq!(from_sets(8), vec![40]);
        assert_eq!(from_sets(15), vec![63]);
        assert_eq!(bits::listed(&heap.buffer_bits, Some(1)), vec![1, 17, 33]);
        assert_eq!(
            bits::listed(&heap.buffer_bits, None),
            vec![1, 17, 33, 40, 63]
        );
        assert!(!heap.buffers_stale.load(std::sync::atomic::Ordering::SeqCst));
        // Not behind: the sets are left as they are.
        heap.buffers[1].lock().unwrap().insert(49);
        heap.buffers_caught_up();
        assert_eq!(from_sets(1), vec![1, 17, 33, 49]);
    }

    /// Buffer slots as `note_buffer` notes them, read back by the heap
    /// pass's calls, with `VICTORY_BUFFER_BITS` and `VICTORY_TEXTURE_QUICK`
    /// as the run's environment sets them (the suite runs off and on): a
    /// buffer view's slot is listed, by sixteenth too, until another view
    /// is written there; and every change is in `buffer_changes`.
    #[test]
    fn gpu_buffer_slots_follow_the_views_written_whatever_the_switches() {
        let Some(heap) = HostHeap::new(false, 64) else {
            return;
        };
        let resource = [1, 0, 0, 0, 0x4000, 0, 1, 0x10001, 0, 1, 0, 1, 0, 0];
        let mut desc = [0u32; 16];
        (desc[1], desc[6], desc[7], desc[10], desc[11]) = (1, 64, 16, 0x1000, 0x6);
        let buffer = View::Placed(false, resource, desc);
        let constant = View::Constant(0x1_0000_1000, 256);
        for i in [2u32, 18, 34, 50, 7] {
            let _ = heap.note_buffer(i, Some(&buffer), false);
        }
        assert_eq!(heap.buffer_slots(), vec![2, 7, 18, 34, 50]);
        assert_eq!(heap.buffer_slots_in(2), vec![2, 18, 34, 50]);
        let _ = heap.note_buffer(18, Some(&constant), false);
        let _ = heap.note_buffer(7, None, false);
        assert_eq!(heap.buffer_slots(), vec![2, 34, 50]);
        assert_eq!(heap.buffer_slots_in(2), vec![2, 34, 50]);
        assert!(heap.buffer_slots_in(7).is_empty());
        let mut changes = heap.buffer_changes();
        changes.sort_unstable();
        assert_eq!(changes, vec![2, 7, 18, 34, 50]);
        // A slot never a buffer's, written with another view: no change.
        let _ = heap.note_buffer(9, Some(&constant), false);
        assert!(heap.buffer_changes().is_empty());
    }

    /// A null 3D UAV made on the real device leaves it alive.
    #[test]
    fn gpu_null_3d_uav_is_accepted_by_the_device() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        null_for(&view, heap.cpu(0));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Dynamic slots stay taken until given back, and runs do not wrap.
    #[test]
    fn a_structured_view_made_raw_passes_the_host_check() {
        // 100 elements of 20 bytes from element 8, in a copy that starts 32
        // bytes before the view's memory: bytes 192..2192.
        let (first, count) = raw_window(32, 8, 100, 20).unwrap();
        assert_eq!((first, count), (48, 500));
        assert!(buffer_view_ok(
            DXGI_FORMAT_R32_TYPELESS,
            first,
            count,
            0,
            true,
            4096
        ));
        // the format a raw view must name; the structured one's is refused
        assert!(!buffer_view_ok(
            DXGI_FORMAT_UNKNOWN,
            first,
            count,
            0,
            true,
            4096
        ));
        // past the buffer, not on 16 bytes, no elements
        assert!(!buffer_view_ok(
            DXGI_FORMAT_R32_TYPELESS,
            first,
            count,
            0,
            true,
            2000
        ));
        assert!(raw_window(4, 0, 100, 20).is_none());
        assert!(!buffer_view_ok(
            DXGI_FORMAT_R32_TYPELESS,
            0,
            0,
            0,
            true,
            4096
        ));
        // a structured view the host takes as it is
        assert!(buffer_view_ok(DXGI_FORMAT_UNKNOWN, 1, 10, 12, false, 4096));
    }

    /// The queue of textures picked by index serves the slots looked at
    /// before first, then the newest write and the oldest in turns; a
    /// slot whose memory is not there is looked at again after
    /// 1, 2, 4 frames up to the limit; and what the pass reports about a
    /// slot written again meanwhile is dropped.
    #[test]
    fn the_texture_queue_serves_the_newest_writes_first() {
        let mut q = TextureQueue::default();
        // Slots 10..18 written in frames 1..9, slot 5 last.
        for i in 0..8u32 {
            q.written(10 + i, u64::from(i) + 1, 0, false);
        }
        q.written(5, 9, 0, false);
        let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
        // newest, oldest, newest, oldest, and so on
        assert_eq!(order, [5, 10, 17, 11, 16, 12, 15, 13, 14]);
        assert_eq!(q.due(9, 2).len(), 2);
        assert_eq!(q.census(9), [9, 9, 0, 0, 8]);
        // Slot 17's memory is not mapped: again next frame, then in 2, 4, 4.
        let write = |q: &TextureQueue, index: u32| {
            q.due(u64::MAX, 100)
                .iter()
                .find(|d| d.0 == index)
                .unwrap()
                .1
        };
        let w17 = write(&q, 17);
        let mut frame = 9;
        for wait in [1, 2, 4, 4] {
            q.later(17, w17, frame, 4);
            assert!(!q.due(frame + wait - 1, 100).iter().any(|d| d.0 == 17));
            frame += wait;
            // Due again, and ahead of every slot never looked at.
            assert_eq!(q.due(frame, 100)[0].0, 17);
        }
        assert_eq!(q.census(9)[2], 1);
        q.done(17, w17);
        assert!(!q.due(u64::MAX, 100).iter().any(|d| d.0 == 17));
        // Uploaded with part of its memory there: kept, with what was there.
        let w16 = write(&q, 16);
        q.partly(16, w16, 12, 4096);
        assert_eq!(q.mapped(16), 4096);
        assert_eq!(q.due(12, 100)[0].0, 16);
        // The title writes slot 16 again while the pass works on it: what
        // the pass then says about the old write changes nothing.
        q.written(16, 13, 0, false);
        q.done(16, w16);
        q.later(16, w16, 13, 4);
        assert_eq!(q.mapped(16), 0);
        assert_eq!(q.due(13, 100)[0].0, 16);
        // A draw that makes the host slot (`seen`) keeps what the queue knows,
        let w15 = write(&q, 15);
        q.partly(15, w15, 20, 8192);
        q.written(15, 14, 0, true);
        assert_eq!(q.mapped(15), 8192);
        // and queues a slot the queue did not hold.
        q.written(99, 14, 0, true);
        assert!(q.due(14, 100).iter().any(|d| d.0 == 99));
        // A write due later (a table's slot) is not handed out before.
        q.written(98, 14, 16, false);
        assert!(!q.due(15, 100).iter().any(|d| d.0 == 98));
        assert!(q.due(16, 100).iter().any(|d| d.0 == 98));
    }

    /// Slots held back for lack of room on the card are not handed out
    /// until their frame, keep their place, are not counted as waiting
    /// for their memory, and all come back at once when the card has room;
    /// a slot written again meanwhile is the title's new write.
    #[test]
    fn slots_held_for_lack_of_room_come_back_when_there_is_room() {
        let mut q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(20 + i, 1, 0, false);
        }
        let due = q.due(1, 100);
        assert_eq!(due.len(), 4);
        // The card is full: slots 20 and 21 are held back until frame 101.
        for &(index, write) in due.iter().filter(|d| d.0 < 22) {
            q.hold(index, write, 101);
        }
        let now: Vec<u32> = q.due(2, 100).into_iter().map(|d| d.0).collect();
        assert!(!now.contains(&20) && !now.contains(&21));
        assert!(now.contains(&22) && now.contains(&23));
        assert_eq!(q.census(2)[2], 0, "held slots do not wait for their memory");
        // Due again at their frame, in the order they had.
        assert_eq!(q.due(101, 100), due);
        // Slot 21 is written again while held: due as written.
        q.written(21, 3, 0, false);
        assert!(q.due(3, 100).iter().any(|d| d.0 == 21));
        // Room again at frame 5: slot 20 is due at once, and only it was
        // still held as it was.
        assert_eq!(q.room(5), 1);
        assert!(q.due(5, 100).iter().any(|d| d.0 == 20));
        assert_eq!(q.room(6), 0);
    }

    /// A slot uploaded in part keeps the fingerprint of what was uploaded
    /// (`crate::draw::keep_looking`) until the title writes the slot again;
    /// a stale hand-out notes nothing.
    #[test]
    fn a_partly_uploaded_slot_keeps_its_print_until_written_again() {
        let mut q = TextureQueue::default();
        q.written(7, 1, 0, false);
        let (index, write) = q.due(1, 10)[0];
        assert_eq!(q.partial(index), 0);
        q.partly(index, write, 2, 4096);
        q.partial_print(index, write, 0xabcd);
        assert_eq!(q.partial(index), 0xabcd);
        assert_eq!(q.mapped(index), 4096);
        // Looked at later (nothing more mapped): the print stays.
        q.later(index, write, 2, 8);
        assert_eq!(q.partial(index), 0xabcd);
        // Written again: a new texture, no print; the old hand-out notes nothing.
        q.written(7, 3, 0, false);
        assert_eq!(q.partial(index), 0);
        q.partial_print(index, write, 0x1234);
        assert_eq!(q.partial(index), 0);
    }

    /// Textures of which only the smallest levels are held, packed into
    /// one another's address range (the three of run 188: 0x2c000 bytes
    /// each at full size, their starts 0x2000 and 0x4000 apart): writing
    /// any of them, in any order and again, leaves the others.
    #[test]
    fn packed_neighbours_stay() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        let at = 0xb_86bf_8000u64;
        let (a, b, c) = (at, at + 0x2000, at + 0x6000);
        assert!(spans.note(105_998, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        assert!(spans.note(108_521, c, c + 0x2c000, true).is_empty());
        // The first written again (as a title does when levels arrive),
        // from another slot too: its span reaches over the other two.
        assert!(spans.note(7, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        let mut all = spans.slots_in(0, u64::MAX);
        all.sort_unstable();
        assert_eq!(all, [7, 105_998, 106_004, 108_521]);
        // A draw makes a slot of the second texture: it is one of them.
        assert!(spans.note(9, b, b + 0x2c000, false).is_empty());
        assert_eq!(spans.by_slot.get(&9), Some(&b));
    }

    /// A texture written where another starts replaces it: at the same
    /// address with another length, or inside the block of its smallest
    /// levels. The packed neighbours of the one replaced stay.
    #[test]
    fn a_texture_written_at_the_start_of_another_replaces_it() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        // Another length from the same start: slot 1 is stale, slot 2 not.
        assert_eq!(spans.note(3, at, at + 0xb000, true), [1]);
        // A start inside the first 4 KiB of slot 3's texture: stale too.
        assert_eq!(spans.note(4, at + 0x800, at + 0x1800, true), [3]);
        // And the other way: a texture that starts just before one.
        assert_eq!(spans.note(5, at + 0x1800, at + 0x4800, true), [2]);
        let mut left = spans.slots_in(0, u64::MAX);
        left.sort_unstable();
        assert_eq!(left, [4, 5]);
        // Exactly 4 KiB apart: both there.
        assert!(spans.note(6, at + 0x2800, at + 0x3800, true).is_empty());
        // A draw's view that clashes is left out, and nothing is stale.
        assert!(spans.note(8, at + 0x900, at + 0x2900, false).is_empty());
        assert_eq!(spans.by_slot.get(&8), None);
        assert_eq!(spans.by_slot.len(), 3);
    }

    /// A slot written with another texture leaves its old span; the same
    /// view written again changes nothing.
    #[test]
    fn a_slot_rewritten_moves_to_its_new_span() {
        let mut spans = Spans::default();
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert!(spans.note(2, 0x12000, 0x3e000, true).is_empty());
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [1]);
        // Slot 1 now views a texture far away.
        assert!(spans.note(1, 0x90000, 0x91000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x12000, 0x12001), [2]);
        assert_eq!(spans.slots_in(0x90000, 0x90001), [1]);
        spans.forget(1);
        spans.forget(2);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps, unmaps or writes names the textures that
    /// are there: among packed neighbours the one whose held levels the
    /// range lies in (it ends where the next one starts), and the ones
    /// that start inside the range.
    #[test]
    fn memory_changed_under_packed_neighbours_names_the_ones_there() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // Inside the first one's held levels.
        assert_eq!(spans.slots_in(at + 0x1000, at + 0x2000), [1]);
        // Inside the second's: not the first, which ends where it starts.
        assert_eq!(spans.slots_in(at + 0x3000, at + 0x4000), [2]);
        // Past the last start: the last one.
        assert_eq!(spans.slots_in(at + 0x20000, at + 0x21000), [3]);
        // A range over all of them.
        assert_eq!(spans.slots_in(at, at + 0x8000), [1, 2, 3]);
        // Past the end of all: none.
        assert_eq!(spans.slots_in(at + 0x32000, at + 0x33000), [] as [u32; 0]);
    }

    /// A write names the textures that hold its bytes: the one that
    /// starts where the write starts, not the neighbour before it, whose
    /// held levels end there.
    #[test]
    fn a_write_at_the_start_of_a_packed_texture_names_it_alone() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // A request that fills the second texture's held levels.
        assert_eq!(spans.slots_in(at + 0x2000, at + 0x6000), [1, 2]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x6000), [2]);
        // From inside the first one's held levels on: both.
        assert_eq!(spans.slots_holding(at + 0x1000, at + 0x3000), [1, 2]);
        // A whole 64 KiB page: every texture that starts in it.
        assert_eq!(spans.slots_holding(at, at + 0x10000), [1, 2, 3]);
        // Past the last start, the last one; past all, or no bytes, none.
        assert_eq!(spans.slots_holding(at + 0x20000, at + 0x21000), [3]);
        assert_eq!(
            spans.slots_holding(at + 0x32000, at + 0x33000),
            [] as [u32; 0]
        );
        assert_eq!(
            spans.slots_holding(at + 0x2000, at + 0x2000),
            [] as [u32; 0]
        );
    }

    /// A write behind the guards' back under a placed texture: a slot
    /// waiting for its first upload is left alone, one uploaded before is
    /// counted, and made due two frames on when that is asked for. (The
    /// ranges are handed over here, not through the list all heaps share.)
    #[test]
    fn gpu_a_page_write_makes_an_uploaded_texture_slot_due_when_asked() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> {
            heap.texture_slots_due(at, 8)
                .0
                .into_iter()
                .map(|d| d.0)
                .collect()
        };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fed_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(
            false,
            [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0],
            desc,
        );
        assert!(heap.note_buffer(1, Some(&view), false).is_empty());
        let written = [(at, at + 0x1000)];
        // Waiting for its first upload: held, not uploaded, nothing done.
        assert_eq!(heap.slots_written_under(&written, 50, true), [1, 0, 0]);
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Uploaded and out of the queue. Memory elsewhere: nothing.
        assert_eq!(
            heap.slots_written_under(&[(at + 0x10_0000, at + 0x10_1000)], 60, true),
            [0, 0, 0]
        );
        // Under it, counted only: it stays out of the queue.
        assert_eq!(heap.slots_written_under(&written, 60, false), [1, 1, 0]);
        assert_eq!(slots(u64::MAX), []);
        // Under it, asked for: due two frames on, not before.
        assert_eq!(heap.slots_written_under(&written, 60, true), [1, 1, 1]);
        assert_eq!(slots(61), []);
        assert_eq!(slots(62), [1]);
    }

    /// A slot whose texture was uploaded ahead shows it when it is
    /// published, and does not go back into the queue of textures picked by
    /// index for that; one the title wrote again is left alone.
    #[test]
    fn gpu_a_published_slot_stays_out_of_the_queue() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let view = |at: u64| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[2], desc[5]) = (98, 4, 5768, 1);
            (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
            View::Placed(
                false,
                [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0],
                desc,
            )
        };
        let title = [0u32; 8];
        let handle = title.as_ptr() as u64;
        crate::descriptor::record(handle, view(0x7fec_0000_0000));
        let (first, key) = crate::descriptor::view_and_key(handle).unwrap();
        assert!(heap.note_buffer(1, Some(&first), false).is_empty());
        let (index, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(index, 1);
        // Its upload was recorded: out of the queue, the slot not made yet.
        heap.texture_slot_done(1, write, None);
        assert!(!heap.made(1));
        assert!(heap.publish(1, handle, key));
        assert!(heap.made(1));
        assert!(heap.texture_slots_due(u64::MAX, 8).0.is_empty());
        // Written again since the upload was recorded.
        crate::descriptor::record(handle, view(0x7feb_0000_0000));
        assert!(!heap.publish(1, handle, key));
        assert_ne!(crate::descriptor::view_and_key(handle).unwrap().1, key);
    }

    /// `VICTORY_STALE_TEXTURES=0`: nothing is ever stale, and a view that
    /// overlaps others is left out of the spans, as before.
    #[test]
    fn never_stale_leaves_overlapping_views_out() {
        let mut spans = Spans {
            rule: Rule::Never,
            ..Default::default()
        };
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x2000, 0x4000, true).is_empty());
        assert!(spans.note(3, 0x1000, 0x2000, true).is_empty());
        assert_eq!(spans.slots_in(0, u64::MAX), [1]);
    }

    /// The rule until run 188 (`VICTORY_STALE_TEXTURES=overlap`): a view
    /// written over memory that older views describe otherwise makes
    /// those stale; views of the same span are one texture's.
    #[test]
    fn a_newer_view_of_other_memory_makes_the_older_stale() {
        let mut spans = Spans {
            rule: Rule::Overlap,
            ..Default::default()
        };
        // Three textures side by side, the first in two slots.
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(3, 0x3000, 0x4000, true).is_empty());
        assert!(spans.note(4, 0x8000, 0x9000, true).is_empty());
        // The same slot written with the same span again: nothing changes.
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        assert_eq!(spans.slots_in(0x4000, 0x8000), [] as [u32; 0]);
        // A draw makes a slot whose view overlaps them: left out, nothing stale.
        assert!(spans.note(9, 0x2000, 0x3800, false).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        // The title writes a texture over the end of the first and all of
        // the second: their three slots are stale.
        let mut stale = spans.note(5, 0x2000, 0x4000, true);
        stale.sort_unstable();
        assert_eq!(stale, [1, 2, 3]);
        assert_eq!(spans.slots_in(0, u64::MAX), [5, 4]);
        // Another start in the same memory: stale in turn. Another length
        // from the same start too.
        assert_eq!(spans.note(6, 0x2800, 0x3000, true), [5]);
        assert_eq!(spans.note(7, 0x2800, 0x2c00, true), [6]);
        // A slot that moves to another texture leaves its span behind.
        assert!(spans.note(7, 0x8000, 0x9000, true).is_empty());
        assert_eq!(spans.slots_in(0x2800, 0x2c00), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x8000, 0x8001), [4, 7]);
        spans.forget(4);
        spans.forget(7);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps under a slot's texture makes the slot due
    /// again from the next frame; a stale slot leaves the queue.
    #[test]
    fn gpu_remapped_memory_makes_its_texture_slots_due() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> {
            heap.texture_slots_due(at, 8)
                .0
                .into_iter()
                .map(|d| d.0)
                .collect()
        };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fee_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(
                false,
                [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0],
                desc,
            )
        };
        let len = crate::resource::placed_bytes(&[
            3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0,
        ])
        .unwrap();
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Memory elsewhere: nothing. Under the texture: due from the next frame.
        remapped((at + 2 * len) as usize, 0x1000);
        remapped(at as usize, 0x1000);
        assert_eq!(heap.texture_slots_remapped(50), 1);
        assert_eq!(slots(50), []);
        assert_eq!(slots(51), [1]);
        // A wider texture written at the same address: slot 1 is stale.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [1]);
        assert_eq!(slots(u64::MAX), [2]);
    }

    /// A slot a draw read through a table leaves the queue; the title's
    /// next write of it waits for its draw, and is due after the grace
    /// frames if none reads it.
    #[test]
    fn gpu_slots_read_through_tables_leave_the_texture_queue() {
        // With entries the queue holds entries, not title slots.
        if entries::on() {
            return;
        }
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let frame = 100;
        let slots = |at: u64| -> Vec<u32> {
            heap.texture_slots_due(at, 8)
                .0
                .into_iter()
                .map(|d| d.0)
                .collect()
        };
        let texture = View::Placed(
            false,
            [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0],
            [0; 16],
        );
        assert!(is_texture_view(&texture));
        heap.queue_texture(2, true, false, frame);
        heap.queue_texture(3, true, false, frame);
        assert_eq!(slots(frame), [3, 2]);
        heap.tabled_in(3, true, frame);
        assert_eq!(slots(frame), [2]);
        // Made in place by the draw that read it: still out.
        heap.queue_texture(3, true, true, frame);
        assert_eq!(slots(frame), [2]);
        // Written again in the next frame: due once the grace frames have
        // passed without a draw that reads it.
        heap.queue_texture(3, true, false, frame + 1);
        assert_eq!(slots(frame + TABLED_GRACE), [2]);
        assert_eq!(slots(frame + 1 + TABLED_GRACE), [3, 2]);
        // The draw comes after all: out again.
        heap.tabled_in(3, true, frame + 1);
        assert_eq!(slots(u64::MAX), [2]);
        // A slot of a table no draw read stays queued; its next write waits.
        heap.tabled_in(2, false, frame + 1);
        assert_eq!(slots(frame + 1), [2]);
        heap.queue_texture(2, true, false, frame + 2);
        assert_eq!(slots(frame + 2), []);
        // Long after the last table, a write is due at once.
        heap.queue_texture(2, true, false, frame + 3 + TABLED_FRAMES);
        assert_eq!(slots(frame + 3 + TABLED_FRAMES), [2]);
    }

    /// An uncapped heap gives the dynamic slots the room after the title's
    /// (2^18 to 2^20); a capped one keeps [`DYNAMIC_CAPPED`], a heap without
    /// a cap 2^18 (`VICTORY_DYNAMIC_SLOTS` unset).
    #[test]
    fn dynamic_slots_take_the_room_an_uncapped_heap_has() {
        if std::env::var_os("VICTORY_DYNAMIC_SLOTS").is_some() {
            return;
        }
        let null = UNCAPPED_VIEWS - 1;
        assert_eq!(dynamic_reserve(1_245_184, null), null - 1_245_184);
        assert_eq!(dynamic_reserve(4, null), DYNAMIC_MOST);
        assert_eq!(dynamic_reserve(2_000_000, null), DYNAMIC);
        assert_eq!(dynamic_reserve(4, PORTABLE_VIEWS - 1), DYNAMIC_CAPPED);
        assert_eq!(dynamic_reserve(4, 0), DYNAMIC);
    }

    /// Fork 4d0c6345's test: it fails on the search that stopped at `next`.
    #[test]
    fn gpu_a_free_run_across_the_place_the_search_starts_from_is_found() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        // Slots 0..8 and 8..16 of the ring: the search now starts at 16.
        assert_eq!((heap.dynamic(8), heap.dynamic(8)), (Some(4), Some(12)));
        // Everything after them, so that only what is given back is free.
        let rest = heap.dynamic - 16;
        assert_eq!(heap.dynamic(rest), Some(4 + 16));
        // The search starts at 0 again. Slots 0..16 back, then 0..12 taken:
        // it starts at 12, with 12..16 free.
        heap.release(heap.id, 4, 16);
        assert_eq!(heap.dynamic(12), Some(4));
        // 10..12 back: the free run 10..16 lies across 12. Six slots fit
        // only there.
        heap.release(heap.id, 4 + 10, 2);
        assert_eq!(heap.dynamic(6), Some(4 + 10));
        // And nothing is found where nothing is.
        assert_eq!(heap.dynamic(1), None);
    }

    /// Slots run out: a table waits and gets them when another thread gives
    /// some back; with nothing given back it is refused at its time limit;
    /// without a wait it is refused at once.
    #[test]
    fn gpu_a_table_waits_for_slots_given_back_and_is_refused_after_its_time() {
        use std::time::Duration;
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let all = heap.dynamic_waiting(heap.dynamic, None).unwrap();
        assert_eq!(heap.dynamic_waiting(10, None), None);
        let heap = std::sync::Arc::new(heap);
        let giver = {
            let heap = heap.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                heap.release(heap.id, all, 20);
            })
        };
        let started = std::time::Instant::now();
        let got = heap.dynamic_waiting(10, Some(Duration::from_secs(5)));
        giver.join().unwrap();
        assert_eq!(got, Some(all));
        assert!(started.elapsed() >= Duration::from_millis(40));
        // Ten of the twenty given back are left; twenty more are not there.
        let started = std::time::Instant::now();
        assert_eq!(
            heap.dynamic_waiting(20, Some(Duration::from_millis(60))),
            None
        );
        assert!(started.elapsed() >= Duration::from_millis(55));
        assert_eq!(heap.dynamic_waiting(10, None), Some(all + 10));
    }

    #[test]
    fn gpu_dynamic_slots_are_held_until_released() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let a = heap.dynamic(heap.dynamic - 100).unwrap();
        let b = heap.dynamic(60).unwrap();
        assert_eq!((a, b), (4, 4 + heap.dynamic - 100));
        // 40 left at the end: 50 do not fit until something is given back.
        assert_eq!(heap.dynamic(50), None);
        // Given back under another heap's id (a heap made later at the
        // address of the one that gave them): nothing comes free.
        heap.release(heap.id + 1, a, 50);
        assert_eq!(heap.dynamic(50), None);
        heap.release(heap.id, a, 50);
        assert_eq!(heap.dynamic(50), Some(4));
        assert_eq!(heap.dynamic(40), Some(4 + heap.dynamic - 40));
    }

    /// The slots held over all heaps (`DYNAMIC_IN_USE`, what
    /// `VICTORY_LATE_SLOTS` follows) rise by what a heap gives and fall by
    /// what comes back, and a release under another heap's id changes
    /// nothing. (Deltas: other heaps of the run hold their own.)
    #[test]
    fn gpu_slots_held_follow_takes_and_releases() {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        assert!(DYNAMIC_IN_USE[1].load(Relaxed) >= heap.dynamic);
        let before = DYNAMIC_IN_USE[0].load(Relaxed);
        let a = heap.dynamic(100).unwrap();
        let b = heap.dynamic(30).unwrap();
        assert_eq!(DYNAMIC_IN_USE[0].load(Relaxed), before + 130);
        heap.release(heap.id + 1, a, 100);
        assert_eq!(DYNAMIC_IN_USE[0].load(Relaxed), before + 130);
        heap.release(heap.id, a, 100);
        assert_eq!(DYNAMIC_IN_USE[0].load(Relaxed), before + 30);
        heap.release(heap.id, b, 30);
        assert_eq!(DYNAMIC_IN_USE[0].load(Relaxed), before);
    }
}

#[cfg(test)]
mod record_print_tests {
    use super::record_print;

    /// Equal records print alike; a record that differs in any one byte,
    /// or in its length, prints otherwise.
    #[test]
    fn a_record_that_changed_prints_otherwise() {
        let record: Vec<u8> = (0..32u8)
            .map(|i| i.wrapping_mul(37).wrapping_add(5))
            .collect();
        let print = record_print(&record);
        assert_eq!(print, record_print(&record.clone()));
        for at in 0..32 {
            for bit in 0..8 {
                let mut other = record.clone();
                other[at] ^= 1 << bit;
                assert_ne!(record_print(&other), print, "byte {at} bit {bit}");
            }
        }
        assert_ne!(record_print(&record[..16]), print);
        assert_ne!(record_print(&[0u8; 32]), record_print(&[0u8; 16]));
        // A record of zeros is told from "never looked at" by the caller's `| 1`.
        assert_ne!(record_print(&[0u8; 32]) | 1, 0);
    }
}

#[cfg(test)]
mod own_copy_tests {
    use super::own_bytes_if;

    /// A buffer view gets a copy of its own bytes only when it has no host
    /// view on its buffer's copy: off that copy's elements, and not a
    /// structured view that can be a raw view of the same bytes.
    #[test]
    fn a_view_off_its_copys_elements_gets_its_own_bytes() {
        let base = 0xd_9000_0000u64;
        // On an element: the buffer's copy (the two cases of every run's
        // log are the ones below).
        assert_eq!(own_bytes_if(true, 24, base, 3, 10, 12, 0, false), None);
        assert_eq!(own_bytes_if(true, 0, base, 0, 10, 12, 0, false), None);
        // A typed view of 12-byte elements, 5,222,240 bytes into its copy
        // (8 past an element): its own bytes, from its first element.
        assert_eq!(
            own_bytes_if(true, 5_222_240, base, 3, 10, 12, 0, false),
            Some((base + 36, 120))
        );
        // A structured view of 32-byte elements 8 bytes in: not on 16, so
        // no raw view of the copy either.
        assert_eq!(
            own_bytes_if(true, 8, base, 2, 4, 32, 32, true),
            Some((base + 64, 128))
        );
        // The same 16 bytes in: off its elements, but a raw view of the
        // copy's bytes does (as before).
        assert_eq!(own_bytes_if(true, 16, base, 2, 4, 32, 32, true), None);
        // No elements, no size, or the switch off: as before.
        assert_eq!(own_bytes_if(true, 8, base, 2, 0, 32, 32, true), None);
        assert_eq!(own_bytes_if(true, 8, base, 2, 4, 0, 0, false), None);
        assert_eq!(own_bytes_if(false, 8, base, 2, 4, 32, 32, true), None);
    }
}

/// `VICTORY_KEEP_BY_LIST` (toggled!, on; rezon 1641cb65, GPL-3.0, ported):
/// what a dynamic descriptor slot views is kept by the list that took the
/// slot, not by the slot.
///
/// A dynamic slot is a list's from when the list takes it until the list's
/// submissions have run, and a list keeps what its commands name until its
/// reset, which comes after its slots are given back. Each slot kept its
/// resource itself instead: a reference taken, the slot's pointer swapped,
/// and the old resource retired (a `Box` and a lock on the recording thread,
/// a `Release` in `bury` on the submitting one), for every slot of every
/// table made afresh: 65.6k slots a frame in run 713 (mission1), 111k in
/// 718 (the house), a few resources each list over and over. Now a list
/// keeps each once (`HostList::keep_once`), asked in the thread's own memory
/// by list and epoch (asking the list per slot cost rezon as much as it
/// saved). Only while a list binds on the thread ([`keep_by_list::keeping`]);
/// a dynamic slot made elsewhere keeps its resource itself, as before. The
/// slot's own pointer is left as it was (what a slot holds is read for title
/// slots only, which are not dynamic).
pub(crate) mod keep_by_list {
    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

    pub(crate) fn on() -> bool {
        crate::toggled!("VICTORY_KEEP_BY_LIST", on)
    }

    thread_local! {
        /// The list that binds on this thread now ([`keeping`]); null: none.
        static KEEPER: std::cell::Cell<*const crate::host::HostList> =
            const { std::cell::Cell::new(std::ptr::null()) };
        /// The resources this thread had a list keep, for one list and epoch
        /// of its: ((the list, its epoch), their addresses).
        // (Hashed by `crate::heap_spans::Quick`, not SipHash: run 861's
        // replay spent 3.7 thread-ms a frame hashing these addresses.)
        static SEEN: std::cell::RefCell<((usize, u64), crate::heap_spans::Set<usize>)> =
            std::cell::RefCell::new(((0, 0), crate::heap_spans::Set::default()));
    }

    /// While it lives, dynamic slots made on this thread have what they view
    /// kept by its list.
    pub(crate) struct Keeping(*const crate::host::HostList);

    /// See [`Keeping`]: `list` is the one whose tables are being made, the
    /// one that takes the dynamic slots.
    pub(crate) fn keeping(list: &crate::host::HostList) -> Keeping {
        Keeping(KEEPER.replace(std::ptr::from_ref(list)))
    }

    impl Drop for Keeping {
        fn drop(&mut self) {
            KEEPER.set(self.0);
        }
    }

    /// Whether a dynamic slot's `resource` is kept by the list binding on
    /// this thread (then the slot keeps nothing of its own).
    pub(super) fn kept(resource: Option<&ID3D12Resource>) -> bool {
        let list = KEEPER.get();
        if list.is_null() || !on() {
            return false;
        }
        if let Some(resource) = resource {
            // SAFETY: set by `keeping` from a list borrowed for as long as
            // its guard lives, on this thread; the guard takes it back.
            let list = unsafe { &*list };
            let key = (std::ptr::from_ref(list) as usize, list.epoch());
            let raw = windows::core::Interface::as_raw(resource) as usize;
            let fresh = SEEN.with(|seen| {
                let mut seen = seen.borrow_mut();
                if seen.0 != key {
                    seen.0 = key;
                    seen.1.clear();
                }
                seen.1.insert(raw)
            });
            let first = fresh && list.keep_once(resource);
            #[cfg(feature = "diagnostics")]
            super::KEEPS[4 + usize::from(first)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            #[cfg(not(feature = "diagnostics"))]
            let _ = first;
        }
        true
    }
}

/// Slot keeps since the last line (diagnostics): into title slots with a
/// resource (0) or none (1), into dynamic slots with one (2) or none (3);
/// kept by their list (4), the list's first of it (5).
#[cfg(feature = "diagnostics")]
static KEEPS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

#[cfg(feature = "diagnostics")]
fn keep_count(dynamic: bool, some: bool) {
    crate::hot_count::add(&KEEPS[usize::from(dynamic) * 2 + usize::from(!some)], 1);
}

/// Table fills' entries by kind (constant, texture, buffer, other) and what
/// their title slot's entry was ([`HostHeap::entry_readiness`]: made for
/// draws, stale, not ready, unmade), since the last line (diagnostics).
#[cfg(feature = "diagnostics")]
static FILL_READY: [std::sync::atomic::AtomicU64; 16] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 16];

/// One table fill's entry of `kind` whose entry was `readiness`.
#[cfg(feature = "diagnostics")]
pub(crate) fn note_fill_ready(kind: usize, readiness: usize) {
    if let Some(c) = FILL_READY.get(kind * 4 + readiness.min(3)) {
        crate::hot_count::add(c, 1);
    }
}

/// With the frame line (diagnostics): slot keeps and retirements per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn keep_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if frames <= 0.0 {
        return;
    }
    static LAST: [std::sync::atomic::AtomicU64; 2] =
        [const { std::sync::atomic::AtomicU64::new(0) }; 2];
    let k: [f64; 6] = std::array::from_fn(|i| KEEPS[i].swap(0, Relaxed) as f64 / frames);
    let r: [f64; 2] = std::array::from_fn(|i| {
        let now = crate::host::RETIREMENTS[i].load(Relaxed);
        now.saturating_sub(LAST[i].swap(now, Relaxed)) as f64 / frames
    });
    let f: [f64; 16] = std::array::from_fn(|i| FILL_READY[i].swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "table fills' entries per frame by their title slot's entry (made for draws / stale / not ready / unmade): \
         constant {:.0}/{:.0}/{:.0}/{:.0}, texture {:.0}/{:.0}/{:.0}/{:.0}, buffer {:.0}/{:.0}/{:.0}/{:.0}, other {:.0}/{:.0}/{:.0}/{:.0}",
        f[0],
        f[1],
        f[2],
        f[3],
        f[4],
        f[5],
        f[6],
        f[7],
        f[8],
        f[9],
        f[10],
        f[11],
        f[12],
        f[13],
        f[14],
        f[15],
    );
    tracing::info!(
        "slot keeps per frame: title slots {:.0} with a resource, {:.0} none; dynamic slots {:.0} with a resource, {:.0} none; kept by their list (VICTORY_KEEP_BY_LIST={}) {:.0}, {:.0} of them the list's first; retired: {:.0} dropped at once, {:.0} waiting for submissions",
        k[0],
        k[1],
        k[2],
        k[3],
        u8::from(keep_by_list::on()),
        k[4],
        k[5],
        r[0],
        r[1],
    );
}

/// Texture budget, stage B (`crate::resource::tex_budget_evict`).
#[cfg(all(test, windows))]
mod budget_tests {
    use super::HostHeap;
    use crate::descriptor::View;

    /// A texture is the budget's to take only if every title slot holding
    /// its host copy is one a draw last read through its table at least the
    /// idle frames ago; the slots that hold it are made null again.
    #[test]
    fn gpu_the_budget_takes_only_textures_held_by_tables_unread_for_long() {
        if crate::host::host().is_none() {
            return; // no host GPU here
        }
        let Some(heap) = HostHeap::new(false, 64) else {
            return;
        };
        let texture = crate::resource::test_texture(4, 4);
        let view = View::Shader(texture as usize, None);
        heap.make_at(1, &view);
        heap.make_at(2, &view);
        let raw = crate::resource::host_copy(texture)
            .map(|h| windows::core::Interface::as_raw(&h.texture) as usize)
            .expect("its host copy");
        let wanted: std::collections::HashSet<usize> = [raw].into();
        let found = |frame: u64| {
            let mut found = std::collections::HashMap::new();
            heap.budget_holders(&wanted, frame, 50, &mut found);
            found.get(&raw).copied()
        };
        let frame = crate::frame::current();
        // Slot 2 was never read through a table: not the budget's.
        heap.texture_slot_tabled(1, true);
        assert_eq!(found(frame + 100), Some((4, 2)));
        heap.texture_slot_tabled(2, true);
        // Both tables' now, read lately: not yet; long unread: taken.
        assert_eq!(found(frame + 10), Some((3, 2)));
        assert_eq!(found(frame + 100), Some((0, 2)));
    }
}
