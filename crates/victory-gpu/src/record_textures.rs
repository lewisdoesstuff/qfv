//! Stage 2b-1 (`VICTORY_RECORD_TEXTURES=1`, with `VICTORY_RECORD_BUFFERS=1`
//! and without `VICTORY_SLOT_VIEW`; gpu/stage2b-design.md §3, §12): shader
//! views of textures are host heap entries by content ([`crate::entries2b`]),
//! and the record the title's create call gets holds the entry's index in
//! dword 3. Translated shaders read the view at
//! `ResourceDescriptorHeap[base + dw3]`, `base` the dword at
//! [`RECORD_TEXTURES_AT`] of the heap's strides buffer.
//!
//! - Each shader-visible host view heap gets a run of [`RANGE`] dynamic
//!   slots once ([`ready`], beside `crate::record_windows`'), its first
//!   [`RECORD_TEXTURE_NULLS`] null views by SRV dimension, and the run's
//!   first slot at [`RECORD_TEXTURES_AT`].
//! - An entry's descriptor is written once, when the entry is made, in
//!   every ready heap; a heap made ready later gets every live entry.
//! - Retiring makes the slot a null view of its kind at once; the index
//!   waits out the submission current then plus `entries2b::HOLD` frames.
//! - Views of buffers, typed or not, unordered views and samplers are not
//!   entries (dword 3 zero): 2a reads buffers by the inline fields, typed
//!   buffers are a later piece, and tables that hold a write stay filled.
//! - A placed texture view whose descriptor cannot be made yet (its memory
//!   not mapped, say) still gets its index, a null slot, and is made again
//!   when memory at its start is remapped ([`remapped`]): the title writes
//!   no descriptor when it maps pages, and its record holds the index for
//!   good. A remap retires nothing: the view names the address, and what
//!   is mapped there is the contents' business (the known-write feed), as
//!   on the console.
//! - Host copies stay made on use (piece 2): a texture without its copy
//!   gets a null entry, made when the copy is ([`at_submission`], before
//!   the next submission runs). The copy is made by the walk's read today,
//!   and by the card's mark ([`used`], `crate::draw_log`) once the walk's
//!   texture part goes: the first read of such a texture is then null for
//!   a submission or two. Entries of placed textures whose first level
//!   with memory moved (levels on demand) are made again there too.
//!
//! shortcut: nothing tells the host that the title freed memory a placed
//! texture lay in (`inplace::title_memory_freeing` is the remap's), so
//! placed entries retire only when another texture's view is made at
//! their start; the table's counts say whether that holds.
//! shortcut: a moved first level is followed for placed textures only, as
//! the old path's slots (`descriptor::host::levels_changed`).

use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{
    AtomicBool, AtomicU64, Ordering::Acquire, Ordering::Relaxed, Ordering::Release,
};
use std::sync::{Mutex, OnceLock};

use victory_shader::emit::{RECORD_TEXTURE_NULLS, RECORD_TEXTURES_AT};

use crate::descriptor::View;
use crate::descriptor::host::HostHeap;
use crate::entries2b::{Entries, Key, Slots};

/// The most dynamic slots a host view heap gives the entries ([`range`]:
/// what it gives now). Run 786: ~39k live viewed textures at the house;
/// run 836: 64k full, 118k made and 52k retired in six minutes (entries are
/// views, not textures).
pub(crate) const RANGE: u32 = 1 << 17;

/// The slots each heap gives the entries now: `VICTORY_RECORD_TEXTURES_SLOTS`
/// (16 to [`RANGE`]), 2^14 by default. The host view heap is capped at
/// 1,000,000 on NVIDIA (737k mirrored title slots and the 2^18 dynamic
/// reserve), and per-draw tables past the cap already fill the reserve at
/// peaks: run 842's 2^17 run left 7.9k table fills a frame refused, 25-63
/// thread-ms a frame searching, and ~1.8k indirect draws a frame dropped
/// (run 834, no run: none). Entries get room when the translator reads
/// dword 3 and past-cap texture tables need no fill.
pub(crate) fn range() -> u32 {
    static R: OnceLock<u32> = OnceLock::new();
    *R.get_or_init(|| {
        // `VICTORY_FILL_INDEX`: the processor-only heap's entries.
        if crate::descriptor::host::fill_index::launch_on() {
            return crate::descriptor::host::fill_index::CAP;
        }
        std::env::var("VICTORY_RECORD_TEXTURES_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map_or(1 << 14, |n| n.clamp(RECORD_TEXTURE_NULLS + 16, RANGE))
    })
}

/// Whether texture views are entries (read once; no slot view table,
/// whose heap sync stamps dword 3 itself). Records are then written whole
/// (32 bytes) with or without 2a's `VICTORY_RECORD_BUFFERS`.
pub(crate) fn on() -> bool {
    if crate::descriptor::host::fill_index::forced() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var_os("VICTORY_RECORD_TEXTURES").is_some_and(|v| v != "0")
            || crate::descriptor::host::fill_index::launch_on();
        if !asked {
            return false;
        }
        if victory_shader::emit::slot_view_on() {
            tracing::warn!("VICTORY_RECORD_TEXTURES needs no VICTORY_SLOT_VIEW: off");
            return false;
        }
        true
    })
}

/// Whether the entries are made into the processor-only heap of
/// `VICTORY_FILL_INDEX` (T1) and not into runs of the shader-visible heaps.
pub(crate) fn cpu_mode() -> bool {
    on() && crate::descriptor::host::fill_index::launch_on()
}

/// Whether the entries are the card's to read (stage 2b's runs, the heap
/// image and the draw log), not T1's.
pub(crate) fn cards() -> bool {
    on() && !crate::descriptor::host::fill_index::launch_on()
}

/// T1's entry `index` made of `view` (true without T1).
fn cpu_put(index: u32, view: &View) -> bool {
    !cpu_mode() || crate::descriptor::host::fill_index::put(index, view)
}

/// T1's entry `index` null.
fn cpu_null(index: u32) {
    if cpu_mode() {
        crate::descriptor::host::fill_index::null(index);
    }
}

struct State {
    entries: Entries,
    /// Per index, the view it holds: for heaps made ready later, and for
    /// the null of its kind when it retires.
    views: Vec<Option<View>>,
    /// The ready heaps (by id) and their run's first slot.
    bases: HashMap<u64, u32>,
    /// Placed entries whose descriptor could not be made, by start.
    pending: BTreeMap<u64, Vec<u32>>,
    waiting: Waiting,
}

/// Entries of textures whose host copy is not made yet (made on use, as
/// the walk does: run 786 has ~29k small viewed textures, 1.1 GB, that
/// making every host copy at its first view would place on a nearly full
/// card): null until the copy is made ([`at_submission`]).
#[derive(Default)]
struct Waiting {
    by_resource: HashMap<usize, Vec<u32>>,
    of: HashMap<u32, usize>,
}

impl Waiting {
    fn add(&mut self, resource: usize, index: u32) {
        self.by_resource.entry(resource).or_default().push(index);
        self.of.insert(index, resource);
    }

    fn drop_index(&mut self, index: u32) {
        let Some(r) = self.of.remove(&index) else {
            return;
        };
        if let Some(there) = self.by_resource.get_mut(&r) {
            there.retain(|&i| i != index);
            if there.is_empty() {
                self.by_resource.remove(&r);
            }
        }
    }
}

/// The title texture `view` shows (a placed one's made now if it is not).
fn title_texture(view: &View) -> Option<usize> {
    match view {
        View::Shader(r, _) => Some(*r),
        // (T1's unordered texture views.)
        View::Unordered(r, 0, _) => Some(*r),
        View::Placed(false, ..) => match crate::descriptor::host::placed_texture(view)? {
            View::Shader(r, _) => Some(r),
            _ => None,
        },
        _ => None,
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Since the start, for the line: views given no index (not a texture
/// view, refused), placed entries left null to make later, of those made
/// by a remap, entries left null for their host copy, of those made when
/// it was, entries made again for a moved first level, views replaced by
/// one of another mip range (retired after the hold), and of those retired.
static PASSED: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// Since the last submission: textures whose first level with memory
/// moved, by placed start (`descriptor::host::levels_changed`).
static RESHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    match STATE.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let waited = std::time::Instant::now();
            let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
            LOCK_WAITS[0].fetch_add(1, Relaxed);
            LOCK_WAITS[1].fetch_add(waited.elapsed().as_nanos() as u64, Relaxed);
            guard
        }
    }
}

/// Since the last line: takings of the entries' lock that waited for it,
/// and the nanoseconds waited; [`index_for`] calls answered without it
/// (the thread's own note of a live entry, [`KEYED`]), and with it; of
/// those with it, buffer views (of a title buffer); and placed buffer
/// views given no entry ([`placed_buffers`]).
pub(crate) static LOCK_WAITS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Whether views of placed buffer memory are entries
/// (`VICTORY_FILL_PLACED_BUFFERS=1`; read once).
fn placed_buffers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FILL_PLACED_BUFFERS").is_some_and(|v| v == "1"))
}

/// The counts of [`LOCK_WAITS`] since the last call, taken.
pub(crate) fn lock_waits() -> [u64; 6] {
    LOCK_WAITS.each_ref().map(|c| c.swap(0, Relaxed))
}

/// Per entry, the hash of the key it is live under (0: none): set when the
/// entry is made for a key, cleared when it retires. A thread's note of a
/// key's entry ([`NOTED`]) holds while the hash is still the key's, so a
/// view made again by content (most of the ~70k records a frame) is given
/// its index with no lock.
static KEYED: [AtomicU64; crate::descriptor::host::fill_index::CAP as usize] =
    [const { AtomicU64::new(0) }; crate::descriptor::host::fill_index::CAP as usize];

thread_local! {
    /// This thread's notes of keys' entries (emptied when full).
    static NOTED: std::cell::RefCell<HashMap<Key, u32>> = std::cell::RefCell::new(HashMap::new());
}

/// `key`'s hash for [`KEYED`] (never 0).
fn key_hash(key: &Key) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    key.hash(&mut h);
    h.finish() | 1
}

/// Counts an [`index_for`] answered from the thread's notes
/// (`LOCK_WAITS[2]`). Wave 12B (`VICTORY_VK_RECORD_OPT`, on unless `0`):
/// added 64 at a time from each thread's count (the title's view-making
/// threads all added to that one line, ~70k times a frame), not one at a
/// time.
fn count_noted() {
    if !crate::toggled!("VICTORY_VK_RECORD_OPT", on) {
        LOCK_WAITS[2].fetch_add(1, Relaxed);
        return;
    }
    thread_local! {
        static HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }
    let n = HERE
        .try_with(|h| {
            let n = h.get() + 1;
            h.set(if n >= 64 { 0 } else { n });
            if n >= 64 { n } else { 0 }
        })
        .unwrap_or(1);
    if n != 0 {
        LOCK_WAITS[2].fetch_add(n, Relaxed);
    }
}

/// The live entry of `key` this thread noted, if its entry is still the
/// key's.
fn noted(key: &Key) -> Option<u32> {
    let index = NOTED.with_borrow(|n| n.get(key).copied())?;
    (KEYED.get(index as usize)?.load(Acquire) == key_hash(key)).then_some(index)
}

fn note(key: Key, index: u32) {
    NOTED.with_borrow_mut(|n| {
        if n.len() >= 1 << 14 {
            n.clear();
        }
        n.insert(key, index);
    });
}

/// `f` on the state, made at first use, with the submission and frame
/// current now.
fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut guard = state();
    let state = guard.get_or_insert_with(|| State {
        entries: Entries::new(RECORD_TEXTURE_NULLS, range()),
        views: Vec::new(),
        bases: HashMap::new(),
        pending: BTreeMap::new(),
        waiting: Waiting::default(),
    });
    state.entries.advance(
        crate::host::started(),
        crate::host::finished(),
        crate::queue::frames_presented(),
    );
    // Views the title replaced with another mip range, due now.
    if state.entries.any_later() {
        let mut slots = Made {
            view: None,
            views: &mut state.views,
            bases: &state.bases,
            pending: &mut state.pending,
            waiting: &mut state.waiting,
        };
        let n = state.entries.retire_due(&mut slots);
        PASSED[8].fetch_add(n as u64, Relaxed);
    }
    let r = f(state);
    ANY_PENDING.store(!state.pending.is_empty(), Relaxed);
    r
}

/// Whether any entry waits for a remap ([`remapped`] takes no lock without).
static ANY_PENDING: AtomicBool = AtomicBool::new(false);

/// The words of a view hashed, for its key.
fn hash(words: &[u32]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    words.hash(&mut h);
    h.finish()
}

/// `view`'s key if it is a shader view of a texture.
fn key(view: &View) -> Option<Key> {
    const BUFFER: u32 = 1;
    match view {
        // `VICTORY_FILL_BUFFERS`: shader views of buffers too (T1).
        View::Shader(resource, Some(desc))
            if crate::descriptor::host::fill_index::buffers_on()
                && crate::descriptor::host::fill_index::is_buffer_entry(view) =>
        {
            Some(Key::Resource(*resource, hash(desc) | 1))
        }
        // Views of placed buffer memory (the ring, per-frame memory) start
        // elsewhere every frame: new keys that never come back, each made
        // under the entries' lock (run 919: the thread's note hit ~10% of
        // 12-16k records a frame, 40-46 ms of lock waits). Not entries
        // unless `VICTORY_FILL_PLACED_BUFFERS=1`.
        View::Placed(false, resource, desc)
            if resource[0] == BUFFER
                && crate::descriptor::host::fill_index::buffers_on()
                && placed_buffers() =>
        {
            let start = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            Some(Key::Placed(start, hash(resource), hash(desc)))
        }
        View::Shader(resource, desc) => {
            let r = *resource as crate::object::This;
            if crate::resource::buffer_bytes(r).is_some() || desc.is_some_and(|d| d[1] == BUFFER) {
                return None;
            }
            // (Bit 1 clear: a shader view; set: an unordered one.)
            Some(Key::Resource(
                *resource,
                desc.map_or(0, |d| hash(&d) & !2 | 1),
            ))
        }
        // T1 (`cpu_mode`): unordered views of textures are entries too (run
        // 904: 8k fills a frame made as before for want of one).
        View::Unordered(resource, 0, desc) if cpu_mode() => {
            let r = *resource as crate::object::This;
            if crate::resource::buffer_bytes(r).is_some() || desc.is_some_and(|d| d[1] == BUFFER) {
                return None;
            }
            Some(Key::Resource(*resource, desc.map_or(2, |d| hash(&d) | 3)))
        }
        View::Placed(false, resource, desc) if resource[0] != BUFFER => {
            let start = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            // As `resource::texture_at`'s key: words 1 and 13 are the
            // layout's filler, not part of the texture.
            let mut texture = *resource;
            texture[1] = 0;
            texture[13] = 0;
            let mut words = [0u32; 14];
            words[..10].copy_from_slice(&desc[..10]);
            words[10..].copy_from_slice(&desc[12..]);
            Some(Key::Placed(start, hash(&texture), hash(&words)))
        }
        _ => None,
    }
}

/// The caller's side of the table: descriptors in every ready heap.
struct Made<'a> {
    /// The view an index is made for (none when only retiring).
    view: Option<&'a View>,
    views: &'a mut Vec<Option<View>>,
    bases: &'a HashMap<u64, u32>,
    pending: &'a mut BTreeMap<u64, Vec<u32>>,
    waiting: &'a mut Waiting,
}

impl Made<'_> {
    fn each(&self, mut f: impl FnMut(&HostHeap, u32)) {
        crate::descriptor::each_host_view_heap(|heap| {
            if let Some(&base) = self.bases.get(&heap.id) {
                f(heap, base);
            }
        });
    }
}

impl Slots for Made<'_> {
    fn make(&mut self, index: u32, key: &Key) -> bool {
        let Some(view) = self.view else {
            return false;
        };
        if let Some(k) = KEYED.get(index as usize) {
            k.store(key_hash(key), Release);
        }
        let at = index as usize;
        if self.views.len() <= at {
            self.views.resize(at + 1, None);
        }
        // A texture without its host copy: null until the copy is made
        // (on use; making the descriptor would make the copy).
        if let Some(r) = title_texture(view)
            && crate::resource::host_waits(r as crate::object::This)
        {
            self.each(|heap, base| heap.null_view_at(base + index, view));
            cpu_null(index);
            self.waiting.add(r, index);
            self.views[at] = Some(view.clone());
            PASSED[4].fetch_add(1, Relaxed);
            return true;
        }
        // No heap ready yet: made in each as it becomes ready.
        let mut made = true;
        self.each(|heap, base| made &= heap.view_at(base + index, view));
        made &= cpu_put(index, view);
        if !made {
            self.each(|heap, base| heap.null_view_at(base + index, view));
            cpu_null(index);
            // A buffer view whose host copy is not found yet: its index
            // all the same, made at a fill once the copies' tables changed
            // (`fill_index`).
            if crate::descriptor::host::fill_index::is_buffer_entry(view) {
                self.views[at] = Some(view.clone());
                return true;
            }
            // A placed texture: null until a remap there makes it.
            let &Key::Placed(start, ..) = key else {
                return false;
            };
            self.pending.entry(start).or_default().push(index);
            PASSED[2].fetch_add(1, Relaxed);
        }
        self.views[at] = Some(view.clone());
        true
    }

    fn null(&mut self, index: u32, key: &Key) {
        if let Some(k) = KEYED.get(index as usize) {
            k.store(0, Release);
        }
        cpu_null(index);
        self.waiting.drop_index(index);
        if let &Key::Placed(start, ..) = key
            && let Some(there) = self.pending.get_mut(&start)
        {
            there.retain(|&i| i != index);
            if there.is_empty() {
                self.pending.remove(&start);
            }
        }
        let Some(view) = self.views.get_mut(index as usize).and_then(Option::take) else {
            return;
        };
        self.each(|heap, base| heap.null_view_at(base + index, &view));
    }
}

/// The index for `view`'s record (dword 3): its entry's, made if new; 0
/// (null) for views that are not entries or could not be made.
pub(crate) fn index_for(view: &View) -> u32 {
    if !on() {
        return 0;
    }
    let Some(key) = key(view) else {
        PASSED[0].fetch_add(1, Relaxed);
        if matches!(view, View::Placed(false, r, _) if r[0] == 1)
            && crate::descriptor::host::fill_index::buffers_on()
        {
            LOCK_WAITS[5].fetch_add(1, Relaxed);
        }
        return 0;
    };
    // A view made before by content, its entry still live: no lock.
    if let Some(index) = noted(&key) {
        count_noted();
        return index;
    }
    LOCK_WAITS[3].fetch_add(1, Relaxed);
    if crate::descriptor::host::fill_index::is_buffer_entry(view) {
        LOCK_WAITS[4].fetch_add(1, Relaxed);
    }
    let noted_key = key;
    let index = with(|s| {
        if check_on() {
            beside(s, &key, view);
        }
        let old = replaced(s, &key, view);
        let mut slots = Made {
            view: Some(view),
            views: &mut s.views,
            bases: &s.bases,
            pending: &mut s.pending,
            waiting: &mut s.waiting,
        };
        let index = s.entries.index(key, &mut slots);
        if index.is_some() {
            for k in old {
                s.entries.retire_later(k);
                PASSED[7].fetch_add(1, Relaxed);
            }
        }
        index
    });
    if let Some(index) = index
        && KEYED
            .get(index as usize)
            .is_some_and(|k| k.load(Acquire) == key_hash(&noted_key))
    {
        note(noted_key, index);
    }
    index.unwrap_or_else(|| {
        PASSED[1].fetch_add(1, Relaxed);
        0
    })
}

/// The view words that only say which levels a view of a placed texture
/// shows: most detailed level, level count, and the LOD clamp (words 4, 5
/// and 7 of a 2D view; run 838: the title moves them as levels stream in,
/// 50.7k new views beside live ones of the same texture, up to 4).
const LEVEL_WORDS: [usize; 3] = [4, 5, 7];

/// Views of one placed texture that differ only in [`LEVEL_WORDS`] kept
/// live at once. Run 842 retired every older one as replaced and the title
/// made them again (made 148k to 245k, found 140k to 59k): it reads two or
/// three level ranges of a texture side by side (run 838: up to 4 beside a
/// new one). Past this many, the oldest go.
const LEVEL_VIEWS_MOST: usize = 6;

/// The live views at `key`'s start of the same texture that `view` (new)
/// differs from only in [`LEVEL_WORDS`], oldest first, past
/// [`LEVEL_VIEWS_MOST`] with the new one. They retire
/// [`entries2b::HOLD`](crate::entries2b::HOLD) frames on, not at once:
/// tables filled this frame may hold their records still.
fn replaced(s: &State, key: &Key, view: &View) -> Vec<Key> {
    if crate::descriptor::host::fill_index::is_buffer_entry(view) {
        return buffers_replaced(s, key);
    }
    let &Key::Placed(start, texture, _) = key else {
        return Vec::new();
    };
    let View::Placed(false, _, words) = view else {
        return Vec::new();
    };
    if s.entries.find(key).is_some() {
        return Vec::new();
    }
    let mut same = s
        .entries
        .at_start(start)
        .into_iter()
        .filter_map(|i| s.views.get(i as usize)?.as_ref())
        .filter_map(|v| {
            let View::Placed(false, _, old) = v else {
                return None;
            };
            let k = key_of(v)?;
            let Key::Placed(_, t, _) = k else {
                return None;
            };
            let same =
                t == texture && (0..16).all(|w| LEVEL_WORDS.contains(&w) || old[w] == words[w]);
            same.then_some(k)
        })
        .collect::<Vec<Key>>();
    // Oldest first (the order they were made in); the newest stay beside
    // the new one.
    let keep = LEVEL_VIEWS_MOST - 1;
    let over = same.len().saturating_sub(keep);
    same.truncate(over);
    same
}

/// Buffer views (`VICTORY_FILL_BUFFERS`) of one buffer, or at one placed
/// start, kept live at once: the ring's typed views are 300-600 new a
/// frame (run 784), at other offsets of the same memory, and nothing else
/// would retire them. Past this many, the oldest go (after the hold).
const BUFFER_VIEWS_MOST: usize = 64;

/// The live buffer views of `key`'s buffer or start, oldest first, past
/// [`BUFFER_VIEWS_MOST`] with the new one (none if `key` is live).
fn buffers_replaced(s: &State, key: &Key) -> Vec<Key> {
    if s.entries.find(key).is_some() {
        return Vec::new();
    }
    let there = match *key {
        Key::Placed(start, ..) => s.entries.at_start(start),
        Key::Resource(resource, _) => s.entries.at_resource(resource),
    };
    let mut same: Vec<Key> = there
        .into_iter()
        .filter_map(|i| s.views.get(i as usize)?.as_ref())
        .filter(|v| crate::descriptor::host::fill_index::is_buffer_entry(v))
        .filter_map(key_of)
        .collect();
    let over = same.len().saturating_sub(BUFFER_VIEWS_MOST - 1);
    same.truncate(over);
    same
}

/// A buffer entry's host copy moved (`fill_index`): its descriptor made
/// again from the view it holds. False if it holds none or could not be.
pub(crate) fn remake(index: u32) -> bool {
    if !cpu_mode() {
        return false;
    }
    with(|s| {
        let Some(view) = s.views.get(index as usize).cloned().flatten() else {
            return false;
        };
        cpu_put(index, &view)
    })
}

/// `VICTORY_DRAW_LOG_CHECK` (run 836: entries grew to the cap): a new
/// placed entry beside live ones of the same texture at the same start is
/// counted, and the first few are logged with the view words that differ
/// (a moving LOD clamp, say, would make one entry per step that nothing
/// retires).
fn beside(s: &State, key: &Key, view: &View) {
    let &Key::Placed(start, texture, _) = key else {
        return;
    };
    if s.entries.find(key).is_some() {
        return;
    }
    let View::Placed(_, _, words) = view else {
        return;
    };
    let others: Vec<&View> = s
        .entries
        .at_start(start)
        .into_iter()
        .filter_map(|i| s.views.get(i as usize)?.as_ref())
        .filter(|v| match (key_of(v), texture) {
            (Some(Key::Placed(_, t, _)), want) => t == want,
            _ => false,
        })
        .collect();
    if others.is_empty() {
        return;
    }
    let n = BESIDE.fetch_add(1, Relaxed);
    BESIDE_MOST.fetch_max(others.len() as u64, Relaxed);
    if n < 24 {
        let View::Placed(_, _, old) = others[others.len() - 1] else {
            return;
        };
        let differ: Vec<(usize, u32, u32)> = (0..16)
            .filter(|&k| old[k] != words[k])
            .map(|k| (k, old[k], words[k]))
            .collect();
        tracing::info!(
            start = format_args!("{start:#x}"),
            live_beside = others.len(),
            differ = ?differ,
            "VICTORY_DRAW_LOG_CHECK: a new view of a placed texture beside live ones (word, old, new)"
        );
    }
}

/// [`beside`]'s counts since the start: new placed entries beside live
/// ones of the same texture, and the most live beside one.
pub(crate) static BESIDE: AtomicU64 = AtomicU64::new(0);
pub(crate) static BESIDE_MOST: AtomicU64 = AtomicU64::new(0);

/// Views replaced by one of another mip range, and of those retired.
pub(crate) fn replaced_counts() -> [u64; 2] {
    [PASSED[7].load(Relaxed), PASSED[8].load(Relaxed)]
}

fn key_of(view: &View) -> Option<Key> {
    key(view)
}

/// The title released `resource`: its views' entries retire.
pub(crate) fn released(resource: usize) {
    if !on() {
        return;
    }
    with(|s| {
        let mut slots = Made {
            view: None,
            views: &mut s.views,
            bases: &s.bases,
            pending: &mut s.pending,
            waiting: &mut s.waiting,
        };
        s.entries.released(resource, &mut slots);
    });
}

/// `[at, at + len)` shows other memory now: placed entries starting there
/// that were left null are made again.
pub(crate) fn remapped(at: u64, len: u64) {
    if !on() || !ANY_PENDING.load(Relaxed) {
        return;
    }
    with(|s| {
        let starts: Vec<u64> = s
            .pending
            .range(at..at.saturating_add(len))
            .map(|(&start, _)| start)
            .collect();
        for start in starts {
            let Some(indices) = s.pending.remove(&start) else {
                continue;
            };
            let mut still = Vec::new();
            for index in indices {
                let Some(view) = s.views.get(index as usize).and_then(Option::as_ref) else {
                    continue;
                };
                let mut made = true;
                crate::descriptor::each_host_view_heap(|heap| {
                    if let Some(&base) = s.bases.get(&heap.id) {
                        made &= heap.view_at(base + index, view);
                    }
                });
                made &= cpu_put(index, view);
                if made {
                    PASSED[3].fetch_add(1, Relaxed);
                } else {
                    crate::descriptor::each_host_view_heap(|heap| {
                        if let Some(&base) = s.bases.get(&heap.id) {
                            heap.null_view_at(base + index, view);
                        }
                    });
                    cpu_null(index);
                    still.push(index);
                }
            }
            if !still.is_empty() {
                s.pending.insert(start, still);
            }
        }
    });
}

/// The first level with memory of the placed texture at `start` moved
/// (`crate::tiles`): its entries are made again at the next submission.
pub(crate) fn reshown(start: u64) {
    if on() {
        RESHOWN
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(start);
    }
}

/// Before a submission runs, on the thread that submits
/// (`descriptor::make_waiting`): entries of textures whose host copy was
/// made since (`made`), and of placed textures whose first shown level
/// moved, get their descriptor.
///
/// shortcut: a moved level rewrites a live entry's descriptor in place,
/// which earlier submissions still in flight may read (the old path's
/// slots did the same).
pub(crate) fn at_submission(made: &[usize]) {
    if !on() {
        return;
    }
    if check_on() {
        mapped_line();
    }
    let starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
    if made.is_empty() && starts.is_empty() {
        return;
    }
    with(|s| {
        let make = |s: &State, index: u32, view: &View| {
            let mut ok = true;
            crate::descriptor::each_host_view_heap(|heap| {
                if let Some(&base) = s.bases.get(&heap.id) {
                    ok &= heap.view_at(base + index, view);
                }
            });
            ok &= cpu_put(index, view);
            if !ok {
                crate::descriptor::each_host_view_heap(|heap| {
                    if let Some(&base) = s.bases.get(&heap.id) {
                        heap.null_view_at(base + index, view);
                    }
                });
                cpu_null(index);
            }
        };
        for &r in made {
            let Some(indices) = s.waiting.by_resource.remove(&r) else {
                continue;
            };
            for index in indices {
                s.waiting.of.remove(&index);
                let Some(view) = s.views.get(index as usize).cloned().flatten() else {
                    continue;
                };
                // Only if the index still shows that texture.
                if title_texture(&view) == Some(r) {
                    make(s, index, &view);
                    PASSED[5].fetch_add(1, Relaxed);
                }
            }
        }
        for start in starts {
            for index in s.entries.at_start(start) {
                if s.waiting.of.contains_key(&index) {
                    continue;
                }
                let Some(view) = s.views.get(index as usize).cloned().flatten() else {
                    continue;
                };
                make(s, index, &view);
                PASSED[6].fetch_add(1, Relaxed);
            }
        }
    });
}

/// `VICTORY_DRAW_LOG_CHECK`, every ten seconds (Mythos, 2b-2's rule 1:
/// does uploading by write, marked or not, fit under the card's line?):
/// the distinct title textures under live entries, their layout bytes,
/// and the bytes of their memory the title has mapped, beside the card's
/// budget and use.
fn mapped_line() {
    static AT_MS: AtomicU64 = AtomicU64::new(0);
    let ms = crate::host::now_ms();
    let last = AT_MS.load(Relaxed);
    if ms < last + 10_000 || AT_MS.compare_exchange(last, ms, Relaxed, Relaxed).is_err() {
        return;
    }
    // The textures, under the lock; their memory, outside it.
    let mut textures: Vec<usize> = {
        let guard = state();
        let Some(s) = guard.as_ref() else {
            return;
        };
        s.views
            .iter()
            .flatten()
            .filter_map(|v| match v {
                View::Shader(r, _) => Some(*r),
                View::Placed(false, resource, desc) => {
                    let start = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    crate::resource::texture_at(start, resource).map(|r| r as usize)
                }
                _ => None,
            })
            .collect()
    };
    textures.sort_unstable();
    textures.dedup();
    let (mut layout, mut mapped, mut outside, mut waiting) = (0u64, 0u64, 0u64, 0u64);
    for &r in &textures {
        let this = r as crate::object::This;
        let Some((at, len)) = crate::resource::texture_span(this) else {
            continue;
        };
        layout += len;
        let there: usize = crate::inplace::physical_runs(at, len as usize)
            .iter()
            .map(|run| run.2)
            .sum();
        // No view over any of it: the title's own private memory (all
        // there, as far as this line goes; asking Windows per texture
        // would take a millisecond each).
        if there == 0 {
            outside += len;
        }
        mapped += there as u64;
        if crate::resource::host_waits(this) {
            waiting += 1;
        }
    }
    let card = crate::host::host().and_then(|h| h.video_memory());
    tracing::info!(
        textures = textures.len(),
        layout_mb = layout >> 20,
        mapped_in_views_mb = mapped >> 20,
        outside_views_mb = outside >> 20,
        no_host_copy = waiting,
        // Host texture copies on the card: those with memory of their own,
        // and the tiles given to those made level by level.
        host_copies_mb = crate::resource::KINDS[1].load(Relaxed) >> 20,
        host_tiles_mb = crate::tiles::given_total() >> 20,
        card_budget_mb = card.map(|c| c[0] >> 20),
        card_used_mb = card.map(|c| c[1] >> 20),
        "VICTORY_DRAW_LOG_CHECK: title-mapped bytes under live texture views"
    );
}

/// Makes `heap`'s run if it is not yet (once per heap): the nulls, every
/// live entry, and the base in its strides buffer.
pub(crate) fn ready(heap: &HostHeap) {
    // (T1's entries are in their processor-only heap.)
    if !cards() {
        return;
    }
    with(|s| {
        if s.bases.contains_key(&heap.id) {
            return;
        }
        let Some(base) = heap.dynamic(range()) else {
            tracing::warn!(
                "VICTORY_RECORD_TEXTURES: no dynamic slots for the entries; this heap's textures read null"
            );
            return;
        };
        for d in 0..RECORD_TEXTURE_NULLS {
            // 0 and the dimensions past 10 read as 2D.
            heap.null_srv_at(base + d, if (1..=10).contains(&d) { d } else { 4 });
        }
        let mut live = 0u32;
        for (i, view) in s.views.iter().enumerate() {
            if let Some(view) = view {
                // (A waiting entry stays null: its descriptor would make
                // the copy.)
                if s.waiting.of.contains_key(&(i as u32)) || !heap.view_at(base + i as u32, view) {
                    heap.null_view_at(base + i as u32, view);
                }
                live += 1;
            }
        }
        // (Kept even without a strides buffer, so the run is not reserved
        // again at the next bind.)
        s.bases.insert(heap.id, base);
        if !heap.strides_write(RECORD_TEXTURES_AT, &[base]) {
            tracing::warn!("VICTORY_RECORD_TEXTURES: a view heap without a strides buffer");
            return;
        }
        tracing::info!(
            base,
            live,
            "VICTORY_RECORD_TEXTURES: a view heap's entries made"
        );
    });
}

/// Per entry, the frame the card last marked it used
/// (`crate::draw_log`'s pass), and with `VICTORY_DRAW_LOG_CHECK=1` the
/// frame the walk last made its texture readable.
struct Frames {
    used: Vec<u64>,
    walked: Vec<u64>,
    /// The frame the check last looked up to, and when (ms).
    checked: u64,
    at_ms: u64,
}

static FRAMES: Mutex<Frames> = Mutex::new(Frames {
    used: Vec::new(),
    walked: Vec::new(),
    checked: 0,
    at_ms: 0,
});

/// Since the start: entries marked used; with the check, entries the walk
/// made readable, and of those, ones the card had not marked within
/// [`CHECK_LAG`] frames (the log missed a read: 0 before the walk can go);
/// host copies made because the card read a waiting entry; with the
/// fillers' hooks, entries the card read that no filler copied, and the
/// other way round.
pub(crate) static USE_COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Frames a mark may come after the walk (the pass's read-back is taken
/// at a later submission).
const CHECK_LAG: u64 = 3;

fn frames() -> std::sync::MutexGuard<'static, Frames> {
    FRAMES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the walk's reads are checked against the card's marks.
pub(crate) fn check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && std::env::var_os("VICTORY_DRAW_LOG_CHECK").is_some_and(|v| v != "0"))
}

/// The card marked `entries` used in submission `_submission` (its fence
/// passed now).
pub(crate) fn used(entries: &[u32], _submission: u64) {
    if entries.is_empty() {
        return;
    }
    USE_COUNTS[0].fetch_add(entries.len() as u64, Relaxed);
    // Entries the card read null for want of a host copy: their copies are
    // made now, and their descriptors at the next submission.
    let wanted: Vec<usize> = state().as_ref().map_or_else(Vec::new, |s| {
        entries
            .iter()
            .filter_map(|e| s.waiting.of.get(e).copied())
            .collect()
    });
    for r in wanted {
        USE_COUNTS[3].fetch_add(1, Relaxed);
        let _ = crate::resource::host_copy(r as crate::object::This);
    }
    let frame = crate::queue::frames_presented();
    let mut f = frames();
    for &e in entries {
        let at = e as usize;
        if f.used.len() <= at {
            f.used.resize(at + 1, 0);
        }
        f.used[at] = frame;
    }
    if check_on() {
        check(&mut f, frame);
    }
}

/// `VICTORY_DRAW_LOG_CHECK`: the walk made `view` readable for a draw.
pub(crate) fn walked(view: &View) {
    if !check_on() {
        return;
    }
    let Some(key) = key(view) else {
        return;
    };
    let Some(index) = state().as_ref().and_then(|s| s.entries.find(&key)) else {
        return;
    };
    USE_COUNTS[1].fetch_add(1, Relaxed);
    let frame = crate::queue::frames_presented();
    let mut f = frames();
    let at = index as usize;
    if f.walked.len() <= at {
        f.walked.resize(at + 1, 0);
    }
    f.walked[at] = frame;
}

/// Every two seconds: entries the walk read in frames up to `now -
/// CHECK_LAG` that the card has not marked since, counted and the first
/// few logged.
fn check(f: &mut Frames, now: u64) {
    let ms = crate::host::now_ms();
    if ms < f.at_ms + 2000 || now <= CHECK_LAG {
        return;
    }
    f.at_ms = ms;
    let upto = now - CHECK_LAG;
    let from = f.checked;
    f.checked = upto;
    let mut missed = 0u64;
    let mut first = Vec::new();
    for (i, &w) in f.walked.iter().enumerate() {
        if w <= from || w > upto {
            continue;
        }
        if f.used.get(i).copied().unwrap_or(0) < w {
            missed += 1;
            if first.len() < 8 {
                first.push(i);
            }
        }
    }
    USE_COUNTS[2].fetch_add(missed, Relaxed);
    // With the fillers' hooks (`crate::fill_marks`): entries the card read
    // that no filler copied in the frames around (the hooks' gap: tables
    // filled some other way), and entries copied that the card did not
    // read (tables never drawn, or culled).
    let (mut pass_only, mut hook_only) = (0u64, 0u64);
    if crate::fill_marks::any() {
        let lo = from.saturating_sub(CHECK_LAG) as u32;
        for i in 0..RANGE {
            let hook = crate::fill_marks::stamp(i);
            let card = f.used.get(i as usize).copied().unwrap_or(0);
            let card_now = card > from && card <= upto + CHECK_LAG;
            let hook_now = hook > from as u32 && hook <= upto as u32;
            if card_now && hook < lo {
                pass_only += 1;
            }
            if hook_now && card < u64::from(hook) {
                hook_only += 1;
            }
        }
        USE_COUNTS[4].fetch_add(pass_only, Relaxed);
        USE_COUNTS[5].fetch_add(hook_only, Relaxed);
    }
    let d = &crate::draw_log::COUNTS;
    tracing::info!(
        frames = ?(from, upto),
        missed,
        first = ?first,
        marked = USE_COUNTS[0].load(Relaxed),
        walked = USE_COUNTS[1].load(Relaxed),
        missed_total = USE_COUNTS[2].load(Relaxed),
        pass_only,
        hook_only,
        log = ?d.iter().map(|c| c.load(Relaxed)).collect::<Vec<_>>(),
        "VICTORY_DRAW_LOG_CHECK: walk reads the card did not mark"
    );
}

/// For the frame line: live entries and those null waiting for a remap,
/// then since the start made, found again, retired, refused (full or not
/// made), views that were not texture views, placed entries left null,
/// and of those made by a remap.
#[allow(dead_code)]
pub(crate) fn counts() -> [u64; 9] {
    let guard = state();
    let Some(s) = guard.as_ref() else {
        return [0; 9];
    };
    let c = s.entries.counts;
    let waiting = s.pending.values().map(Vec::len).sum::<usize>() as u64;
    [
        s.entries.live() as u64,
        waiting,
        c[0],
        c[1],
        c[2],
        c[3],
        PASSED[0].load(Relaxed),
        PASSED[2].load(Relaxed),
        PASSED[3].load(Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_views_of_one_placed_texture_share_the_texture_hash() {
        let mut resource = [0u32; 14];
        resource[0] = 3; // 2D
        resource[4] = 256;
        let mut a = [0u32; 16];
        a[1] = 4;
        a[10] = 0x1_0000;
        let mut b = a;
        b[0] = 28; // another format
        let mut filler = resource;
        filler[1] = 0xDEAD;
        let ka = key(&View::Placed(false, resource, a)).unwrap();
        let kb = key(&View::Placed(false, filler, b)).unwrap();
        match (ka, kb) {
            (Key::Placed(sa, ta, va), Key::Placed(sb, tb, vb)) => {
                assert_eq!((sa, ta), (sb, tb), "same start and texture");
                assert_ne!(va, vb, "other view words");
            }
            _ => panic!("placed keys"),
        }
    }

    #[test]
    fn a_waiting_entry_leaves_both_maps_when_it_retires() {
        let mut w = Waiting::default();
        w.add(7, 20);
        w.add(7, 21);
        w.add(8, 22);
        w.drop_index(20);
        assert_eq!(w.by_resource[&7], [21]);
        w.drop_index(21);
        assert!(!w.by_resource.contains_key(&7));
        assert_eq!(w.of.len(), 1);
        w.drop_index(99);
        assert_eq!(w.of[&22], 8);
    }

    #[test]
    fn buffers_and_unordered_views_are_not_entries() {
        let mut buffer = [0u32; 14];
        buffer[0] = 1;
        // (T1's buffer entries, `VICTORY_FILL_BUFFERS`: placed buffer views
        // only with `VICTORY_FILL_PLACED_BUFFERS=1`.)
        assert_eq!(
            key(&View::Placed(false, buffer, [0; 16])).is_some(),
            crate::descriptor::host::fill_index::buffers_on() && placed_buffers()
        );
        let mut texture = [0u32; 14];
        texture[0] = 3;
        assert!(key(&View::Placed(true, texture, [0; 16])).is_none());
        assert!(key(&View::Constant(0x1000, 256)).is_none());
    }
}
