//! The handles' records behind their lock, and what a description gives of a
//! texture's shape.

use super::*;

// ---- the records -----------------------------------------------------------

/// A change of a handle's level set.
pub(super) struct Change {
    pub(super) id: u64,
    /// The first title level the handle holds once it is complete.
    pub(super) first: u32,
    /// The title levels it brings, `[from, to)`.
    pub(super) new: (u32, u32),
    /// Its region, made at its first read.
    pub(super) region: Option<Arc<Memory>>,
    /// Reads not landed yet; whether one failed.
    pub(super) open: u32,
    pub(super) failed: bool,
    pub(super) issued: bool,
    pub(super) name: Option<Name>,
    /// Its image was found in the store: it reads nothing.
    pub(super) found: Option<Arc<TexImage>>,
    /// What of its region has landed, when its last read did.
    pub(super) landed: BTreeMap<usize, usize>,
    /// When the title asked for it ([`latency`]).
    pub(super) asked: Instant,
}

/// A complete change, for the worker, in order.
pub(super) struct Done {
    pub(super) id: u64,
    /// When the title asked, and when the change was complete ([`latency`]).
    pub(super) asked: Instant,
    pub(super) completed: Instant,
    pub(super) first: u32,
    pub(super) new: (u32, u32),
    pub(super) region: Option<Arc<Memory>>,
    /// Subresources (title numbering) whose bytes landed whole in the region.
    pub(super) upload: Vec<u32>,
    /// Pieces of the new levels that no read brought whole.
    pub(super) missing: u32,
    pub(super) found: Option<Arc<TexImage>>,
    pub(super) name: Option<Name>,
    /// Retries of its item (the staging ring was full).
    pub(super) tries: u32,
}

/// The image a handle shows.
pub(super) struct Shown {
    pub(super) first: u32,
    pub(super) image: Arc<TexImage>,
    /// The store's name for it, if the handle is one of its users.
    pub(super) name: Option<Name>,
    /// It holds every piece of its levels.
    pub(super) whole: bool,
}

/// What the description of a handle gives, once.
pub(super) struct Shape {
    /// The full texture: its host description (the source's offsets from 0).
    pub(super) td: tex::TextureDesc,
    /// Its console layout (the CPU images).
    pub(super) layout: Option<victory_formats::texture::Layout>,
    /// A shifted whole range: the description from `first` on, its layout
    /// and its source's subresources (offsets from 0).
    pub(super) shifted: Option<(victory_formats::texture::Layout, Vec<(u64, u64)>)>,
    /// The words of the view the title last rewrote of such a texture, for
    /// the worker to make the next ones by ([`warm_views`]).
    pub(super) view: OnceLock<[u32; 16]>,
}

/// A loaded handle's own part.
pub(super) struct Loading {
    /// The texture's memory field names the handle, and whether the front
    /// end said so once.
    pub(super) field: bool,
    pub(super) told: bool,
    /// Resource objects at the handle that live.
    pub(super) objects: u32,
    /// The placement memory and its bytes.
    pub(super) memory: usize,
    pub(super) size: u64,
    /// The original bytes the CPU row reader can address.
    pub(super) row_prefix: Option<Arc<[u8]>>,
}

pub(super) struct Record {
    pub(super) range: Range,
    pub(super) key: [u32; 14],
    pub(super) shape: Option<Arc<Shape>>,
    pub(super) shown: Option<Shown>,
    /// The handle's `VkTexture`, made with its first image.
    pub(super) vk: Option<Arc<VkTexture>>,
    /// The first level of the last change opened.
    pub(super) target: u32,
    /// Changes not complete, oldest first.
    pub(super) changes: VecDeque<Change>,
    pub(super) next_change: u64,
    /// Complete changes the worker has not shown, oldest first; whether it
    /// holds the front one, and since when it began on it (its item out).
    pub(super) ready: VecDeque<Done>,
    pub(super) busy: bool,
    pub(super) begun: bool,
    pub(super) cpu_image: Option<CpuImage>,
    pub(super) loaded: Option<Box<Loading>>,
    /// W40-1: the handle the title's texture moved to from this one
    /// ([`succeed()`]; 0: none), for [`release`]'s hand-off of the slots that
    /// still name this one.
    pub(super) successor: u64,
    /// Reverse link of `successor`: the handle this one succeeded (0: none),
    /// so `vkdesc`'s w20a young-view guard treats `Handle(old) -> Handle(new)`
    /// as the same live texture even after `old` has been released.
    pub(super) predecessor: u64,
}

pub(super) struct Entry {
    pub(super) generation: u16,
    pub(super) record: Option<Record>,
}

#[derive(Default)]
pub(super) struct Mips {
    pub(super) entries: Vec<Entry>,
    pub(super) free: VecDeque<u32>,
    pub(super) store: Store,
    /// Handles with a complete change for the worker.
    pub(super) work: VecDeque<u64>,
}

/// The handles' records, the store and the worker's queue. Run 2002's pans
/// timed every hook at 10-73 ms worst cases with one plain lock over all of
/// it (the title's view and residency hooks, every storage completion and
/// the worker), so with [`split`] on: the hooks that only look (views,
/// textures, `reads_pending`, `wants_reads`, the loaded handles' readers)
/// share it; the landing index has its own lock ([`LANDINGS`]); and region
/// allocation, image swaps, the table work of a new loaded handle and the
/// store's dropped images are done outside it.
pub(super) static MIPS: RwLock<Option<Mips>> = RwLock::new(None);

/// Regions with reads to land, by their start (LARP keeps its landing
/// bookkeeping apart from its handles too). Lock order: [`MIPS`], then
/// this; with [`split`] on, [`landed`] holds only this one for its
/// bookkeeping and takes [`MIPS`] after it let this go.
static LANDINGS: Mutex<BTreeMap<usize, Landing>> = Mutex::new(BTreeMap::new());

/// The worker's wake-up: work was queued since it last looked.
pub(super) static WORK_FLAG: Mutex<bool> = Mutex::new(false);
pub(super) static WORK: Condvar = Condvar::new();

/// Regions with reads to land: with none, [`landed`] takes no lock.
pub(super) static REGIONS: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_VK_MIPS_SPLIT` (on; `=0`: one exclusive lock over everything,
/// as run 2002; flips by bench lap).
pub(super) fn split() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_SPLIT", on)
}

/// `VICTORY_VK_MIPS_WAKE_TRIM` (on; `=0`: as before): the worker is woken for
/// a queued handle only. Before, the title's threads woke it at every change
/// issued, though its reads were still to land, and the DirectStorage workers
/// at every read landed, though others of the change were not: a system call
/// for the waker, and for the worker a turn with the records' exclusive lock
/// (which the title's hooks and every landing take) to find nothing.
pub(super) fn wake_trim() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_WAKE_TRIM", on)
}

/// Wakes the worker.
pub(super) fn wake() {
    *WORK_FLAG.lock().unwrap_or_else(|e| e.into_inner()) = true;
    WORK.notify_one();
}

/// H34: the finisher ended a round: a worker waiting in `coalesce` looks
/// again (no work is flagged; a worker waiting for work waits on).
pub(super) fn finisher_done() {
    let _g = WORK_FLAG.lock().unwrap_or_else(|e| e.into_inner());
    WORK.notify_one();
}

fn write_mips() -> RwLockWriteGuard<'static, Option<Mips>> {
    let _t = timed(Spot::lock_write);
    MIPS.write().unwrap_or_else(|e| e.into_inner())
}

thread_local! {
    /// True only on the `vk-mips` background worker thread when
    /// [`scoped_ceiling_on`] is active. Only that thread runs at
    /// `ABOVE_NORMAL` (+1) and needs a scoped `ceiling::raise()` around
    /// shared locks; calling `ceiling::raise()` on `dstorage` workers or the
    /// title's streaming thread (`-1`) would strip their Windows I/O priority
    /// boosts on drop and starve streaming.
    static IS_MIPS_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Marks the calling thread as the `vk-mips` worker for [`raise_if_mips_worker`].
pub(super) fn mark_mips_worker() {
    IS_MIPS_WORKER.with(|c| c.set(true));
}

/// Raises the calling thread to `TIME_CRITICAL` if and only if it is the
/// `vk-mips` worker running with [`scoped_ceiling_on`].
#[inline]
pub(super) fn raise_if_mips_worker() -> Option<victory_mem::ceiling::Ceiling> {
    if scoped_ceiling_on() && IS_MIPS_WORKER.with(std::cell::Cell::get) {
        Some(victory_mem::ceiling::raise())
    } else {
        None
    }
}

/// `VICTORY_VK_MIPS_SCOPED_CEILING` (on by default; `=0` / `off` off): keep
/// `vk-mips` at `ABOVE_NORMAL` (+1) instead of permanent `TIME_CRITICAL` (15)
/// so its heavy image creation / staging upload work (3-6 ms/frame in dense
/// driving) does not preempt the title's `+2` recording threads, while still
/// raising `vk-mips` itself to `TIME_CRITICAL` around shared locks (`MIPS`,
/// `views_first`, `warm_views`, policy/submitter queries).
pub(super) fn scoped_ceiling_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_VK_MIPS_SCOPED_CEILING")
                .as_deref()
                .map(str::trim),
            Ok("0") | Ok("off")
        )
    })
}

/// The records, to change. What the store let go is dropped after the lock
/// (with [`split`] on).
pub(super) fn with_mips<R>(f: impl FnOnce(&mut Mips) -> R) -> R {
    let _up = raise_if_mips_worker();
    let mut g = write_mips();
    let held = now();
    let m = g.get_or_insert_with(Mips::default);
    let out = f(m);
    let dropped = if split() {
        std::mem::take(&mut m.store.dropped)
    } else {
        m.store.dropped.clear();
        Vec::new()
    };
    drop(g);
    drop(_up);
    spot_add(Spot::lock_held, now().saturating_sub(held));
    drop(dropped);
    out
}

/// The records, to look at: shared with other lookers (with [`split`] on).
pub(super) fn with_mips_ref<R>(f: impl FnOnce(&Mips) -> R) -> R {
    if split() {
        let _up = raise_if_mips_worker();
        let g = {
            let _t = timed(Spot::lock_read);
            MIPS.read().unwrap_or_else(|e| e.into_inner())
        };
        if let Some(m) = g.as_ref() {
            return f(m);
        }
    }
    with_mips(|m| f(m))
}

pub(super) fn lock_landings() -> MutexGuard<'static, BTreeMap<usize, Landing>> {
    let _t = timed(Spot::lock_landings);
    LANDINGS.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn record(m: &mut Mips, handle: u64) -> Result<&mut Record, Premise> {
    record_in(&mut m.entries, handle)
}

pub(super) fn record_in(entries: &mut [Entry], handle: u64) -> Result<&mut Record, Premise> {
    let (index, generation) = parts(handle).ok_or(Premise::Unknown)?;
    let e = entries.get_mut(index as usize).ok_or(Premise::Unknown)?;
    if generation == 0 {
        return Err(Premise::Unknown);
    }
    if e.generation != generation {
        return Err(Premise::Stale);
    }
    e.record.as_mut().ok_or(Premise::Stale)
}

/// [`record`], to look at.
pub(super) fn record_ref(m: &Mips, handle: u64) -> Result<&Record, Premise> {
    let (index, generation) = parts(handle).ok_or(Premise::Unknown)?;
    let e = m.entries.get(index as usize).ok_or(Premise::Unknown)?;
    if generation == 0 {
        return Err(Premise::Unknown);
    }
    if e.generation != generation {
        return Err(Premise::Stale);
    }
    e.record.as_ref().ok_or(Premise::Stale)
}

/// [`mip_record`], to look at.
pub(super) fn mip_record_ref(m: &Mips, handle: u64) -> Result<&Record, Premise> {
    record_ref(m, handle).and_then(|r| {
        if r.loaded.is_some() {
            Err(Premise::OtherKind)
        } else {
            Ok(r)
        }
    })
}

pub(super) fn mip_record(m: &mut Mips, handle: u64) -> Result<&mut Record, Premise> {
    record(m, handle).and_then(|r| {
        if r.loaded.is_some() {
            Err(Premise::OtherKind)
        } else {
            Ok(r)
        }
    })
}

/// `record` under a handle of its own: [`HANDLE`] (no record's) when every
/// index is in use.
pub(super) fn insert(m: &mut Mips, record: Record) -> u64 {
    let index = match m.free.pop_front() {
        Some(i) => i,
        None if m.entries.len() < 1 << INDEX_BITS => {
            m.entries.push(Entry {
                generation: 1,
                record: None,
            });
            m.entries.len() as u32 - 1
        }
        None => {
            premise(Premise::Unknown, || {
                "every handle index is in use: a handle of no record is handed out".into()
            });
            return HANDLE;
        }
    };
    let e = &mut m.entries[index as usize];
    e.record = Some(record);
    LIVE.fetch_add(1, Relaxed);
    handle_of(index, e.generation)
}

/// The handle's record goes and its index is free; what it held is
/// returned, to be let go outside the lock ([`let_go`]).
pub(super) fn free(m: &mut Mips, handle: u64) -> Option<Record> {
    let (index, _) = parts(handle)?;
    let e = m.entries.get_mut(index as usize)?;
    let r = e.record.take()?;
    e.generation = e.generation.wrapping_add(1).max(1);
    m.free.push_back(index);
    LIVE.fetch_sub(1, Relaxed);
    // The store's images it used.
    for c in r.changes.iter() {
        if let (Some(name), Some(image)) = (c.name, &c.found) {
            m.store.release(name, image);
        }
    }
    for d in r.ready.iter() {
        if let (Some(name), Some(image)) = (d.name, &d.found) {
            m.store.release(name, image);
        }
    }
    if let Some(s) = &r.shown
        && let Some(name) = s.name
    {
        m.store.release(name, &s.image);
    }
    if r.loaded.is_some()
        && let Some(vk) = &r.vk
    {
        // Mark before `MIPS` drops so any concurrent `begin_visit_with` that
        // already grabbed an `Arc<VkTexture>` skips before reading placement
        // memory.
        vk.host_decommitted
            .store(true, std::sync::atomic::Ordering::Release);
    }
    Some(r)
}

/// A freed record's texture leaves the table. Called outside the handles'
/// lock to avoid `MIPS -> table` lock nesting stalls when `table` contends
/// with `vk-pipe-submit`: `free()` already bumped `handle`'s generation, so
/// `worker::finish` cannot insert at `handle` after `MIPS` drops, and no
/// other thread can reuse `handle`.
pub(super) fn unlist(handle: u64, r: &Record) {
    if r.vk.is_some() {
        super::super::global().handle_remove(TexKey::Handle(handle));
    }
}

/// After [`unlist`], outside the handles' lock: the slots naming the handle
/// are nulled, then its texture and images let go ([`retire()`]).
pub(super) fn let_go(handle: u64, r: Record) {
    let _t = timed(Spot::let_go);
    if r.vk.is_some() {
        crate::vkdesc::forget_key(TexKey::Handle(handle));
    }
    retire(handle, r);
}

/// The description's shape: the host description, the console layout and,
/// for a shifted whole range from `first`, the shifted one.
pub(super) fn shape_of(key: &[u32; 14], shifted_from: Option<u32>) -> Option<Shape> {
    let plain = plain_of(key);
    let (td, _) = super::super::texture_desc(&plain, 0).ok()?;
    td.source.as_ref()?;
    let layout = console_layout(key);
    let shifted = shifted_from.filter(|&f| f > 0).and_then(|first| {
        let k = shifted_key(key, first);
        let (std, _) = super::super::texture_desc(&plain_of(&k), 0).ok()?;
        Some((console_layout(&k)?, std.source?.subresources))
    });
    if shifted_from.is_some_and(|f| f > 0) && shifted.is_none() {
        premise(Premise::Place, || {
            format!(
                "no console layout of {key:x?} shifted to level {shifted_from:?}: its levels are not uploaded"
            )
        });
    }
    Some(Shape {
        td,
        layout,
        shifted,
        view: OnceLock::new(),
    })
}

/// [`shape_of`], worked out once for a description and first level and shared
/// by its handles (`VICTORY_VK_TEX_LAYOUT_MEMO`). One with something missing
/// is not kept: it is said and counted each time.
pub(super) fn shared_shape(key: &[u32; 14], shifted_from: Option<u32>) -> Option<Arc<Shape>> {
    use victory_decode::texture::{Memo, mix};
    type Key = ([u32; 14], u32);
    static MEMO: std::sync::LazyLock<Memo<Key, Option<Arc<Shape>>>> =
        std::sync::LazyLock::new(|| Memo::new(2048));
    let make = || shape_of(key, shifted_from).map(Arc::new);
    if !crate::resource::layout_memo_on() {
        return make();
    }
    // (Level 0 on is not shifted: the same shape as with none.)
    let from = shifted_from.unwrap_or(0);
    let hash = key
        .chunks_exact(2)
        .map(|w| u64::from(w[0]) << 32 | u64::from(w[1]))
        .fold(u64::from(from), mix);
    MEMO.get_if(hash, &(*key, from), make, |s| {
        s.as_ref().is_some_and(|s| from == 0 || s.shifted.is_some())
    })
}

/// The plain fields of a console description's words.
pub(crate) fn plain_of(w: &[u32; 14]) -> victory_decode::texture::Desc {
    victory_decode::texture::Desc {
        dimension: w[0],
        alignment: u64::from(w[2]) | u64::from(w[3]) << 32,
        width: u64::from(w[4]) | u64::from(w[5]) << 32,
        height: w[6],
        depth_or_array_size: w[7] as u16,
        mip_levels: (w[7] >> 16) as u16,
        format: w[8],
        sample_count: w[9],
        layout: w[11],
        flags: w[12],
    }
}

/// The console layout of a description (one plane).
fn console_layout(w: &[u32; 14]) -> Option<victory_formats::texture::Layout> {
    let t = victory_decode::texture::layout(&plain_of(w))?;
    let [plane] = &t.planes[..] else { return None };
    Some(plane.layout.clone())
}

/// The description shifted to start at level `first`, as the title shifts
/// it (width and height right by `first`, `first` levels fewer).
pub(super) fn shifted_key(key: &[u32; 14], first: u32) -> [u32; 14] {
    let mut k = *key;
    let width = ((u64::from(k[5]) << 32) | u64::from(k[4])) >> (first & 0x3F);
    k[4] = width as u32;
    k[5] = (width >> 32) as u32;
    k[6] >>= first & 0x1F;
    let levels = ((k[7] >> 16) as u16).wrapping_sub(first as u16);
    k[7] = (k[7] & 0xFFFF) | (u32::from(levels) << 16);
    k
}

/// The description as views and objects are compared: the filler words 1
/// and 13 zeroed.
pub(super) fn desc_key(w: &[u32; 14]) -> [u32; 14] {
    let mut k = *w;
    k[1] = 0;
    k[13] = 0;
    k
}

/// The levels of a shape's description and its slices (one for a volume).
pub(super) fn levels_slices(s: &Shape) -> (u32, u32) {
    let slices = if s.td.image_type == vk::ImageType::TYPE_3D {
        1
    } else {
        s.td.layers.max(1)
    };
    (s.td.mips.max(1), slices)
}
