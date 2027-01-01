//! V4 (true Architecture A, `VICTORY_VK_GPU_DESC_XLAT_IMG`, on unless `=0` /
//! `off`): the view dictionary's texture views made on the card, in the
//! title's descriptor ring only.
//!
//! **The image table.** A dictionary entry `i` whose record is a shader
//! (sampled) view of a texture the CPU path has made a view of already (the
//! view cached and not young: vk-w20a) gets image table entry `i` on the card:
//! a version, whether it is live, the view's descriptor (made here, put in
//! the prelude of the batch its first run goes into: queue order). The card
//! writes binding 0 and binding 2 with the descriptor and keeps the slot's
//! version (`ST_IMG`). The CPU keeps the entry here ([`Book`]): its record,
//! texture key, image and descriptor.
//!
//! **What the CPU path did per slot, here per entry.**
//! - The reverse map (a texture's re-point rewrites the slots naming its
//!   key): [`repoint()`] / [`forget_key_to`] make the entry's descriptor again
//!   against the new image (as `fill_young` does, `Young::Repoint`: a young
//!   view is not written; the newest safe view of the image, or the old one
//!   kept and the key's adopt queued) and put it with a new version; the
//!   batch's sweep rewrites every ring slot holding an older version.
//! - The view index (an image's retirement nulls the slots showing it):
//!   [`images_dead`] (called by `ViewCache::forget_images_held` before it
//!   takes the views) kills the entries of the images: dead with a new
//!   version, the sweep writes the image nulls. [`forget_key`] likewise (a
//!   released texture's slots are nulled at once).
//! - The use stamp (`note_use`): once per entry and frame, where the
//!   pre-filter meets one of its records (owned or handed over).
//! - WP-M28 (`on_named`): when an entry is made or its texture changes, and
//!   when it is met again after [`NAMING_FRAMES`] frames without (its texture
//!   may have gone stale meanwhile); after the batch's lock ([`flush_named`]).
//! - `slots_naming`: an entry met within [`NAMING_FRAMES`] frames names its
//!   texture once ([`naming`]).
//!
//! **Ring only.** The sweep covers the ring's slots (`XlatGpu::sweep_range`);
//! a record over any other slot stays the CPU's (`img_skip_static`), so no
//! slot the sweep does not reach ever holds a card image.
//!
//! **Reuse.** An entry live for one generation is not taken by another while
//! its record is still live (the other's records stay the CPU's); once its
//! record is gone it is killed (its slots nulled: ring tables are read only
//! by the frames in flight after they are written) and taken again once the
//! batch that killed it is done.
//!
//! Lock order: the batch's writer, then the book, then the view cache and
//! the texture table (as the CPU path takes them). The hooks take the book
//! alone (never the batch's writer).
//!
//! V5 ([`placed`], `VICTORY_VK_GPU_DESC_XLAT_V5`): the ring's other texture
//! views too: unordered ones, and those of placed memory. An entry whose image
//! went is asked for again once a frame (V4: the CPU's for its generation).

use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::{AcqRel, Acquire};

use victory_vk::desc::xlat::{DICT_CAP, IMG_VER_MASK, ImgOp};

use super::*;

// V5: the ring's texture views of placed memory.
pub(super) mod placed;

/// `dict_state`'s card kind of an image entry (`D_CARD`).
pub(super) const WC_IMG: u8 = 3;
/// V5: the same of an unordered view (the CPU's while V5 is off).
pub(super) const WC_IMG_U: u8 = 5;
/// V5: why a texture view is the CPU's (`D_IMG`) for a while only: its
/// texture or view was not made yet, or its image went ([`asked_again`]).
pub(super) const W_AGAIN: u8 = 1;

/// Frames an entry the pre-filter has not met since still names its texture
/// ([`naming`]) and needs no `on_named` again: a ring table is read only by
/// the frames in flight after it is written.
const NAMING_FRAMES: u32 = 8;

/// One entry of the card's image table.
struct Ent {
    generation: u32,
    words: [u32; 3],
    /// An unordered view (V5).
    unordered: bool,
    key: TexKey,
    /// The texture's id (`VkTexture::id`, `on_named`).
    id: u64,
    image: vk::Image,
    bytes: [u8; 16],
    ver: u32,
    live: bool,
    /// Dead: the batch serial whose prelude is past the kill (its sweep).
    dead_at: u64,
}

#[derive(Default)]
struct Book {
    ents: victory_mem::fxhash::FxHashMap<u32, Ent>,
    by_key: victory_mem::fxhash::FxHashMap<TexKey, Vec<u32>>,
    by_image: victory_mem::fxhash::FxHashMap<vk::Image, Vec<u32>>,
}

struct BookGuard {
    guard: std::sync::MutexGuard<'static, Book>,
    _up: Option<victory_mem::ceiling::Ceiling>,
}

impl std::ops::Deref for BookGuard {
    type Target = Book;
    #[inline]
    fn deref(&self) -> &Book {
        &self.guard
    }
}

impl std::ops::DerefMut for BookGuard {
    #[inline]
    fn deref_mut(&mut self) -> &mut Book {
        &mut self.guard
    }
}

fn book_ceiling_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_IMG_BOOK_CEILING").map_or(true, |v| {
            let v = v.trim();
            v != "0" && !v.eq_ignore_ascii_case("off")
        })
    })
}

fn book() -> BookGuard {
    static B: OnceLock<Mutex<Book>> = OnceLock::new();
    let up = if book_ceiling_on() {
        crate::descriptor::lock_ceiling()
    } else {
        None
    };
    let guard = B
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    BookGuard { guard, _up: up }
}

/// Per entry, lock-free: `frame << 32 | texture id` (`note_use`'s), the
/// frame the pre-filter last met it in.
fn hot() -> &'static [AtomicU64] {
    static H: OnceLock<Box<[AtomicU64]>> = OnceLock::new();
    H.get_or_init(|| (0..DICT_CAP).map(|_| AtomicU64::new(0)).collect())
}

std::thread_local! {
    /// Entries whose `on_named` is due (after the batch's lock).
    static NAMED: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}

// ---- counters (the 10 s line) -------------------------------------------------------

pub(super) const I_SETS: usize = 0;
pub(super) const I_KILLS: usize = 1;
pub(super) const I_FIXES: usize = 2;
pub(super) const I_KEPT: usize = 3;
pub(super) const I_ALT: usize = 4;
pub(super) const I_RETRY: usize = 5;
pub(super) const I_STICKY: usize = 6;
pub(super) const I_NAMED: usize = 7;
/// V5: keys given an entry, entries taken from a key not met for long.
pub(super) const I_PLACED: usize = 8;
pub(super) const I_AGED: usize = 9;
pub(super) const I_N: usize = 10;
pub(super) static ICOUNTS: ShardedSet<I_N> = ShardedSet::new();

#[inline]
fn icount(i: usize, n: u64) {
    if n != 0 {
        ICOUNTS.add(i, n);
    }
}

// ---- switches and the ring ------------------------------------------------------------

/// Whether texture views go to the card (the switch, binding 2 bound).
#[inline]
pub(super) fn on(xg: &XlatGpu) -> bool {
    xl::img_requested() && xg.has_img()
}

/// V5: unordered views and views of placed memory go too.
#[inline]
pub(super) fn v5_on(xg: &XlatGpu) -> bool {
    crate::toggled!("VICTORY_VK_GPU_DESC_XLAT_V5", on) && on(xg)
}

/// Every slot counts as the ring's (a test process has no ring).
#[cfg(test)]
pub(super) static ALL_RING: AtomicBool = AtomicBool::new(false);

/// Sets the sweep's range to the ring's slots of the claimed heap (once:
/// the ring does not move; before it is known no slot is in it).
pub(super) fn set_ring(xg: &XlatGpu, heap: &Heap, slots: u32) {
    static SET: AtomicBool = AtomicBool::new(false);
    if SET.load(Relaxed) {
        return;
    }
    #[cfg(test)]
    if ALL_RING.load(Relaxed) {
        SET.store(true, Relaxed);
        xg.set_sweep_range(0, slots);
        return;
    }
    let Some((r0, r1)) = crate::vram_home::vk_ring_bounds() else {
        xg.set_sweep_range(0, 0);
        return;
    };
    let hs = heap.start as usize;
    let lo = r0.max(hs).saturating_sub(hs).div_ceil(32);
    let hi = (r1.saturating_sub(hs) / 32).min(slots as usize);
    if SET.swap(true, AcqRel) {
        return;
    }
    let (lo, hi) = if lo < hi {
        (lo as u32, hi as u32)
    } else {
        (0, 0)
    };
    xg.set_sweep_range(lo, hi);
    tracing::info!(
        lo,
        hi,
        "vk true-arch-a V4: texture views on the card in ring slots"
    );
    eprintln!("victory-vk: true-arch-a V4: texture views on the card in ring slots [{lo}, {hi})");
}

// ---- the pre-filter's side ---------------------------------------------------------------

/// [`pack`]'s answer.
pub(super) enum Pack {
    /// The card's: the dictionary entry (its image table entry put in the
    /// open batch's prelude).
    Card(xl::DictEntry),
    /// The CPU's for this generation.
    Sticky,
    /// The CPU's now (asked again next time).
    Retry,
}

/// The CPU path's view of a texture for a record ([`view_of`]).
struct Seen {
    /// The texture's own image, and the one the view is of (an unordered view
    /// of a depth texture: its colour twin's).
    base: vk::Image,
    image: vk::Image,
    /// The view's descriptor and birth (`made`, serial).
    born: victory_vk::desc::Born,
    want: victory_vk::desc::ViewDesc,
}

/// The CPU path's view of `t` for `words` (`unordered`: an unordered view), as
/// `texture_view_fast` makes it. `None`: none (unsupported).
fn view_of(
    b: &Backend,
    t: &crate::vk_tex::VkTexture,
    words: [u32; 3],
    unordered: bool,
) -> Option<Seen> {
    let view = crate::descriptor::view_of_words(words)?;
    let words = view_words(&view);
    let mut tex = t.texture();
    let base = tex.image;
    if unordered && let Some(tw) = t.twin() {
        let format = words.map_or(0, |w| victory_decode::format::pc_format(w[0]));
        if let Some((img, _)) = tw.for_view(format) {
            tex = img.clone();
        }
    }
    let l = look(words.as_ref(), unordered, &tex.desc)
        .and_then(|l| resident(l, tex.first_level))
        .ok()?;
    let want = l.view_desc(tex.image);
    let born = b.views.get_born(&b.dev, &want, 0).ok()?;
    Some(Seen {
        base,
        image: tex.image,
        born,
        want,
    })
}

/// Whether a texture view the card does not have (`st`: its entry's state,
/// of its generation) is asked for again now: one the CPU has for a while
/// only, once a frame.
#[inline]
pub(super) fn asked_again(st: u64, i: u32, frame: u32) -> bool {
    if st & 3 == 0 {
        return true;
    }
    if st & 3 != D_IMG || (st >> 2 & 0x3f) as u8 != W_AGAIN {
        return false;
    }
    let (cell, now) = (&hot()[i as usize], stamp(frame));
    let v = cell.load(Relaxed);
    (v >> 32) as u32 != now
        && cell
            .compare_exchange(v, u64::from(now) << 32, Relaxed, Relaxed)
            .is_ok()
}

fn bytes16(d: &victory_vk::desc::DescBytes) -> Option<[u8; 16]> {
    let s = d.as_slice();
    (s.len() <= 16).then(|| {
        let mut o = [0u8; 16];
        o[..s.len()].copy_from_slice(s);
        o
    })
}

/// The next version after `v` (never 0: the table's zeroed state).
#[inline]
pub(super) fn next_ver(v: u32) -> u32 {
    match v.wrapping_add(1) & IMG_VER_MASK {
        0 => 1,
        n => n,
    }
}

/// The batch serial a change pushed now is in at the latest (the open one,
/// or the next if a seal took the list meanwhile).
fn after(x_core: &victory_vk::desc::gpu::Core) -> u64 {
    x_core.open_serial() + 1
}

/// Kills entry `i` (dead with a new version; the sweep nulls its slots), its
/// dictionary state the CPU's for its generation.
fn kill(bk: &mut Book, g: &GpuDesc, x: &XCore, i: u32) {
    let Some(e) = bk.ents.get_mut(&i) else { return };
    if !e.live {
        return;
    }
    e.live = false;
    e.ver = next_ver(e.ver);
    e.dead_at = after(&g.core);
    x.push_img(
        ImgOp::Set {
            i,
            ver: e.ver,
            live: false,
            bytes: [0; 16],
        },
        true,
    );
    let cell = &x.dict_state[i as usize];
    let st = cell.load(Acquire);
    if st >> 8 == u64::from(e.generation) {
        cell.store(
            dict_word(e.generation, W_AGAIN, D_IMG),
            std::sync::atomic::Ordering::Release,
        );
    }
    placed::unlink(i);
    let (key, image) = (e.key, e.image);
    if let Some(v) = bk.by_key.get_mut(&key) {
        v.retain(|&k| k != i);
        if v.is_empty() {
            bk.by_key.remove(&key);
        }
    }
    if let Some(v) = bk.by_image.get_mut(&image) {
        v.retain(|&k| k != i);
        if v.is_empty() {
            bk.by_image.remove(&image);
        }
    }
    icount(I_KILLS, 1);
}

/// A record `(i, generation)` that is a texture view (`words`; `unordered`:
/// an unordered one, V5's): its image table entry made and put in the open
/// batch (`w`'s) if the CPU path's view of it is cached and not young.
pub(super) fn pack(
    cx: Cx<'_>,
    w: &Writer<'_>,
    x: &XCore,
    i: u32,
    generation: u32,
    words: [u32; 3],
    unordered: bool,
) -> Pack {
    let b = cx.b;
    let Some(g) = b.heap.gpu_desc() else {
        return Pack::Sticky;
    };
    if i as usize >= DICT_CAP {
        icount(I_STICKY, 1);
        return Pack::Sticky;
    }
    let Some(view) = crate::descriptor::view_of_words(words) else {
        icount(I_STICKY, 1);
        return Pack::Sticky;
    };
    let Some(source) = texture_source(&view) else {
        icount(I_RETRY, 1);
        return Pack::Retry;
    };
    // The texture as the CPU path made it (never made here).
    crate::vk_tex::register();
    let Some(t) = crate::vk_tex::global().lookup(&source.key) else {
        icount(I_RETRY, 1);
        return Pack::Retry;
    };
    let _ = victory_vk::desc::xlat::IMG_DEAD.get_or_init(|| images_dead);
    let mut bk = book();
    if let Some(e) = bk.ents.get(&i) {
        if e.live && e.generation == generation {
            // Live already (its dictionary state was another's meanwhile).
            return Pack::Card(entry());
        }
        if e.live {
            if crate::descriptor::record_still_names(e.words) {
                icount(I_STICKY, 1);
                return Pack::Sticky;
            }
            kill(&mut bk, g, x, i);
            icount(I_RETRY, 1);
            return Pack::Retry;
        }
        if !w.done(e.dead_at) {
            icount(I_RETRY, 1);
            return Pack::Retry;
        }
    }
    // Under the book: a swap's re-point of the key waits for it, so the
    // image read here is the one the entry follows from now on.
    let swaps = t.swap_gen();
    let Some(Seen {
        base, image, born, ..
    }) = view_of(b, &t, words, unordered)
    else {
        icount(I_RETRY, 1);
        return Pack::Retry;
    };
    if born.made
        || b.views.is_young(born.serial)
        || t.swap_gen() != swaps
        || t.current_image() != base
    {
        icount(I_RETRY, 1);
        return Pack::Retry;
    }
    let Some(bytes) = bytes16(&born.bytes) else {
        icount(I_STICKY, 1);
        return Pack::Sticky;
    };
    let ver = next_ver(bk.ents.get(&i).map_or(0, |e| e.ver));
    // A fresh entry: no slot holds it (a dead one's were swept), no sweep.
    x.push_img(
        ImgOp::Set {
            i,
            ver,
            live: true,
            bytes,
        },
        false,
    );
    bk.ents.insert(
        i,
        Ent {
            generation,
            words,
            unordered,
            key: source.key,
            id: t.id(),
            image,
            bytes,
            ver,
            live: true,
            dead_at: 0,
        },
    );
    bk.by_key.entry(source.key).or_default().push(i);
    bk.by_image.entry(image).or_default().push(i);
    drop(bk);
    // Met for the first time: stamped and named at the first meeting.
    hot()[i as usize].store(u64::from(t.texture_id().0), Relaxed);
    icount(I_SETS, 1);
    Pack::Card(entry())
}

/// The dictionary entry of an image entry (`xlat.comp` reads the table).
fn entry() -> xl::DictEntry {
    xl::DictEntry {
        va: 0,
        len: 0,
        stride: 0,
        flags: xl::DF_IMG,
        card: 0,
        bytes: [0; 16],
    }
}

/// The pre-filter met a record of image entry `i` (owned or handed over) in
/// frame `frame`: the texture's use stamp once a frame, its `on_named` when
/// it was not met for a while (queued: [`flush_named`]).
#[inline]
pub(super) fn met(i: u32, frame: u32) {
    let Some(cell) = hot().get(i as usize) else {
        return;
    };
    let v = cell.load(Relaxed);
    let f = (v >> 32) as u32;
    let fs = stamp(frame);
    if f == fs {
        return;
    }
    let tid = v as u32;
    cell.store(u64::from(fs) << 32 | u64::from(tid), Relaxed);
    if tid != 0 {
        crate::vk_tex::note_use(victory_mem::TextureId(tid), frame);
    }
    if f == 0 || fs.wrapping_sub(f) > NAMING_FRAMES {
        NAMED.with(|n| n.borrow_mut().push(i));
    }
}

/// [`met`] for the entries of one staging: the table and the frame at hand.
pub(super) struct Marks {
    hot: &'static [AtomicU64],
    frame: u32,
    stamp: u32,
}

impl Marks {
    pub(super) fn new(frame: u32) -> Self {
        Marks {
            hot: hot(),
            frame,
            stamp: stamp(frame),
        }
    }

    #[inline(always)]
    pub(super) fn frame(&self) -> u32 {
        self.frame
    }

    #[inline(always)]
    pub(super) fn met(&self, i: u32) {
        let at = self.hot.get(i as usize);
        // Nearly always: met in this frame already.
        if at.is_none_or(|c| (c.load(Relaxed) >> 32) as u32 != self.stamp) {
            met(i, self.frame);
        }
    }

    /// Non-faulting prefetch hint for entry `i`'s `hot` frame-stamp line.
    #[inline(always)]
    pub(super) fn prefetch(&self, i: u32) {
        #[cfg(target_arch = "x86_64")]
        if let Some(c) = self.hot.get(i as usize) {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            // SAFETY: non-faulting hint for a valid static slice element.
            unsafe { _mm_prefetch::<{ _MM_HINT_T0 }>(std::ptr::from_ref(c).cast()) };
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = i;
    }
}

/// A frame as [`hot`] keeps it (never 0: never met).
#[inline]
fn stamp(frame: u32) -> u32 {
    frame.wrapping_add(1).max(1)
}

/// Whether the pre-filter met a record of entry `i` within [`NAMING_FRAMES`]
/// frames: a table in flight may name it.
pub(crate) fn met_lately(i: u32) -> bool {
    let Some(cell) = hot().get(i as usize) else {
        return false;
    };
    let f = (cell.load(Relaxed) >> 32) as u32;
    f != 0 && stamp(crate::frame::current() as u32).wrapping_sub(f) <= NAMING_FRAMES
}

/// Whether this thread has queued `on_named` calls waiting for [`flush_named`].
#[inline(always)]
pub(super) fn has_named() -> bool {
    NAMED.with(|n| !n.borrow().is_empty())
}

/// The `on_named` calls [`met`] queued on this thread (outside the batch's
/// lock and the book's).
pub(super) fn flush_named() {
    let due: Vec<u32> = NAMED.with(|n| std::mem::take(&mut *n.borrow_mut()));
    if due.is_empty() {
        return;
    }
    let calls: Vec<(TexKey, u64)> = {
        let bk = book();
        due.iter()
            .filter_map(|i| bk.ents.get(i).filter(|e| e.live).map(|e| (e.key, e.id)))
            .collect()
    };
    icount(I_NAMED, calls.len() as u64);
    for (key, id) in calls {
        crate::vk_tex::on_named(key, id);
    }
}

// ---- the hooks ------------------------------------------------------------------------------

fn parts(b: &Backend) -> Option<(&GpuDesc, &XlatGpu, &XCore)> {
    let g = b.heap.gpu_desc()?;
    Some((g, g.xlat.as_ref()?, g.core.x.as_ref()?))
}

/// What a re-point made of one entry.
enum Again {
    Same,
    Put(vk::Image, [u8; 16]),
    Kept,
    Dead,
}

/// Entry `e`'s descriptor made again against `t` (as `fill_young` does with
/// `Young::Repoint`).
fn again(b: &Backend, e: &Ent, t: &crate::vk_tex::VkTexture) -> Again {
    let Some(Seen {
        image, born, want, ..
    }) = view_of(b, t, e.words, e.unordered)
    else {
        return Again::Dead;
    };
    let young = born.made || b.views.is_young(born.serial);
    let bytes = if young && w20a_on() {
        match b
            .views
            .safe_alternative(&want)
            .and_then(|(_, alt)| bytes16(&alt))
        {
            Some(alt) => {
                icount(I_ALT, 1);
                alt
            }
            None => return Again::Kept,
        }
    } else {
        match bytes16(&born.bytes) {
            Some(x) => x,
            None => return Again::Dead,
        }
    };
    if image == e.image && bytes == e.bytes {
        Again::Same
    } else {
        Again::Put(image, bytes)
    }
}

/// Moves entry `i` to `image` / `bytes` with a new version (the sweep
/// rewrites its slots).
fn put(bk: &mut Book, x: &XCore, i: u32, image: vk::Image, bytes: [u8; 16]) {
    let Some(e) = bk.ents.get_mut(&i) else { return };
    let old = e.image;
    e.image = image;
    e.bytes = bytes;
    e.ver = next_ver(e.ver);
    x.push_img(
        ImgOp::Set {
            i,
            ver: e.ver,
            live: true,
            bytes,
        },
        true,
    );
    if old != image {
        if let Some(v) = bk.by_image.get_mut(&old) {
            v.retain(|&k| k != i);
            if v.is_empty() {
                bk.by_image.remove(&old);
            }
        }
        bk.by_image.entry(image).or_default().push(i);
    }
    icount(I_FIXES, 1);
}

/// `vkdesc::repoint(key, t)`'s card side (before the reverse map): the
/// entries of `key` follow `t`'s image.
pub(crate) fn repoint(key: TexKey, t: &crate::vk_tex::VkTexture) {
    let Some(b) = active() else { return };
    let Some((g, _, x)) = parts(b) else { return };
    let (requeue, moved) = {
        let mut bk = book();
        let Some(ids) = bk.by_key.get(&key).cloned() else {
            return;
        };
        let (mut requeue, mut moved) = (false, false);
        for i in ids {
            let Some(e) = bk.ents.get(&i).filter(|e| e.live) else {
                continue;
            };
            if e.id != t.id() {
                moved = true;
            }
            match again(b, e, t) {
                Again::Same => {}
                Again::Put(image, bytes) => put(&mut bk, x, i, image, bytes),
                Again::Kept => {
                    requeue = true;
                    icount(I_KEPT, 1);
                }
                Again::Dead => kill(&mut bk, g, x, i),
            }
            if let Some(e) = bk.ents.get_mut(&i).filter(|e| e.live) {
                e.id = t.id();
                hot()[i as usize].store(
                    (hot()[i as usize].load(Relaxed) & !0xffff_ffff) | u64::from(t.texture_id().0),
                    Relaxed,
                );
            }
        }
        (requeue, moved)
    };
    after_change(key, t, requeue, moved);
}

/// After the book: the key's adopt queued for a kept entry, `on_named` for
/// a moved one.
fn after_change(key: TexKey, t: &crate::vk_tex::VkTexture, requeue: bool, moved: bool) {
    if requeue
        && let Some(arc) = crate::vk_tex::global()
            .lookup(&key)
            .filter(|a| a.id() == t.id())
    {
        crate::vk_tex::queue_adopt(key, &arc);
    }
    if moved {
        crate::vk_tex::on_named(key, t.id());
    }
}

/// `vkdesc::forget_key(key)`'s card side: the key's entries die (the CPU
/// path nulls its slots at once).
pub(crate) fn forget_key(key: TexKey) {
    let Some(b) = active() else { return };
    let Some((g, _, x)) = parts(b) else { return };
    let mut bk = book();
    let Some(ids) = bk.by_key.get(&key).cloned() else {
        return;
    };
    for i in ids {
        kill(&mut bk, g, x, i);
    }
}

/// `vkdesc::forget_key_to(old, new, t)`'s card side: `old`'s entries go to
/// `new` and follow `t` (killed if `new` no longer has `t`).
pub(crate) fn forget_key_to(
    old: TexKey,
    new: TexKey,
    t: &std::sync::Arc<crate::vk_tex::VkTexture>,
) {
    let Some(b) = active() else { return };
    let Some((g, _, x)) = parts(b) else { return };
    // The texture table before the book (as the CPU path: never under it).
    let live = crate::vk_tex::global()
        .lookup(&new)
        .is_some_and(|a| a.id() == t.id());
    let (requeue, moved) = {
        let mut bk = book();
        let Some(ids) = bk.by_key.remove(&old) else {
            return;
        };
        let (mut requeue, mut moved) = (false, false);
        for i in ids {
            let Some(e) = bk.ents.get_mut(&i).filter(|e| e.live) else {
                continue;
            };
            // Under `new` from here (a kill takes it out of `new`'s list).
            e.key = new;
            bk.by_key.entry(new).or_default().push(i);
            if !live {
                kill(&mut bk, g, x, i);
                continue;
            }
            moved = true;
            let e = bk.ents.get(&i).expect("live above");
            match again(b, e, t) {
                Again::Same => {}
                Again::Put(image, bytes) => put(&mut bk, x, i, image, bytes),
                Again::Kept => {
                    requeue = true;
                    icount(I_KEPT, 1);
                }
                Again::Dead => kill(&mut bk, g, x, i),
            }
            if let Some(e) = bk.ents.get_mut(&i).filter(|e| e.live) {
                e.id = t.id();
                hot()[i as usize].store(
                    (hot()[i as usize].load(Relaxed) & !0xffff_ffff) | u64::from(t.texture_id().0),
                    Relaxed,
                );
            }
        }
        (requeue, moved)
    };
    after_change(new, t, requeue, moved);
}

/// `ViewCache::forget_images_held`'s hook (before it takes the views): the
/// entries showing a view of these images die (the CPU path nulls the slots
/// the view index lists).
pub(crate) fn images_dead(images: &[(vk::Image, victory_mem::GpuEpoch)]) {
    let Some(b) = active() else { return };
    let Some((g, _, x)) = parts(b) else { return };
    let mut bk = book();
    if bk.by_image.is_empty() {
        return;
    }
    for &(image, _) in images {
        let Some(ids) = bk.by_image.remove(&image) else {
            continue;
        };
        for i in ids {
            kill(&mut bk, g, x, i);
        }
    }
}

/// `vkdesc::slots_naming`'s card side: per `(key, texture id)`, the live
/// entries met within [`NAMING_FRAMES`] frames that name it.
pub(crate) fn naming(keys: &[(TexKey, u64)], totals: &mut [u32]) {
    let bk = book();
    if bk.by_key.is_empty() {
        return;
    }
    let now = stamp(crate::frame::current() as u32);
    for (k, (key, id)) in keys.iter().enumerate() {
        let Some(ids) = bk.by_key.get(key) else {
            continue;
        };
        for i in ids {
            if !bk.ents.get(i).is_some_and(|e| e.live && e.id == *id) {
                continue;
            }
            let f = (hot()[*i as usize].load(Relaxed) >> 32) as u32;
            if f != 0 && now.wrapping_sub(f) <= NAMING_FRAMES {
                totals[k] += 1;
            }
        }
    }
}

/// VERIFY: entry `i`'s descriptor and version now, if it is live for
/// `generation`.
pub(super) fn entry_now(i: u32, generation: u32) -> Option<([u8; 16], u32)> {
    book()
        .ents
        .get(&i)
        .filter(|e| e.live && e.generation == generation)
        .map(|e| (e.bytes, e.ver))
}

/// The book's size (the 10 s line): live entries, dead ones, and of the live
/// the unordered views (V5).
pub(super) fn sizes() -> (usize, usize, usize) {
    let bk = book();
    let live = bk.ents.values().filter(|e| e.live).count();
    let unordered = bk.ents.values().filter(|e| e.live && e.unordered).count();
    (live, bk.ents.len() - live, unordered)
}

/// VERIFY: the live entries against the view the CPU path would write for
/// their record now: how many show the same descriptor, how many another one
/// (a re-point's or a young view's for a few frames only), how many a texture
/// that has no such view.
pub(super) fn audit(b: &Backend) -> (u64, u64, u64) {
    crate::vk_tex::register();
    let table = crate::vk_tex::global();
    let ents: Vec<([u32; 3], bool, TexKey, [u8; 16])> = book()
        .ents
        .values()
        .filter(|e| e.live)
        .map(|e| (e.words, e.unordered, e.key, e.bytes))
        .collect();
    let (mut same, mut other, mut none) = (0, 0, 0);
    for (words, unordered, key, bytes) in ents {
        let now = table
            .lookup(&key)
            .and_then(|t| view_of(b, &t, words, unordered))
            .and_then(|s| bytes16(&s.born.bytes));
        match now {
            Some(n) if n == bytes => same += 1,
            Some(_) => other += 1,
            None => none += 1,
        }
    }
    (same, other, none)
}
