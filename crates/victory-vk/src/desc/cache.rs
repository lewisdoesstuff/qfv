//! Content-keyed image views and samplers (WP-06, Haiku, t3-OK).
//!
//! - One `VkImageView` per distinct [`ViewDesc`]; its descriptor bytes are
//!   kept, so writing it to another slot is a small store.
//! - **Reverse index** image → heap slots. Before a view or image dies (evicted,
//!   destroyed, re-created by `residency`), every slot naming it gets a
//!   same-kind null *first*; then the view is handed to the retire queue
//!   (review B1; L7/L12: PLACED_SHELLS' use-after-free). The nulls are
//!   written while the slots' index shard is held and still says they are
//!   noted ([`ViewCache::forget_images_held`]), so none can land on what a
//!   writer puts in the slot next.
//! - Views of ring memory get a new address each time the ring moves: a
//!   view is retired when a newer view overlaps it or it ages out (L12).
//!   A view of title memory carries its range ([`ViewDesc::ring`]);
//!   [`ViewCache::retire_overlapping`] and [`ViewCache::age_out`] retire
//!   them, nulling the slots first.
//! - Thread use: title threads call [`ViewCache::get`] and
//!   [`ViewCache::note_slot`] at once. Hits take no exclusive lock;
//!   descriptor bytes come back **by value** ([`DescBytes`], 64 bytes), so
//!   no reference into the cache escapes its lock (re-review 2 E2c).
//! - Halves twin views (`HALVES_AS_BITS`, L17): **none needed** (U3, 12-02:
//!   every live view in the house and mission1 logs is shown as it is).
//!   [`ViewDesc::twin`] stays in the key and is refused (`Unsupported`)
//!   until a title needs it.
//! - The reverse index is per **image**: a slot names one image; the slots
//!   [`ViewCache::forget_image`] returns are every slot noted for it. Ring
//!   views are over distinct images (streamed memory), so retiring a ring
//!   view returns its image's slots too.
//! - Descriptor bytes are `vkGetDescriptorEXT` of the view in `GENERAL`
//!   (sampled or storage image, by [`ViewDesc::storage`]).

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use ash::vk;

use crate::desc::heap::NullKind;
use crate::device::Device;
use crate::error::{Error, Result};

/// The room of [`DescBytes`]: the widest view descriptor a heap slot holds
/// (`heap::WIDE_MAX`: AMD's 32/64-byte images, lavapipe's 64).
pub const DESC_BYTES_MAX: usize = 64;

/// A descriptor's bytes, copied out (the largest descriptor this card
/// writes into the heap fits: 4 B images on NVIDIA, 32/64 B on AMD and
/// lavapipe; [`DESC_BYTES_MAX`] room).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescBytes {
    pub bytes: [u8; DESC_BYTES_MAX],
    pub len: u8,
}

const _: () = assert!(DESC_BYTES_MAX == super::heap::WIDE_MAX);

impl DescBytes {
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes[..usize::from(self.len)]
    }
}

/// A decoded image view (victory-gpu's console decode → here).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ViewDesc {
    pub image: vk::Image,
    pub view_type: vk::ImageViewType,
    pub format: vk::Format,
    pub components: [vk::ComponentSwizzle; 4],
    pub base_mip: u32,
    pub mips: u32,
    pub base_layer: u32,
    pub layers: u32,
    pub aspect: vk::ImageAspectFlags,
    pub storage: bool,
    /// The unsigned twin of a 16-bit float/sint view (`HALVES_AS_BITS`).
    pub twin: bool,
    /// The title range the view reads, for views of ring or streamed memory
    /// that move (retired by overlap or age); `None` for a fixed image.
    pub ring: Option<victory_mem::Range>,
}

/// A sampler, decoded (the content key of a sampler object).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerDesc {
    pub mag: vk::Filter,
    pub min: vk::Filter,
    pub mip: vk::SamplerMipmapMode,
    pub address: [vk::SamplerAddressMode; 3],
    /// f32 bits (exact compare and hash).
    pub mip_bias: u32,
    pub max_anisotropy: u32,
    pub compare: Option<vk::CompareOp>,
    pub min_lod: u32,
    pub max_lod: u32,
    pub border: vk::BorderColor,
    /// `VK_EXT_custom_border_color`, f32 bits.
    pub border_rgba: Option<[u32; 4]>,
    pub reduction: vk::SamplerReductionMode,
    pub unnormalized: bool,
}

/// Shards of the view map (hits take one shard's read lock), and of the young
/// views' bytes.
const SHARDS: usize = 64;
const YOUNG_SHARDS: usize = 16;

/// `VICTORY_VK_VIEW_LOCKS` (default on; `=0`: 16 view shards, one lock for the
/// young views). Recording threads waited 0.9 ms of a 40 ms frame in
/// [`ViewCache::get_born`] (5600X, dense city, 12-26).
fn view_locks_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_VIEW_LOCKS").map_or(true, |v| v.trim() != "0"))
}

/// A lock on cache lines of its own.
#[repr(align(128))]
struct Padded<T>(T);

type YoungShard = Padded<Mutex<victory_mem::fxhash::FxHashMap<(u64, u64), u64>>>;

/// Wave 11 + Wave 32 + Wave 52: 64-way page-aligned sharded reverse index
/// (`(slot >> 7) & 63`, 128 slots = 1 full 4 KiB OS page per shard) with
/// 64-byte cache-line padding per shard mutex. In `sync_pages`, each worker
/// processes whole 4 KiB pages, so all 128 slots on a page hit ONE uncontended
/// shard sequentially in L1 instead of bouncing across all 64 mutexes!
const INDEX_SHARDS: usize = 64;
const INDEX_PAGE_SHIFT: u32 = 7;

#[inline]
fn index_shard(slot: u32) -> usize {
    ((slot as usize) >> INDEX_PAGE_SHIFT) & (INDEX_SHARDS - 1)
}

#[repr(align(64))]
struct PaddedIndex(Mutex<Index>);

/// One live view: its handle, its descriptor bytes and the frame it was last
/// used in (an atomic, so a hit needs only the shard's read lock).
struct Entry {
    view: vk::ImageView,
    bytes: DescBytes,
    stamp: AtomicU32,
    /// vk-w20a: the view's birth serial ([`ViewCache::serial_now`]).
    serial: u64,
    /// vk-w24a: when it was made (ms, [`super::grave`]; 0 when that is off).
    born_ms: u64,
}

/// `VICTORY_VK_W23A_FIX` (default on; `=0`: as 010d7ac21): a view of an
/// image whose retire has begun is never cached.
///
/// Why (vk-w23a, 4K Series X `prologue`: exit 86 in 16-81 s, a read of a 4
/// MiB image-arena block freed 5-10 s before, whose images went 10-15 s
/// before; the slot audit clean): `ViewCache::forget_images_held` took an
/// image's cached views *before* it held the image dying, and
/// [`ViewCache::get_born`] never looked at the hold. A writer that read a
/// texture's image just before a swap replaced it (`texture_view_fast`'s
/// pre-resolve, a re-point's or the mips worker's `prepare_views`) and asked
/// for its view after the take cached a new view of the old image, filed
/// under its handle, that no retire would take again. The image was
/// destroyed and its block freed; the view lived on, its texture header
/// naming the freed block. The driver hands the handle value to a later
/// image (a swap makes images of the same shape), and `get_born` of that
/// image's view found the orphan: its descriptor went into live slots
/// (a live view of the image their index names: no audit class sees it),
/// and the card read the freed block.
///
/// Now the retire holds its images dying first, and a view of a dying image
/// is refused (the caller writes the slot's null; a swap's writer goes on to
/// the texture's current image). Counted: [`W23A_REFUSED`]; with the switch
/// off, the views cached the old way: [`W23A_ORPHANS`].
pub fn w23a_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_W23A_FIX").map_or(true, |v| v.trim() != "0"))
}

/// vk-w23a: views of a dying image refused ([`w23a_on`]).
pub static W23A_REFUSED: AtomicU64 = AtomicU64::new(0);

/// vk-w23a: views of a dying image cached anyway (`VICTORY_VK_W23A_FIX=0`):
/// orphans no retire takes.
pub static W23A_ORPHANS: AtomicU64 = AtomicU64::new(0);
/// vk-w23a: image views made by every [`ViewCache`] so far (each a possible
/// reuse of a texture-header index), counted before the view's descriptor
/// is handed out. A batch prelude skips its header flush when none was made
/// since its queue's last one (`desc::tic_flush::carrier_on`).
pub static VIEWS_MADE: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_VK_W20A_TIC_SAFE` (default on; `=0`: as 55c2d2507): a view is
/// *young* from its birth until every list submitted before it was made has
/// finished ([`ViewCache::mark_safe`]); a young view is never written over a
/// live slot that lists in flight read (`vkdesc`, vk-w20a).
pub fn w20a_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_W20A_TIC_SAFE").map_or(true, |v| v.trim() != "0"))
}

/// Writers that wanted a slot while a retire was writing its null, and so
/// waited for it ([`ViewCache::slot_cleared`]). Had the null come after the
/// shard was let go of, it could have replaced what they wrote.
pub static RETIRE_MET: AtomicU64 = AtomicU64::new(0);

/// The first 16 bytes of a descriptor as two words (the heap's stride): the
/// young map's key.
#[inline]
fn words16(b: &[u8]) -> (u64, u64) {
    let mut t = [0u8; 16];
    let n = b.len().min(16);
    t[..n].copy_from_slice(&b[..n]);
    (
        u64::from_le_bytes(t[..8].try_into().unwrap()),
        u64::from_le_bytes(t[8..].try_into().unwrap()),
    )
}

/// The young map's bound (views made with no gate reached in between).
const YOUNG_CAP: usize = 1 << 16;

/// What [`ViewCache::get_born`] returns.
#[derive(Clone, Copy, Debug)]
pub struct Born {
    pub view: vk::ImageView,
    pub bytes: DescBytes,
    /// This call made the view.
    pub made: bool,
    /// The view's birth serial.
    pub serial: u64,
}

/// Slots a `Many` list holds before upgrading to an `O(1)` `Big` hash set;
/// demotes back at `<= 8` for hysteresis (matches `vkdesc::KeySlotSet`).
const SLOT_SET_BIG: usize = 32;

/// The slots of one image in one index shard. Wave H3b + Wave H13b: inline up
/// to 6 slots inside the existing 32-byte enum (`FxHashSet<u32>` is 24 bytes +
/// tag) so 2..=6 slot images never heap-allocate, and promote large slot lists
/// (`>= 32`) to `FxHashSet<u32>` so `Index::note` and `SlotSet::remove` stay
/// `O(1)` instead of linearly scanning hundreds of slots.
/// The kinds live in [`Index::by_slot`].
enum SlotSet {
    Empty,
    Small([u32; 6], u8),
    Many(Vec<u32>),
    Big(victory_mem::fxhash::FxHashSet<u32>),
}

impl SlotSet {
    fn insert(&mut self, slot: u32) {
        match self {
            SlotSet::Empty => *self = SlotSet::Small([slot, 0, 0, 0, 0, 0], 1),
            SlotSet::Small(arr, len) => {
                let n = usize::from(*len);
                if arr[..n].contains(&slot) {
                    return;
                }
                if n < 6 {
                    arr[n] = slot;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(12);
                    v.extend_from_slice(arr);
                    v.push(slot);
                    *self = SlotSet::Many(v);
                }
            }
            SlotSet::Many(v) => {
                if !v.contains(&slot) {
                    if v.len() >= SLOT_SET_BIG {
                        let mut s: victory_mem::fxhash::FxHashSet<u32> =
                            victory_mem::fxhash::FxHashSet::with_capacity_and_hasher(
                                v.len() * 2,
                                Default::default(),
                            );
                        s.extend(v.iter().copied());
                        s.insert(slot);
                        *self = SlotSet::Big(s);
                    } else {
                        v.push(slot);
                    }
                }
            }
            SlotSet::Big(s) => {
                s.insert(slot);
            }
        }
    }

    /// Removes `slot`; returns `true` if the set is now empty.
    fn remove(&mut self, slot: u32) -> bool {
        match self {
            SlotSet::Empty => true,
            SlotSet::Small(arr, len) => {
                let n = usize::from(*len);
                if let Some(pos) = arr[..n].iter().position(|&s| s == slot) {
                    let last = n - 1;
                    arr[pos] = arr[last];
                    *len -= 1;
                    if *len == 0 {
                        *self = SlotSet::Empty;
                    }
                }
                matches!(self, SlotSet::Empty)
            }
            SlotSet::Many(v) => {
                if let Some(pos) = v.iter().position(|s| *s == slot) {
                    v.swap_remove(pos);
                }
                if v.len() <= 6 {
                    if v.is_empty() {
                        *self = SlotSet::Empty;
                    } else {
                        let mut arr = [0u32; 6];
                        let n = v.len();
                        arr[..n].copy_from_slice(v);
                        *self = SlotSet::Small(arr, n as u8);
                    }
                }
                matches!(self, SlotSet::Empty)
            }
            SlotSet::Big(s) => {
                s.remove(&slot);
                if s.len() <= 8 {
                    if s.is_empty() {
                        *self = SlotSet::Empty;
                    } else if s.len() <= 6 {
                        let mut arr = [0u32; 6];
                        let mut n = 0usize;
                        for &x in s.iter() {
                            arr[n] = x;
                            n += 1;
                        }
                        *self = SlotSet::Small(arr, n as u8);
                    } else {
                        let v: Vec<u32> = s.iter().copied().collect();
                        *self = SlotSet::Many(v);
                    }
                }
                matches!(self, SlotSet::Empty)
            }
        }
    }
}

/// Low bits of a [`Index::by_slot`] entry: the slot's [`NullKind`].
const KIND_BITS: u32 = 4;
const KIND_MASK: u32 = (1 << KIND_BITS) - 1;
/// Image ids are 1..=MAX_IMAGE_ID (28 bits) per shard; ids are recycled, so
/// a shard never holds more than its live images (bounded by its slots).
const MAX_IMAGE_ID: u32 = u32::MAX >> KIND_BITS;

#[inline]
fn kind_code(k: NullKind) -> u32 {
    match k {
        NullKind::SampledImage => 0,
        NullKind::StorageImage => 1,
        NullKind::UniformTexel => 2,
        NullKind::StorageTexel => 3,
        NullKind::Uniform => 4,
        NullKind::Storage => 5,
    }
}

#[inline]
fn kind_of(code: u32) -> NullKind {
    match code & KIND_MASK {
        0 => NullKind::SampledImage,
        1 => NullKind::StorageImage,
        2 => NullKind::UniformTexel,
        3 => NullKind::StorageTexel,
        4 => NullKind::Uniform,
        _ => NullKind::Storage,
    }
}

/// One image of a shard's index, by its id.
struct ImageEntry {
    /// `vk::Image::null()`: the id is free.
    image: vk::Image,
    slots: SlotSet,
}

/// Reverse index of one shard: image → its slots, and slot → (image, kind).
///
/// vk-l3-desc-shrink (uProf 1710: `note_slot` IPC 0.52, `slot_cleared` IPC
/// 0.32, L3-miss bound): `by_slot` was `Option<(vk::Image, NullKind)>`, 16 B a
/// slot (~20 MiB over the heap's 1.24M slots). Each image of the shard now
/// has a small id (recycled through `free`), and a slot holds
/// `(id << 4) | kind` in 4 B (~5 MiB; 16 slots a cache line, not 4); 0 is
/// "names no image", so a fresh entry is empty.
#[derive(Default)]
struct Index {
    /// image → its id (1-based index into `entries`).
    ids: victory_mem::fxhash::FxHashMap<vk::Image, u32>,
    /// By id - 1.
    entries: Vec<ImageEntry>,
    /// Ids of free `entries`.
    free: Vec<u32>,
    /// Wave 48: direct-indexed by [`Index::slot_idx`]; `(id << 4) | kind`,
    /// 0 = the slot names no image.
    by_slot: Vec<u32>,
}

/// vk-fix-slot-audit's images being retired, held process-wide
/// (vk-desc-sync-fast; this was a map in each of the 64 index shards).
/// A retire holds each of its images here *before* it takes their slots
/// from the shards; [`ViewCache::note_slot_checked`] reads it under the
/// slot's shard lock, so a checked note either comes before the retire's
/// take in that shard (and its slot is among those taken) or sees the image
/// dying and is refused. A [`Tombstone`]'s lift lets go of it after the
/// image is destroyed.
///
/// uProf 1884 (house-pan): `forget_image_held` was 6.6k samples at 33.9%
/// L1D misses: each retire inserted into, and each lift removed from, all
/// 64 shards' maps under their locks (~1350 retires/s, nearly all of
/// textures no slot names).
struct Dying {
    shards: Box<[PaddedDyingShard]>,
    /// How many held images hash to each bucket: a checked note of an image
    /// whose bucket is 0 is not dying, read without a lock. Raised under the
    /// image's map shard lock before its retire takes any slot.
    hint: Box<[AtomicU32]>,
}

#[repr(align(64))]
struct PaddedDyingShard(Mutex<victory_mem::fxhash::FxHashMap<vk::Image, u32>>);

const DYING_SHARDS: usize = 16;
const DYING_HINTS: usize = 4096;

impl Dying {
    fn new() -> Dying {
        Dying {
            shards: (0..DYING_SHARDS)
                .map(|_| PaddedDyingShard(Mutex::new(Default::default())))
                .collect(),
            hint: (0..DYING_HINTS).map(|_| AtomicU32::new(0)).collect(),
        }
    }

    #[inline]
    fn hash(image: vk::Image) -> usize {
        let mut h = victory_mem::fxhash::FxHasher::default();
        image.hash(&mut h);
        h.finish() as usize
    }

    #[inline]
    fn shard(
        &self,
        h: usize,
    ) -> std::sync::MutexGuard<'_, victory_mem::fxhash::FxHashMap<vk::Image, u32>> {
        self.shards[(h >> 12) % DYING_SHARDS]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// One more retire holds `image` (before it takes any of its slots).
    fn hold(&self, image: vk::Image) {
        let h = Self::hash(image);
        let mut m = self.shard(h);
        *m.entry(image).or_insert(0) += 1;
        self.hint[h % DYING_HINTS].fetch_add(1, Ordering::SeqCst);
    }

    /// One retire of `image` lets go of it.
    fn lift(&self, image: vk::Image) {
        let h = Self::hash(image);
        let mut m = self.shard(h);
        if let Some(n) = m.get_mut(&image) {
            *n -= 1;
            if *n == 0 {
                m.remove(&image);
            }
            self.hint[h % DYING_HINTS].fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// Whether a retire holds `image`. The callers read it under an index
    /// shard lock a retire takes after its [`Self::hold`] (see the type).
    #[inline]
    fn is_dying(&self, image: vk::Image) -> bool {
        let h = Self::hash(image);
        if self.hint[h % DYING_HINTS].load(Ordering::Acquire) == 0 {
            return false;
        }
        self.shard(h).contains_key(&image)
    }

    #[cfg(test)]
    fn held(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.0.lock().unwrap_or_else(|e| e.into_inner()).len())
            .sum()
    }
}

impl Index {
    #[inline]
    fn slot_idx(slot: u32) -> usize {
        // Bijective local index stripping the 6 shard bits `(slot >> 7) & 63`:
        // consecutive slots on a 4 KiB page map to contiguous indices!
        let s = slot as usize;
        ((s >> (INDEX_PAGE_SHIFT + 6)) << INDEX_PAGE_SHIFT) | (s & ((1 << INDEX_PAGE_SHIFT) - 1))
    }

    #[inline]
    fn entry(&mut self, id: u32) -> &mut ImageEntry {
        &mut self.entries[(id - 1) as usize]
    }

    /// The id of `image`, given one if it has none.
    fn id_of(&mut self, image: vk::Image) -> u32 {
        if let Some(&id) = self.ids.get(&image) {
            return id;
        }
        let id = match self.free.pop() {
            Some(id) => {
                *self.entry(id) = ImageEntry {
                    image,
                    slots: SlotSet::Empty,
                };
                id
            }
            None => {
                self.entries.push(ImageEntry {
                    image,
                    slots: SlotSet::Empty,
                });
                let id = self.entries.len() as u32;
                assert!(id <= MAX_IMAGE_ID, "view cache index: image ids exhausted");
                id
            }
        };
        self.ids.insert(image, id);
        id
    }

    /// `id`'s image has no slot left in this shard: the id is free.
    fn release_id(&mut self, id: u32) {
        let e = self.entry(id);
        let image = std::mem::replace(&mut e.image, vk::Image::null());
        e.slots = SlotSet::Empty;
        self.ids.remove(&image);
        self.free.push(id);
    }

    /// `slot` names `image` as `kind` (moved off whatever it named before).
    /// Returns `true` when `image` was newly inserted into this shard.
    fn note(&mut self, image: vk::Image, slot: u32, kind: NullKind) -> bool {
        let idx = Self::slot_idx(slot);
        if idx >= self.by_slot.len() {
            self.by_slot.resize(idx + 1, 0);
        }
        let old = self.by_slot[idx];
        if old != 0 {
            let old_id = old >> KIND_BITS;
            if self.entry(old_id).image == image {
                // Same image: only the kind can differ.
                self.by_slot[idx] = (old_id << KIND_BITS) | kind_code(kind);
                return false;
            }
            if self.entry(old_id).slots.remove(slot) {
                self.release_id(old_id);
            }
        }
        let is_new = !self.ids.contains_key(&image);
        let id = self.id_of(image);
        self.entry(id).slots.insert(slot);
        self.by_slot[idx] = (id << KIND_BITS) | kind_code(kind);
        is_new
    }

    /// Removes `image` from the index, returning its slots and their kinds.
    #[cfg(test)]
    fn take_image(&mut self, image: vk::Image) -> Vec<(u32, NullKind)> {
        let mut out = Vec::new();
        self.take_image_into(image, &mut out);
        out
    }

    /// [`Self::take_image`] into `out` (no allocation for an image this
    /// shard has no id for, the common case of a retire).
    #[inline]
    fn take_image_into(&mut self, image: vk::Image, out: &mut Vec<(u32, NullKind)>) -> usize {
        let Some(&id) = self.ids.get(&image) else {
            return 0;
        };
        let before = out.len();
        let slots = std::mem::replace(&mut self.entry(id).slots, SlotSet::Empty);
        let mut take = |s: u32| {
            let v = std::mem::take(&mut self.by_slot[Self::slot_idx(s)]);
            debug_assert_eq!(v >> KIND_BITS, id, "slot {s} names its image");
            out.push((s, kind_of(v)));
        };
        match slots {
            SlotSet::Empty => {}
            SlotSet::Small(arr, len) => {
                for &s in &arr[..usize::from(len)] {
                    take(s);
                }
            }
            SlotSet::Many(v) => v.into_iter().for_each(take),
            SlotSet::Big(s) => s.into_iter().for_each(take),
        }
        self.release_id(id);
        out.len() - before
    }

    /// The image and kind `slot` is noted under, if any.
    fn image_of(&self, slot: u32) -> Option<(vk::Image, NullKind)> {
        let v = *self.by_slot.get(Self::slot_idx(slot))?;
        if v == 0 {
            return None;
        }
        let id = v >> KIND_BITS;
        Some((self.entries[(id - 1) as usize].image, kind_of(v)))
    }

    /// Removes `slot` from whichever image names it.
    #[inline]
    fn clear_slot(&mut self, slot: u32) {
        let Some(v) = self.by_slot.get_mut(Self::slot_idx(slot)) else {
            return;
        };
        let old = std::mem::take(v);
        if old == 0 {
            return;
        }
        let id = old >> KIND_BITS;
        if self.entry(id).slots.remove(slot) {
            self.release_id(id);
        }
    }
}

/// vk-l3-desc-shrink: one bit a host slot, set while the slot is in the
/// index (written under the slot's shard lock: a 64-slot word lies in one
/// 128-slot shard page). [`ViewCache::slot_cleared`] reads it without a lock
/// and returns at once for a slot that names no image (nulls, buffers and
/// copies over non-image slots), the common case.
///
/// A clear bit also says that a retire's null of the slot has been written
/// (`Release` in [`Occupied::set`], `Acquire` in [`Occupied::maybe`]): who
/// sees it clear may write the slot without the lock.
struct Occupied(Box<[AtomicU64]>);

impl Occupied {
    fn new() -> Occupied {
        Occupied(
            (0..crate::desc::HOST_VIEW_SLOTS.div_ceil(64))
                .map(|_| AtomicU64::new(0))
                .collect(),
        )
    }

    /// Whether `slot` may be in the index (`true` past the bits' end).
    #[inline]
    fn maybe(&self, slot: u32) -> bool {
        self.0
            .get((slot >> 6) as usize)
            .is_none_or(|w| w.load(Ordering::Acquire) & (1 << (slot & 63)) != 0)
    }

    /// Under `slot`'s shard lock.
    #[inline]
    fn set(&self, slot: u32, on: bool) {
        if let Some(w) = self.0.get((slot >> 6) as usize) {
            let bit = 1u64 << (slot & 63);
            let v = w.load(Ordering::Relaxed);
            let n = if on { v | bit } else { v & !bit };
            if n != v {
                w.store(n, Ordering::Release);
            }
        }
    }
}

/// Wave 35: each view shard holds both `views` and `by_image` (sharded by
/// `vk::Image`), so `forget_image` is O(1) in 1 shard instead of linearly
/// scanning thousands of `ViewDesc`s across all 16 shards (83.3% L1 miss!).
#[derive(Default)]
struct ViewShard {
    views: victory_mem::fxhash::FxHashMap<ViewDesc, Entry>,
    by_image: victory_mem::fxhash::FxHashMap<vk::Image, Vec<ViewDesc>>,
}

/// Per-image 64-bit mask of which `INDEX_SHARDS` shards may hold a slot for
/// that image (default ON; `VICTORY_VK_VIEW_SHARD_MASK=0` scans all 64 shards).
const MASK_SHARDS: usize = 16;
const _: () = assert!(INDEX_SHARDS == 64);

#[repr(align(64))]
struct PaddedMaskShard(Mutex<victory_mem::fxhash::FxHashMap<vk::Image, u64>>);

fn shard_mask_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_VIEW_SHARD_MASK").map_or(true, |v| v.trim() != "0")
    })
}

#[inline]
fn mask_shard_idx(image: vk::Image) -> usize {
    let mut h = victory_mem::fxhash::FxHasher::default();
    image.hash(&mut h);
    (h.finish() as usize) & (MASK_SHARDS - 1)
}

pub struct ViewCache {
    /// Views, sharded by `key.image` hash.
    shards: Box<[Padded<RwLock<ViewShard>>]>,
    /// Reverse index (image → slots), page-aligned sharded by `(slot >> 7) & 63`.
    index: Box<[PaddedIndex]>,
    /// Per-image bitmask of index shards that may hold slots for that image.
    /// Always a pure leaf lock (never held while acquiring any `index` shard).
    shard_masks: Box<[PaddedMaskShard]>,
    /// The images being retired. Shared with the retire closures that lift
    /// [`Tombstone`]s.
    dying: Arc<Dying>,
    /// Which slots are in `index` (a lock-free filter for `slot_cleared`).
    occupied: Occupied,
    /// vk-fix-slot-audit: retires that have begun to take slots
    /// ([`Self::take_gen`]), bumped after the images are held dying and
    /// before the first slot is taken and nulled.
    taken: AtomicU64,
    /// Samplers by content (made once per distinct description).
    samplers: Mutex<HashMap<SamplerDesc, vk::Sampler>>,
    /// The device's function table, kept for the retire closures (set when
    /// the first view is made; no view exists before that).
    dev: OnceLock<Arc<ash::Device>>,
    /// vk-w20a: birth serials given so far (the last view's).
    births: AtomicU64,
    /// vk-w20a: every view with a serial at or below this is seen right by
    /// every list that can still run ([`Self::mark_safe`]).
    safe: AtomicU64,
    /// vk-w20a: descriptor bytes of young views (serial above `safe`) and
    /// their serials, for writers that see only bytes (slot copies).
    young: Box<[YoungShard]>,
}

// The cache is shared between title threads and the retire queue.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ViewCache>();
};

/// One reverse-index update for [`ViewCache::apply_copy_ops`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexOp {
    /// The slot names this image now.
    Note(vk::Image, u32, NullKind),
    /// The slot names no image.
    Clear(u32),
}

impl IndexOp {
    #[inline]
    fn slot(self) -> u32 {
        match self {
            IndexOp::Note(_, slot, _) | IndexOp::Clear(slot) => slot,
        }
    }
}

impl ViewCache {
    pub fn new() -> ViewCache {
        ViewCache::with_shards(view_locks_on())
    }

    fn with_shards(many: bool) -> ViewCache {
        let (shards, young) = if many {
            (SHARDS, YOUNG_SHARDS)
        } else {
            (16, 1)
        };
        ViewCache {
            shards: (0..shards)
                .map(|_| Padded(RwLock::new(Default::default())))
                .collect(),
            index: (0..INDEX_SHARDS)
                .map(|_| PaddedIndex(Mutex::new(Index::default())))
                .collect(),
            shard_masks: (0..MASK_SHARDS)
                .map(|_| PaddedMaskShard(Mutex::new(Default::default())))
                .collect(),
            dying: Arc::new(Dying::new()),
            occupied: Occupied::new(),
            taken: AtomicU64::new(0),
            samplers: Mutex::new(HashMap::new()),
            dev: OnceLock::new(),
            births: AtomicU64::new(0),
            safe: AtomicU64::new(0),
            young: (0..young)
                .map(|_| Padded(Mutex::new(Default::default())))
                .collect(),
        }
    }

    /// The young views' shard of the descriptor words `k`.
    fn young(
        &self,
        k: &(u64, u64),
    ) -> std::sync::MutexGuard<'_, victory_mem::fxhash::FxHashMap<(u64, u64), u64>> {
        // (Not `FxHasher`, whose low bits the shard's own map uses.)
        let h = (k.0 ^ k.1.rotate_left(32)).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
        self.young[h as usize % self.young.len()]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// vk-w20a: the latest birth serial given. A gate reads it *before* it
    /// reads the submitted epoch: once that epoch is reached, every view with
    /// a serial up to it is safe ([`Self::mark_safe`]).
    #[inline]
    pub fn serial_now(&self) -> u64 {
        self.births.load(Ordering::SeqCst)
    }

    /// vk-w20a: every list submitted before views up to `serial` were made
    /// has finished: those views are no longer young.
    pub fn mark_safe(&self, serial: u64) {
        let prev = self.safe.fetch_max(serial, Ordering::AcqRel);
        if serial <= prev {
            return;
        }
        for shard in &self.young {
            let mut y = shard.0.lock().unwrap_or_else(|e| e.into_inner());
            if !y.is_empty() {
                y.retain(|_, s| *s > serial);
            }
        }
    }

    /// vk-w20a: the safe serial ([`Self::mark_safe`]).
    #[inline]
    pub fn safe_serial(&self) -> u64 {
        self.safe.load(Ordering::Acquire)
    }

    /// vk-w20a: whether a view of birth serial `serial` is young (a list in
    /// flight may read a texture-header index it reused through its old
    /// header).
    #[inline]
    pub fn is_young(&self, serial: u64) -> bool {
        serial > self.safe.load(Ordering::Acquire)
    }

    /// vk-w20a: whether any view is young now.
    #[inline]
    pub fn any_young(&self) -> bool {
        self.births.load(Ordering::Acquire) > self.safe.load(Ordering::Acquire)
    }

    /// vk-w20a: whether `bytes` (a slot's 16) are a young view's descriptor.
    pub fn young_bytes(&self, bytes: &[u8]) -> bool {
        if !self.any_young() {
            return false;
        }
        let k = words16(bytes);
        let safe = self.safe.load(Ordering::Acquire);
        self.young(&k).get(&k).is_some_and(|&s| s > safe)
    }

    /// vk-w20a: a view of `want.image` that is not young and reads as `want`
    /// does but for its mip range (format, type, swizzle, layers, aspect and
    /// kind the same; the widest overlap of levels), for a re-point that may
    /// not write `want`'s young view yet: the slot shows the image now, with
    /// a level range a frame late. `None`: no such view.
    pub fn safe_alternative(&self, want: &ViewDesc) -> Option<(vk::ImageView, DescBytes)> {
        let safe = self.safe.load(Ordering::Acquire);
        let s = self.shard(want).read().unwrap_or_else(|e| e.into_inner());
        let keys = s.by_image.get(&want.image)?;
        let lo = want.base_mip;
        let hi = want.base_mip.saturating_add(want.mips);
        keys.iter()
            .filter(|k| {
                k.view_type == want.view_type
                    && k.format == want.format
                    && k.components == want.components
                    && k.base_layer == want.base_layer
                    && k.layers == want.layers
                    && k.aspect == want.aspect
                    && k.storage == want.storage
                    && k.twin == want.twin
                    && k.ring == want.ring
            })
            .filter_map(|k| s.views.get(k).map(|e| (k, e)))
            .filter(|(_, e)| e.serial <= safe)
            .max_by_key(|(k, _)| {
                let (a, b) = (
                    k.base_mip.max(lo),
                    k.base_mip.saturating_add(k.mips).min(hi),
                );
                // The widest overlap; then the nearest base level.
                (b.saturating_sub(a), u32::MAX - k.base_mip.abs_diff(lo))
            })
            .map(|(_, e)| (e.view, e.bytes))
    }

    fn shard_for_image(&self, image: vk::Image) -> &RwLock<ViewShard> {
        let mut h = victory_mem::fxhash::FxHasher::default();
        image.hash(&mut h);
        &self.shards[(h.finish() as usize) % self.shards.len()].0
    }

    fn shard(&self, key: &ViewDesc) -> &RwLock<ViewShard> {
        self.shard_for_image(key.image)
    }

    /// The view for `key` and its descriptor bytes, made on first use;
    /// `frame` stamps it for [`ViewCache::age_out`].
    pub fn get(
        &self,
        dev: &Device,
        key: &ViewDesc,
        frame: u32,
    ) -> Result<(vk::ImageView, DescBytes)> {
        self.get_made(dev, key, frame).map(|(v, b, _)| (v, b))
    }

    /// [`Self::get`], and whether this call made the view (`true`) or found
    /// it made already. vk-fix-slot-audit: a view made after a list was
    /// submitted is not one that list can read through a heap slot (on
    /// NVIDIA its texture-header index may still show the list the index's
    /// previous header): a re-point of slots that lists in flight read makes
    /// its views first and writes them once those lists are done.
    pub fn get_made(
        &self,
        dev: &Device,
        key: &ViewDesc,
        frame: u32,
    ) -> Result<(vk::ImageView, DescBytes, bool)> {
        self.get_born(dev, key, frame)
            .map(|b| (b.view, b.bytes, b.made))
    }

    /// [`Self::get_made`] with the view's birth serial (vk-w20a: young while
    /// [`Self::is_young`]).
    pub fn get_born(&self, dev: &Device, key: &ViewDesc, frame: u32) -> Result<Born> {
        if key.twin {
            return Err(Error::Unsupported("halves twin views (none needed, U3)"));
        }
        let shard = self.shard(key);
        let hit = {
            let s = shard.read().unwrap_or_else(|e| e.into_inner());
            s.views.get(key).map(|e| {
                if e.stamp.load(Ordering::Relaxed) != frame {
                    e.stamp.store(frame, Ordering::Relaxed);
                }
                (e.view, e.bytes, e.serial)
            })
        };
        if let Some((view, bytes, serial)) = hit {
            return Ok(Born {
                view,
                bytes,
                made: false,
                serial,
            });
        }

        // A miss: make the view outside any lock, then insert it. If another
        // thread made the same key first, keep its view and destroy ours.
        let view = make_view(dev, key)?;
        // vk-w23a: counted before its descriptor can reach any slot.
        VIEWS_MADE.fetch_add(1, Ordering::SeqCst);
        let bytes = match descriptor_bytes(dev, view, key.storage) {
            Ok(b) => b,
            Err(e) => {
                // SAFETY: made above and never handed out.
                unsafe { dev.device.destroy_image_view(view, None) };
                return Err(e);
            }
        };
        self.dev.get_or_init(|| Arc::new(dev.device.clone()));
        // Before the view can be found (and retired): its index is taken now.
        if super::tic_hold::on() {
            super::tic_hold::born(super::grave::word8(&bytes));
        }
        let mut s = shard.write().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = s.views.get(key) {
            e.stamp.store(frame, Ordering::Relaxed);
            let kept = (e.view, e.bytes, e.serial);
            drop(s);
            // SAFETY: ours, never handed out; the kept view stays.
            unsafe { dev.device.destroy_image_view(view, None) };
            if super::grave::on() {
                super::grave::dropped(view, key.image, super::grave::word8(&bytes));
            }
            if super::tic_hold::on() {
                super::tic_hold::made_and_destroyed(key.image, super::grave::word8(&bytes));
            }
            // Made just now by another thread: as new as ours.
            return Ok(Born {
                view: kept.0,
                bytes: kept.1,
                made: true,
                serial: kept.2,
            });
        }
        // vk-w23a: under the shard's write lock, which the image's retire
        // takes (`take_views`) after it holds the image dying.
        if self.dying.is_dying(key.image) {
            if w23a_on() {
                drop(s);
                // SAFETY: ours, never handed out.
                unsafe { dev.device.destroy_image_view(view, None) };
                if super::grave::on() {
                    super::grave::dropped(view, key.image, super::grave::word8(&bytes));
                }
                if super::tic_hold::on() {
                    super::tic_hold::made_and_destroyed(key.image, super::grave::word8(&bytes));
                }
                W23A_REFUSED.fetch_add(1, Ordering::Relaxed);
                return Err(Error::Unsupported(
                    "a view of an image on its way out (vk-w23a)",
                ));
            }
            // `=0`: cached as before, where no retire of the image takes it.
            W23A_ORPHANS.fetch_add(1, Ordering::Relaxed);
        }
        // vk-w20a: given under the shard's write lock, after the view was
        // made: a gate that read `serial_now` before this is not one this
        // view may rely on (it reads as young, the safe side).
        let serial = self.births.fetch_add(1, Ordering::SeqCst) + 1;
        s.views.insert(
            *key,
            Entry {
                view,
                bytes,
                stamp: AtomicU32::new(frame),
                serial,
                born_ms: super::grave::born_now(),
            },
        );
        s.by_image.entry(key.image).or_default().push(*key);
        drop(s);
        if w20a_on() {
            let k = words16(bytes.as_slice());
            let mut y = self.young(&k);
            // Bounded if nothing marks views safe (no gate read for long):
            // the oldest half goes (they read as not young after).
            if y.len() >= YOUNG_CAP / self.young.len() {
                let keep_above = serial.saturating_sub(YOUNG_CAP as u64 / 2);
                y.retain(|_, s| *s > keep_above);
            }
            y.insert(k, serial);
        }
        Ok(Born {
            view,
            bytes,
            made: true,
            serial,
        })
    }

    /// Records that `image` may have a slot in `index[sh]`.
    /// `shard_masks` is always a pure leaf lock.
    #[inline]
    fn mark_image_shard(&self, image: vk::Image, sh: usize) {
        let mut m = self.shard_masks[mask_shard_idx(image)]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *m.entry(image).or_insert(0) |= 1u64 << sh;
    }

    /// Removes and returns the shard presence mask for `image`.
    #[inline]
    fn take_image_shards(&self, image: vk::Image) -> u64 {
        self.shard_masks[mask_shard_idx(image)]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&image)
            .unwrap_or(0)
    }

    /// Notes that heap `slot` now names a view of `image`, read as `kind`
    /// (the reverse index; `kind` is the null it gets if the image goes).
    /// A slot names one thing: noting it again moves it.
    pub fn note_slot(&self, image: vk::Image, slot: u32, kind: NullKind) {
        let sh = index_shard(slot);
        let mut ix = self.index[sh].0.lock().unwrap_or_else(|e| e.into_inner());
        if ix.note(image, slot, kind) {
            self.mark_image_shard(image, sh);
        }
        self.occupied.set(slot, true);
    }

    /// Lock-free check of whether `slot` is currently marked occupied in the
    /// reverse index (used by callers already holding the slot's reverse-map
    /// shard to skip redundant `note_slot` locks when the same live image is
    /// re-written).
    #[inline]
    pub fn is_occupied(&self, slot: u32) -> bool {
        self.occupied.maybe(slot)
    }

    /// `slot` was overwritten with something that is not a view of an image
    /// (a buffer record, a null, a copy): it leaves the reverse index. A slot
    /// that names no image returns without taking the shard's lock; one whose
    /// image is being retired waits until its null is written.
    pub fn slot_cleared(&self, slot: u32) {
        if !self.occupied.maybe(slot) {
            return;
        }
        let mut ix = self.index[index_shard(slot)]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !self.occupied.maybe(slot) {
            RETIRE_MET.fetch_add(1, Ordering::Relaxed);
            return;
        }
        ix.clear_slot(slot);
        self.occupied.set(slot, false);
    }

    /// [`Self::slot_cleared`] of each of `slots`, the index shard's lock
    /// taken once for each run of slots in one shard (consecutive slots of a
    /// page are one: `INDEX_PAGE_SHIFT`).
    pub fn slots_cleared(&self, slots: &[u32]) {
        let mut at = 0usize;
        while at < slots.len() {
            let sh = index_shard(slots[at]);
            let mut end = at + 1;
            while end < slots.len() && index_shard(slots[end]) == sh {
                end += 1;
            }
            let run = &slots[at..end];
            at = end;
            let noted = run.iter().filter(|&&s| self.occupied.maybe(s)).count();
            if noted == 0 {
                continue;
            }
            let mut ix = self.index[sh].0.lock().unwrap_or_else(|e| e.into_inner());
            let mut cleared = 0;
            for &s in run {
                if self.occupied.maybe(s) {
                    ix.clear_slot(s);
                    self.occupied.set(s, false);
                    cleared += 1;
                }
            }
            if cleared < noted {
                RETIRE_MET.fetch_add((noted - cleared) as u64, Ordering::Relaxed);
            }
        }
    }

    /// [`Self::note_slot`] for a descriptor *copied* from another slot
    /// (`vkdesc::copy_views`), whose image the copier only knows from its
    /// own books and may be on its way out: an image whose retire has taken
    /// its slots in `slot`'s shard ([`Self::forget_image`]) is refused, and
    /// `slot` leaves the index (the caller stores the image null there).
    /// True: noted. The writers that note a texture's *current* image use
    /// [`Self::note_slot`] (a current image is never dying).
    ///
    /// vk-fix-slot-audit: without it, a copy that noted its destination
    /// after the retire had taken the image's slots left the destination
    /// under an index entry no retire ever takes again, holding the
    /// descriptor of an image that was then destroyed (device lost on the
    /// freed image's memory long after).
    pub fn note_slot_checked(&self, image: vk::Image, slot: u32, kind: NullKind) -> bool {
        let sh = index_shard(slot);
        // Set the shard bit BEFORE acquiring `index[sh]` so any concurrent
        // `take_slots` that ran `dying.hold(image)` + `take_image_shards`
        // either saw bit `sh` (and synchronizes on `index[sh]`) or completed
        // `dying.hold(image)` before our `is_dying` check below.
        self.mark_image_shard(image, sh);
        let mut ix = self.index[sh].0.lock().unwrap_or_else(|e| e.into_inner());
        // Under the shard lock: a retire holds the image (`Dying`) before it
        // takes this shard's slots.
        if self.dying.is_dying(image) {
            ix.clear_slot(slot);
            self.occupied.set(slot, false);
            return false;
        }
        ix.note(image, slot, kind);
        self.occupied.set(slot, true);
        true
    }

    /// Applies a sequence of [`IndexOp`]s (from `vkdesc::copy_views`, usually
    /// monotonically ascending slots) locking each 128-slot index shard at
    /// most once per contiguous same-shard run, and skipping the lock entirely
    /// for pure-clear runs over unoccupied slots.
    ///
    /// When `w20a` is true and `slot` already holds `(image, kind)`, calls
    /// `should_defer(slot, image, kind)`: if that returns `true`, the slot is
    /// left untouched in the index and `on_note` is not called. Otherwise runs
    /// the normal dying check / note and calls `on_note(slot, image, noted)`.
    pub fn apply_copy_ops<D, F>(
        &self,
        checked: bool,
        w20a: bool,
        ops: &[IndexOp],
        mut should_defer: D,
        mut on_note: F,
    ) where
        D: FnMut(u32, vk::Image, NullKind) -> bool,
        F: FnMut(u32, vk::Image, bool),
    {
        let mut i = 0;
        while i < ops.len() {
            let shard = index_shard(ops[i].slot());
            let mut j = i + 1;
            while j < ops.len() && index_shard(ops[j].slot()) == shard {
                j += 1;
            }
            let run = &ops[i..j];
            let need_lock = run.iter().any(|&op| match op {
                IndexOp::Note(..) => true,
                IndexOp::Clear(slot) => self.occupied.maybe(slot),
            });
            if need_lock {
                if checked {
                    for &op in run {
                        if let IndexOp::Note(image, _, _) = op {
                            self.mark_image_shard(image, shard);
                        }
                    }
                }
                let mut ix = self.index[shard]
                    .0
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                for &op in run {
                    match op {
                        IndexOp::Note(image, slot, kind) => {
                            if w20a
                                && ix.image_of(slot) == Some((image, kind))
                                && should_defer(slot, image, kind)
                            {
                                on_note(slot, image, true);
                                continue;
                            }
                            if checked && self.dying.is_dying(image) {
                                ix.clear_slot(slot);
                                self.occupied.set(slot, false);
                                on_note(slot, image, false);
                            } else {
                                if ix.note(image, slot, kind) && !checked {
                                    self.mark_image_shard(image, shard);
                                }
                                self.occupied.set(slot, true);
                                on_note(slot, image, true);
                            }
                        }
                        IndexOp::Clear(slot) => {
                            if self.occupied.maybe(slot) {
                                ix.clear_slot(slot);
                                self.occupied.set(slot, false);
                            }
                        }
                    }
                }
            }
            i = j;
        }
    }

    /// How many retires have begun to take their images' slots (`SeqCst`).
    /// A copier reads it before its [`Self::note_slot_checked`] calls and
    /// again after storing the copies: unchanged, no retire's nulls can
    /// have landed before its stores (a retire bumps it before its first
    /// null), so no destination needs [`Self::slot_dying`]. A retire whose
    /// bump the first read saw has its images held dying already, so the
    /// copier's notes of them are refused.
    pub fn take_gen(&self) -> u64 {
        self.taken.load(Ordering::SeqCst)
    }

    /// Whether `slot` may be in the index (a lock-free filter: `false`
    /// means it is not).
    #[inline]
    pub fn maybe_noted(&self, slot: u32) -> bool {
        self.occupied.maybe(slot)
    }

    /// Whether `image` is dying as seen from `slot`'s shard: a retire holds
    /// it (it takes, or has taken, its slots in every shard) and its
    /// [`Tombstone`] is not lifted yet. `slot` no longer matters: the hold is
    /// process-wide, made before the retire's takes and its [`Self::take_gen`]
    /// bump, so a copier that saw the bump sees the hold.
    pub fn slot_dying(&self, slot: u32, image: vk::Image) -> bool {
        let _ = slot;
        self.dying.is_dying(image)
    }

    /// Diagnostic (`VICTORY_VK_SLOT_AUDIT`) and tests: the image and kind
    /// `slot` is noted under in the index, if any.
    pub fn slot_image(&self, slot: u32) -> Option<(vk::Image, NullKind)> {
        if !self.occupied.maybe(slot) {
            return None;
        }
        self.index[index_shard(slot)]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .image_of(slot)
    }

    /// The sampler for `d`, made on first use.
    pub fn sampler(&self, dev: &Device, d: &SamplerDesc) -> Result<vk::Sampler> {
        let mut map = self.samplers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = map.get(d) {
            return Ok(*s);
        }
        let s = make_sampler(dev, d)?;
        map.insert(*d, s);
        Ok(s)
    }

    /// Diagnostic (`VICTORY_VK_SLOT_AUDIT`): every cached view's image and
    /// descriptor bytes, one shard's read lock at a time.
    /// vk-w24a: every live view with its handle, birth serial and birth
    /// time ([`super::grave::scan`]).
    pub fn for_each_view_full(
        &self,
        mut f: impl FnMut(vk::Image, vk::ImageView, &DescBytes, u64, u64),
    ) {
        for shard in self.shards.iter() {
            let s = shard.0.read().unwrap_or_else(|e| e.into_inner());
            for (k, e) in s.views.iter() {
                f(k.image, e.view, &e.bytes, e.serial, e.born_ms);
            }
        }
    }

    pub fn for_each_view(&self, mut f: impl FnMut(vk::Image, &DescBytes)) {
        for shard in self.shards.iter() {
            let s = shard.0.read().unwrap_or_else(|e| e.into_inner());
            for (k, e) in s.views.iter() {
                f(k.image, &e.bytes);
            }
        }
    }

    /// Diagnostic (`VICTORY_VK_AUDIT_RETIRE=1`): descriptor bytes of all cached
    /// views currently belonging to `image`.
    pub fn image_descriptors(&self, image: vk::Image) -> Vec<DescBytes> {
        let shard = self.shard_for_image(image);
        let s = shard.read().unwrap_or_else(|e| e.into_inner());
        let Some(keys) = s.by_image.get(&image) else {
            return Vec::new();
        };
        keys.iter()
            .filter_map(|k| s.views.get(k).map(|e| e.bytes))
            .collect()
    }

    /// `image` is going: calls `null` for each heap slot that names it, with
    /// the null the slot needs ([`Self::forget_images_held`]), returns those
    /// slots, and hands its views to the retire queue after `last`. The image is
    /// dying ([`Self::note_slot_checked`] refuses it) until `last`: the
    /// tombstone is lifted by a closure queued now. `tex::retire_image`,
    /// which destroys the image, uses [`Self::forget_image_held`] and lifts
    /// it after the destroy.
    pub fn forget_image(
        &self,
        image: vk::Image,
        retire: &crate::submit::Retire,
        last: victory_mem::GpuEpoch,
        null: &mut dyn FnMut(u32, NullKind),
    ) -> Vec<(u32, NullKind)> {
        let (slots, tomb) = self.forget_image_held(image, retire, last, null);
        retire.after(last, Box::new(move || tomb.lift()));
        slots
    }

    /// [`Self::forget_image`], handing back the image's [`Tombstone`]: the
    /// caller lifts it once the image is destroyed (no new image can have
    /// its handle before that), never earlier.
    pub fn forget_image_held(
        &self,
        image: vk::Image,
        retire: &crate::submit::Retire,
        last: victory_mem::GpuEpoch,
        null: &mut dyn FnMut(u32, NullKind),
    ) -> (Vec<(u32, NullKind)>, Tombstone) {
        let (slots, mut tombs) = self.forget_images_held(&[(image, last)], retire, null);
        (slots, tombs.pop().expect("one tombstone an image"))
    }

    /// [`Self::forget_image_held`] of several images at once, each with the
    /// epoch its views retire after (vk-desc-sync-fast: one pass over the
    /// index shards for the whole batch, not one an image). Returns every
    /// slot that named one of them, and a [`Tombstone`] for each image, in
    /// `images`' order (a repeated image gets one of each).
    ///
    /// **`null` writes each slot's null, and runs under the slot's index
    /// shard lock**, before the slot counts as cleared. A writer that is to put
    /// something else in the slot lets go of the index first
    /// ([`Self::slot_cleared`], [`Self::maybe_noted`]), so it either did so
    /// before the take, and the slot is not among those nulled, or it waits
    /// for the null and writes over it. Nulls written later, with no lock
    /// held, landed on descriptors that the slot had been given since: a
    /// shader then read zeros from a live buffer.
    ///
    /// Lock order: the reverse map's shard, the index shard, then whatever a
    /// heap write takes (the card's open batch, its groups, the image
    /// shadow). `null` must not call this cache, and nobody may ask for an
    /// index shard while holding one of the heap's locks.
    pub fn forget_images_held(
        &self,
        images: &[(vk::Image, victory_mem::GpuEpoch)],
        retire: &crate::submit::Retire,
        null: &mut dyn FnMut(u32, NullKind),
    ) -> (Vec<(u32, NullKind)>, Vec<Tombstone>) {
        // V4 (true Architecture A): the card's image table entries of these
        // images die first (no lock of ours held: the hook's lock is taken
        // before ours elsewhere).
        if let Some(dead) = super::xlat::IMG_DEAD.get() {
            dead(images);
        }
        // vk-w23a: the images are dying before their views are taken, so a
        // view made of one after the take is refused ([`Self::get_born`]),
        // never cached where no retire takes it again.
        let early = w23a_on();
        if early {
            for &(image, _) in images {
                self.dying.hold(image);
            }
        }
        let views: Vec<Vec<vk::ImageView>> = images
            .iter()
            .map(|&(image, _)| self.take_views(image))
            .collect();
        let mut list: Vec<vk::Image> = images.iter().map(|&(i, _)| i).collect();
        let slots = self.take_slots(&mut list, !early, null);
        for (v, &(_, last)) in views.into_iter().zip(images) {
            self.retire_views(v, retire, last);
        }
        let tombs = images
            .iter()
            .map(|&(image, _)| Tombstone {
                dying: Arc::clone(&self.dying),
                images: TombImages::One(image),
            })
            .collect();
        (slots, tombs)
    }

    /// Wave 35: `image`'s cached views out of the map, in O(1) in the single
    /// shard owning `image` (no 16-shard linear scan).
    fn take_views(&self, image: vk::Image) -> Vec<vk::ImageView> {
        let shard = self.shard_for_image(image);
        let has = shard
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .by_image
            .contains_key(&image);
        if !has {
            return Vec::new();
        }
        let mut s = shard.write().unwrap_or_else(|e| e.into_inner());
        let keys = s.by_image.remove(&image).unwrap_or_default();
        let mut out = Vec::with_capacity(keys.len());
        let hold = super::tic_hold::on();
        let mut leaving = Vec::new();
        for k in keys {
            if let Some(e) = s.views.remove(&k) {
                if slot_audit_on() {
                    graveyard_note(&e.bytes, image);
                }
                if super::grave::on() {
                    super::grave::retired(
                        super::grave::Kind::Cache,
                        e.view,
                        image,
                        super::grave::word8(&e.bytes),
                        e.serial,
                        e.born_ms,
                    );
                }
                if hold {
                    leaving.push((e.view, image, super::grave::word8(&e.bytes)));
                }
                out.push(e.view);
            }
        }
        drop(s);
        // Before the caller can have them destroyed.
        super::tic_hold::leaving_many(&leaving);
        out
    }

    /// A new view over `r` was made: every older ring view overlapping `r`
    /// is retired (its slots nulled first and returned, as
    /// [`ViewCache::forget_image`]).
    pub fn retire_overlapping(
        &self,
        r: victory_mem::Range,
        retire: &crate::submit::Retire,
        last: victory_mem::GpuEpoch,
        null: &mut dyn FnMut(u32, NullKind),
    ) -> Vec<(u32, NullKind)> {
        let gone = self.drain_views(|k, _| k.ring.is_some_and(|v| v.intersect(&r).is_some()));
        self.retire_gone_lifted(gone, retire, last, null)
    }

    /// Ring views not used since `frame - max_age` are retired (same contract).
    pub fn age_out(
        &self,
        frame: u32,
        max_age: u32,
        retire: &crate::submit::Retire,
        last: victory_mem::GpuEpoch,
        null: &mut dyn FnMut(u32, NullKind),
    ) -> Vec<(u32, NullKind)> {
        let cutoff = frame.saturating_sub(max_age);
        let gone =
            self.drain_views(|k, e| k.ring.is_some() && e.stamp.load(Ordering::Relaxed) < cutoff);
        self.retire_gone_lifted(gone, retire, last, null)
    }

    /// The ring views' retire: [`Self::take_slots`], the images' tombstones
    /// lifted at `last` (the images are not ours to destroy).
    fn retire_gone_lifted(
        &self,
        gone: Vec<(vk::Image, vk::ImageView)>,
        retire: &crate::submit::Retire,
        last: victory_mem::GpuEpoch,
        null: &mut dyn FnMut(u32, NullKind),
    ) -> Vec<(u32, NullKind)> {
        if gone.is_empty() {
            // A ring pass that found nothing: no shard to lock, no take.
            return Vec::new();
        }
        let mut images: Vec<vk::Image> = gone.iter().map(|(i, _)| *i).collect();
        self.retire_views(gone.into_iter().map(|(_, v)| v).collect(), retire, last);
        // One hold (and one lift) a distinct image.
        images.sort_unstable();
        images.dedup();
        let slots = self.take_slots(&mut images.clone(), true, null);
        let tomb = Tombstone {
            dying: Arc::clone(&self.dying),
            images: TombImages::Many(images),
        };
        retire.after(last, Box::new(move || tomb.lift()));
        slots
    }

    /// (views, samplers) alive.
    pub fn counts(&self) -> (usize, usize) {
        let views = self
            .shards
            .iter()
            .map(|s| s.0.read().unwrap_or_else(|e| e.into_inner()).views.len())
            .sum();
        let samplers = self
            .samplers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len();
        (views, samplers)
    }

    pub fn destroy(self, dev: &Device) {
        for shard in self.shards.into_vec() {
            let s = shard.0.into_inner().unwrap_or_else(|e| e.into_inner());
            for e in s.views.into_values() {
                // SAFETY: the caller waited for the device: no work uses it.
                unsafe { dev.device.destroy_image_view(e.view, None) };
            }
        }
        let samplers = self
            .samplers
            .into_inner()
            .unwrap_or_else(|e| e.into_inner());
        for s in samplers.into_values() {
            // SAFETY: as above.
            unsafe { dev.device.destroy_sampler(s, None) };
        }
    }

    /// Removes every view whose `(image, entry)` matches `pred` from the
    /// map, returning `(image, view)` for each. Shards with no match are
    /// skipped without a write lock.
    fn drain_views(
        &self,
        pred: impl Fn(&ViewDesc, &Entry) -> bool,
    ) -> Vec<(vk::Image, vk::ImageView)> {
        let mut out = Vec::new();
        let hold = super::tic_hold::on();
        let mut leaving = Vec::new();
        for shard in self.shards.iter() {
            let shard = &shard.0;
            let any = shard
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .views
                .iter()
                .any(|(k, e)| pred(k, e));
            if !any {
                continue;
            }
            let mut s = shard.write().unwrap_or_else(|e| e.into_inner());
            let mut removed_keys: Vec<ViewDesc> = Vec::new();
            s.views.retain(|k, e| {
                if pred(k, e) {
                    if super::grave::on() {
                        super::grave::retired(
                            super::grave::Kind::Ring,
                            e.view,
                            k.image,
                            super::grave::word8(&e.bytes),
                            e.serial,
                            e.born_ms,
                        );
                    }
                    if hold {
                        leaving.push((e.view, k.image, super::grave::word8(&e.bytes)));
                    }
                    out.push((k.image, e.view));
                    removed_keys.push(*k);
                    false
                } else {
                    true
                }
            });
            for k in removed_keys {
                if let Some(list) = s.by_image.get_mut(&k.image) {
                    if let Some(pos) = list.iter().position(|x| x == &k) {
                        list.swap_remove(pos);
                    }
                    if list.is_empty() {
                        s.by_image.remove(&k.image);
                    }
                }
            }
        }
        super::tic_hold::leaving_many(&leaving);
        out
    }

    /// Holds every image of `images` dying (one hold each entry: the caller
    /// owes a [`Tombstone::lift`] for each), then takes their slots out of
    /// the index, each nulled by `null` under its shard's lock
    /// ([`Self::forget_images_held`] says why), and returns them (`images`
    /// is sorted and deduplicated here). One lock of each index shard for the whole list (a shard that
    /// notes no image is let go at once).
    /// `hold`: the images are held dying here (false: the caller held each
    /// once already).
    fn take_slots(
        &self,
        images: &mut Vec<vk::Image>,
        hold: bool,
        null: &mut dyn FnMut(u32, NullKind),
    ) -> Vec<(u32, NullKind)> {
        if images.is_empty() {
            return Vec::new();
        }
        // Before any take: a checked note in a shard not taken yet sees
        // the hold (`Dying`).
        if hold {
            for &img in images.iter() {
                self.dying.hold(img);
            }
        }
        images.sort_unstable();
        images.dedup();
        // After the holds, before the first null ([`Self::take_gen`]).
        self.taken.fetch_add(1, Ordering::SeqCst);
        let mut slots = Vec::new();
        if shard_mask_on() {
            let mut masks = Vec::with_capacity(images.len());
            let mut union_mask = 0u64;
            for &img in images.iter() {
                let m = self.take_image_shards(img);
                masks.push(m);
                union_mask |= m;
            }
            if union_mask == 0 {
                return slots;
            }
            let mut bits = union_mask;
            while bits != 0 {
                let sh = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let sh_bit = 1u64 << sh;
                let mut ix = self.index[sh].0.lock().unwrap_or_else(|e| e.into_inner());
                if ix.ids.is_empty() {
                    continue;
                }
                let from = slots.len();
                for (&img, &m) in images.iter().zip(masks.iter()) {
                    if (m & sh_bit) != 0 {
                        ix.take_image_into(img, &mut slots);
                    }
                }
                for &(slot, kind) in &slots[from..] {
                    null(slot, kind);
                    self.occupied.set(slot, false);
                }
            }
            return slots;
        }
        for shard in self.index.iter() {
            let mut ix = shard.0.lock().unwrap_or_else(|e| e.into_inner());
            if ix.ids.is_empty() {
                continue;
            }
            let from = slots.len();
            for &img in images.iter() {
                ix.take_image_into(img, &mut slots);
            }
            for &(slot, kind) in &slots[from..] {
                // The null, then the bit: the lock-free readers of the bit
                // take a clear one for a slot that nobody will null any more.
                null(slot, kind);
                self.occupied.set(slot, false);
            }
        }
        slots
    }

    /// Hands `views` to the retire queue after `last`, each destroyed then.
    fn retire_views(
        &self,
        views: Vec<vk::ImageView>,
        retire: &crate::submit::Retire,
        last: victory_mem::GpuEpoch,
    ) {
        if views.is_empty() {
            return;
        }
        // Views exist only after `get` set the device.
        let dev = self.dev.get().expect("views exist, so the device is set");
        for v in views {
            let d = Arc::clone(dev);
            retire.after(
                last,
                Box::new(move || {
                    // SAFETY: the retire queue runs this after `last` has
                    // passed on every queue, so the card no longer uses
                    // the view; the device outlives the cache.
                    unsafe { d.destroy_image_view(v, None) };
                    if super::grave::on() {
                        super::grave::destroyed(v);
                    }
                    if super::tic_hold::on() {
                        super::tic_hold::destroyed(v);
                    }
                }),
            );
        }
    }

    /// Tests: images held dying now.
    #[cfg(test)]
    fn dying_held(&self) -> usize {
        self.dying.held()
    }
}

/// A [`Tombstone`]'s images (one, the common case, needs no allocation).
enum TombImages {
    One(vk::Image),
    Many(Vec<vk::Image>),
}

/// vk-fix-slot-audit: images a retire took out of the index, dying for
/// every shard ([`ViewCache::note_slot_checked`] refuses them) until
/// [`Self::lift`]. Dropping one without lifting leaves the images refused for
/// copies (harmless for a destroyed image, but a later image with the same
/// handle would have its copies nulled), so callers lift it once the image
/// is gone.
#[must_use = "lift the tombstone once the image is destroyed"]
pub struct Tombstone {
    dying: Arc<Dying>,
    images: TombImages,
}

impl Tombstone {
    /// The images are no longer dying (their handles may name new images).
    /// One map shard lock an image (it was every index shard's).
    pub fn lift(self) {
        match &self.images {
            TombImages::One(img) => self.dying.lift(*img),
            TombImages::Many(v) => v.iter().for_each(|&img| self.dying.lift(img)),
        }
    }
}

/// `VICTORY_VK_SLOT_AUDIT=1` (diagnostic, default off): the forgotten
/// views' descriptors are kept in [`graveyard`] so the slot audit can name
/// the image a dangling slot's descriptor was made for.
pub fn slot_audit_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_SLOT_AUDIT").is_ok_and(|v| v.trim() == "1"))
}

/// A forgotten view's descriptor (its first 8 bytes): the image it was of
/// and when ([`slot_audit_on`] only).
#[derive(Clone, Copy, Debug)]
pub struct Grave {
    pub image: vk::Image,
    pub at: std::time::Instant,
}

fn graveyard_map() -> &'static Mutex<HashMap<u64, Grave>> {
    static G: OnceLock<Mutex<HashMap<u64, Grave>>> = OnceLock::new();
    G.get_or_init(|| Mutex::new(HashMap::new()))
}

fn graveyard_note(bytes: &DescBytes, image: vk::Image) {
    let mut b = [0u8; 8];
    let n = usize::from(bytes.len).min(8);
    b[..n].copy_from_slice(&bytes.bytes[..n]);
    let mut g = graveyard_map().lock().unwrap_or_else(|e| e.into_inner());
    if g.len() >= 1 << 21 {
        g.clear();
    }
    g.insert(
        u64::from_le_bytes(b),
        Grave {
            image,
            at: std::time::Instant::now(),
        },
    );
}

/// The forgotten view whose descriptor's first `stride` bytes are `word`
/// ([`slot_audit_on`] only; the latest one forgotten with those bytes).
pub fn graveyard(word: u64, stride: u64) -> Option<Grave> {
    // The image array keeps a descriptor's first `stride` bytes, and image
    // descriptors are that long (NVIDIA: 4), so the key is the word itself.
    let mask = if stride >= 8 {
        u64::MAX
    } else {
        (1u64 << (stride.max(1) * 8)) - 1
    };
    let g = graveyard_map().lock().unwrap_or_else(|e| e.into_inner());
    g.get(&(word & mask)).copied()
}

/// A view of `key`'s image, made with `vkCreateImageView`.
fn make_view(dev: &Device, key: &ViewDesc) -> Result<vk::ImageView> {
    let ci = vk::ImageViewCreateInfo::default()
        .image(key.image)
        .view_type(key.view_type)
        .format(key.format)
        .components(vk::ComponentMapping {
            r: key.components[0],
            g: key.components[1],
            b: key.components[2],
            a: key.components[3],
        })
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(key.aspect)
                .base_mip_level(key.base_mip)
                .level_count(key.mips)
                .base_array_layer(key.base_layer)
                .layer_count(key.layers),
        );
    // SAFETY: valid create info; the image is alive (the caller's contract).
    unsafe { dev.device.create_image_view(&ci, None) }
        .map_err(|e| Error::vk("vkCreateImageView", e))
}

/// The descriptor bytes of `view` in `GENERAL`, sampled or storage, from
/// `vkGetDescriptorEXT`.
fn descriptor_bytes(dev: &Device, view: vk::ImageView, storage: bool) -> Result<DescBytes> {
    let dbuf = dev
        .dbuf
        .as_ref()
        .ok_or(Error::Unsupported("VK_EXT_descriptor_buffer"))?;
    let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
    // SAFETY: plain query into a valid chain.
    unsafe {
        dev.instance
            .get_physical_device_properties2(dev.pdev, &mut p2)
    };
    let info = vk::DescriptorImageInfo::default()
        .image_view(view)
        .image_layout(vk::ImageLayout::GENERAL);
    let (ty, size, data) = if storage {
        (
            vk::DescriptorType::STORAGE_IMAGE,
            props.storage_image_descriptor_size,
            vk::DescriptorDataEXT {
                p_storage_image: &info,
            },
        )
    } else {
        (
            vk::DescriptorType::SAMPLED_IMAGE,
            props.sampled_image_descriptor_size,
            vk::DescriptorDataEXT {
                p_sampled_image: &info,
            },
        )
    };
    if size == 0 || size > DESC_BYTES_MAX {
        return Err(Error::Unsupported("a view descriptor wider than 64 bytes"));
    }
    let mut bytes = [0u8; DESC_BYTES_MAX];
    let get = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
    // SAFETY: valid get info (`info` is alive here); the slice is the driver's
    // size for this type, at most `DESC_BYTES_MAX` bytes.
    unsafe { dbuf.get_descriptor(&get, &mut bytes[..size]) };
    Ok(DescBytes {
        bytes,
        len: size as u8,
    })
}

/// `VICTORY_VK_FORCE_AF=2..=16` (0 / unset = off): raise minimum anisotropy on
/// eligible linear mip-mapped samplers so distant roads/ground stay sharp even
/// when the console title leaves `<anisotropicFiltering>` at 0.
fn force_af_override() -> u32 {
    static LEVEL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = std::env::var("VICTORY_VK_FORCE_AF")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| v >= 2)
            .map(|v| v.min(16))
            .unwrap_or(0);
        if level >= 2 {
            tracing::info!(
                level,
                "vk: forcing minimum anisotropic filtering on linear mip-mapped samplers (VICTORY_VK_FORCE_AF)"
            );
        }
        level
    })
}

/// Effective anisotropy for `d` given a `VICTORY_VK_FORCE_AF` floor (`0` = off).
/// Only upgrades linear mip-mapped non-comparison `WEIGHTED_AVERAGE` samplers
/// with a non-degenerate LOD range (keeping nearest, shadow-compare, HiZ
/// min/max, unnormalized and 2D/single-mip samplers untouched and VVL-clean).
fn effective_anisotropy(d: &SamplerDesc, force_af: u32) -> u32 {
    if force_af > 1
        && !d.unnormalized
        && d.reduction == vk::SamplerReductionMode::WEIGHTED_AVERAGE
        && d.compare.is_none()
        && d.min == vk::Filter::LINEAR
        && d.mag == vk::Filter::LINEAR
        && d.mip == vk::SamplerMipmapMode::LINEAR
        && f32::from_bits(d.max_lod) > f32::from_bits(d.min_lod)
    {
        d.max_anisotropy.max(force_af.min(16))
    } else {
        d.max_anisotropy
    }
}

/// A sampler with every field of `d` (and the reduction and custom border
/// colour structs when they apply).
fn make_sampler(dev: &Device, d: &SamplerDesc) -> Result<vk::Sampler> {
    let max_anisotropy = effective_anisotropy(d, force_af_override());
    let mut red = vk::SamplerReductionModeCreateInfo::default().reduction_mode(d.reduction);
    let mut custom = d.border_rgba.map(|rgba| {
        vk::SamplerCustomBorderColorCreateInfoEXT::default()
            .custom_border_color(vk::ClearColorValue {
                float32: rgba.map(f32::from_bits),
            })
            .format(vk::Format::UNDEFINED)
    });
    let mut ci = vk::SamplerCreateInfo::default()
        .mag_filter(d.mag)
        .min_filter(d.min)
        .mipmap_mode(d.mip)
        .address_mode_u(d.address[0])
        .address_mode_v(d.address[1])
        .address_mode_w(d.address[2])
        .mip_lod_bias(f32::from_bits(d.mip_bias))
        .anisotropy_enable(max_anisotropy > 1)
        .max_anisotropy(max_anisotropy as f32)
        .compare_enable(d.compare.is_some())
        .compare_op(d.compare.unwrap_or(vk::CompareOp::NEVER))
        .min_lod(f32::from_bits(d.min_lod))
        .max_lod(f32::from_bits(d.max_lod))
        .border_color(d.border)
        .unnormalized_coordinates(d.unnormalized)
        .push_next(&mut red);
    if let Some(c) = custom.as_mut() {
        ci = ci.push_next(c);
    }
    // SAFETY: valid create info; the chained structs live across the call.
    unsafe { dev.device.create_sampler(&ci, None) }.map_err(|e| Error::vk("vkCreateSampler", e))
}

impl Default for ViewCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::desc::heap::SamplerHeap;
    use crate::submit::Retire;
    use crate::testkit::Kit;
    use victory_mem::{GpuEpoch, Range};

    fn img(n: u64) -> vk::Image {
        use ash::vk::Handle;
        vk::Image::from_raw(n)
    }

    /// For the tests of the index alone: no heap, so nothing to null.
    fn unseen(_: u32, _: NullKind) {}

    fn sorted(mut v: Vec<(u32, NullKind)>) -> Vec<(u32, NullKind)> {
        v.sort_by_key(|&(s, _)| s);
        v
    }

    /// vk-fix-slot-audit (playtest-house-20261209: device lost reading an
    /// image destroyed 14-19 s before): a copy that notes its destination
    /// under an image *after* the image's retire took its slots made an index
    /// entry no retire takes again, so the destination kept the destroyed
    /// image's descriptor. A retire's take now leaves the image dying in
    /// every shard: a checked note of it is refused (and the slot leaves the
    /// index), until the tombstone is lifted (the image destroyed), after
    /// which the handle is anyone's again. Plain notes (a texture's current
    /// image) are not refused.
    #[test]
    fn a_copy_noted_after_the_retire_took_its_image_is_refused() {
        let cache = ViewCache::new();
        let retire = Retire::new();
        let epoch = GpuEpoch([1, 0, 0]);
        let (a, b) = (img(0xA0), img(0xB0));
        let far = 128 * 9 + 3;
        cache.note_slot(a, 10, NullKind::SampledImage);
        cache.note_slot(b, 20, NullKind::SampledImage);
        let gen0 = cache.take_gen();
        // The retire of `a`: its slots taken, the caller not yet nulling.
        let (slots, tomb) = cache.forget_image_held(a, &retire, epoch, &mut unseen);
        assert_eq!(slots, vec![(10, NullKind::SampledImage)]);
        assert_ne!(cache.take_gen(), gen0, "the take is seen by copiers");
        // A copy of slot 10 (still holding `a`'s descriptor) into 20 and into
        // a slot of another shard: both refused, and 20 leaves `b` too (the
        // copier stores the image null there).
        assert!(!cache.note_slot_checked(a, 20, NullKind::SampledImage));
        assert!(!cache.note_slot_checked(a, far, NullKind::StorageImage));
        assert_eq!(cache.slot_image(20), None);
        assert_eq!(cache.slot_image(far), None);
        assert!(cache.slot_dying(20, a) && cache.slot_dying(far, a));
        assert!(!cache.slot_dying(20, b));
        // The index never lists a slot under `a` again: nothing escapes the
        // nulls of this retire.
        assert!(
            cache
                .forget_image(a, &retire, epoch, &mut unseen)
                .is_empty()
        );
        // Other images are noted as ever, checked or not.
        assert!(cache.note_slot_checked(b, 21, NullKind::SampledImage));
        assert_eq!(cache.slot_image(21), Some((b, NullKind::SampledImage)));
        // `forget_image` (not held) queued its own lift for `epoch`; the held
        // tombstone still stands until its owner lifts it.
        assert_eq!(retire.reached(epoch), 1);
        assert!(!cache.note_slot_checked(a, 22, NullKind::SampledImage));
        // The image is destroyed: a new image may have its handle.
        tomb.lift();
        assert!(!cache.slot_dying(22, a));
        assert!(cache.note_slot_checked(a, 22, NullKind::SampledImage));
        assert_eq!(
            cache.forget_image(a, &retire, epoch, &mut unseen),
            vec![(22, NullKind::SampledImage)]
        );
        retire.run_all();
        assert!(cache.note_slot_checked(a, 23, NullKind::SampledImage));
    }

    /// vk-desc-sync-fast: a batch retire takes every image's slots in one
    /// pass (any shard, a repeated image once), holds each entry dying (one
    /// tombstone each, in order), and the lifts leave nothing held.
    #[test]
    fn a_batch_retire_takes_every_image_and_each_tombstone_lifts_its_own() {
        let cache = ViewCache::new();
        let retire = Retire::new();
        let (e1, e2) = (GpuEpoch([1, 0, 0]), GpuEpoch([2, 0, 0]));
        let (a, b, c, d) = (img(0xA0), img(0xB0), img(0xC0), img(0xD0));
        let far = 128 * 40 + 9;
        cache.note_slot(a, 10, NullKind::SampledImage);
        cache.note_slot(a, far, NullKind::StorageImage);
        cache.note_slot(b, 300, NullKind::SampledImage);
        cache.note_slot(d, 301, NullKind::SampledImage);
        let gen0 = cache.take_gen();
        // `c` names no slot (a retired texture's usual case); `a` twice.
        let (slots, tombs) =
            cache.forget_images_held(&[(a, e1), (b, e2), (c, e1), (a, e2)], &retire, &mut unseen);
        assert_eq!(
            sorted(slots),
            vec![
                (10, NullKind::SampledImage),
                (300, NullKind::SampledImage),
                (far, NullKind::StorageImage),
            ]
        );
        assert_eq!(cache.take_gen(), gen0 + 1, "one take for the batch");
        assert_eq!(tombs.len(), 4);
        for s in [10, 300, far] {
            assert!(!cache.occupied.maybe(s));
        }
        assert_eq!(cache.slot_image(301), Some((d, NullKind::SampledImage)));
        for (i, x) in [a, b, c].into_iter().enumerate() {
            assert!(!cache.note_slot_checked(x, 400 + i as u32, NullKind::SampledImage));
            assert!(cache.slot_dying(7, x));
        }
        assert!(cache.note_slot_checked(d, 410, NullKind::SampledImage));
        let mut tombs = tombs.into_iter();
        // `a`'s first tombstone: its second still holds it.
        tombs.next().unwrap().lift();
        assert!(!cache.note_slot_checked(a, 420, NullKind::SampledImage));
        for t in tombs {
            t.lift();
        }
        assert_eq!(cache.dying_held(), 0, "every hold lifted");
        for x in [a, b, c] {
            assert!(!cache.slot_dying(7, x));
        }
        assert!(cache.note_slot_checked(a, 420, NullKind::SampledImage));
        assert_eq!(cache.slot_image(420), Some((a, NullKind::SampledImage)));
    }

    /// vk-desc-sync-fast: the process-wide dying set keeps vk-fix-slot-audit's
    /// contract under a race: while one thread retires images, others make
    /// checked notes of them in every shard. Each note is either among the
    /// slots its image's retire took, or refused; nothing is left in the
    /// index under a retired image, and every hold is lifted at the end.
    #[test]
    fn checked_notes_racing_retires_are_taken_or_refused() {
        use std::sync::atomic::AtomicBool;
        const IMAGES: u64 = 400;
        let cache = Arc::new(ViewCache::new());
        let retire = Retire::new();
        let epoch = GpuEpoch([1, 0, 0]);
        let done = Arc::new(AtomicBool::new(false));
        let noters: Vec<_> = (0..4u32)
            .map(|t| {
                let (cache, done) = (Arc::clone(&cache), Arc::clone(&done));
                std::thread::spawn(move || {
                    // (image, slot) of each accepted note.
                    let mut noted = Vec::new();
                    let mut n = t.wrapping_mul(0x9E37_79B9);
                    while !done.load(Ordering::Relaxed) {
                        let image = 1 + u64::from(n.wrapping_mul(2_654_435_761) >> 8) % IMAGES;
                        // Spread over every shard (and its pages).
                        let slot = n.wrapping_mul(40_503) % (128 * 64 * 4);
                        if cache.note_slot_checked(img(image), slot, NullKind::SampledImage) {
                            noted.push((image, slot));
                        }
                        n = n.wrapping_add(1);
                    }
                    noted
                })
            })
            .collect();
        let mut tombs = Vec::new();
        let mut took = 0usize;
        for chunk in (1..=IMAGES).collect::<Vec<_>>().chunks(16) {
            std::thread::sleep(std::time::Duration::from_micros(200));
            let batch: Vec<_> = chunk.iter().map(|&i| (img(i), epoch)).collect();
            let (slots, t) = cache.forget_images_held(&batch, &retire, &mut unseen);
            took += slots.len();
            tombs.extend(t);
        }
        // Notes keep coming after the last retire: all refused.
        std::thread::sleep(std::time::Duration::from_millis(5));
        done.store(true, Ordering::Relaxed);
        let noted: Vec<(u64, u32)> = noters.into_iter().flat_map(|h| h.join().unwrap()).collect();
        assert!(
            !noted.is_empty() && took > 0,
            "the race ran ({} notes, {took} taken)",
            noted.len()
        );
        // Every image is retired (dying): a note accepted after its take
        // would be left in the index.
        for (image, slot) in &noted {
            if let Some((i, _)) = cache.slot_image(*slot) {
                panic!(
                    "slot {slot} still names image {:#x} after every retire (noted {image:#x})",
                    ash::vk::Handle::as_raw(i)
                );
            }
        }
        assert_eq!(cache.dying_held(), IMAGES as usize);
        for t in tombs {
            t.lift();
        }
        assert_eq!(cache.dying_held(), 0);
        assert!(cache.note_slot_checked(img(1), 5, NullKind::SampledImage));
    }

    /// What a slot of the tests' own heap holds.
    const IMAGE: u32 = 1;
    const NULL: u32 = 2;
    const BUFFER: u32 = 3;

    /// A title thread gives `slot` to a buffer, as `vkdesc` does it: the
    /// index lets go of the slot (nothing to do for one it does not note),
    /// then the descriptor is written.
    fn give_to_buffer(cache: &ViewCache, heap: &[AtomicU32], slot: u32) {
        if cache.maybe_noted(slot) {
            cache.slot_cleared(slot);
        }
        heap[slot as usize].store(BUFFER, Ordering::Relaxed);
    }

    /// A slot whose image is being retired is given to a buffer before the
    /// null is written. `late`: the retire writes its nulls after the take,
    /// with no lock held, as it once did. The buffer's descriptor was then
    /// replaced by the image null, which a shader reads as zeros. Under the
    /// lock, the writer waits for the null and writes over it.
    #[test]
    fn a_slot_given_to_a_buffer_while_its_image_retires_keeps_the_buffer() {
        use std::sync::mpsc::channel;
        use std::time::Duration;
        let retire = Retire::new();
        for late in [true, false] {
            let cache = ViewCache::new();
            let heap = [const { AtomicU32::new(IMAGE) }; 16];
            cache.note_slot(img(0xA0), 10, NullKind::SampledImage);
            let (go, wait) = channel::<()>();
            let (written, seen) = channel::<()>();
            std::thread::scope(|s| {
                let (cache, heap) = (&cache, &heap);
                s.spawn(move || {
                    wait.recv().unwrap();
                    give_to_buffer(cache, heap, 10);
                    written.send(()).unwrap();
                });
                let null = |slot: u32| heap[slot as usize].store(NULL, Ordering::Relaxed);
                let (slots, tomb) = cache.forget_image_held(
                    img(0xA0),
                    &retire,
                    GpuEpoch([1, 0, 0]),
                    &mut |slot, _| {
                        if !late {
                            go.send(()).unwrap();
                            // The writer cannot be done before this returns.
                            assert!(seen.recv_timeout(Duration::from_millis(50)).is_err());
                            null(slot);
                        }
                    },
                );
                assert_eq!(slots, vec![(10, NullKind::SampledImage)]);
                if late {
                    go.send(()).unwrap();
                }
                seen.recv().unwrap();
                if late {
                    slots.iter().for_each(|&(slot, _)| null(slot));
                }
                tomb.lift();
            });
            let want = if late { NULL } else { BUFFER };
            assert_eq!(heap[10].load(Ordering::Relaxed), want, "late: {late}");
            assert_eq!(cache.slot_image(10), None);
        }
    }

    /// The same race at speed: batches of images retire while three threads
    /// give their slots, in every shard, to buffers. Every slot ends as its
    /// last writer left it.
    #[test]
    fn slots_given_to_buffers_while_batches_retire_keep_the_buffers() {
        const SLOTS: u32 = 128 * 64;
        const IMAGES: u32 = 64;
        let retire = Retire::new();
        let cache = ViewCache::new();
        let heap: Vec<AtomicU32> = (0..SLOTS).map(|_| AtomicU32::new(0)).collect();
        let nulled = AtomicU32::new(0);
        for round in 0..40u32 {
            for slot in 0..SLOTS {
                let image = img(u64::from(round * IMAGES + slot * 7 % IMAGES) + 1);
                cache.note_slot(image, slot, NullKind::SampledImage);
                heap[slot as usize].store(IMAGE, Ordering::Relaxed);
            }
            let start = std::sync::Barrier::new(4);
            std::thread::scope(|s| {
                for w in 0..3u32 {
                    let (cache, heap, start) = (&cache, &heap, &start);
                    s.spawn(move || {
                        start.wait();
                        // One in four slots is left to the retire.
                        for slot in (0..SLOTS).filter(|s| s % 4 == w) {
                            // Out of step with the retire's walk of the shards.
                            give_to_buffer(cache, heap, (slot * 8 + w + 8191 * w) % SLOTS);
                        }
                    });
                }
                start.wait();
                let images: Vec<_> = (0..IMAGES)
                    .map(|i| (img(u64::from(round * IMAGES + i) + 1), GpuEpoch([1, 0, 0])))
                    .collect();
                for batch in images.chunks(8) {
                    let (_, tombs) = cache.forget_images_held(batch, &retire, &mut |slot, _| {
                        heap[slot as usize].store(NULL, Ordering::Relaxed);
                        nulled.fetch_add(1, Ordering::Relaxed);
                    });
                    tombs.into_iter().for_each(Tombstone::lift);
                }
            });
            let mut given = vec![false; SLOTS as usize];
            for w in 0..3u32 {
                for slot in (0..SLOTS).filter(|s| s % 4 == w) {
                    given[((slot * 8 + w + 8191 * w) % SLOTS) as usize] = true;
                }
            }
            for (slot, given) in given.into_iter().enumerate() {
                let want = if given { BUFFER } else { NULL };
                assert_eq!(heap[slot].load(Ordering::Relaxed), want, "slot {slot}");
            }
        }
        assert!(nulled.load(Ordering::Relaxed) > 0, "the retires took slots");
    }

    /// The ring views' retire (`retire_overlapping`, `age_out`) leaves their
    /// images dying until `last`, then lifts them itself.
    #[test]
    fn ring_retires_lift_their_tombstones_at_last() {
        let cache = ViewCache::new();
        let retire = Retire::new();
        let epoch = GpuEpoch([2, 0, 0]);
        let a = img(0xA0);
        cache.note_slot(a, 5, NullKind::SampledImage);
        // No view of `a` exists: the ring paths find none (nothing to drain),
        // and leave the index alone.
        assert!(
            cache
                .age_out(100, 1, &retire, epoch, &mut unseen)
                .is_empty()
        );
        assert_eq!(cache.slot_image(5), Some((a, NullKind::SampledImage)));
        assert_eq!(retire.pending(), 0);
        let slots = cache.forget_image(a, &retire, epoch, &mut unseen);
        assert_eq!(slots, vec![(5, NullKind::SampledImage)]);
        assert!(!cache.note_slot_checked(a, 6, NullKind::SampledImage));
        assert_eq!(retire.reached(GpuEpoch([1, 0, 0])), 0, "not yet");
        assert!(!cache.note_slot_checked(a, 6, NullKind::SampledImage));
        assert_eq!(retire.reached(epoch), 1);
        assert!(cache.note_slot_checked(a, 6, NullKind::SampledImage));
    }

    /// vk-l3-desc-shrink: the 4-byte index (image ids per shard) keeps the
    /// old contract with no device: a slot names one image, noting it again
    /// moves it or changes its kind, a cleared slot leaves, `forget_image`
    /// returns exactly the image's slots with their kinds, and freed ids are
    /// reused without mixing images up.
    #[test]
    fn vk_cpu_slots_cleared_is_slot_cleared_of_each_one_lock_a_shard() {
        // V3 (true Architecture A's batched image let-go): a page's slots
        // and slots of other shards, some never noted, cleared in one call:
        // the same index as `slot_cleared` of each.
        let one = ViewCache::new();
        let many = ViewCache::new();
        let (a, b) = (img(0xA0), img(0xB0));
        let far = 128 * 64 + 5;
        let noted = [3u32, 4, 5, 127, 128, 130, far, far + 1];
        for c in [&one, &many] {
            for &s in &noted {
                c.note_slot(if s % 2 == 0 { a } else { b }, s, NullKind::SampledImage);
            }
        }
        let clear = [3u32, 5, 6, 127, 128, far + 1];
        for &s in &clear {
            one.slot_cleared(s);
        }
        many.slots_cleared(&clear);
        many.slots_cleared(&[]);
        for s in (0..260).chain(far - 2..far + 4) {
            assert_eq!(one.slot_image(s), many.slot_image(s), "slot {s}");
            assert_eq!(one.occupied.maybe(s), many.occupied.maybe(s), "slot {s}");
        }
        assert!(many.slot_image(4).is_some() && many.slot_image(far).is_some());
        assert!(many.slot_image(5).is_none() && many.slot_image(128).is_none());
    }

    #[test]
    fn compact_index_moves_clears_and_recycles_ids() {
        let cache = ViewCache::new();
        let retire = Retire::new();
        let epoch = GpuEpoch([1, 0, 0]);
        let (a, b, c) = (img(0xA0), img(0xB0), img(0xC0));
        // Slots in one shard (0..128) and in others (128 *  k) and past the
        // first 64 shards' pages (128 * 64 + 5).
        let far = 128 * 64 + 5;
        cache.note_slot(a, 10, NullKind::SampledImage);
        cache.note_slot(a, 11, NullKind::StorageImage);
        cache.note_slot(a, 200, NullKind::SampledImage);
        cache.note_slot(a, far, NullKind::StorageImage);
        cache.note_slot(b, 12, NullKind::SampledImage);
        // Moves 12 from b to a (b has no slot left: its id is freed).
        cache.note_slot(a, 12, NullKind::SampledImage);
        // Same image, new kind.
        cache.note_slot(a, 10, NullKind::StorageImage);
        // c takes b's freed id in shard 0.
        cache.note_slot(c, 13, NullKind::SampledImage);
        cache.note_slot(a, 14, NullKind::SampledImage);
        cache.slot_cleared(14);
        // Never noted: filtered without the lock, and harmless.
        cache.slot_cleared(15);
        cache.slot_cleared(crate::desc::HOST_VIEW_SLOTS + 7);
        assert!(cache.occupied.maybe(10) && !cache.occupied.maybe(14));
        assert!(!cache.occupied.maybe(15));
        assert_eq!(
            cache.forget_image(b, &retire, epoch, &mut unseen),
            Vec::new(),
            "b has no slot left"
        );
        assert_eq!(
            sorted(cache.forget_image(a, &retire, epoch, &mut unseen)),
            vec![
                (10, NullKind::StorageImage),
                (11, NullKind::StorageImage),
                (12, NullKind::SampledImage),
                (200, NullKind::SampledImage),
                (far, NullKind::StorageImage),
            ]
        );
        for s in [10, 11, 12, 200, far] {
            assert!(!cache.occupied.maybe(s), "slot {s} left the filter");
        }
        assert!(
            cache
                .forget_image(a, &retire, epoch, &mut unseen)
                .is_empty()
        );
        // a's ids are free; new images reuse them and stay distinct.
        let d = img(0xD0);
        cache.note_slot(d, 10, NullKind::SampledImage);
        cache.note_slot(a, 11, NullKind::Uniform);
        assert_eq!(
            cache.forget_image(c, &retire, epoch, &mut unseen),
            vec![(13, NullKind::SampledImage)]
        );
        assert_eq!(
            cache.forget_image(d, &retire, epoch, &mut unseen),
            vec![(10, NullKind::SampledImage)]
        );
        assert_eq!(
            cache.forget_image(a, &retire, epoch, &mut unseen),
            vec![(11, NullKind::Uniform)]
        );
        for k in [
            NullKind::SampledImage,
            NullKind::StorageImage,
            NullKind::UniformTexel,
            NullKind::StorageTexel,
            NullKind::Uniform,
            NullKind::Storage,
        ] {
            assert_eq!(kind_of(kind_code(k)), k);
        }
    }

    /// Many images through one shard: the id table stays as small as the
    /// live images (ids recycled), and a slot moved between images many
    /// times ends up under the last.
    #[test]
    fn compact_index_ids_stay_bounded() {
        let mut ix = Index::default();
        for n in 1..=10_000u64 {
            ix.note(img(n), (n % 100) as u32, NullKind::SampledImage);
        }
        assert!(ix.entries.len() <= 101, "{} ids", ix.entries.len());
        assert_eq!(ix.ids.len(), 100);
        for s in 0..100u32 {
            let last = (9_901..=10_000u64).find(|n| (n % 100) as u32 == s).unwrap();
            assert_eq!(ix.take_image(img(last)), vec![(s, NullKind::SampledImage)]);
        }
        assert!(ix.ids.is_empty());
        assert!(ix.by_slot.iter().all(|&v| v == 0));
    }

    fn image(dev: &Device) -> (vk::Image, vk::DeviceMemory) {
        let d = &dev.device;
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: 8,
                height: 8,
                depth: 1,
            })
            .mip_levels(2)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE);
        // SAFETY: valid create info; freed by `free_image`.
        unsafe {
            let image = d.create_image(&ci, None).unwrap();
            let req = d.get_image_memory_requirements(image);
            let ty = dev
                .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .unwrap();
            let memory = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty),
                    None,
                )
                .unwrap();
            d.bind_image_memory(image, memory, 0).unwrap();
            (image, memory)
        }
    }

    fn free_image(dev: &Device, (image, memory): (vk::Image, vk::DeviceMemory)) {
        // SAFETY: idle; its views were retired and run first.
        unsafe {
            dev.device.destroy_image(image, None);
            dev.device.free_memory(memory, None);
        }
    }

    fn key(image: vk::Image) -> ViewDesc {
        ViewDesc {
            image,
            view_type: vk::ImageViewType::TYPE_2D,
            format: vk::Format::R8G8B8A8_UNORM,
            components: [vk::ComponentSwizzle::IDENTITY; 4],
            base_mip: 0,
            mips: 2,
            base_layer: 0,
            layers: 1,
            aspect: vk::ImageAspectFlags::COLOR,
            storage: false,
            twin: false,
            ring: None,
        }
    }

    /// What `vkGetDescriptorEXT` says for `view` (the bytes `get` must give).
    fn expected(dev: &Device, view: vk::ImageView, storage: bool) -> Vec<u8> {
        let mut p = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p);
        // SAFETY: a plain query; `p` outlives it.
        unsafe {
            dev.instance
                .get_physical_device_properties2(dev.pdev, &mut p2)
        };
        let info = vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL);
        let (ty, size, data) = if storage {
            (
                vk::DescriptorType::STORAGE_IMAGE,
                p.storage_image_descriptor_size,
                vk::DescriptorDataEXT {
                    p_storage_image: &info,
                },
            )
        } else {
            (
                vk::DescriptorType::SAMPLED_IMAGE,
                p.sampled_image_descriptor_size,
                vk::DescriptorDataEXT {
                    p_sampled_image: &info,
                },
            )
        };
        let mut out = vec![0u8; size];
        let get = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
        // SAFETY: valid get info; `out` is the driver's size.
        unsafe { dev.dbuf.as_ref().unwrap().get_descriptor(&get, &mut out) };
        out
    }

    #[test]
    fn vk_gpu_same_key_same_view_and_forget_returns_slots() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let a = image(dev);
        let b = image(dev);
        let cache = ViewCache::new();
        let retire = Retire::new();
        let (v1, d1) = cache.get(dev, &key(a.0), 1).unwrap();
        let (v2, d2) = cache.get(dev, &key(a.0), 2).unwrap();
        assert_eq!((v1, d1), (v2, d2), "same key, same view and bytes");
        assert_eq!(d1.as_slice(), expected(dev, v1, false).as_slice());
        let storage = ViewDesc {
            storage: true,
            ..key(a.0)
        };
        let (vs, ds) = cache.get(dev, &storage, 2).unwrap();
        assert_ne!(vs, v1);
        assert_eq!(ds.as_slice(), expected(dev, vs, true).as_slice());
        let mip1 = ViewDesc {
            base_mip: 1,
            mips: 1,
            ..key(a.0)
        };
        assert_ne!(
            cache.get(dev, &mip1, 2).unwrap().0,
            v1,
            "the whole key counts"
        );
        let (vb, _) = cache.get(dev, &key(b.0), 2).unwrap();
        assert_eq!(cache.counts().0, 4);
        // Twins are refused (U3: none needed).
        let twin = ViewDesc {
            twin: true,
            ..key(a.0)
        };
        assert!(matches!(
            cache.get(dev, &twin, 2),
            Err(crate::error::Error::Unsupported(_))
        ));

        // The reverse index: a slot names one image; noting it again moves it.
        cache.note_slot(a.0, 10, NullKind::SampledImage);
        cache.note_slot(a.0, 11, NullKind::StorageImage);
        cache.note_slot(a.0, 12, NullKind::SampledImage);
        cache.note_slot(b.0, 12, NullKind::SampledImage);
        cache.note_slot(a.0, 13, NullKind::SampledImage);
        cache.slot_cleared(13);
        let epoch = GpuEpoch([9, 0, 0]);
        let mut slots = cache.forget_image(a.0, &retire, epoch, &mut unseen);
        slots.sort_by_key(|&(s, _)| s);
        assert_eq!(
            slots,
            vec![(10, NullKind::SampledImage), (11, NullKind::StorageImage)]
        );
        assert_eq!(
            retire.pending(),
            4,
            "a's three views go to the retire queue, and its tombstone's lift"
        );
        assert_eq!(cache.counts().0, 1, "b's view stays");
        assert!(
            cache
                .forget_image(a.0, &retire, epoch, &mut unseen)
                .is_empty(),
            "forgotten once"
        );
        // A new image may reuse the handle value: it starts with no slots and views.
        assert_eq!(
            retire.reached(GpuEpoch([8, 0, 0])),
            0,
            "not before its epoch"
        );
        // The three views and the two forgets' lifts.
        assert_eq!(retire.reached(epoch), 5);
        assert_eq!(
            cache.forget_image(b.0, &retire, epoch, &mut unseen),
            vec![(12, NullKind::SampledImage)]
        );
        let _ = vb;
        retire.run_all();
        assert_eq!(cache.counts().0, 0);
        cache.destroy(dev);
        free_image(dev, a);
        free_image(dev, b);
        k.vvl_check().unwrap();
    }

    /// vk-fix-slot-audit: `get_made` says whether the call made the view
    /// (what a swap's `prepare_views` counts to gate its re-point); a hit,
    /// and `get`, return the same view and bytes.
    #[test]
    fn vk_gpu_get_made_says_whether_the_call_made_the_view() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let a = image(dev);
        let cache = ViewCache::new();
        let retire = Retire::new();
        let (v1, d1, made) = cache.get_made(dev, &key(a.0), 1).unwrap();
        assert!(made, "a miss makes the view");
        let (v2, d2, made) = cache.get_made(dev, &key(a.0), 2).unwrap();
        assert!(!made, "a hit");
        assert_eq!((v1, d1), (v2, d2));
        assert_eq!(cache.get(dev, &key(a.0), 3).unwrap(), (v1, d1));
        let storage = ViewDesc {
            storage: true,
            ..key(a.0)
        };
        assert!(cache.get_made(dev, &storage, 3).unwrap().2, "another key");
        // Forgotten (the image retired): a view of the same key is made again.
        cache.forget_image(a.0, &retire, GpuEpoch([1, 0, 0]), &mut unseen);
        retire.run_all();
        assert!(cache.get_made(dev, &key(a.0), 4).unwrap().2);
        cache.forget_image(a.0, &retire, GpuEpoch([1, 0, 0]), &mut unseen);
        retire.run_all();
        cache.destroy(dev);
        free_image(dev, a);
        k.vvl_check().unwrap();
    }

    /// vk-w20a: a view is young from its birth until a serial at or past its
    /// own is marked safe; a hit gives the view's own serial; the safe
    /// alternative is the safe view of the image with the nearest levels.
    #[test]
    fn vk_gpu_w20a_views_are_young_until_marked_safe() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let a = image(dev);
        let cache = ViewCache::new();
        let retire = Retire::new();
        let both = key(a.0);
        let top = ViewDesc {
            mips: 1,
            ..key(a.0)
        };
        let low = ViewDesc {
            base_mip: 1,
            mips: 1,
            ..key(a.0)
        };
        let b1 = cache.get_born(dev, &both, 0).unwrap();
        assert!(b1.made);
        assert_eq!(b1.serial, cache.serial_now());
        assert!(cache.is_young(b1.serial) && cache.any_young());
        if w20a_on() {
            assert!(cache.young_bytes(b1.bytes.as_slice()));
        }
        // Nothing is safe yet: no alternative.
        assert!(cache.safe_alternative(&top).is_none());
        // A hit gives the same serial.
        let again = cache.get_born(dev, &both, 1).unwrap();
        assert!(!again.made);
        assert_eq!(again.serial, b1.serial);
        // A gate read now, reached: `both` is safe.
        let cut = cache.serial_now();
        cache.mark_safe(cut);
        assert!(!cache.is_young(b1.serial) && !cache.any_young());
        assert!(!cache.young_bytes(b1.bytes.as_slice()));
        // A new view is young; the alternative for it is the safe `both`.
        let b2 = cache.get_born(dev, &top, 2).unwrap();
        assert!(b2.made && b2.serial > b1.serial && cache.is_young(b2.serial));
        assert_eq!(cache.safe_alternative(&top), Some((b1.view, b1.bytes)));
        // Of two safe views, the one with the wider overlap.
        cache.mark_safe(cache.serial_now());
        assert_eq!(cache.safe_alternative(&top), Some((b2.view, b2.bytes)));
        let b3 = cache.get_born(dev, &low, 3).unwrap();
        assert!(cache.is_young(b3.serial));
        assert_eq!(cache.safe_alternative(&low), Some((b1.view, b1.bytes)));
        // Another kind is no alternative.
        let storage = ViewDesc {
            storage: true,
            ..low
        };
        assert!(cache.safe_alternative(&storage).is_none());
        // An older mark never takes safety back.
        cache.mark_safe(1);
        assert!(!cache.is_young(b2.serial) && cache.is_young(b3.serial));
        cache.forget_image(a.0, &retire, GpuEpoch([1, 0, 0]), &mut unseen);
        retire.run_all();
        cache.destroy(dev);
        free_image(dev, a);
        k.vvl_check().unwrap();
    }

    /// vk-w23a: once an image's retire has begun (its views taken, the
    /// image held dying until its tombstone is lifted), a view of it is
    /// refused, never cached where no later retire takes it (the prologue
    /// device losses: such an orphan, found again under a reused handle,
    /// named a freed block). With `VICTORY_VK_W23A_FIX=0` it is cached and
    /// counted as an orphan. After the lift the handle is anyone's again.
    #[test]
    fn vk_gpu_w23a_a_dying_image_gets_no_new_view() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let a = image(dev);
        let cache = ViewCache::new();
        let retire = Retire::new();
        let top = ViewDesc {
            mips: 1,
            ..key(a.0)
        };
        let before = cache.get_born(dev, &key(a.0), 0).unwrap();
        assert!(before.made);
        let (refused, orphans) = (
            W23A_REFUSED.load(Ordering::Relaxed),
            W23A_ORPHANS.load(Ordering::Relaxed),
        );
        let (slots, tomb) = cache.forget_image_held(a.0, &retire, GpuEpoch([1, 0, 0]), &mut unseen);
        assert!(slots.is_empty());
        assert!(cache.image_descriptors(a.0).is_empty(), "its views taken");
        // A writer that read the image before the retire asks for a view now.
        let late = cache.get_born(dev, &top, 1);
        let orphan = late.as_ref().ok().map(|b| b.view);
        if w23a_on() {
            assert!(late.is_err(), "a view of a dying image is refused");
            assert!(W23A_REFUSED.load(Ordering::Relaxed) > refused);
            assert!(
                cache.image_descriptors(a.0).is_empty(),
                "nothing cached under the dying image's handle"
            );
        } else {
            assert!(late.is_ok_and(|b| b.made));
            assert!(W23A_ORPHANS.load(Ordering::Relaxed) > orphans);
            assert_eq!(cache.image_descriptors(a.0).len(), 1, "the orphan");
        }
        // The views go at `last`; the image is destroyed; the lift frees the
        // handle for a new image.
        retire.run_all();
        tomb.lift();
        let after = cache.get_born(dev, &top, 2).unwrap();
        if w23a_on() {
            assert!(after.made, "after the lift a view is made again");
        } else {
            // The bug: an image given the handle now would get the orphan,
            // a view of the destroyed image.
            assert!(
                !after.made && Some(after.view) == orphan,
                "the orphan found again"
            );
        }
        cache.forget_image(a.0, &retire, GpuEpoch([2, 0, 0]), &mut unseen);
        retire.run_all();
        cache.destroy(dev);
        free_image(dev, a);
        k.vvl_check().unwrap();
    }

    /// vk-w20a: the young map's bookkeeping (no device: the map is filled as
    /// `get_born` fills it).
    #[test]
    fn w20a_young_bytes_follow_the_safe_serial() {
        let cache = ViewCache::new();
        let d = |n: u8| {
            let mut b = DescBytes {
                bytes: [0; DESC_BYTES_MAX],
                len: 4,
            };
            b.bytes[0] = n;
            b
        };
        for s in 1..=3u64 {
            cache.births.store(s, Ordering::SeqCst);
            let k = words16(d(s as u8).as_slice());
            cache.young(&k).insert(k, s);
        }
        let kept = || -> usize { cache.young.iter().map(|y| y.0.lock().unwrap().len()).sum() };
        assert!(cache.any_young());
        assert!((1..=3).all(|s| cache.young_bytes(d(s).as_slice())));
        assert!(!cache.young_bytes(d(9).as_slice()));
        // The heap's 16-byte slot of the same descriptor matches.
        let mut slot = [0u8; 16];
        slot[0] = 2;
        assert!(cache.young_bytes(&slot));
        cache.mark_safe(2);
        assert!(!cache.young_bytes(d(1).as_slice()) && !cache.young_bytes(d(2).as_slice()));
        assert!(cache.young_bytes(d(3).as_slice()));
        assert_eq!(kept(), 1, "safe entries pruned");
        cache.mark_safe(3);
        assert!(!cache.any_young() && kept() == 0);
    }

    fn sampler(compare: Option<vk::CompareOp>, border_rgba: Option<[u32; 4]>) -> SamplerDesc {
        SamplerDesc {
            mag: vk::Filter::LINEAR,
            min: vk::Filter::LINEAR,
            mip: vk::SamplerMipmapMode::LINEAR,
            address: [vk::SamplerAddressMode::CLAMP_TO_BORDER; 3],
            mip_bias: 0.0f32.to_bits(),
            max_anisotropy: 1,
            compare,
            min_lod: 0.0f32.to_bits(),
            max_lod: 1000.0f32.to_bits(),
            border: if border_rgba.is_some() {
                vk::BorderColor::FLOAT_CUSTOM_EXT
            } else {
                vk::BorderColor::FLOAT_TRANSPARENT_BLACK
            },
            border_rgba,
            reduction: vk::SamplerReductionMode::WEIGHTED_AVERAGE,
            unnormalized: false,
        }
    }

    #[test]
    fn vk_gpu_samplers_dedupe_by_words_and_compare_and_static_slots_persist() {
        // Upstream #1477: two samplers equal but for the comparison are two
        // samplers. Static slots (SamplerHeap, WP-05) stay the same across runs.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let cache = ViewCache::new();
        let plain = cache.sampler(dev, &sampler(None, None)).unwrap();
        assert_eq!(cache.sampler(dev, &sampler(None, None)).unwrap(), plain);
        let less = cache
            .sampler(dev, &sampler(Some(vk::CompareOp::LESS), None))
            .unwrap();
        assert_ne!(less, plain);
        let red = cache
            .sampler(
                dev,
                &sampler(None, Some([1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()])),
            )
            .unwrap();
        assert_ne!(red, plain);
        assert_eq!(cache.counts().1, 3);

        let dir = std::env::temp_dir().join(format!("vk-samplers-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let first = {
            let heap = SamplerHeap::new(dev, 64, &dir).unwrap();
            let s1 = heap.static_slot(dev, &cache, &sampler(None, None)).unwrap();
            let s2 = heap
                .static_slot(dev, &cache, &sampler(Some(vk::CompareOp::LESS), None))
                .unwrap();
            assert_eq!((s1, s2), (63, 62), "from the top down");
            assert_eq!(
                heap.static_slot(dev, &cache, &sampler(None, None)).unwrap(),
                63
            );
            heap.destroy(dev);
            (s1, s2)
        };
        // The next run: the kept slots, whatever order they are asked in.
        let heap = SamplerHeap::new(dev, 64, &dir).unwrap();
        let s2 = heap
            .static_slot(dev, &cache, &sampler(Some(vk::CompareOp::LESS), None))
            .unwrap();
        let s1 = heap.static_slot(dev, &cache, &sampler(None, None)).unwrap();
        assert_eq!((s1, s2), first);
        let s3 = heap
            .static_slot(
                dev,
                &cache,
                &sampler(None, Some([0, 0, 0, 1.0f32.to_bits()])),
            )
            .unwrap();
        assert_eq!(s3, 61);
        heap.destroy(dev);
        cache.destroy(dev);
        let _ = std::fs::remove_dir_all(&dir);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_ring_views_retire_by_overlap_and_age() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let (a, b, c) = (image(dev), image(dev), image(dev));
        let cache = ViewCache::new();
        let retire = Retire::new();
        let ring = |img: vk::Image, start: u64| ViewDesc {
            ring: Some(Range::new(start, 0x1000)),
            ..key(img)
        };
        cache.get(dev, &ring(a.0, 0x10_000), 1).unwrap();
        cache.get(dev, &ring(b.0, 0x20_000), 1).unwrap();
        cache.get(dev, &key(c.0), 1).unwrap(); // fixed: never aged out
        cache.note_slot(a.0, 1, NullKind::SampledImage);
        cache.note_slot(b.0, 2, NullKind::SampledImage);
        cache.note_slot(c.0, 3, NullKind::SampledImage);
        let e = GpuEpoch([1, 0, 0]);
        // A new view over [0x20800, 0x21800) overlaps b's only.
        let got = cache.retire_overlapping(Range::new(0x20_800, 0x1000), &retire, e, &mut unseen);
        assert_eq!(got, vec![(2, NullKind::SampledImage)]);
        // b's view and its image's tombstone lift (vk-fix-slot-audit).
        assert_eq!((cache.counts().0, retire.pending()), (2, 2));
        // a used at frame 8; aging at 10 with max 5 keeps it, at 20 retires it.
        cache.get(dev, &ring(a.0, 0x10_000), 8).unwrap();
        assert!(cache.age_out(10, 5, &retire, e, &mut unseen).is_empty());
        assert_eq!(
            cache.age_out(20, 5, &retire, e, &mut unseen),
            vec![(1, NullKind::SampledImage)]
        );
        assert_eq!(cache.counts().0, 1, "the fixed view stays");
        assert!(cache.age_out(1000, 5, &retire, e, &mut unseen).is_empty());
        retire.run_all();
        cache.destroy(dev);
        for i in [a, b, c] {
            free_image(dev, i);
        }
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_hits_from_many_threads_share_one_view() {
        // Title threads call get at once: one view per key, whoever made it.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let imgs: Vec<_> = (0..4).map(|_| image(dev)).collect();
        let cache = ViewCache::new();
        let views: Vec<Vec<vk::ImageView>> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..8)
                .map(|t| {
                    let (cache, imgs) = (&cache, &imgs);
                    s.spawn(move || {
                        (0..2000)
                            .map(|i| {
                                let img = imgs[(i + t) % 4].0;
                                cache.get(dev, &key(img), i as u32).unwrap().0
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(cache.counts().0, 4);
        for img in 0..4 {
            let one = cache.get(dev, &key(imgs[img].0), 0).unwrap().0;
            for (t, v) in views.iter().enumerate() {
                for (i, &x) in v.iter().enumerate() {
                    if (i + t) % 4 == img {
                        assert_eq!(x, one);
                    }
                }
            }
        }
        cache.destroy(dev);
        for i in imgs {
            free_image(dev, i);
        }
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_cpu_force_af_upgrades_only_eligible_linear_samplers() {
        let base = SamplerDesc {
            mag: vk::Filter::LINEAR,
            min: vk::Filter::LINEAR,
            mip: vk::SamplerMipmapMode::LINEAR,
            address: [vk::SamplerAddressMode::REPEAT; 3],
            mip_bias: 0f32.to_bits(),
            max_anisotropy: 1,
            compare: None,
            min_lod: 0f32.to_bits(),
            max_lod: 12f32.to_bits(),
            border: vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            border_rgba: None,
            reduction: vk::SamplerReductionMode::WEIGHTED_AVERAGE,
            unnormalized: false,
        };
        assert_eq!(effective_anisotropy(&base, 0), 1);
        assert_eq!(effective_anisotropy(&base, 16), 16);
        assert_eq!(effective_anisotropy(&base, 32), 16);

        let mut already_higher = base;
        already_higher.max_anisotropy = 8;
        assert_eq!(effective_anisotropy(&already_higher, 4), 8);

        let mut nearest = base;
        nearest.min = vk::Filter::NEAREST;
        assert_eq!(effective_anisotropy(&nearest, 16), 1);

        let mut compare = base;
        compare.compare = Some(vk::CompareOp::LESS_OR_EQUAL);
        assert_eq!(effective_anisotropy(&compare, 16), 1);

        let mut min_red = base;
        min_red.reduction = vk::SamplerReductionMode::MIN;
        assert_eq!(effective_anisotropy(&min_red, 16), 1);

        let mut single_mip = base;
        single_mip.max_lod = 0f32.to_bits();
        assert_eq!(effective_anisotropy(&single_mip, 16), 1);

        let mut unnorm = base;
        unnorm.unnormalized = true;
        assert_eq!(effective_anisotropy(&unnorm, 16), 1);
    }

    #[test]
    fn vk_cpu_view_cache_shard_mask_exact_retire_and_reuse() {
        let cache = ViewCache::new();
        let retire = crate::submit::Retire::new();
        let e = GpuEpoch([1, 0, 0]);
        let img_a = img(0x1001);
        let img_b = img(0x2002);
        let img_c = img(0x3003);

        // Spread img_a across 3 distinct index shards.
        let s0 = 5u32;
        let s1 = (1u32 << INDEX_PAGE_SHIFT) + 7;
        let s2 = (17u32 << INDEX_PAGE_SHIFT) + 3;
        cache.note_slot(img_a, s0, NullKind::SampledImage);
        cache.note_slot(img_a, s1, NullKind::StorageImage);
        assert!(cache.note_slot_checked(img_a, s2, NullKind::SampledImage));
        cache.note_slot(img_b, 9, NullKind::SampledImage);

        // Retiring img_c (no slots noted) must return empty without touching img_a/img_b.
        let mut nulled = Vec::new();
        let (slots_c, tombs_c) =
            cache.forget_images_held(&[(img_c, e)], &retire, &mut |slot, k| {
                nulled.push((slot, k))
            });
        assert!(slots_c.is_empty());
        assert!(nulled.is_empty());
        for t in tombs_c {
            t.lift();
        }

        // Retiring img_a must find and null all 3 slots across all 3 shards.
        let (slots_a, tombs_a) =
            cache.forget_images_held(&[(img_a, e)], &retire, &mut |slot, k| {
                nulled.push((slot, k))
            });
        let mut got: Vec<u32> = slots_a.iter().map(|&(s, _)| s).collect();
        got.sort_unstable();
        assert_eq!(got, vec![s0, s1, s2]);
        assert_eq!(nulled.len(), 3);

        // Checked note while img_a is still held dying must be refused.
        assert!(!cache.note_slot_checked(img_a, s0, NullKind::SampledImage));
        for t in tombs_a {
            t.lift();
        }

        // Handle reuse after Tombstone::lift works cleanly.
        assert!(cache.note_slot_checked(img_a, s1, NullKind::SampledImage));
        let mut nulled2 = Vec::new();
        let (slots_a2, tombs_a2) =
            cache.forget_images_held(&[(img_a, e)], &retire, &mut |slot, k| {
                nulled2.push((slot, k))
            });
        assert_eq!(slots_a2, vec![(s1, NullKind::SampledImage)]);
        assert_eq!(nulled2, vec![(s1, NullKind::SampledImage)]);
        for t in tombs_a2 {
            t.lift();
        }

        // img_b must still be present.
        assert_eq!(cache.slot_image(9), Some((img_b, NullKind::SampledImage)));
    }
}
