//! AMD Blocker 1: wide resource-heap slots (32- and 64-byte descriptors).
//!
//! NVIDIA's view descriptors are 4 to 16 bytes, and the heap was built for
//! them: a binding-0 slot's CPU shadow is two `u64` words, and so are the
//! side arrays' (binding 1 texel, binding 2 image). AMD's image descriptors
//! are 32 bytes (64 with FMASK before RDNA3), and lavapipe's descriptors are
//! 64 bytes for every type. Before this module `Heap::new` refused them.
//!
//! **Layout in the descriptor buffer (unchanged, the driver's).** The set has
//! up to three `MUTABLE_EXT` bindings, each at the offset
//! `vkGetDescriptorSetLayoutBindingOffsetEXT` gives. A mutable descriptor's
//! array stride is the largest size in its type list, so:
//!
//! - binding 0 (six view types, plus the acceleration structure): the widest
//!   of all of them (`Heap::stride`);
//! - binding 1 (the two texel types): the wider texel size;
//! - binding 2 (the two image types): the wider image size.
//!
//! Slot `i` of binding `b` sits at `offset(b) + i * stride(b)`, which is
//! where the shaders read it. `Heap::new` checks each binding fits the layout
//! size.
//!
//! **The shadows.** On a wide heap each binding keeps the old two head words
//! a slot (bytes 0..16, so every head reader, prefetch and diagnostic works
//! unchanged) plus `tw[b]` tail words a slot (bytes 16..16 + 8 * tw). Binding
//! 0's tail is [`Wide::tail0`], binding 1's [`Wide::tail1`], and binding 2's
//! sits in its [`super::image_shadow::ImageShadow`] (under the shard locks,
//! with the head). Every write, null, copy, write-combined batch settle and
//! TLAS tag store on a wide heap goes through this module. It compares,
//! stores and publishes the head and the tail together, and the heap store
//! writes the binding's real stride of bytes from them. On a 16-byte heap
//! `Heap::wide` is `None`, and each entry point takes the old code after one
//! branch.
//!
//! **What stays off on a wide heap.** The card's descriptor writers (B4
//! `VICTORY_VK_GPU_DESC`, true Architecture A `VICTORY_VK_GPU_DESC_XLAT`)
//! store 16-byte slots, so `enable_gpu_desc` refuses a wide heap. The direct
//! buffer packers (`write_storage_inline`, `write_cbv_ssbo_inline`) are
//! dropped: their callers fall back to `write_buffer_fast`, which asks the
//! driver. The TLAS slot refresh program steps 16 bytes a slot, so it is
//! made only when binding 0's real stride is 16.
//!
//! **`VICTORY_VK_FORCE_WIDE_DESC=32|64`** (a smoke test on NVIDIA). The card's
//! descriptors stay 4 to 16 bytes and its real strides stay as the driver
//! made them; nothing the card reads changes. The shadows become wide, as on
//! AMD: every slot of every binding carries `(W - 16) / 8` tail words, so the
//! whole wide path runs (stores, copies, batches, settles, image shard locks,
//! nulls, fills). The driver's bytes fill the head. The tail is a *seal*, a
//! function of the head ([`seal`]), never zero for a non-zero head. Each heap
//! store writes only the binding's real stride (the head) and checks that the
//! tail it carries is the seal of the head it stores ([`wide_check_counts`],
//! a `vk wide` line). A path that moved a head without its tail, left a stale
//! tail, or tore the two would show up there. What it does not exercise is
//! storing more than 16 bytes into the card's memory. Lavapipe's 64-byte
//! descriptors (t3, `T3_GPU=lvp`) and the CPU tests cover that.

use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use super::{
    BufferDesc, CopyFlags, Heap, NullKind, StridesTable, WC_BATCH, WcBatchState, cbv_ssbo,
    wc_count, wc_sfence,
};
use crate::device::Device;
use crate::error::{Error, Result};

/// The widest descriptor a heap slot holds (lavapipe's, AMD's with FMASK).
pub const WIDE_MAX: usize = 64;
/// Words of the widest slot.
pub(super) const WORDS_MAX: usize = WIDE_MAX / 8;
/// Tail words of the widest slot (past the two head words).
const TAIL_MAX: usize = WORDS_MAX - 2;

/// A wide slot's words, head first (zero past the binding's `2 + tw`).
pub(super) type Words = [u64; WORDS_MAX];

/// Marks a binding-1 entry in the settle's recheck list.
const TEXEL: u32 = 1 << 31;

/// `VICTORY_VK_FORCE_WIDE_DESC` (32 or 64; unset or 0: off): wide shadows
/// on a card whose descriptors fit 16 bytes (the module notes).
pub fn force_wide_desc() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let v = std::env::var("VICTORY_VK_FORCE_WIDE_DESC").ok()?;
        parse_force(&v)
    })
}

/// The width `VICTORY_VK_FORCE_WIDE_DESC` asks for: a multiple of 8 from 24
/// to [`WIDE_MAX`]; anything else is off (said once).
fn parse_force(v: &str) -> Option<usize> {
    let v = v.trim();
    if v.is_empty() || v == "0" {
        return None;
    }
    match v.parse::<usize>() {
        Ok(n) if n > 16 && n <= WIDE_MAX && n % 8 == 0 => Some(n),
        _ => {
            eprintln!(
                "victory-vk: VICTORY_VK_FORCE_WIDE_DESC={v} ignored (want 32 or 64: a multiple of 8, 24..={WIDE_MAX})"
            );
            None
        }
    }
}

/// Tail words a binding of real stride `stride` needs (0: it fits 16 bytes).
pub(super) fn tail_words_for(stride: u64) -> usize {
    if stride > 16 {
        (stride.div_ceil(8) as usize) - 2
    } else {
        0
    }
}

/// A wide heap's state (`Heap::wide`).
pub(super) struct Wide {
    /// `VICTORY_VK_FORCE_WIDE_DESC`: sealed tails, checked at each heap store.
    pub(super) forced: bool,
    /// The logical slot width (bytes): `16 + 8 * max(tw)`.
    pub(super) width: usize,
    /// Tail words a slot of bindings 0, 1 and 2.
    pub(super) tw: [usize; 3],
    /// Binding 0's tails (`tw[0]` words a slot).
    pub(super) tail0: Box<[AtomicU64]>,
    /// Binding 1's tails (`tw[1]` words a slot; empty without the array).
    pub(super) tail1: Box<[AtomicU64]>,
    /// The nulls as slot words (by `NullKind::index`; sealed when forced).
    pub(super) nulls: [Words; 6],
}

/// `[heap stores checked, checks failed]` of forced wide heaps since the
/// last [`wide_check_counts`].
static CHECKS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `VICTORY_VK_FORCE_WIDE_DESC`: `[heap stores checked, tails that were not
/// the seal of their head]` since the last call (the sync's 10 s line).
/// Zero failures is the expected state.
pub fn wide_check_counts() -> [u64; 2] {
    std::array::from_fn(|i| CHECKS[i].swap(0, Ordering::Relaxed))
}

/// One tail word of the seal: a mix of the head; zero for a zero head (a
/// slot nothing wrote holds zeros, head and tail).
#[inline]
fn seal_word(lo: u64, hi: u64, k: usize) -> u64 {
    let k = k as u32;
    lo.rotate_left(8 * k + 3)
        ^ hi.rotate_left(8 * k + 29)
        ^ lo.wrapping_mul(0x9E37_79B9_7F4A_7C15 ^ (u64::from(k) * 2 + 1))
        ^ hi.wrapping_mul(0xC2B2_AE3D_27D4_EB4F ^ u64::from(k))
}

/// `VICTORY_VK_FORCE_WIDE_DESC`: the tail words become the seal of the head.
#[inline]
pub(super) fn seal(w: &mut Words) {
    let (lo, hi) = (w[0], w[1]);
    for k in 0..TAIL_MAX {
        w[2 + k] = seal_word(lo, hi, k);
    }
}

/// Whether `v`'s tail (`v.len() - 2` words) is the seal of its head.
#[inline]
fn sealed(v: &[u64]) -> bool {
    (2..v.len()).all(|i| v[i] == seal_word(v[0], v[1], i - 2))
}

/// A descriptor's bytes as slot words (zero past them).
#[inline]
pub(super) fn words_of(bytes: &[u8]) -> Words {
    let mut b = [0u8; WIDE_MAX];
    let n = bytes.len().min(WIDE_MAX);
    b[..n].copy_from_slice(&bytes[..n]);
    std::array::from_fn(|i| u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap()))
}

/// Slot words as bytes (`n` of them).
fn bytes_of(w: &[u64], n: usize) -> Vec<u8> {
    let mut out: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    out.resize(n, 0);
    out
}

#[inline]
fn tail_eq(t: &[AtomicU64], tw: usize, slot: u32, v: &[u64]) -> bool {
    let at = slot as usize * tw;
    (0..tw).all(|k| t[at + k].load(Ordering::Relaxed) == v[k])
}

#[inline]
fn tail_set(t: &[AtomicU64], tw: usize, slot: u32, v: &[u64]) {
    let at = slot as usize * tw;
    for k in 0..tw {
        t[at + k].store(v[k], Ordering::Relaxed);
    }
}

#[inline]
fn tail_get(t: &[AtomicU64], tw: usize, slot: u32, out: &mut [u64]) {
    let at = slot as usize * tw;
    for k in 0..tw {
        out[k] = t[at + k].load(Ordering::Relaxed);
    }
}

impl Wide {
    /// The state for a heap of `slots` (tails of `tw` words a slot for
    /// bindings 0, 1, 2; binding 1's only `with_texel`). The nulls are set
    /// by [`Heap::wide_nulls`].
    pub(super) fn new(slots: u32, tw: [usize; 3], with_texel: bool, forced: bool) -> Wide {
        let n = slots as usize;
        Wide {
            forced,
            width: 16 + 8 * tw.iter().copied().max().unwrap_or(0),
            tw,
            tail0: super::zeroed_atomics(n * tw[0]),
            tail1: super::zeroed_atomics(if with_texel { n * tw[1] } else { 0 }),
            nulls: [[0; WORDS_MAX]; 6],
        }
    }
}

impl Heap {
    /// A descriptor's bytes as this wide heap's slot words (sealed when
    /// forced: the driver's bytes are the head).
    #[inline]
    pub(super) fn wide_words(&self, w: &Wide, bytes: &[u8]) -> Words {
        let mut v = words_of(bytes);
        if w.forced {
            seal(&mut v);
        }
        v
    }

    /// Sets the nulls' slot words from the driver's (full-size) nulls.
    pub(super) fn wide_nulls(&mut self, dev: &Device) {
        let mut nulls = [[0u64; WORDS_MAX]; 6];
        for kind in NullKind::ALL {
            let mut b = [0u8; WIDE_MAX];
            self.null_bytes(dev, kind, &mut b);
            nulls[kind.index()] = words_of(&b);
        }
        if let Some(w) = self.wide.as_deref_mut() {
            for n in &mut nulls {
                if w.forced {
                    seal(n);
                }
            }
            w.nulls = nulls;
        }
    }

    /// Writes the first `stride` bytes of `v` (a slot's words) to the heap's
    /// memory at `base + slot * stride` (binding 0, 1 or 2). Forced: checks
    /// the tail is the head's seal first.
    #[inline]
    pub(super) fn store_heap_w(&self, w: &Wide, base: usize, stride: u64, slot: u32, v: &[u64]) {
        if w.forced {
            CHECKS[0].fetch_add(1, Ordering::Relaxed);
            if !sealed(v) {
                let n = CHECKS[1].fetch_add(1, Ordering::Relaxed);
                if n < 4 {
                    tracing::error!(
                        slot,
                        base,
                        words = ?v,
                        "vk: VICTORY_VK_FORCE_WIDE_DESC: a slot's tail is not its head's seal"
                    );
                    eprintln!(
                        "victory-vk: VICTORY_VK_FORCE_WIDE_DESC: slot {slot} (binding at {base}): tail is not the head's seal: {v:x?}"
                    );
                }
            }
        }
        let s = stride as usize;
        let whole = s / 8;
        let rem = s % 8;
        debug_assert!(whole + usize::from(rem != 0) <= v.len());
        let at = base + slot as usize * s;
        // SAFETY: `slot < slots` (callers check) and the binding holds
        // `slots * stride` bytes from `base` inside the mapped buffer
        // (checked in `new`); `v` has the binding's words (its stride
        // rounded up to 8 bytes, or at least the two head words).
        unsafe {
            let p = self.buf.mapped.add(at);
            for (k, x) in v.iter().take(whole).enumerate() {
                p.add(k * 8).cast::<u64>().write_unaligned(*x);
            }
            if rem != 0 {
                let b = v[whole].to_le_bytes();
                std::ptr::copy_nonoverlapping(b.as_ptr(), p.add(whole * 8), rem);
            }
        }
    }

    /// Binding 0's words of `slot` (shadow head and tail).
    #[inline]
    pub(super) fn read0_w(&self, w: &Wide, slot: u32) -> Words {
        let mut v = [0u64; WORDS_MAX];
        let i = slot as usize * 2;
        v[0] = self.shadow[i].load(Ordering::Relaxed);
        v[1] = self.shadow[i + 1].load(Ordering::Relaxed);
        tail_get(&w.tail0, w.tw[0], slot, &mut v[2..]);
        v
    }

    /// Binding 1's words of `slot` (shadow head and tail).
    #[inline]
    fn read1_w(&self, w: &Wide, slot: u32) -> Words {
        let mut v = [0u64; WORDS_MAX];
        let i = slot as usize * 2;
        v[0] = self.texel_shadow[i].load(Ordering::Relaxed);
        v[1] = self.texel_shadow[i + 1].load(Ordering::Relaxed);
        tail_get(&w.tail1, w.tw[1], slot, &mut v[2..]);
        v
    }

    /// Binding 0's heap memory of `slot` from its shadow now; the words
    /// stored.
    #[inline]
    fn flush0_w(&self, w: &Wide, slot: u32) -> Words {
        let v = self.read0_w(w, slot);
        self.store_heap_w(w, self.base, self.stride, slot, &v[..2 + w.tw[0]]);
        v
    }

    /// Binding 1's heap memory of `slot` from its shadow now.
    #[inline]
    fn flush1_w(&self, w: &Wide, slot: u32) -> Words {
        let v = self.read1_w(w, slot);
        if let Some((base, stride)) = self.texel {
            self.store_heap_w(w, base, stride, slot, &v[..2 + w.tw[1]]);
        }
        v
    }

    /// `Heap::store` on a wide heap: `v` into binding 0's shadow (head and
    /// tail) and its heap memory (now, or at this thread's batch settle).
    pub(super) fn store0_w(&self, w: &Wide, slot: u32, v: &Words) {
        self.untag(slot);
        let tw = w.tw[0];
        let i = slot as usize * 2;
        if self.shadow[i].load(Ordering::Relaxed) == v[0]
            && self.shadow[i + 1].load(Ordering::Relaxed) == v[1]
            && tail_eq(&w.tail0, tw, slot, &v[2..])
        {
            return;
        }
        tail_set(&w.tail0, tw, slot, &v[2..]);
        self.shadow[i].store(v[0], Ordering::Relaxed);
        self.shadow[i + 1].store(v[1], Ordering::Relaxed);
        if !self.wc_defer(slot, false) {
            self.store_heap_w(w, self.base, self.stride, slot, &v[..2 + tw]);
        }
    }

    /// `Heap::store_texel` on a wide heap.
    pub(super) fn store1_w(&self, w: &Wide, slot: u32, v: &Words) {
        let Some((base, stride)) = self.texel else {
            return;
        };
        let tw = w.tw[1];
        let i = slot as usize * 2;
        if self.texel_shadow[i].load(Ordering::Relaxed) == v[0]
            && self.texel_shadow[i + 1].load(Ordering::Relaxed) == v[1]
            && tail_eq(&w.tail1, tw, slot, &v[2..])
        {
            return;
        }
        tail_set(&w.tail1, tw, slot, &v[2..]);
        self.texel_shadow[i].store(v[0], Ordering::Relaxed);
        self.texel_shadow[i + 1].store(v[1], Ordering::Relaxed);
        if !self.wc_defer(slot, true) {
            self.store_heap_w(w, base, stride, slot, &v[..2 + tw]);
        }
    }

    /// `Heap::store_image_words` on a wide heap (under the shard lock; into
    /// this thread's batch under an `image_defer` guard).
    pub(super) fn store2_w(&self, w: &Wide, slot: u32, v: &Words) {
        let Some((base, stride)) = self.image else {
            return;
        };
        let n = 2 + w.tw[2];
        let me = self as *const Heap as usize;
        let defer = WC_BATCH
            .try_with(|cell| {
                // SAFETY: thread-local field reads only.
                let b = unsafe { &*cell.get() };
                b.images && b.heap == me
            })
            .unwrap_or(false);
        if defer {
            if self.image_shadow.store_w(slot, &v[..n], |_| {}) {
                let _ = WC_BATCH.try_with(|cell| {
                    // SAFETY: thread-local; `settle_wc` never re-enters `WC_BATCH`.
                    let b = unsafe { &mut *cell.get() };
                    b.image.push(slot);
                    if b.slots.len() + b.texel.len() + b.image.len() >= super::WC_BATCH_MAX {
                        self.settle_wc(b);
                    }
                });
            }
            return;
        }
        self.image_shadow.store_w(slot, &v[..n], |x| {
            self.store_heap_w(w, base, stride, slot, x)
        });
    }

    /// `Heap::tag`'s store of binding 0 from the shadow (now) on a wide heap.
    pub(super) fn tag_store_w(&self, w: &Wide, slot: u32) {
        self.flush0_w(w, slot);
    }

    /// The image null into binding 2 of `slot` (wide).
    #[inline]
    fn clear_image_w(&self, w: &Wide, slot: u32) {
        if self.image.is_some() {
            self.store2_w(w, slot, &w.nulls[NullKind::SampledImage.index()]);
        }
    }

    /// `Heap::clear_image_slot` on a wide heap.
    pub(super) fn clear_image_slot_w(&self, w: &Wide, slot: u32) {
        if slot < self.slots {
            self.clear_image_w(w, slot);
        }
    }

    /// A new wide heap's first fill (`Heap::new`'s r1s/r1v/r1w fills).
    pub(super) fn fill_w(&self, w: &Wide, image_null_fill: bool) {
        let zero = [0u64; WORDS_MAX];
        let n = w.nulls[NullKind::SampledImage.index()];
        if image_null_fill && n != zero {
            for slot in 0..self.slots {
                self.store0_w(w, slot, &n);
            }
        }
        if self.texel.is_some() {
            let t = w.nulls[NullKind::UniformTexel.index()];
            if t != zero {
                for slot in 0..self.slots {
                    self.store1_w(w, slot, &t);
                }
            }
        }
        if self.image.is_some() {
            for slot in 0..self.slots {
                // A zero null still stores (a fresh shadow is zero: no-op).
                self.store2_w(w, slot, &n);
            }
        }
    }

    /// A driver descriptor of `ty` from `data` (`size` bytes) as slot words.
    fn driver_words(
        &self,
        w: &Wide,
        dbuf: &ash::ext::descriptor_buffer::Device,
        ty: vk::DescriptorType,
        data: vk::DescriptorDataEXT<'_>,
        size: usize,
    ) -> Words {
        let mut b = [0u8; WIDE_MAX];
        let get = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
        // SAFETY: valid get info (the caller keeps what `data` points at
        // alive); the slice is the driver's size for `ty`, at most
        // `WIDE_MAX` (checked in `new`).
        unsafe { dbuf.get_descriptor(&get, &mut b[..size.min(WIDE_MAX)]) };
        self.wide_words(w, &b)
    }

    /// A buffer-address descriptor (`STORAGE_BUFFER` / `UNIFORM_BUFFER`).
    fn buffer_words(
        &self,
        w: &Wide,
        dbuf: &ash::ext::descriptor_buffer::Device,
        storage: bool,
        address: vk::DeviceAddress,
        len: u64,
    ) -> Words {
        let info = vk::DescriptorAddressInfoEXT::default()
            .address(address)
            .range(len);
        if storage {
            self.driver_words(
                w,
                dbuf,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorDataEXT {
                    p_storage_buffer: &info,
                },
                self.sizes.storage,
            )
        } else {
            self.driver_words(
                w,
                dbuf,
                vk::DescriptorType::UNIFORM_BUFFER,
                vk::DescriptorDataEXT {
                    p_uniform_buffer: &info,
                },
                self.sizes.uniform,
            )
        }
    }

    /// `Heap::texel_bytes` on a wide heap (no per-thread cache: the driver
    /// is asked each time).
    fn texel_words(
        &self,
        w: &Wide,
        dbuf: &ash::ext::descriptor_buffer::Device,
        address: vk::DeviceAddress,
        len: u64,
        format: vk::Format,
        writable: bool,
    ) -> Words {
        if len == 0 || format == vk::Format::UNDEFINED {
            let kind = if writable {
                NullKind::StorageTexel
            } else {
                NullKind::UniformTexel
            };
            return w.nulls[kind.index()];
        }
        let info = vk::DescriptorAddressInfoEXT::default()
            .address(address)
            .range(len)
            .format(format);
        if writable {
            self.driver_words(
                w,
                dbuf,
                vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                vk::DescriptorDataEXT {
                    p_storage_texel_buffer: &info,
                },
                self.sizes.storage_texel,
            )
        } else {
            self.driver_words(
                w,
                dbuf,
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                vk::DescriptorDataEXT {
                    p_uniform_texel_buffer: &info,
                },
                self.sizes.uniform_texel,
            )
        }
    }

    /// `Heap::write_buffer_fast` on a wide heap.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_buffer_w(
        &self,
        w: &Wide,
        dev: &Device,
        slot: u32,
        d: &BufferDesc,
        title: Option<victory_mem::Range>,
        was_image: bool,
        had_title: bool,
    ) -> Result<Option<victory_mem::Range>> {
        self.check(slot)?;
        let dbuf = dev
            .dbuf
            .as_ref()
            .ok_or(Error::Unsupported("VK_EXT_descriptor_buffer"))?;
        let v = match *d {
            BufferDesc::Cbv { address, len } if len > 0 && cbv_ssbo() => {
                // H19: on 16 bytes and whole rows for the shader's `uvec4` row loads.
                let (address, len) = crate::desc::cbv_vec4::cbv_range(address, len);
                self.buffer_words(w, dbuf, true, address, len)
            }
            BufferDesc::Cbv { .. } if cbv_ssbo() => w.nulls[NullKind::Storage.index()],
            BufferDesc::Cbv { address, len } if len > 0 => {
                self.buffer_words(w, dbuf, false, address, len)
            }
            BufferDesc::Cbv { .. } => w.nulls[NullKind::Uniform.index()],
            BufferDesc::Storage {
                address,
                len,
                writable,
            } if len > 0 => {
                if address % 16 != 0 {
                    super::MISALIGNED_SSBO[usize::from(writable)].fetch_add(1, Ordering::Relaxed);
                }
                self.buffer_words(w, dbuf, true, address, len)
            }
            BufferDesc::Storage { .. } => w.nulls[NullKind::Storage.index()],
            BufferDesc::Texel {
                address,
                len,
                format,
                writable,
            } => self.texel_words(w, dbuf, address, len, format, writable),
        };
        self.store0_w(w, slot, &v);
        if was_image {
            self.clear_image_w(w, slot);
        }
        Ok(if title.is_some() || had_title {
            self.swap_title(slot, title)
        } else {
            None
        })
    }

    /// `Heap::write_image_fast` on a wide heap.
    pub(super) fn write_image_w(
        &self,
        w: &Wide,
        slot: u32,
        bytes: &crate::desc::DescBytes,
        had_title: bool,
    ) -> Result<Option<victory_mem::Range>> {
        self.check(slot)?;
        let s = bytes.as_slice();
        if s.len() > w.width {
            return Err(Error::Unsupported(
                "a view descriptor wider than the heap's wide slots",
            ));
        }
        let v = self.wide_words(w, s);
        self.store0_w(w, slot, &v);
        self.store2_w(w, slot, &v);
        Ok(if had_title {
            self.swap_title(slot, None)
        } else {
            None
        })
    }

    /// `Heap::write_accel` on a wide heap.
    pub(super) fn write_accel_w(
        &self,
        w: &Wide,
        dev: &Device,
        slot: u32,
        address: vk::DeviceAddress,
        tag: u32,
    ) -> Result<Option<victory_mem::Range>> {
        self.check(slot)?;
        if self.accel_size == 0 {
            return Err(Error::Unsupported("acceleration structures in the heap"));
        }
        let dbuf = dev
            .dbuf
            .as_ref()
            .ok_or(Error::Unsupported("VK_EXT_descriptor_buffer"))?;
        let v = self.driver_words(
            w,
            dbuf,
            vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
            vk::DescriptorDataEXT {
                acceleration_structure: address,
            },
            self.accel_size,
        );
        self.store0_w(w, slot, &v);
        self.tag(slot, tag);
        self.clear_image_w(w, slot);
        Ok(self.swap_title(slot, None))
    }

    /// `Heap::write_null_fast` on a wide heap.
    pub(super) fn write_null_w(
        &self,
        w: &Wide,
        slot: u32,
        kind: NullKind,
        was_image: bool,
        had_title: bool,
    ) -> Result<Option<victory_mem::Range>> {
        self.check(slot)?;
        let kind = if kind == NullKind::Uniform && cbv_ssbo() {
            NullKind::Storage
        } else {
            kind
        };
        self.store0_w(w, slot, &w.nulls[kind.index()]);
        if was_image && self.image.is_some() {
            let image = match kind {
                NullKind::StorageImage => NullKind::StorageImage,
                _ => NullKind::SampledImage,
            };
            self.store2_w(w, slot, &w.nulls[image.index()]);
        }
        Ok(if had_title {
            self.swap_title(slot, None)
        } else {
            None
        })
    }

    /// `Heap::write_texel` on a wide heap.
    pub(super) fn write_texel_w(
        &self,
        w: &Wide,
        dev: &Device,
        slot: u32,
        d: Option<&BufferDesc>,
    ) -> Result<()> {
        self.check(slot)?;
        if self.texel.is_none() {
            return Ok(());
        }
        let v = match d {
            Some(&BufferDesc::Texel {
                address,
                len,
                format,
                writable,
            }) => {
                let dbuf = dev
                    .dbuf
                    .as_ref()
                    .ok_or(Error::Unsupported("VK_EXT_descriptor_buffer"))?;
                self.texel_words(w, dbuf, address, len, format, writable)
            }
            _ => w.nulls[NullKind::UniformTexel.index()],
        };
        self.store1_w(w, slot, &v);
        Ok(())
    }

    /// One slot's bytes of a copy (bindings 0, 1, 2 and the TLAS tag) on a
    /// wide heap: `Heap::copy_slots_skip_fast`'s per-slot store.
    fn copy_bytes_w(&self, w: &Wide, d: u32, s: u32, flags: CopyFlags) {
        let v = self.read0_w(w, s);
        // The source's tag goes with its bytes: cleared (and fenced)
        // before the store, set after it.
        let src_tag = if flags.any_accel {
            let t = self.accel_tag(s);
            self.untag(d);
            t
        } else {
            0
        };
        self.store0_w(w, d, &v);
        if src_tag != 0 {
            self.tag(d, src_tag);
        }
        if flags.any_texel && self.texel.is_some() {
            let v = self.read1_w(w, s);
            self.store1_w(w, d, &v);
        }
        if flags.any_image && self.image.is_some() {
            let mut v = [0u64; WORDS_MAX];
            if self.image_shadow.get_w(s, &mut v[..2 + w.tw[2]]) {
                self.store2_w(w, d, &v);
            }
        }
    }

    /// Runs `one(i)` for each copied index (skipping `skip`), from the end
    /// when the runs overlap with `dst` above `src` (as `copy_slots_skip_fast`).
    fn copy_runs_w(dst: u32, src: u32, count: u32, skip: &[u32], mut one: impl FnMut(u32)) {
        let mut each = |i: u32| {
            if skip.is_empty() || skip.binary_search(&i).is_err() {
                one(i);
            }
        };
        if dst <= src || u64::from(dst) >= u64::from(src) + u64::from(count) {
            for i in 0..count {
                each(i);
            }
        } else {
            for i in (0..count).rev() {
                each(i);
            }
        }
    }

    /// `Heap::copy_slots_skip_fast` on a wide heap (bounds checked by the
    /// caller; the card writes no slot of a wide heap).
    pub(super) fn copy_slots_w(
        &self,
        w: &Wide,
        dst: u32,
        src: u32,
        count: u32,
        skip: &[u32],
        flags: CopyFlags,
    ) -> Vec<victory_mem::Range> {
        let mut held = Vec::new();
        let backwards = !(dst <= src || u64::from(dst) >= u64::from(src) + u64::from(count));
        Self::copy_runs_w(dst, src, count, skip, |i| {
            let (d, s) = (dst + i, src + i);
            let (a, b) = (s as usize * 2, d as usize * 2);
            let (start, end) = if flags.any_title {
                (
                    self.titles[a].load(Ordering::Relaxed),
                    self.titles[a + 1].load(Ordering::Relaxed),
                )
            } else {
                (0, 0)
            };
            self.copy_bytes_w(w, d, s, flags);
            if flags.any_title && (end != 0 || self.titles[b + 1].load(Ordering::Relaxed) != 0) {
                let old_end = self.titles[b + 1].swap(end, Ordering::Relaxed);
                let old_start = self.titles[b].swap(start, Ordering::Relaxed);
                if old_end != 0 {
                    held.push(victory_mem::Range {
                        start: old_start,
                        end: old_end,
                    });
                }
            }
        });
        if backwards {
            held.reverse();
        }
        held
    }

    /// `Heap::copy_slots_skip_fast_into` on a wide heap.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn copy_slots_into_w(
        &self,
        w: &Wide,
        dst: u32,
        src: u32,
        count: u32,
        skip: &[u32],
        flags: CopyFlags,
        pins: &mut Vec<victory_mem::Range>,
        unpins: &mut Vec<victory_mem::Range>,
    ) {
        Self::copy_runs_w(dst, src, count, skip, |i| {
            let (d, s) = (dst + i, src + i);
            let (a, b) = (s as usize * 2, d as usize * 2);
            let (start, end) = if flags.any_title {
                (
                    self.titles[a].load(Ordering::Relaxed),
                    self.titles[a + 1].load(Ordering::Relaxed),
                )
            } else {
                (0, 0)
            };
            self.copy_bytes_w(w, d, s, flags);
            if flags.any_title {
                let cur_e = self.titles[b + 1].load(Ordering::Relaxed);
                let cur_s = self.titles[b].load(Ordering::Relaxed);
                if cur_e != end || cur_s != start {
                    let old_end = self.titles[b + 1].swap(end, Ordering::Relaxed);
                    let old_start = self.titles[b].swap(start, Ordering::Relaxed);
                    if end != 0 {
                        pins.push(victory_mem::Range { start, end });
                    }
                    if old_end != 0 {
                        unpins.push(victory_mem::Range {
                            start: old_start,
                            end: old_end,
                        });
                    }
                }
            }
        });
    }

    /// `Heap::settle_wc_with` on a wide heap: each listed slot's shadow
    /// words (head and tail) now, then the recheck of both against what was
    /// stored.
    pub(super) fn settle_wc_w(
        &self,
        w: &Wide,
        b: &mut WcBatchState,
        strides_tbl: Option<&StridesTable>,
    ) {
        let has_heap = !b.slots.is_empty() || !b.texel.is_empty() || !b.image.is_empty();
        let has_strides = strides_tbl.is_some() && !b.strides.is_empty();
        if !has_heap && !has_strides {
            return;
        }
        wc_sfence();
        let WcBatchState {
            slots,
            texel,
            image,
            strides,
            strides_stored,
            wide_stored,
            ..
        } = b;
        wide_stored.clear();
        for &s in slots.iter() {
            let v = self.flush0_w(w, s);
            wide_stored.push((s, v));
        }
        if self.texel.is_some() {
            for &s in texel.iter() {
                let v = self.flush1_w(w, s);
                wide_stored.push((s | TEXEL, v));
            }
        }
        if let Some(t) = strides_tbl
            && !strides.is_empty()
        {
            t.write_wc_entries(strides, strides_stored);
        } else {
            strides_stored.clear();
        }
        if let Some((base, stride)) = self.image {
            self.image_shadow
                .settle_w(image, |s, x| self.store_heap_w(w, base, stride, s, x));
        } else {
            image.clear();
        }
        let first_heap = wide_stored.len();
        let first_strides = strides_stored.len();
        let mut again = 0usize;
        if first_heap != 0 || first_strides != 0 {
            std::sync::atomic::fence(Ordering::SeqCst);
            for pass in 0..64 {
                if pass > 0 {
                    std::sync::atomic::fence(Ordering::SeqCst);
                }
                wide_stored.retain_mut(|(tagged, v)| {
                    let s = *tagged & !TEXEL;
                    let now = if *tagged & TEXEL == 0 {
                        self.read0_w(w, s)
                    } else {
                        self.read1_w(w, s)
                    };
                    if now == *v {
                        return false;
                    }
                    if *tagged & TEXEL == 0 {
                        self.flush0_w(w, s);
                    } else {
                        self.flush1_w(w, s);
                    }
                    *v = now;
                    true
                });
                if wide_stored.is_empty() {
                    break;
                }
                again += wide_stored.len();
            }
            if !wide_stored.is_empty() {
                wc_sfence();
            }
            if let Some(t) = strides_tbl
                && first_strides != 0
            {
                again += t.recheck_wc_entries(strides_stored);
            }
        }
        wc_count(first_heap + first_strides, again);
        slots.clear();
        texel.clear();
        wide_stored.clear();
        if strides_tbl.is_some() {
            strides.clear();
            strides_stored.clear();
        }
    }

    /// Whether this heap's slots are wide (wider than 16 bytes in a shadow:
    /// AMD's, lavapipe's, or `VICTORY_VK_FORCE_WIDE_DESC`).
    pub fn is_wide(&self) -> bool {
        self.wide.is_some()
    }

    /// `(logical slot bytes, forced)` of a wide heap; `None` on a 16-byte one.
    pub fn wide_slots(&self) -> Option<(usize, bool)> {
        self.wide.as_deref().map(|w| (w.width, w.forced))
    }

    /// The real stride (bytes a slot in the card's memory) of binding
    /// `binding` (0, [`super::TEXEL_BINDING`], [`super::IMAGE_BINDING`]);
    /// `None` without it.
    pub fn binding_stride(&self, binding: u32) -> Option<u64> {
        match binding {
            0 => Some(self.stride),
            super::TEXEL_BINDING => self.texel.map(|t| t.1),
            super::IMAGE_BINDING => self.image.map(|t| t.1),
            _ => None,
        }
    }

    /// The bytes `slot` of `binding` holds in its CPU shadow, as wide as the
    /// shadow keeps them (16 on a 16-byte heap; `16 + 8 * tw` on a wide one,
    /// with the seal past the driver's bytes when forced). `None` without the
    /// binding or past the end. Tests and diagnostics.
    pub fn shadow_slot_bytes(&self, binding: u32, slot: u32) -> Option<Vec<u8>> {
        if slot >= self.slots {
            return None;
        }
        let Some(w) = self.wide.as_deref() else {
            let b = match binding {
                0 => self.slot_bytes(slot),
                super::TEXEL_BINDING => self.texel_slot_bytes(slot),
                super::IMAGE_BINDING => self.image_slot_bytes(slot),
                _ => None,
            }?;
            return Some(b.to_vec());
        };
        match binding {
            0 => Some(bytes_of(&self.read0_w(w, slot), 16 + 8 * w.tw[0])),
            super::TEXEL_BINDING => {
                self.texel?;
                Some(bytes_of(&self.read1_w(w, slot), 16 + 8 * w.tw[1]))
            }
            super::IMAGE_BINDING => {
                self.image?;
                let n = 2 + w.tw[2];
                let mut v = [0u64; WORDS_MAX];
                self.image_shadow
                    .get_w(slot, &mut v[..n])
                    .then(|| bytes_of(&v, n * 8))
            }
            _ => None,
        }
    }

    /// The bytes `slot` of `binding` holds in the card's memory (its real
    /// stride; an uncached read of write-combined memory: tests and
    /// diagnostics only). `None` without the binding or past the end.
    pub fn mapped_slot_bytes(&self, binding: u32, slot: u32) -> Option<Vec<u8>> {
        let (base, stride) = match binding {
            0 => (self.base, self.stride),
            super::TEXEL_BINDING => self.texel?,
            super::IMAGE_BINDING => self.image?,
            _ => return None,
        };
        if slot >= self.slots {
            return None;
        }
        let at = base + slot as usize * stride as usize;
        // SAFETY: inside the binding (`slot < slots`, checked in `new`);
        // volatile: the card may write it.
        Some(
            (0..stride as usize)
                .map(|k| unsafe { std::ptr::read_volatile(self.buf.mapped.add(at + k)) })
                .collect(),
        )
    }

    /// The driver's bytes of `slot` of `binding` as the shadow holds them,
    /// cut to the binding's real stride: what [`Self::mapped_slot_bytes`]
    /// must read. Tests.
    pub fn expected_mapped_bytes(&self, binding: u32, slot: u32) -> Option<Vec<u8>> {
        let stride = self.binding_stride(binding)? as usize;
        let mut b = self.shadow_slot_bytes(binding, slot)?;
        b.resize(stride.max(b.len()), 0);
        b.truncate(stride);
        Some(b)
    }

    /// Whether slots `a` and `b` hold the same descriptors in every binding
    /// (the shadows, at their full width).
    pub fn slots_same(&self, a: u32, b: u32) -> bool {
        [0, super::TEXEL_BINDING, super::IMAGE_BINDING]
            .iter()
            .all(|&k| self.shadow_slot_bytes(k, a) == self.shadow_slot_bytes(k, b))
    }

    /// Whether binding 0 of slots `a` and `b` holds the same descriptor (its
    /// full width; B4 slots the card wrote are read from the heap).
    pub fn slot_eq(&self, a: u32, b: u32) -> bool {
        match self.wide.as_deref() {
            Some(w) => a < self.slots && b < self.slots && self.read0_w(w, a) == self.read0_w(w, b),
            None => self.slot_bytes(a) == self.slot_bytes(b),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{SamplerHeap, dbuf_props, image_defer};
    use super::*;
    use crate::desc::TITLE_SLOTS;
    use crate::desc::test_shaders::HEAP_READ;
    use crate::testkit::Kit;
    use victory_mem::Range;

    fn usage() -> vk::BufferUsageFlags {
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
            | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
    }

    fn host() -> vk::MemoryPropertyFlags {
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
    }

    /// Runs `f` on each wide heap this card has: its own when its
    /// descriptors are wide (lavapipe 64, AMD 32/64), else forced 32 and 64
    /// (`VICTORY_VK_FORCE_WIDE_DESC`, NVIDIA).
    fn each_wide_heap(dev: &Device, slots: u32, mut f: impl FnMut(&Heap, &str)) {
        let natural = Heap::new_with(dev, slots, None).unwrap();
        if natural.is_wide() {
            let (width, forced) = natural.wide_slots().unwrap();
            assert!(!forced);
            eprintln!(
                "wide test: the card's own wide heap ({width} B shadows, strides {:?})",
                [0, 1, 2].map(|b| natural.binding_stride(b))
            );
            f(&natural, "natural");
            natural.destroy(dev);
            return;
        }
        natural.destroy(dev);
        for width in [32usize, 64] {
            let h = Heap::new_force_wide(dev, slots, width).unwrap();
            assert_eq!(h.wide_slots(), Some((width, true)));
            assert!(h.fast_storage.is_none() && h.fast_uniform.is_none());
            eprintln!("wide test: forced {width} B shadows on a 16-byte card");
            f(
                &h,
                if width == 32 {
                    "forced 32"
                } else {
                    "forced 64"
                },
            );
            h.destroy(dev);
        }
    }

    /// Every binding of `slot`: the card's memory holds the shadow's bytes
    /// cut to the binding's real stride, and a forced heap's tails are the
    /// seal of their heads.
    fn assert_slot_settled(heap: &Heap, slot: u32, what: &str) {
        let forced = heap.wide_slots().is_some_and(|w| w.1);
        for b in [0, super::super::TEXEL_BINDING, super::super::IMAGE_BINDING] {
            let (Some(mapped), Some(want)) = (
                heap.mapped_slot_bytes(b, slot),
                heap.expected_mapped_bytes(b, slot),
            ) else {
                continue;
            };
            assert_eq!(mapped, want, "{what}: slot {slot} binding {b}: card memory");
            if forced {
                let s = heap.shadow_slot_bytes(b, slot).unwrap();
                let w: Vec<u64> = s
                    .chunks_exact(8)
                    .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                assert!(sealed(&w), "{what}: slot {slot} binding {b}: torn {w:x?}");
            }
        }
    }

    /// A 1x1 `R32_UINT` image holding `value` in `GENERAL`, its view, and its
    /// memory (sampled and storage).
    fn image_of(dev: &Device, value: u32) -> (vk::Image, vk::DeviceMemory, vk::ImageView) {
        let d = &dev.device;
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R32_UINT)
            .extent(vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::TRANSFER_DST,
            );
        // SAFETY: valid create infos; freed by `free_image`.
        let (image, memory, view) = unsafe {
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
            let view = d
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(vk::Format::R32_UINT)
                        .subresource_range(range),
                    None,
                )
                .unwrap();
            (image, memory, view)
        };
        dev.once(|cb| {
            let to_dst = [vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range)];
            let to_general = [vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range)];
            // SAFETY: recording into `cb`; the image is alive until the wait.
            unsafe {
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_dst,
                );
                d.cmd_clear_color_image(
                    cb,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &vk::ClearColorValue {
                        uint32: [value, 0, 0, 0],
                    },
                    &[range],
                );
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_general,
                );
            }
        })
        .unwrap();
        (image, memory, view)
    }

    fn free_image(
        dev: &Device,
        (image, memory, view): (vk::Image, vk::DeviceMemory, vk::ImageView),
    ) {
        // SAFETY: idle (every `once` waited).
        unsafe {
            dev.device.destroy_image_view(view, None);
            dev.device.destroy_image(image, None);
            dev.device.free_memory(memory, None);
        }
    }

    /// `view`'s descriptor in `GENERAL` (sampled or storage), as the view
    /// cache makes it (`cache::descriptor_bytes`).
    fn image_desc(dev: &Device, view: vk::ImageView, storage: bool) -> crate::desc::DescBytes {
        let dbuf = dev.dbuf.as_ref().unwrap();
        let props = dbuf_props(dev);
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
        let mut bytes = [0u8; crate::desc::DESC_BYTES_MAX];
        let get = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
        // SAFETY: valid get info (`info` is alive here); the driver's size.
        unsafe { dbuf.get_descriptor(&get, &mut bytes[..size]) };
        crate::desc::DescBytes {
            bytes,
            len: size as u8,
        }
    }

    /// `HEAP_READ` with its constant buffers read as storage buffers (the
    /// heap writes CBVs as storage descriptors, `cbv_ssbo`; a uniform read of
    /// one is another descriptor type, read as 0 on NVIDIA: the old
    /// `vk_gpu_buffer_descriptors_and_nulls_are_read_through_the_heap`
    /// fails so), and the `Binding` decoration of each variable id in `to`
    /// changed: binding 1 (the texel array) and 2 (the image array) read
    /// with the same program.
    fn heap_read_at(to: &[(u32, u32)]) -> Vec<u32> {
        const UNIFORM: u32 = 2;
        const STORAGE_BUFFER: u32 = 12;
        let mut w = HEAP_READ.to_vec();
        let (mut patched, mut classes) = (0, 0);
        let mut i = 5;
        while i < w.len() {
            let (op, n) = (w[i] & 0xffff, (w[i] >> 16) as usize);
            match op {
                // OpDecorate %id Binding n
                71 if n == 4
                    && w[i + 2] == 33
                    && let Some(&(_, b)) = to.iter().find(|(id, _)| *id == w[i + 1]) =>
                {
                    w[i + 3] = b;
                    patched += 1;
                }
                // OpTypePointer %t Uniform %x (only the CBV's)
                32 if w[i + 2] == UNIFORM => {
                    w[i + 2] = STORAGE_BUFFER;
                    classes += 1;
                }
                // OpVariable %t %id Uniform
                59 if w[i + 3] == UNIFORM => {
                    w[i + 3] = STORAGE_BUFFER;
                    classes += 1;
                }
                _ => {}
            }
            i += n.max(1);
        }
        assert_eq!(patched, to.len(), "every variable's binding was found");
        assert!(classes >= 2, "the CBV's variable and pointer types");
        w
    }

    /// `HEAP_READ`'s variables: the typed and storage texel arrays, the
    /// sampled and storage image arrays.
    const TYPED: u32 = 0x37;
    const STEXEL: u32 = 0x68;
    const SAMPLED: u32 = 0x77;
    const SIMAGE: u32 = 0x88;

    /// Runs `words` (a `HEAP_READ`) once over `heap` with the 11 slots of
    /// its push constants; the 11 words it wrote.
    fn run_read(
        k: &Kit,
        heap: &Heap,
        samplers: &SamplerHeap,
        words: &[u32],
        slots: [u32; 11],
        out: &crate::device::Buf,
    ) -> Vec<u32> {
        let dev = &k.dev;
        let d = &dev.device;
        out.words().fill(0);
        let sets = [heap.set_layout, samplers.set_layout];
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(11 * 4)];
        // SAFETY: valid create infos; destroyed below.
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&sets)
                    .push_constant_ranges(&push),
                None,
            )
        }
        .unwrap();
        // SAFETY: `HEAP_READ` (spirv-val'd) with binding numbers and the
        // CBV's storage class changed (VVL validates the module).
        let module = unsafe {
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
        }
        .unwrap();
        let mut rob = crate::shader::pipeline::robustness(false);
        let mut ci = [vk::ComputePipelineCreateInfo::default()
            .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main"),
            )
            .layout(layout)];
        ci[0].stage.p_next = crate::shader::pipeline::robustness_p_next(&mut rob);
        // SAFETY: as above; `rob` outlives the call.
        let pipe = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) }
            .map_err(|(_, e)| e)
            .unwrap()[0];
        // SAFETY: the pipeline holds what it needs.
        unsafe { d.destroy_shader_module(module, None) };
        let bytes: Vec<u8> = slots.iter().flat_map(|s| s.to_le_bytes()).collect();
        dev.once(|cb| {
            // SAFETY: recording into `cb`; every object is alive until the wait.
            unsafe { d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe) };
            heap.bind(dev, samplers, cb, layout, vk::PipelineBindPoint::COMPUTE);
            // SAFETY: as above; the range is the layout's.
            unsafe {
                d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                d.cmd_dispatch(cb, 1, 1, 1);
            }
            dev.host_read_barrier(cb);
        })
        .unwrap();
        let got = out.words()[..11].to_vec();
        // SAFETY: idle (`once` waited).
        unsafe {
            d.destroy_pipeline(pipe, None);
            d.destroy_pipeline_layout(layout, None);
        }
        got
    }

    /// AMD Blocker 1, on the card: every view kind written into a wide heap
    /// (buffers, CBVs, uniform and storage texels, sampled and storage
    /// images, the six nulls, slot copies) is read back by a program through
    /// binding 0, and through the texel array (binding 1) and the image
    /// array (binding 2), at the top of the title's heap; the second pass's
    /// writes go through a write-combined batch. Lavapipe: its own 64-byte
    /// descriptors. NVIDIA: forced 32 and 64 (the card's strides unchanged).
    #[test]
    fn vk_gpu_wide_heap_views_nulls_and_copies_read_through_every_binding() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let dir = std::env::temp_dir().join(format!("vk-wide-read-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let samplers = SamplerHeap::new(dev, 2048, &dir).unwrap();
        let raw = dev.buffer(64, usage(), host()).unwrap();
        raw.words()[..4].copy_from_slice(&[10, 11, 12, 13]);
        let cbv = dev.buffer(256, usage(), host()).unwrap();
        cbv.words()[..4].copy_from_slice(&[20, 21, 22, 23]);
        let typed = dev.buffer(64, usage(), host()).unwrap();
        typed.words()[..4].copy_from_slice(&[30, 31, 32, 33]);
        let utex = dev.buffer(64, usage(), host()).unwrap();
        utex.words()[..4].copy_from_slice(&[40, 41, 42, 43]);
        let stex = dev.buffer(64, usage(), host()).unwrap();
        stex.words()[..4].copy_from_slice(&[50, 51, 52, 53]);
        let out = dev.buffer(64, usage(), host()).unwrap();
        let sampled = image_of(dev, 0x5A5A);
        let storage = image_of(dev, 0x7B7B);
        let (s_desc, i_desc) = (
            image_desc(dev, sampled.2, false),
            image_desc(dev, storage.2, true),
        );
        // Counts from here on (the counter is the process's).
        let _ = wide_check_counts();
        each_wide_heap(dev, TITLE_SLOTS, |heap, what| {
            let top = TITLE_SLOTS - 1;
            let (raw_s, cbv_s, typed_s, out_s) = (top - 9, top - 8, top - 7, top);
            let (utex_s, stex_s, img_s, simg_s) = (top - 6, top - 5, top - 4, top - 3);
            let (copy_s, copy_img, copy_tex) = (20, 21, 22);
            let w = |slot, d: BufferDesc| {
                heap.write_buffer(dev, slot, &d, None).unwrap();
            };
            w(
                raw_s,
                BufferDesc::Storage {
                    address: raw.address,
                    len: 64,
                    writable: false,
                },
            );
            w(
                cbv_s,
                BufferDesc::Cbv {
                    address: cbv.address,
                    len: 256,
                },
            );
            w(
                typed_s,
                BufferDesc::Texel {
                    address: typed.address,
                    len: 64,
                    format: vk::Format::R32_UINT,
                    writable: false,
                },
            );
            w(
                out_s,
                BufferDesc::Storage {
                    address: out.address,
                    len: 64,
                    writable: true,
                },
            );
            w(
                utex_s,
                BufferDesc::Texel {
                    address: utex.address,
                    len: 64,
                    format: vk::Format::R32_UINT,
                    writable: false,
                },
            );
            w(
                stex_s,
                BufferDesc::Texel {
                    address: stex.address,
                    len: 64,
                    format: vk::Format::R32_UINT,
                    writable: true,
                },
            );
            heap.write_image(img_s, &s_desc).unwrap();
            heap.write_image(simg_s, &i_desc).unwrap();
            for (s, kind) in [
                (10, NullKind::Storage),
                (11, NullKind::Uniform),
                (12, NullKind::UniformTexel),
                (13, NullKind::StorageTexel),
                (14, NullKind::SampledImage),
                (15, NullKind::StorageImage),
            ] {
                heap.write_null(s, kind).unwrap();
            }
            assert_eq!(heap.copy_slots(copy_s, raw_s, 1).unwrap(), vec![]);
            // Binding 0: buffers, CBV, typed, copy, nulls of each kind.
            let base = heap_read_at(&[]);
            let got = run_read(
                &k,
                heap,
                &samplers,
                &base,
                [raw_s, cbv_s, typed_s, out_s, copy_s, 10, 11, 12, 13, 14, 15],
                &out,
            );
            k.vvl_check().unwrap();
            assert_eq!(
                &got[..4],
                &[11, 21, 32, 11],
                "{what}: raw, CBV, typed, copied slot"
            );
            assert_eq!(
                &got[4..10],
                &[0; 6],
                "{what}: a null of each kind reads zero"
            );
            assert_eq!(got[10], 0xC0FFEE, "{what}");
            // Binding 0: real texel and image views in the "null" places.
            let got = run_read(
                &k,
                heap,
                &samplers,
                &base,
                [
                    raw_s, cbv_s, typed_s, out_s, copy_s, 10, 11, utex_s, stex_s, img_s, simg_s,
                ],
                &out,
            );
            k.vvl_check().unwrap();
            assert_eq!(
                &got[6..11],
                &[42, 52, 0x5A5A, 0x7B7B, 0xC0FFEE],
                "{what}: binding 0's texel and image views"
            );

            // Bindings 1 and 2, written in a write-combined batch (images
            // under an image deferral), then copied.
            {
                let _b = heap.wc_batch();
                let _d = image_defer();
                for (s, buf, wr) in [
                    (typed_s, &typed, false),
                    (utex_s, &utex, false),
                    (stex_s, &stex, true),
                ] {
                    heap.write_texel(
                        dev,
                        s,
                        Some(&BufferDesc::Texel {
                            address: buf.address,
                            len: 64,
                            format: vk::Format::R32_UINT,
                            writable: wr,
                        }),
                    )
                    .unwrap();
                }
                heap.write_texel(dev, 12, None).unwrap();
                heap.write_image(img_s, &s_desc).unwrap();
                heap.write_image(simg_s, &i_desc).unwrap();
            }
            assert_eq!(heap.copy_slots(copy_img, img_s, 1).unwrap(), vec![]);
            assert_eq!(heap.copy_slots(copy_tex, stex_s, 1).unwrap(), vec![]);
            let side = heap_read_at(&[(TYPED, 1), (STEXEL, 1), (SAMPLED, 2), (SIMAGE, 2)]);
            let got = run_read(
                &k,
                heap,
                &samplers,
                &side,
                [
                    raw_s, cbv_s, typed_s, out_s, copy_s, 10, 11, 12, copy_tex, copy_img, simg_s,
                ],
                &out,
            );
            k.vvl_check().unwrap();
            assert_eq!(
                got,
                vec![11, 21, 32, 11, 0, 0, 0, 52, 0x5A5A, 0x7B7B, 0xC0FFEE],
                "{what}: bindings 1 and 2 (typed, texel null, copied storage texel, copied sampled image, storage image)"
            );
            // A repoint: the image slot gets a buffer, binding 2 its null.
            heap.write_buffer_fast(
                dev,
                img_s,
                &BufferDesc::Storage {
                    address: raw.address,
                    len: 64,
                    writable: false,
                },
                None,
                true,
                false,
            )
            .unwrap();
            let got = run_read(
                &k,
                heap,
                &samplers,
                &side,
                [
                    img_s, cbv_s, typed_s, out_s, copy_s, 10, 11, 12, copy_tex, img_s, 15,
                ],
                &out,
            );
            k.vvl_check().unwrap();
            assert_eq!(got[0], 11, "{what}: the repointed slot's buffer");
            assert_eq!(
                got[8], 0,
                "{what}: binding 2 of the repointed slot reads the null"
            );
            for s in [
                raw_s, cbv_s, typed_s, out_s, utex_s, stex_s, img_s, simg_s, copy_s, copy_img,
                copy_tex, 10, 11, 12, 13, 14, 15,
            ] {
                assert_slot_settled(heap, s, what);
            }
        });
        let bad = wide_check_counts()[1];
        assert_eq!(
            bad, 0,
            "forced: every heap store's tail was its head's seal"
        );
        free_image(dev, sampled);
        free_image(dev, storage);
        for b in [&raw, &cbv, &typed, &utex, &stex, &out] {
            dev.free(b);
        }
        samplers.destroy(dev);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// AMD Blocker 1, the host machinery on a device's wide heap: buffers,
    /// texels, images and nulls in every binding; forward, overlapping and
    /// skipping copies (both copy calls); write-combined batches (deferred
    /// until the drop, a long one settling early) and writers on several
    /// threads. After each step every slot's card memory is its shadow cut to
    /// the binding's stride, and a forced heap's tails are their heads'
    /// seals.
    #[test]
    fn vk_gpu_wide_heap_copies_batches_and_repoints_keep_head_and_tail() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let buf = dev.buffer(1 << 16, usage(), host()).unwrap();
        const SLOTS: u32 = 1 << 16;
        let _ = wide_check_counts();
        each_wide_heap(dev, SLOTS, |heap, what| {
            let len = heap.sizes.sampled.max(heap.sizes.storage_image) as u8;
            let img = |n: u32| {
                let mut b = crate::desc::DescBytes {
                    bytes: std::array::from_fn(|j| (j as u32 * 7 + n * 13 + 1) as u8),
                    len,
                };
                b.bytes[usize::from(len)..].fill(0);
                b
            };
            // Slot `s`'s kind by `s % 5`: storage, CBV, typed (+ binding
            // 1), image (+ binding 2), null.
            let write = |s: u32, salt: u32| {
                // Inside the 64 KiB buffer with room for a 256-byte CBV.
                let a = buf.address + u64::from((s + salt) % 4000) * 16;
                match s % 5 {
                    0 => {
                        heap.write_buffer(
                            dev,
                            s,
                            &BufferDesc::Storage {
                                address: a,
                                len: 16,
                                writable: salt % 2 == 0,
                            },
                            Some(Range::new(0x4000_0000 + u64::from(s) * 64, 64)),
                        )
                        .unwrap();
                    }
                    1 => {
                        heap.write_buffer(
                            dev,
                            s,
                            &BufferDesc::Cbv {
                                address: a,
                                len: 256,
                            },
                            None,
                        )
                        .unwrap();
                    }
                    2 => {
                        let d = BufferDesc::Texel {
                            address: a,
                            len: 64,
                            format: vk::Format::R32_UINT,
                            writable: salt % 2 == 1,
                        };
                        heap.write_buffer(dev, s, &d, None).unwrap();
                        heap.write_texel(dev, s, Some(&d)).unwrap();
                    }
                    3 => {
                        heap.write_image(s, &img(s + salt)).unwrap();
                    }
                    _ => {
                        heap.write_null(s, NullKind::Storage).unwrap();
                    }
                };
            };
            for s in 0..400 {
                write(s, 0);
            }
            for s in 0..400 {
                assert_slot_settled(heap, s, what);
            }
            // A slot nothing wrote: the fills (image null in 0 and 2, texel null in 1).
            assert_slot_settled(heap, SLOTS - 2, what);
            assert_eq!(
                heap.shadow_slot_bytes(2, SLOTS - 2),
                heap.shadow_slot_bytes(2, 3000),
                "{what}: untouched slots hold the same fill"
            );

            // Copies: forward, overlapping from the end, skipping.
            let held = heap.copy_slots(1000, 0, 100).unwrap();
            assert!(held.is_empty());
            for i in 0..100 {
                assert!(heap.slots_same(1000 + i, i), "{what}: forward copy {i}");
                assert_eq!(heap.title_of(1000 + i), heap.title_of(i));
                assert_slot_settled(heap, 1000 + i, what);
            }
            let snapshot: Vec<_> = (0..120)
                .map(|i| [0, 1, 2].map(|b| heap.shadow_slot_bytes(b, 50 + i)))
                .collect();
            heap.copy_slots(60, 50, 100).unwrap();
            for i in 0..100 {
                assert_eq!(
                    [0, 1, 2].map(|b| heap.shadow_slot_bytes(b, 60 + i)),
                    snapshot[i as usize],
                    "{what}: overlapping copy {i}"
                );
                assert_slot_settled(heap, 60 + i, what);
            }
            let keep: Vec<_> = [0, 1, 2].map(|b| heap.shadow_slot_bytes(b, 2003)).to_vec();
            let (mut pins, mut unpins) = (Vec::new(), Vec::new());
            heap.copy_slots_skip_fast_into(
                2000,
                300,
                10,
                &[3],
                CopyFlags::ALL,
                true,
                &mut pins,
                &mut unpins,
            )
            .unwrap();
            assert_eq!(
                [0, 1, 2].map(|b| heap.shadow_slot_bytes(b, 2003)).to_vec(),
                keep,
                "{what}: a skipped destination is left as it was"
            );
            for i in (0..10).filter(|&i| i != 3) {
                assert!(heap.slots_same(2000 + i, 300 + i), "{what}: copy into {i}");
                assert_slot_settled(heap, 2000 + i, what);
            }
            assert_eq!(
                pins.len(),
                2,
                "{what}: the two storage slots' ranges pinned"
            );

            // A batch: binding 0 and 1 stores wait for the drop.
            {
                let b = heap.wc_batch();
                assert!(b.is_on());
                let before0 = heap.mapped_slot_bytes(0, 5000);
                heap.write_buffer(
                    dev,
                    5000,
                    &BufferDesc::Storage {
                        address: buf.address + 64,
                        len: 32,
                        writable: true,
                    },
                    None,
                )
                .unwrap();
                assert_eq!(
                    heap.mapped_slot_bytes(0, 5000),
                    before0,
                    "{what}: deferred until the drop"
                );
                assert_ne!(heap.expected_mapped_bytes(0, 5000), before0);
            }
            assert_slot_settled(heap, 5000, what);
            // A long batch settles early and keeps the last write.
            {
                let _b = heap.wc_batch();
                let _d = image_defer();
                for s in 6000..9000 {
                    write(s, 1);
                }
                for s in 6000..6100 {
                    write(s, 2);
                }
            }
            for s in 6000..9000 {
                assert_slot_settled(heap, s, what);
            }
            // Repoints: an image slot given a buffer and a null.
            heap.write_image(9500, &img(1)).unwrap();
            heap.write_buffer_fast(
                dev,
                9500,
                &BufferDesc::Storage {
                    address: buf.address,
                    len: 16,
                    writable: false,
                },
                None,
                true,
                false,
            )
            .unwrap();
            assert_eq!(
                heap.shadow_slot_bytes(2, 9500),
                heap.shadow_slot_bytes(2, SLOTS - 2),
                "{what}: binding 2 back to the image null"
            );
            heap.write_image(9501, &img(2)).unwrap();
            heap.write_null_fast(9501, NullKind::StorageImage, true, false)
                .unwrap();
            heap.write_image(9502, &img(3)).unwrap();
            heap.clear_image_slot(9502);
            assert_eq!(
                heap.shadow_slot_bytes(2, 9502),
                heap.shadow_slot_bytes(2, SLOTS - 2)
            );
            for s in 9500..9503 {
                assert_slot_settled(heap, s, what);
            }
            // Writers on four threads, each its own slots, batched and not,
            // with copies inside their ranges.
            std::thread::scope(|sc| {
                for t in 0..4u32 {
                    sc.spawn(move || {
                        let lo = 10_000 + t * 5_000;
                        for round in 0..3 {
                            let _b = (round % 2 == 0).then(|| heap.wc_batch());
                            for s in lo..lo + 2_000 {
                                write(s, round + t);
                            }
                            heap.copy_slots(lo + 2_000, lo, 1_000).unwrap();
                        }
                    });
                }
            });
            for t in 0..4u32 {
                let lo = 10_000 + t * 5_000;
                for s in lo..lo + 3_000 {
                    assert_slot_settled(heap, s, what);
                }
                for i in 0..1_000 {
                    assert!(
                        heap.slots_same(lo + 2_000 + i, lo + i),
                        "{what}: thread {t} copy {i}"
                    );
                }
            }
        });
        assert_eq!(wide_check_counts()[1], 0, "forced: no torn tails");
        dev.free(&buf);
        k.vvl_check().unwrap();
    }

    /// A 16-byte card's own heap stays 16-byte (no wide state, the direct
    /// packers kept), whatever `VICTORY_VK_FORCE_WIDE_DESC` is unset to.
    #[test]
    fn vk_gpu_a_narrow_cards_heap_has_no_wide_state() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let heap = Heap::new_with(dev, 4096, None).unwrap();
        if heap.stride <= 16 && heap.binding_stride(2).is_none_or(|s| s <= 16) {
            assert!(!heap.is_wide());
            assert_eq!(heap.wide_slots(), None);
        } else {
            assert!(heap.is_wide(), "a wide card's heap is wide");
            assert!(heap.wide_slots().is_some_and(|w| !w.1));
        }
        assert!(Heap::new_force_wide(dev, 16, 16).is_err());
        assert!(Heap::new_force_wide(dev, 16, 72).is_err());
        heap.destroy(dev);
    }

    #[test]
    fn vk_cpu_force_wide_desc_parses_32_and_64_only_as_wide() {
        assert_eq!(parse_force("32"), Some(32));
        assert_eq!(parse_force(" 64 "), Some(64));
        assert_eq!(parse_force("24"), Some(24));
        assert_eq!(parse_force("0"), None);
        assert_eq!(parse_force(""), None);
        assert_eq!(parse_force("16"), None);
        assert_eq!(parse_force("33"), None);
        assert_eq!(parse_force("128"), None);
        assert_eq!(parse_force("x"), None);
    }

    #[test]
    fn vk_cpu_tail_words_cover_the_stride() {
        assert_eq!(tail_words_for(4), 0);
        assert_eq!(tail_words_for(16), 0);
        assert_eq!(tail_words_for(24), 1);
        assert_eq!(tail_words_for(32), 2);
        assert_eq!(tail_words_for(40), 3);
        assert_eq!(tail_words_for(64), 6);
        // A stride off 8 bytes rounds up (the store writes its remainder).
        assert_eq!(tail_words_for(36), 3);
    }

    #[test]
    fn vk_cpu_the_seal_is_a_function_of_the_head_and_zero_for_zero() {
        let mut z = [0u64; WORDS_MAX];
        seal(&mut z);
        assert_eq!(z, [0; WORDS_MAX], "a slot nothing wrote stays zero");
        assert!(sealed(&z));
        let mut a = words_of(&[0xff, 0xff, 0xff, 0xff]);
        seal(&mut a);
        assert!(a[2..].iter().all(|&x| x != 0), "{a:x?}");
        assert!(sealed(&a));
        assert!(sealed(&a[..4]), "a binding's prefix is sealed too");
        // Another head, another tail; a stale tail fails.
        let mut b = words_of(&[0xfe, 0xff, 0xff, 0xff]);
        seal(&mut b);
        assert_ne!(a[2..], b[2..]);
        let mut torn = b;
        torn[2..].copy_from_slice(&a[2..]);
        assert!(!sealed(&torn));
        // Every tail word differs (no two the same for one head).
        for i in 2..WORDS_MAX {
            for j in i + 1..WORDS_MAX {
                assert_ne!(a[i], a[j]);
            }
        }
    }

    #[test]
    fn vk_cpu_words_of_keeps_the_bytes_in_order() {
        let bytes: Vec<u8> = (1..=40).collect();
        let w = words_of(&bytes);
        assert_eq!(w[0], u64::from_le_bytes([1, 2, 3, 4, 5, 6, 7, 8]));
        assert_eq!(w[4], u64::from_le_bytes([33, 34, 35, 36, 37, 38, 39, 40]));
        assert_eq!(w[5..], [0, 0, 0]);
        assert_eq!(bytes_of(&w, 40), bytes);
    }
}
