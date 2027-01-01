//! Builder 1 written anew (`VICTORY_DESC_RING_NATIVE`, on unless `=0`;
//! `=verify`: checked against the title's own, see below; flips with
//! `VICTORY_AB`).
//!
//! **Why.** The hook walked a record's entries for their pages, and the title's
//! builder then walked them again. For each block of constants that changed, the
//! builder also had the title describe a view of it and make that through the
//! device: the hottest work on the recording threads (run 2947: 4.6 ms of thread
//! time a frame in ~15,500 tables). Here one walk does all of it: the copies, the
//! constants, their views ([`FixedSrv`]) and the pages, marked once. (Before it the
//! entries' slots are only asked for, so that their lines come side by side.)
//!
//! **What the builder does.** A context holds, by slot, what the shaders of a
//! draw may name; a record lists the slots that one shader does name (sections of
//! packed entries, see [`super`]). For each entry the builder copies one 32-byte
//! descriptor into the table:
//! - *Section 1, constants.* A slot whose *pending size* is set names new bytes in
//!   the title's memory, not a view: they are uploaded first ([`Title::refresh`]),
//!   and the slot then holds the view. An empty slot gives one of the four null
//!   descriptors that the entry's kind (bits 12 and 13) picks, or a fifth one if
//!   its bit 15 is set.
//! - *Section 2, resources.* The slot's view, or a null descriptor as above.
//! - *Section 3, small constant buffers.* As section 1, with one null descriptor;
//!   the title's own function refreshes them (they are few, and that makes its
//!   view by another way).
//!
//! **What is kept.** The title's memory after a table is byte for byte what the
//! title's builder leaves there. Constant uploads carve from the context's
//! current pool block inline (`VICTORY_DESC_RING_NATIVE_INLINE_ALLOC`, on
//! unless `=0`; disabled when `crate::heap_feed::wanted()` so the feed's bump
//! hook sees every allocation) and fall back to the title's allocator whenever
//! the block runs out or the pool is not ready. Slot ownership updates and
//! non-retiring block refcount decrements run inline as well
//! (`VICTORY_DESC_RING_NATIVE_INLINE_HOLD`, on unless `=0`), eliding the
//! matching +1/-1 refcount update when the previous and new uploads lie in the
//! same pool block and falling back to the title's function whenever a block's
//! refcount would reach zero. A device whose method is not
//! [`crate::descriptor::create_placed_srv`] is called as the title calls it.
//!
//! **The marks.** A page is marked after the table's last store to it, once. A
//! take before that finds the table half filled, but no list that names it can
//! have been submitted; the mark brings the page to the next take. (The mark
//! before the stores is only for `VICTORY_VK_DESC_RING_HOOK_VERIFY`, whose
//! comparison with the kernel allows one take of slack. It is made with that
//! switch.)
//!
//! **`=verify`.** Every table is built here, then by the title's builder into
//! memory of ours, and the two are compared entry by entry. (By then no size is
//! pending, so the title's builder uploads nothing again.) Constants are uploaded
//! here and by the title's function in turn. Either way the view's record is
//! compared with what the other way makes: the title's with [`FixedSrv::make`]'s,
//! ours with the device method's for the same view. The upload's bytes, the slot's
//! new view and the block the context holds are compared as well. The 10 s line
//! has the counts (`mismatched` must stay 0).

use std::cell::UnsafeCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};

use super::{ORIGINAL, PAGE, Sharded};
use crate::descriptor::FixedSrv;

const NAME: &str = "VICTORY_DESC_RING_NATIVE";

/// A stretch of the title's code that this module calls, or stands for.
pub(super) struct Code {
    pub name: &'static str,
    pub at: usize,
    pub len: usize,
    pub blake3: &'static str,
}

/// The constants' refresh and what it calls, with the refresh of section 3
/// (each from its thunk). Builder 1 itself is `SITES[0]`.
pub(super) const CODE: [Code; 10] = [
    Code {
        name: "the constants' refresh",
        at: REFRESH,
        len: 0x1c2,
        blake3: "38c135b8c1253b9c3c5e9c232f8a7dfab001f39d734178fad5ee97673ffb249a",
    },
    Code {
        name: "a format's bits",
        at: 0x4d9_f3c0,
        len: 0x17,
        blake3: "ed281a855de94abc5d3daaa1979a13205c30c9bc5aca2d1b8a6c18614a34ec7e",
    },
    Code {
        name: "a format's console number",
        at: 0x4d9_deb0,
        len: 0x17,
        blake3: "a2ddf3b8dd1c53b46138c59bfb0b88d694595476d82ca0454d868c861ba34e7e",
    },
    Code {
        name: "the upload allocator",
        at: ALLOCATE,
        len: 0x1e,
        blake3: "9a564894922fb8faf603ccd439ffd87753a67860a53afaff308a84149c9a06ac",
    },
    Code {
        name: "the upload allocator's chain",
        at: 0x4d9_f400,
        len: 0xe3,
        blake3: "9f0b946f1adc967dfcd67f412c702e9ed5e2f36bc2cbb2cdf96efd5a8f5eda23",
    },
    Code {
        name: "the bump allocator's thunk",
        at: 0x49a0,
        len: 0x5,
        blake3: "b19ba9ffe4e096a4139675947daeec6c1d130eeba560a1a9522f2d04a35ac182",
    },
    Code {
        name: "the bump allocator",
        at: 0x4d9_d990,
        len: 0x55,
        blake3: "49a9bff7519cea595230d0dccb0265e00828f8940a5c970e37beaad72f74b424",
    },
    Code {
        name: "the upload's owner",
        at: HOLD,
        len: 0x91,
        blake3: "449533b891a15b06ed8076db3170b986531d56405bc6a33c91f2ae93f7b4ac4c",
    },
    Code {
        name: "the upload's release",
        at: 0x4da_9f50,
        len: 0x65,
        blake3: "d51f355646851894bdc396006cc949c7e39eb272514c8e0ba597791884ab5b37",
    },
    Code {
        name: "the small buffers' refresh",
        at: REFRESH_SMALL,
        len: 0x12c,
        blake3: "0965147a9d2cc15c2aae9af2917dfbb5e3b5d0ee0f7593f05b80b111fa7c9bd9",
    },
];

const REFRESH: usize = 0x4d9_f1f0;
const REFRESH_SMALL: usize = 0x4d9_f500;
const ALLOCATE: usize = 0x4d9_f3e0;
const HOLD: usize = 0x4430;

/// Tables by format number less one: bits an element, and the console's format.
const FORMAT_BITS: usize = 0x61e_d5b8;
const FORMAT_CONSOLE: usize = 0x61e_db9c;
/// The views' format (`R32_TYPELESS`).
const FORMAT: usize = 39;
/// The words "one sample, quality 0" of the resource description.
const SAMPLES: usize = 0x615_c080;

/// The null descriptors' addresses: sections 1 and 2 (five each), and 3 (one).
const NULLS: [usize; 3] = [0x75e_7540, 0x75e_7570, 0x75e_7598];
/// The upload memory as the CPU has it: base, length, and the base of the same
/// memory as the card names it.
const UPLOADS: usize = 0x9e1_dac0;
/// The upload page pool's globals: CPU base (`+0x00`, `u64`), block record
/// table (`+0x08`, `u64`), and block size in bytes (`+0x14`, `u32`).
const POOL_BASE: usize = 0x75d_f1b8;
const POOL_RECORDS_OFF: usize = 0x08;
const POOL_BLOCK_SIZE_OFF: usize = 0x14;
/// The title's device.
const DEVICE: usize = 0x875_9d00;

/// From the title's context to the part of it that the builder is given.
const PART: usize = 0x1_2780;
/// Per-context downward bump allocator fields inside `context + PART`: current
/// top address (`u64`) and bytes remaining (`u32`).
const BUMP_TOP: usize = 0x90;
const BUMP_REST: usize = 0x98;
/// Size of one upload-pool block record and offset of its `u32` refcount.
const BLOCK_RECORD_SIZE: usize = 0x58;
const BLOCK_RECORD_REFCNT: usize = 0x20;
/// Offsets in the context, by slot: the constants' pending sizes (`u16`) and
/// views (or new bytes), the same of the small buffers, the resources' views,
/// the uploads held, and the constants' own view objects (32 bytes each).
const SIZES: usize = PART - 0xc580;
const VIEWS: usize = PART - 0x1_2740;
const SMALL_SIZES: usize = PART - 0xb6c0;
const SMALL_VIEWS: usize = PART - 0xd240;
const RESOURCES: usize = PART - 0xedc0;
const HELD: usize = 0xe800;
const OWN_VIEWS: usize = PART + 0x1_fa20;
/// Where a view object has its descriptor's address, and a small buffer's has.
const DESCRIPTOR: usize = 0x18;
const SMALL_DESCRIPTOR: usize = 0x38;
/// `CreatePlacedShaderResourceView` in a device's table.
const METHOD: usize = 0x230;

/// The title's functions and variables that a build uses, at their addresses.
pub(super) struct Title {
    /// `(context, slot, bytes, size)`: the title's refreshes; the slot's view.
    refresh: unsafe extern "system" fn(usize, usize, usize, usize) -> usize,
    refresh_small: unsafe extern "system" fn(usize, usize, usize, usize) -> usize,
    /// `(context, size, alignment)`: upload memory, its block held once more.
    allocate: unsafe extern "system" fn(usize, usize, u32) -> usize,
    /// `(context, slot, upload, 0)`: the slot holds that upload from now, and
    /// lets go of its last one.
    hold: unsafe extern "system" fn(usize, usize, usize, u32),
    nulls: [usize; 3],
    uploads: usize,
    uploads_cached: [AtomicUsize; 3],
    /// Address of the title's upload-pool globals (`base + POOL_BASE`), or 0
    /// when none exist (synthetic tests).
    pool: usize,
    /// Cached `[pool_base, records_base, block_size]`, latched once all three
    /// are nonzero (`pool_cached[2]` with `Release`/`Acquire`).
    pool_cached: [AtomicUsize; 3],
    /// Whether the inline bump fast path is allowed (false when `heap_feed`
    /// hooks the bump allocator, or in synthetic tests without pool records).
    allow_inline_alloc: bool,
    /// Whether the inline slot-hold fast path is allowed.
    allow_inline_hold: bool,
    device: usize,
    device_ours: AtomicUsize,
    srv: FixedSrv,
}

/// The `T` at `at`.
///
/// # Safety
/// It is readable.
#[inline(always)]
unsafe fn get<T: Copy>(at: usize) -> T {
    // SAFETY: the caller's.
    unsafe { (at as *const T).read_unaligned() }
}

/// Stores `v` at `at`.
///
/// # Safety
/// It is writable.
#[inline(always)]
unsafe fn put<T: Copy>(at: usize, v: T) {
    // SAFETY: the caller's.
    unsafe { (at as *mut T).write_unaligned(v) }
}

/// Copies one descriptor, as the title does (whole).
///
/// # Safety
/// 32 bytes are readable at `from` and writable at `to`.
#[inline]
#[target_feature(enable = "avx")]
unsafe fn copy_descriptor(to: usize, from: usize) {
    use std::arch::x86_64::{_mm256_loadu_si256, _mm256_storeu_si256};
    // SAFETY: the caller's.
    unsafe { _mm256_storeu_si256(to as *mut _, _mm256_loadu_si256(from as *const _)) }
}

/// Copies the descriptor at `from`, whose first words were just stored and are
/// `words`. (Read back in one piece they would wait for that store to land.)
///
/// # Safety
/// As for [`copy_descriptor`].
#[inline]
unsafe fn copy_made(to: usize, from: usize, words: [u32; 3]) {
    // SAFETY: the caller's.
    unsafe {
        put(to, words);
        put(to + 12, get::<[u32; 4]>(from + 12));
        put(to + 28, get::<u32>(from + 28));
    }
}

/// Asks for the line of `at` (a hint: any address will do).
#[inline(always)]
fn soon(at: usize) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
    // SAFETY: a hint that never faults.
    unsafe { _mm_prefetch::<{ _MM_HINT_T0 }>(at as *const i8) }
}

/// What [`Title::build`] did.
#[derive(Clone, Copy, Default)]
pub(super) struct Built {
    /// As [`super::Span::pages`].
    pub pages: u16,
    /// Per-page 8-bit 512 B sub-page chunk mask (as [`super::Span::chunks`]).
    pub chunks: [u8; 9],
    /// Blocks of constants uploaded.
    refreshed: u32,
}

/// An entry's slot in the context.
#[inline(always)]
fn slot_of(entry: u32) -> usize {
    (entry & 0x7ff) as usize
}

/// An entry's place in the table, in bytes.
#[inline(always)]
fn place_of(entry: u32) -> usize {
    ((entry >> 11) & 0x7fe0) as usize
}

/// Which null descriptor stands for an entry's empty slot.
#[inline(always)]
fn null_of(entry: u32) -> usize {
    if entry & 0x8000 != 0 {
        4
    } else {
        ((entry >> 12) & 3) as usize
    }
}

/// Pool block index for an address inside the upload pool (`block_size != 0`),
/// matching the title's 64-bit unsigned division truncated to `u32`.
#[inline(always)]
fn block_index(ptr: usize, pool_base: usize, block_size: u32) -> u32 {
    let off = ptr.wrapping_sub(pool_base) as u64;
    let idx = if block_size.is_power_of_two() {
        off >> block_size.trailing_zeros()
    } else {
        off / u64::from(block_size)
    };
    idx as u32
}

/// Whether `a` and `b` lie in the same pool block (`block_size != 0`).
#[inline(always)]
fn same_block(a: usize, b: usize, pool_base: usize, block_size: u32) -> bool {
    let oa = a.wrapping_sub(pool_base) as u64;
    let ob = b.wrapping_sub(pool_base) as u64;
    if block_size.is_power_of_two() {
        (oa ^ ob) < u64::from(block_size)
    } else {
        (oa / u64::from(block_size)) as u32 == (ob / u64::from(block_size)) as u32
    }
}

/// Increments the non-atomic block refcount for `upload` in the pool record
/// table.
///
/// # Safety
/// `upload` lies inside the pool described by `(pool_base, records_base,
/// block_size)` with `block_size != 0`.
#[inline(always)]
unsafe fn inc_block_ref(upload: usize, pool_base: usize, records_base: usize, block_size: u32) {
    let rec =
        records_base + block_index(upload, pool_base, block_size) as usize * BLOCK_RECORD_SIZE;
    // SAFETY: the caller's pool record.
    unsafe {
        let count: u32 = get(rec + BLOCK_RECORD_REFCNT);
        put(rec + BLOCK_RECORD_REFCNT, count.wrapping_add(1));
    }
}

impl Title {
    /// The title's image at `base`, whose code [`check`] found as expected.
    ///
    /// # Safety
    /// The image is mapped there for good.
    pub(super) unsafe fn at(base: usize) -> Title {
        // SAFETY: the functions at these offsets have these signatures (read
        // from their code, which `check` compared); the table is in the image.
        unsafe {
            Title {
                refresh: std::mem::transmute::<
                    usize,
                    unsafe extern "system" fn(usize, usize, usize, usize) -> usize,
                >(base + REFRESH),
                refresh_small: std::mem::transmute::<
                    usize,
                    unsafe extern "system" fn(usize, usize, usize, usize) -> usize,
                >(base + REFRESH_SMALL),
                allocate: std::mem::transmute::<
                    usize,
                    unsafe extern "system" fn(usize, usize, u32) -> usize,
                >(base + ALLOCATE),
                hold: std::mem::transmute::<
                    usize,
                    unsafe extern "system" fn(usize, usize, usize, u32),
                >(base + HOLD),
                nulls: NULLS.map(|at| base + at),
                uploads: base + UPLOADS,
                uploads_cached: [const { AtomicUsize::new(0) }; 3],
                pool: base + POOL_BASE,
                pool_cached: [const { AtomicUsize::new(0) }; 3],
                allow_inline_alloc: !crate::heap_feed::wanted(),
                allow_inline_hold: true,
                device: base + DEVICE,
                device_ours: AtomicUsize::new(0),
                srv: FixedSrv::new(get(base + FORMAT_CONSOLE + (FORMAT - 1) * 4)),
            }
        }
    }

    /// The upload pool's `(pool_base, records_base, block_size)`, cached once
    /// the title initializes them.
    #[inline(always)]
    unsafe fn pool_params(&self) -> Option<(usize, usize, u32)> {
        if self.pool == 0 {
            return None;
        }
        let block_size = self.pool_cached[2].load(Acquire);
        if block_size != 0 {
            return Some((
                self.pool_cached[0].load(Relaxed),
                self.pool_cached[1].load(Relaxed),
                block_size as u32,
            ));
        }
        // SAFETY: the title's pool globals at `self.pool`.
        unsafe {
            let base: usize = get(self.pool);
            let records: usize = get(self.pool + POOL_RECORDS_OFF);
            let block_size: u32 = get(self.pool + POOL_BLOCK_SIZE_OFF);
            if base != 0 && records != 0 && block_size != 0 {
                self.pool_cached[0].store(base, Relaxed);
                self.pool_cached[1].store(records, Relaxed);
                self.pool_cached[2].store(block_size as usize, Release);
                Some((base, records, block_size))
            } else {
                None
            }
        }
    }

    /// Carves `size` bytes aligned down to 16 from `context`'s active pool
    /// block, updating `BUMP_TOP` and `BUMP_REST` only on success. Does not
    /// touch the block's refcount (the caller either increments it or elides it
    /// against a same-block release).
    ///
    /// # Safety
    /// `context` is a live title context.
    #[inline(always)]
    unsafe fn try_bump(context: usize, size: u16, pool_base: usize) -> Option<usize> {
        let part = context + PART;
        // SAFETY: the caller's live context.
        unsafe {
            let top: usize = get(part + BUMP_TOP);
            let rest: u32 = get(part + BUMP_REST);
            let upload = (top.wrapping_sub(pool_base.wrapping_add(usize::from(size))) & !15usize)
                .wrapping_add(pool_base);
            let taken = (top as u32).wrapping_sub(upload as u32);
            let (new_rest, borrow) = rest.overflowing_sub(taken);
            if !borrow && upload != 0 {
                put(part + BUMP_TOP, upload);
                put(part + BUMP_REST, new_rest);
                Some(upload)
            } else {
                None
            }
        }
    }

    /// The address by which the card knows the upload at `at`.
    #[inline]
    unsafe fn named(&self, at: usize) -> u64 {
        let len = self.uploads_cached[1].load(Acquire);
        let [base, len, card] = if len != 0 {
            [
                self.uploads_cached[0].load(Relaxed),
                len,
                self.uploads_cached[2].load(Relaxed),
            ]
        } else {
            // SAFETY: the title's variables.
            let [base, len, card] = unsafe { get::<[usize; 3]>(self.uploads) };
            if base != 0 && len != 0 {
                self.uploads_cached[0].store(base, Relaxed);
                self.uploads_cached[2].store(card, Relaxed);
                self.uploads_cached[1].store(len, Release);
            }
            [base, len, card]
        };
        let inside = base <= at && base.wrapping_add(len) > at;
        (if inside {
            at.wrapping_sub(base).wrapping_add(card)
        } else {
            at
        }) as u64
    }

    /// Uploads `size` new bytes at `from` for constants slot `slot` and makes
    /// their view: the view object, and its descriptor's first words if known.
    ///
    /// # Safety
    /// As the title's own refresh: a live context, and bytes of that size.
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn refresh(
        &self,
        context: usize,
        slot: usize,
        from: usize,
        size: u16,
    ) -> (usize, Option<[u32; 3]>) {
        // SAFETY: the caller's; the calls are the title's own, in its order.
        unsafe {
            let own = context + OWN_VIEWS + slot * 32;
            let inline_alloc = self.allow_inline_alloc
                && crate::toggled!("VICTORY_DESC_RING_NATIVE_INLINE_ALLOC", on);
            let inline_hold = self.allow_inline_hold
                && crate::toggled!("VICTORY_DESC_RING_NATIVE_INLINE_HOLD", on);
            let pool = if inline_alloc || inline_hold {
                self.pool_params()
            } else {
                None
            };

            let (upload, bumped) = match pool {
                Some((pool_base, _, _)) if inline_alloc => {
                    match Self::try_bump(context, size, pool_base) {
                        Some(upload) => (upload, true),
                        None => ((self.allocate)(context, usize::from(size), 16), false),
                    }
                }
                _ => ((self.allocate)(context, usize::from(size), 16), false),
            };

            if size == 0x80 {
                for i in 0..4 {
                    copy_descriptor(upload + i * 32, from + i * 32);
                }
            } else {
                std::ptr::copy_nonoverlapping(
                    from as *const u8,
                    upload as *mut u8,
                    usize::from(size),
                );
            }

            if inline_hold {
                let held_at = context + HELD + slot * 8;
                let old: usize = get(held_at);
                if old == 0 {
                    if bumped {
                        // SAFETY: `bumped` is only set when `pool` is `Some`.
                        let (pool_base, records_base, block_size) = pool.unwrap_unchecked();
                        inc_block_ref(upload, pool_base, records_base, block_size);
                    }
                    put(held_at, upload);
                } else if let Some((pool_base, records_base, block_size)) = pool {
                    if bumped && same_block(old, upload, pool_base, block_size) {
                        // Same pool block: the allocation's +1 and release's -1
                        // cancel out (the active block with an existing held
                        // slot has refcount >= 2, so release cannot reach 0).
                        put(held_at, upload);
                    } else {
                        if bumped {
                            inc_block_ref(upload, pool_base, records_base, block_size);
                        }
                        let old_rec = records_base
                            + block_index(old, pool_base, block_size) as usize * BLOCK_RECORD_SIZE;
                        let old_ref: u32 = get(old_rec + BLOCK_RECORD_REFCNT);
                        if old_ref > 1 {
                            put(old_rec + BLOCK_RECORD_REFCNT, old_ref - 1);
                            put(held_at, upload);
                        } else {
                            (self.hold)(context, slot, upload, 0);
                        }
                    }
                } else {
                    // `pool` is `None`, so `bumped` is false.
                    (self.hold)(context, slot, upload, 0);
                }
            } else {
                if bumped {
                    // SAFETY: `bumped` is only set when `pool` is `Some`.
                    let (pool_base, records_base, block_size) = pool.unwrap_unchecked();
                    inc_block_ref(upload, pool_base, records_base, block_size);
                }
                (self.hold)(context, slot, upload, 0);
            }

            let address = self.named(upload);
            let handle: u64 = get(own + DESCRIPTOR);
            let device: usize = get(self.device);
            if device != 0 && device == self.device_ours.load(Acquire) {
                return (own, self.srv.make(handle, address, size));
            }
            let method: usize = get(get::<usize>(device) + METHOD);
            if FixedSrv::stands_for(method) {
                if device != 0 {
                    self.device_ours.store(device, Release);
                }
                return (own, self.srv.make(handle, address, size));
            }
            OTHER_DEVICE.add(1);
            let (resource, view) = self.srv.describe(address, size);
            let method: unsafe extern "system" fn(usize, *const [u32; 14], *const [u32; 16], u64) =
                std::mem::transmute(method);
            method(device, &resource, &view, handle);
            (own, None)
        }
    }

    /// Fills `table` as the record at `record` says, for the builder's part of
    /// a context. The pages are the caller's to mark.
    ///
    /// # Safety
    /// What the title's builder is given.
    #[target_feature(enable = "avx")]
    pub(super) unsafe fn build<const VERIFY: bool>(
        &self,
        part: usize,
        record: *const u8,
        table: usize,
    ) -> Built {
        let context = part - PART;
        let low = table & (PAGE - 1);
        let mut built = Built::default();
        let mut wrote = |place: usize| {
            let a = low + place;
            let b = a + 31;
            let pa = a >> 12;
            let pb = b >> 12;
            built.pages |= (1 << pa) | (1 << pb);
            if pa < built.chunks.len() {
                built.chunks[pa] |= 1u8 << ((a >> 9) & 7);
            }
            if pb < built.chunks.len() {
                built.chunks[pb] |= 1u8 << ((b >> 9) & 7);
            }
        };
        let mut refreshed = 0;
        let mut entry = record as usize + 0x18;
        // SAFETY: the reads and stores of the title's builder, in its order,
        // in memory it was given; the prefetches read slots it reads too.
        unsafe {
            let count = |at: usize| usize::from(get::<u8>(record as usize + at));

            let end1 = entry + count(0xb) * 4;
            let end2 = end1 + count(0xd) * 4;
            let end3 = end2 + count(0xf) * 4;
            self.expect(context, entry, end1, end2, end3);
            while entry != end1 {
                let e: u32 = get(entry);
                let (slot, place) = (slot_of(e), place_of(e));
                let at = context + VIEWS + slot * 8;
                let size: u16 = get(context + SIZES + slot * 2);
                let mut view: usize = get(at);
                let mut words = None;
                if size != 0 {
                    refreshed += 1;
                    put(context + SIZES + slot * 2, 0u16);
                    (view, words) = if VERIFY {
                        (self.refresh_verified(context, slot, view, size), None)
                    } else {
                        self.refresh(context, slot, view, size)
                    };
                    put(at, view);
                }
                let from = if view != 0 {
                    get(view + DESCRIPTOR)
                } else {
                    get(self.nulls[0] + null_of(e) * 8)
                };
                match words {
                    Some(words) => copy_made(table + place, from, words),
                    None => copy_descriptor(table + place, from),
                }
                wrote(place);
                entry += 4;
            }

            if end2 - entry <= 16 || !crate::toggled!("VICTORY_DESC_RING_NATIVE_PIPE", on) {
                while entry != end2 {
                    let e: u32 = get(entry);
                    let place = place_of(e);
                    let view: usize = get(context + RESOURCES + slot_of(e) * 8);
                    let from = if view != 0 {
                        get(view + DESCRIPTOR)
                    } else {
                        get(self.nulls[1] + null_of(e) * 8)
                    };
                    copy_descriptor(table + place, from);
                    wrote(place);
                    entry += 4;
                }
            } else {
                // Two-stage pipelined section 2 (resources have no `refresh()`
                // calls and never mutate `context`): `expect()` already
                // prefetched `view + DESCRIPTOR` before section 1 ran. Resolve
                // `from = *(view + DESCRIPTOR)` and prefetch `*from` for up to
                // 64 entries in parallel before executing the 32-byte AVX
                // copies, breaking the `view -> from -> *from` serial miss.
                const CHUNK: usize = 64;
                let mut places = [const { std::mem::MaybeUninit::<usize>::uninit() }; CHUNK];
                let mut froms = [const { std::mem::MaybeUninit::<usize>::uninit() }; CHUNK];
                while entry != end2 {
                    let rem = (end2 - entry) / 4;
                    let chunk = rem.min(CHUNK);
                    for k in 0..chunk {
                        if k + 4 < chunk {
                            let e_pf: u32 = get(entry + (k + 4) * 4);
                            soon(context + RESOURCES + slot_of(e_pf) * 8);
                        }
                        let e: u32 = get(entry + k * 4);
                        let view: usize = get(context + RESOURCES + slot_of(e) * 8);
                        let from = if view != 0 {
                            get(view + DESCRIPTOR)
                        } else {
                            get(self.nulls[1] + null_of(e) * 8)
                        };
                        soon(from);
                        places[k].write(place_of(e));
                        froms[k].write(from);
                    }
                    for k in 0..chunk {
                        // SAFETY: `0..chunk` were initialized in the loop above.
                        let place = places[k].assume_init();
                        copy_descriptor(table + place, froms[k].assume_init());
                        wrote(place);
                    }
                    entry += chunk * 4;
                }
            }

            while entry != end3 {
                let e: u32 = get(entry);
                let (slot, place) = (slot_of(e), place_of(e));
                let at = context + SMALL_VIEWS + slot * 8;
                let size: u16 = get(context + SMALL_SIZES + slot * 2);
                let mut view: usize = get(at);
                if size != 0 {
                    put(context + SMALL_SIZES + slot * 2, 0u16);
                    view = (self.refresh_small)(context, slot, view, usize::from(size));
                    put(at, view);
                }
                let from = if view != 0 {
                    get(view + SMALL_DESCRIPTOR)
                } else {
                    get(self.nulls[2])
                };
                copy_descriptor(table + place, from);
                wrote(place);
                entry += 4;
            }
        }
        built.refreshed = refreshed;
        built
    }

    /// Asks for what the entries in sections 1 (`[entry, end1)`), 2
    /// (`[end1, end2)`), and 3 (`[end2, end3)`) will need. Slots, view objects
    /// and new bytes are seldom in this core's caches, and a refresh is far
    /// longer than the core looks ahead: the entries behind one would wait for
    /// their lines in turn.
    ///
    /// # Safety
    /// They are entries of the record that `build` was given.
    #[inline(always)]
    unsafe fn expect(&self, context: usize, entry: usize, end1: usize, end2: usize, end3: usize) {
        // SAFETY: slots that `build` reads next; what they name is only asked for.
        unsafe {
            for at in (entry..end1).step_by(4) {
                let slot = slot_of(get(at));
                let view: usize = get(context + VIEWS + slot * 8);
                if view == 0 {
                    continue;
                }
                if get::<u16>(context + SIZES + slot * 2) != 0 {
                    // The new bytes.
                    soon(view);
                    soon(view.wrapping_add(64));
                } else {
                    soon(view.wrapping_add(DESCRIPTOR));
                }
            }
            for at in (end1..end2).step_by(4) {
                let view: usize = get(context + RESOURCES + slot_of(get(at)) * 8);
                if view != 0 {
                    soon(view.wrapping_add(DESCRIPTOR));
                }
            }
            if end2 != end3 && crate::toggled!("VICTORY_DESC_RING_NATIVE_PREFETCH_S3", on) {
                for at in (end2..end3).step_by(4) {
                    let slot = slot_of(get(at));
                    let view: usize = get(context + SMALL_VIEWS + slot * 8);
                    if view == 0 {
                        continue;
                    }
                    if get::<u16>(context + SMALL_SIZES + slot * 2) != 0 {
                        // The new bytes for `refresh_small`.
                        soon(view);
                        soon(view.wrapping_add(64));
                    } else {
                        soon(view.wrapping_add(SMALL_DESCRIPTOR));
                    }
                }
            }
        }
    }

    // ---- the comparison (`=verify`) ------------------------------------------

    /// [`Self::refresh`], or the title's own in turn, each compared with what
    /// the other makes (module notes).
    ///
    /// # Safety
    /// As for [`Self::refresh`].
    #[inline(never)]
    #[target_feature(enable = "avx")]
    unsafe fn refresh_verified(
        &self,
        context: usize,
        slot: usize,
        from: usize,
        size: u16,
    ) -> usize {
        std::thread_local! {
            static SLOTS: Lines<128> = const { Lines(UnsafeCell::new([0; 128])) };
        }
        static TURN: AtomicU32 = AtomicU32::new(0);
        let native = TURN.fetch_add(1, Relaxed) & 1 == 0;
        // SAFETY: the caller's; `SLOTS` is this thread's alone, and nothing
        // here comes back to it.
        unsafe {
            let view = if native {
                self.refresh(context, slot, from, size).0
            } else {
                (self.refresh)(context, slot, from, usize::from(size))
            };
            let upload: usize = get(context + HELD + slot * 8);
            let address = self.named(upload);
            let made: [u32; 3] = get(get::<usize>(view + DESCRIPTOR));
            let (resource, desc) = self.srv.describe(address, size);
            let other: [u32; 3] = SLOTS.with(|s| {
                let handle = s.0.get() as u64;
                if native {
                    crate::descriptor::create_placed_srv(
                        std::ptr::null(),
                        &resource,
                        &desc,
                        handle,
                    );
                } else {
                    // (The first of a length goes to the device's method; the
                    // second is the one to compare.)
                    let _ = self.srv.make(handle, address, size);
                    let _ = self.srv.make(handle + 32, address, size);
                    return get(handle as usize + 32);
                }
                get(handle as usize)
            });
            let bytes = |at: usize| std::slice::from_raw_parts(at as *const u8, usize::from(size));
            let ok = made == other
                && view == context + OWN_VIEWS + slot * 32
                && bytes(from) == bytes(upload);
            VERIFIED_VIEWS.add(1);
            if !ok {
                MISMATCHED_VIEWS.add(1);
                said(|| {
                    format!(
                        "constants slot {slot}, {size} bytes at {address:#x}, made by {}: \
                         {made:08x?}, the other way {other:08x?}, same bytes {}",
                        if native { "us" } else { "the title" },
                        bytes(from) == bytes(upload)
                    )
                });
            }
            view
        }
    }

    /// Builds the table and has `original`, the title's builder, fill one of
    /// ours: both must hold the same.
    ///
    /// # Safety
    /// As for [`Self::build`]; `original` is the title's builder.
    #[target_feature(enable = "avx")]
    pub(super) unsafe fn build_verified(
        &self,
        original: super::Build,
        part: usize,
        record: *const u8,
        table: usize,
    ) -> Built {
        std::thread_local! {
            static TABLE: Box<Lines<0x8000>> = Box::new(Lines(UnsafeCell::new([0; 0x8000])));
        }
        // SAFETY: the caller's; `TABLE` is this thread's alone and holds the
        // largest table there is.
        unsafe {
            let built = self.build::<true>(part, record, table);
            let header = &*record.cast::<[u8; 0x18]>();
            let entries = std::slice::from_raw_parts(
                record.add(0x18).cast::<[u8; 4]>(),
                super::entry_count(header),
            );
            let differs = |copy: usize| {
                original(part, record, copy);
                entries.iter().find_map(|&e| {
                    let place = place_of(u32::from_le_bytes(e));
                    let ours: [u32; 8] = get(table + place);
                    let its: [u32; 8] = get(copy + place);
                    (ours != its).then_some((place / 32, ours, its))
                })
            };
            TABLE.with(|t| {
                let copy = t.0.get() as usize;
                VERIFIED.add(1);
                if differs(copy).is_none() {
                    return;
                }
                // A source may have been written between the two (a view the
                // title streams): once more, and then it is a difference.
                self.build::<true>(part, record, table);
                match differs(copy) {
                    None => MOVED.add(1),
                    Some((slot, ours, its)) => {
                        MISMATCHED.add(1);
                        said(|| format!("table slot {slot}: ours {ours:08x?}, its {its:08x?}"));
                    }
                }
            });
            built
        }
    }
}

/// Memory of a thread's own, aligned as descriptors are.
#[repr(align(32))]
struct Lines<const N: usize>(UnsafeCell<[u8; N]>);

/// The first differences are logged.
#[cold]
fn said(what: impl FnOnce() -> String) {
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Relaxed) < 16 {
        tracing::warn!("vk desc-ring-hook: {NAME}=verify: {}", what());
    }
}

// ---- the switch ----------------------------------------------------------------

/// How builder 1 runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Mode {
    /// The title's own, between two walks for the pages.
    Original = 0,
    Native = 1,
    Verify = 2,
}

/// [`Mode`], or 3 and up: `VICTORY_AB`'s switch of that number less 3 says
/// whether it is `Native`.
static MODE: AtomicU8 = AtomicU8::new(0);
static TITLE: OnceLock<Title> = OnceLock::new();

/// The mode that `value` of the switch asks for.
pub(super) fn asked(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("0") => Mode::Original,
        Some(v) if v.eq_ignore_ascii_case("off") => Mode::Original,
        Some(v) if v.eq_ignore_ascii_case("verify") => Mode::Verify,
        _ => Mode::Native,
    }
}

/// Whether `VICTORY_DESC_RING_NATIVE=verify` is active.
#[inline]
pub(super) fn is_verify() -> bool {
    MODE.load(Relaxed) == Mode::Verify as u8
}

/// The builder to use now, and its mode ([`Mode::Original`]: neither).
#[inline]
pub(super) fn now() -> Option<(&'static Title, Mode)> {
    let mode = match MODE.load(Relaxed) {
        0 => return None,
        1 => Mode::Native,
        2 => Mode::Verify,
        bit if crate::ab::on(u32::from(bit) - 3) => Mode::Native,
        _ => return None,
    };
    Some((TITLE.get()?, mode))
}

/// Compares the code this module stands for or calls with the image at `base`
/// (`size` bytes), and the few constants that the refresh reads.
///
/// # Safety
/// The image is mapped at `base` for `size` bytes.
pub(super) unsafe fn check(base: usize, size: usize) -> Result<(), String> {
    for c in &CODE {
        if c.at + c.len > size {
            return Err(format!("{} lies outside the image", c.name));
        }
        // SAFETY: inside the mapped image.
        let found = unsafe { std::slice::from_raw_parts((base + c.at) as *const u8, c.len) };
        let got = blake3::hash(found).to_hex();
        if got.as_str() != c.blake3 {
            return Err(format!("{} differs (blake3 {got})", c.name));
        }
    }
    let last = [
        FORMAT_BITS,
        FORMAT_CONSOLE,
        SAMPLES,
        UPLOADS,
        DEVICE,
        POOL_BASE,
    ]
    .into_iter()
    .chain(NULLS)
    .max();
    if last.is_none_or(|at| at + FORMAT * 4 > size) {
        return Err("its constants lie outside the image".into());
    }
    // SAFETY: inside the mapped image.
    let (bits, samples) = unsafe {
        (
            get::<u32>(base + FORMAT_BITS + (FORMAT - 1) * 4),
            get::<[u32; 2]>(base + SAMPLES),
        )
    };
    if bits != 32 || samples != [0, 1] {
        return Err(format!("a view of {bits} bits, samples {samples:?}"));
    }
    Ok(())
}

/// Takes builder 1 over if the switch asks for it and the image at `base` is as
/// expected. Its hook must be in.
///
/// # Safety
/// As for [`check`]; the image stays mapped.
pub(super) unsafe fn install(base: usize, size: usize) {
    let value = std::env::var(NAME).ok();
    let mode = asked(value.as_deref());
    let bit = crate::ab::bit(NAME);
    if mode == Mode::Original && bit.is_none() {
        tracing::info!("vk desc-ring-hook: {NAME}=0, builder 1 is the title's own");
        return;
    }
    if !std::arch::is_x86_feature_detected!("avx") {
        return;
    }
    // SAFETY: the caller's.
    if let Err(why) = unsafe { check(base, size) } {
        tracing::warn!(%why, "vk desc-ring-hook: builder 1 stays the title's own");
        return;
    }
    // SAFETY: the caller's; just checked.
    let _ = TITLE.set(unsafe { Title::at(base) });
    let code = match bit {
        Some(bit) if mode != Mode::Verify => bit as u8 + 3,
        _ => mode as u8,
    };
    MODE.store(code, Release);
    tracing::info!(
        ?mode,
        ab = bit.is_some(),
        "vk desc-ring-hook: builder 1 is ours"
    );
}

// ---- counters ------------------------------------------------------------------

/// Tables built here and constants uploaded for them, and what a thread keeps
/// of both until it has 256 tables. (Not `crate::hot_count`: two counters that
/// share a place there take turns in it, and each turn is a locked add.)
static BUILDS: AtomicU64 = AtomicU64::new(0);
static REFRESHED: AtomicU64 = AtomicU64::new(0);
/// Views made through a device whose method is not ours.
static OTHER_DEVICE: Sharded = Sharded::new();
/// `=verify`: tables and views compared, those that differ, and tables whose
/// sources changed between the two.
static VERIFIED: Sharded = Sharded::new();
static MISMATCHED: Sharded = Sharded::new();
static MOVED: Sharded = Sharded::new();
static VERIFIED_VIEWS: Sharded = Sharded::new();
static MISMATCHED_VIEWS: Sharded = Sharded::new();

/// Counts one table.
#[inline]
pub(super) fn count(built: Built) {
    std::thread_local! {
        static HERE: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
    }
    HERE.with(|c| {
        let (builds, refreshed) = c.get();
        let (builds, refreshed) = (builds + 1, refreshed + built.refreshed);
        if builds < 256 {
            c.set((builds, refreshed));
            return;
        }
        BUILDS.fetch_add(u64::from(builds), Relaxed);
        REFRESHED.fetch_add(u64::from(refreshed), Relaxed);
        c.set((0, 0));
    });
}

/// The tables built here and the 10 s line's part (counts since the last).
pub(super) fn line() -> (u64, String) {
    let builds = BUILDS.swap(0, Relaxed);
    let mode = MODE.load(Relaxed);
    let mut s = format!(
        "native={builds} (mode {mode}) refreshed={} other_device={}",
        REFRESHED.swap(0, Relaxed),
        OTHER_DEVICE.take(),
    );
    if mode == Mode::Verify as u8 {
        s += &format!(
            " verified={} mismatched={} moved={} verified_views={} mismatched_views={}",
            VERIFIED.take(),
            MISMATCHED.take(),
            MOVED.take(),
            VERIFIED_VIEWS.take(),
            MISMATCHED_VIEWS.take(),
        );
    }
    (builds, s)
}

/// The title's builder 1, as the detour kept it.
///
/// # Safety
/// The hook is in.
pub(super) unsafe fn original() -> super::Build {
    // SAFETY: the detour stored it before the hook could be reached.
    unsafe { std::mem::transmute::<usize, super::Build>(ORIGINAL[0].load(Acquire)) }
}

#[cfg(test)]
mod tests;
