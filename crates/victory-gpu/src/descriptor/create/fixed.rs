//! The one placed view that the title's graphics table builder makes, made
//! without its descriptions.
//!
//! For each block of constants it uploads, the title describes a raw buffer of
//! that block and a view of all of it, and calls `CreatePlacedShaderResourceView`
//! ([`super::create_placed_srv`]). Of the 30 words of both only the block's
//! address and its length ever differ, and the address is in the record itself.
//! So the shape number is a function of the length alone: [`FixedSrv`] keeps it
//! by length, and nothing is described, hashed or compared.
//!
//! Invariant: what is stored at the handle, pinned for it and counted is what
//! [`super::create_placed_srv`] does with [`FixedSrv::describe`]'s words. A
//! view for which that is not known (a length not met before, a handle in a
//! shader-visible heap, `VICTORY_PLACED_QUICK=0`) goes there.

use std::sync::atomic::{AtomicU32, Ordering::*};

use super::*;

/// The fixed view by the length of its buffer.
pub(crate) struct FixedSrv {
    /// The console's format word of the view (its other three are zero).
    console: u32,
    /// The shape number + 1 for each length (0: not met yet). A shape keeps its
    /// number for good, so a slot never changes once it is set.
    numbers: Box<[AtomicU32]>,
}

impl FixedSrv {
    pub(crate) fn new(console: u32) -> Self {
        FixedSrv {
            console,
            numbers: (0..=usize::from(u16::MAX))
                .map(|_| AtomicU32::new(0))
                .collect(),
        }
    }

    /// Whether `method` (a device's entry at 0x230) is the one [`Self::make`]
    /// stands for.
    #[inline]
    pub(crate) fn stands_for(method: usize) -> bool {
        method == create_placed_srv as *const () as usize
    }

    /// The resource and view descriptions the title writes for `size` bytes at
    /// `address`, the padding that it leaves as it was zero.
    pub(crate) fn describe(&self, address: u64, size: u16) -> ([u32; 14], [u32; 16]) {
        const R32_TYPELESS: u32 = 39;
        const BUFFER: u32 = 1;
        const PLAIN_MAPPING: u32 = 0x1688;
        const RAW: u32 = 1;
        const ROW_MAJOR: u32 = 1;
        let size = u32::from(size);
        // Dimension, alignment, width, height, depth and levels, format,
        // samples, layout, flags.
        let resource = [
            BUFFER, 0, 0, 0, size, 0, 1, 0x1_0001, 0, 1, 0, ROW_MAJOR, 0, 0,
        ];
        // Format, dimension, mapping, first element, count, stride, flags, then
        // the address and the console's words.
        let view = [
            R32_TYPELESS,
            BUFFER,
            PLAIN_MAPPING,
            0,
            0,
            0,
            size / 4,
            0,
            RAW,
            0,
            address as u32,
            (address >> 32) as u32,
            self.console,
            0,
            0,
            0,
        ];
        (resource, view)
    }

    /// Makes the view of `size` bytes at `address` in descriptor slot `handle`.
    /// The words stored there, if they are known without reading them back.
    ///
    /// # Safety
    /// `handle` is null or a descriptor slot, as for the device's method.
    #[inline]
    pub(crate) unsafe fn make(&self, handle: u64, address: u64, size: u16) -> Option<[u32; 3]> {
        let number = self.numbers[usize::from(size)].load(Acquire);
        if number == 0 || handle == 0 || address >> PLACED_ADDRESS_BITS != 0 || !quick() {
            self.make_described(handle, address, size);
            return None;
        }
        if shader_slot(handle).is_some() {
            self.make_described(handle, address, size);
            return None;
        }
        if crate::create_pin::on() {
            self.pin(handle, address, size);
        }
        named_whole(1);
        let [i, generation] = placed_words(number - 1, address, false);
        let words = [VIEW_TAG, i, generation];
        // (Not `store_record`: the heaps whose stores are watched or marked are
        // the shader-visible ones, and this handle is in none of them.)
        // SAFETY: the caller's.
        unsafe { (handle as *mut [u32; 3]).write_unaligned(words) };
        Some(words)
    }

    /// [`super::pin_buffer`] of this view: a raw one's range begins at its
    /// address.
    #[inline]
    fn pin(&self, handle: u64, address: u64, size: u16) {
        // Fast path: nearly all `Title::refresh` constant uploads live in the
        // `0x8404` Class A `InPlace` ring (never `Class::Section`), so two
        // relaxed atomic loads skip `vk_if_made()` and `engine.home_class()`.
        let in_ring = crate::vram_home::vk_ring_bounds()
            .is_some_and(|(lo, hi)| (address as usize) >= lo && (address as usize) < hi);
        let elsewhere = in_ring
            || crate::backend::vk_if_made()
                .is_some_and(|b| b.engine.home_class(address) != Some(victory_mem::Class::Section));
        if elsewhere {
            crate::create_pin::clear_not_b(handle);
        } else {
            let (resource, view) = self.describe(address, size);
            crate::create_pin::created_placed(handle, false, &resource, &view);
        }
    }

    /// The device's method with the descriptions written out; the length's
    /// number is kept for the next.
    #[cold]
    #[inline(never)]
    fn make_described(&self, handle: u64, address: u64, size: u16) {
        let (resource, view) = self.describe(address, size);
        create_placed_srv(std::ptr::null(), &resource, &view, handle);
        let slot = &self.numbers[usize::from(size)];
        if slot.load(Relaxed) == 0 && address >> PLACED_ADDRESS_BITS == 0 && quick() {
            let _up = lock_ceiling();
            if let Some(number) = numbered(shape_of(false, &resource, &view).0) {
                slot.store(number + 1, Release);
            }
        }
    }
}
