//! The resource heap (set 0), the sampler heap (set 1) and the t255 strides
//! table. Package: WP-05 (Haiku; t3-OK, plus a Windows timing).
//!
//! **CPU shadow.** The heap's memory is host-visible and write-combined:
//! reading it costs ~300 ns per 16-byte slot (probe Q5). Every slot is
//! written to a cached CPU shadow and to the heap; reads and slot copies
//! (the title's table fillers copy records as bytes) use the shadow.
//! Title threads write disjoint slots at once: the shadow is atomics (two
//! `AtomicU64` per 16-byte slot), never `&mut` aliasing (re-review 2).
//!
//! **Nulls** are made once in [`Heap::new`] (one per [`NullKind`]), so
//! writing one needs no device (a retire path has none).
//!
//! **Title ranges (S5).** A buffer record over class B title memory names
//! those pages for as long as it sits in the heap. The heap keeps each
//! slot's title range; every write returns the range it replaced, and the
//! caller (the backend) does `engine.unpin(old)` / `engine.pin(new)`.
//!
//! **Mutable types.** The heap's mutable list is the six view types, plus
//! `ACCELERATION_STRUCTURE_KHR` when the device has ray query (8 B on
//! NVIDIA, inside the 16 B stride; re-review 2 L13 follow-up).
//!
//! **Wide slots (AMD Blocker 1).** Descriptors wider than 16 bytes (AMD's
//! 32/64-byte images, lavapipe's 64-byte everything) or
//! `VICTORY_VK_FORCE_WIDE_DESC=32|64` make a wide heap: each shadow keeps a
//! tail past its 16-byte head, and every write goes through [`wide`] (one
//! branch at each entry point; the 16-byte paths are unchanged). See that
//! module for the layout of each binding.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use ash::vk;

use crate::shader::pipeline::WithRobustness;

use crate::device::{Buf, Device};
use crate::error::{Error, Result};

/// The heap's slot stride, and the room a slot's shadow has.
const SLOT_BYTES: u64 = 16;

/// `n` zeroed atomics (a `calloc`, no per-element loop: the shadow is
/// ~40 MB for the title's heap).
fn zeroed_atomics(n: usize) -> Box<[AtomicU64]> {
    let mut v = std::mem::ManuallyDrop::new(vec![0u64; n]);
    let (ptr, len, cap) = (v.as_mut_ptr(), v.len(), v.capacity());
    // SAFETY: `AtomicU64` has the size, alignment and bit validity of `u64`;
    // the allocation came from a `Vec<u64>` and ownership moves whole.
    unsafe { Vec::from_raw_parts(ptr.cast::<AtomicU64>(), len, cap) }.into_boxed_slice()
}

/// `n` zeroed 32-bit atomics (as [`zeroed_atomics`]).
fn zeroed_atomics32(n: usize) -> Box<[AtomicU32]> {
    let mut v = std::mem::ManuallyDrop::new(vec![0u32; n]);
    let (ptr, len, cap) = (v.as_mut_ptr(), v.len(), v.capacity());
    // SAFETY: `AtomicU32` has the size, alignment and bit validity of `u32`;
    // the allocation came from a `Vec<u32>` and ownership moves whole.
    unsafe { Vec::from_raw_parts(ptr.cast::<AtomicU32>(), len, cap) }.into_boxed_slice()
}

/// The descriptor-buffer properties the heaps need.
fn dbuf_props(dev: &Device) -> vk::PhysicalDeviceDescriptorBufferPropertiesEXT<'static> {
    let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
    // SAFETY: plain query into a valid chain.
    unsafe {
        dev.instance
            .get_physical_device_properties2(dev.pdev, &mut p2)
    };
    props.p_next = std::ptr::null_mut();
    props
}

/// The size `vkGetDescriptorEXT` writes for a buffer type: with
/// robustBufferAccess on (always: robustBufferAccess2 needs it) the spec's
/// is the `robust*DescriptorSize`. Off NVIDIA only (12-16 audit), so an
/// NVIDIA heap is made exactly as before; AMD's drivers report the same
/// sizes for both today.
fn buffer_desc_size(dev: &Device, plain: usize, robust: usize) -> usize {
    if dev.props.vendor_id != crate::device::NVIDIA
        && dev.feats.core.features.robust_buffer_access == vk::TRUE
        && robust != 0
    {
        robust
    } else {
        plain
    }
}

fn buf_err(e: String) -> Error {
    Error::Other(e)
}

// M9 (run 1662): whether the descriptor heaps (the resource heap, the
// sampler heap and the t255 strides table, ~67 MB that every shader reads)
// live in ReBAR card memory (`DEVICE_LOCAL | HOST_VISIBLE`) instead of
// system memory read over PCIe (always, when the card has ReBAR).
//
// The CPU only writes those mappings (write-combined writes are fast); its
// reads go to cached shadows (`Heap::shadow`, `StridesTable`'s), and the
// remaining mapping reads (`Heap::mapped_bytes`) are B4 diagnostics.

/// The ReBAR flags (as `mem::bar`'s class C).
const REBAR: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw()
        | vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
        | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
);

/// Whether the card has ReBAR: the first `DEVICE_LOCAL | HOST_VISIBLE |
/// HOST_COHERENT` type (the one [`Device::buffer`] picks) is on a heap
/// bigger than the legacy 256 MiB BAR window (that small window is not
/// ours to fill).
fn rebar(dev: &Device) -> bool {
    (0..dev.mem.memory_type_count)
        .map(|i| dev.mem.memory_types[i as usize])
        .find(|t| t.property_flags.contains(REBAR))
        .is_some_and(|t| dev.mem.memory_heaps[t.heap_index as usize].size > 256 << 20)
}

/// A descriptor heap's buffer: in ReBAR card memory when the card has it (falling back on failure), else in `host` memory.
/// The flag: whether it is card memory (counted as `vram` buffers; the
/// caller gives it back to [`free_heap_buffer`]).
#[track_caller]
fn heap_buffer(
    dev: &Device,
    size: u64,
    usage: vk::BufferUsageFlags,
    host: vk::MemoryPropertyFlags,
    what: &str,
) -> std::result::Result<(Buf, bool), String> {
    let want = rebar(dev);
    let mut why = if want {
        None
    } else {
        Some("no ReBAR".to_string())
    };
    if want {
        match dev.buffer(size, usage, REBAR) {
            Ok(b) => {
                crate::vram::made(crate::vram::Site::Buffer, b.size);
                crate::vram::mem_site(b.memory, "desc_heap");
                tracing::info!(what, mb = size >> 20, "vk: desc_heap_vram=true");
                eprintln!("victory-vk: desc_heap_vram=true {what} ({} MB)", size >> 20);
                return Ok((b, true));
            }
            Err(e) => why = Some(format!("ReBAR allocation failed: {e}")),
        }
    }
    let b = dev.buffer(size, usage, host)?;
    let why = why.unwrap_or_default();
    tracing::info!(what, mb = size >> 20, why = %why, "vk: desc_heap_vram=false");
    eprintln!(
        "victory-vk: desc_heap_vram=false {what} ({} MB): {why}",
        size >> 20
    );
    Ok((b, false))
}

/// Frees a [`heap_buffer`].
fn free_heap_buffer(dev: &Device, b: &Buf, vram: bool) {
    if vram {
        crate::vram::freed(crate::vram::Site::Buffer, b.size);
    }
    dev.free(b);
}

/// Heap storage-buffer descriptors written at an address that is not
/// 16-aligned (Vulkan's minStorageBufferOffsetAlignment on the card), all
/// time: [read-only, writable] (main 12-03; Neon's review item 1).
pub static MISALIGNED_SSBO: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Wave H1b: caller-supplied hints for [`Heap::copy_slots_skip_fast`] so
/// `copy_views` skips touching the 16–20 MiB `titles`, `texel_shadow`,
/// `image_shadow`, and `accel_tags` arrays when neither source nor destination
/// holds any slot of that kind.
#[derive(Clone, Copy, Debug)]
pub struct CopyFlags {
    pub any_title: bool,
    pub any_texel: bool,
    pub any_image: bool,
    pub any_accel: bool,
}

impl CopyFlags {
    pub const ALL: Self = Self {
        any_title: true,
        any_texel: true,
        any_image: true,
        any_accel: true,
    };
}

/// What a buffer descriptor is (no view object; written from an address).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferDesc {
    Cbv {
        address: vk::DeviceAddress,
        len: u64,
    },
    Storage {
        address: vk::DeviceAddress,
        len: u64,
        writable: bool,
    },
    Texel {
        address: vk::DeviceAddress,
        len: u64,
        format: vk::Format,
        writable: bool,
    },
}

/// The kind of a null descriptor: a stale or refused slot reads a null *of
/// the kind the shader expects* (L14: a wrong-kind null hung run 384).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NullKind {
    SampledImage,
    StorageImage,
    UniformTexel,
    StorageTexel,
    Uniform,
    Storage,
}

/// The two heaps' device addresses: what binding them needs, as a `Copy`
/// value a recorder keeps (the heaps live in the backend).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapAddrs {
    pub resource: vk::DeviceAddress,
    pub samplers: vk::DeviceAddress,
    /// The bounded root views' set (D3; the heap's [`RootViewSet`]).
    pub root_views: RootViewLayout,
}

/// The bounded root views' set layout (D3, main 12-02; set
/// [`crate::shader::layout::ROOT_VIEW_SET`]): `ROOT_VIEW_BINDINGS` storage
/// buffers, binding `i` = root descriptor index `i`. What a recorder needs to
/// write one set (`Copy`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RootViewLayout {
    /// Bytes of one set (`vkGetDescriptorSetLayoutSizeEXT`).
    pub size: u64,
    /// Each binding's offset in a set.
    pub offsets: [u64; crate::shader::layout::ROOT_VIEW_BINDINGS as usize],
    /// Bytes of a storage-buffer descriptor.
    pub desc_size: usize,
    /// `descriptorBufferOffsetAlignment`: a set's offset in its buffer.
    pub align: u64,
    /// Wave 28A: the verified direct packing of a binding's storage
    /// descriptor ([`RootViewFast`]); `None` when the heap's
    /// `FastBufDesc` probe or the root views' own probe failed (every
    /// write then asks the driver, as before).
    pub fast: Option<RootViewFast>,
    /// Wave 28A: binding offsets rise with the binding number (checked
    /// when the layout is made, not assumed): [`Self::span`]'s shortcut.
    pub ordered: bool,
    /// Wave 30: the device address of the sink, a small card buffer that a
    /// room-checked root view's accesses past its room go to
    /// (`RootLayout::bda_rooms`; never read for a result). 0: none was made
    /// (no stage is then translated with room-checked views).
    pub sink: vk::DeviceAddress,
}

/// Wave 30: bytes of the sink ([`RootViewLayout::sink`]): one access of up to
/// 16 bytes at its start, with room to spare.
pub const ROOT_VIEW_SINK_BYTES: u64 = 256;

/// Wave 28A (`VICTORY_VK_W28A_REC_OPT`): a bounded root view's storage
/// descriptor packed directly (the heap's verified `FastBufDesc` packing),
/// without `vkGetDescriptorEXT`: the recorder wrote one per changed root
/// view per draw through the driver. Verified at start
/// ([`RootViewFast::probe`]: bit-exact against the driver over aligned and
/// unaligned addresses and ranges up to `maxStorageBufferRange`), and
/// sampled again in the game (`Recorder::root_views_ready`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RootViewFast {
    lo_mask: u64,
    hi_mask: u64,
    len_sub: u64,
    /// The null storage descriptor (range 0), as the driver gives it.
    null: [u8; 16],
    /// Addresses that are not 16-byte aligned packed the same too.
    unaligned: bool,
    /// The largest range verified.
    max_range: u64,
}

impl RootViewFast {
    /// The packing of the heap's `fast` storage packer, verified for root
    /// views: `None` unless every aligned case matches the driver's bytes
    /// (`desc_size` of them, the rest zero).
    fn probe(
        dbuf: &ash::ext::descriptor_buffer::Device,
        fast: FastBufDesc,
        desc_size: usize,
        max_range: u64,
    ) -> Option<RootViewFast> {
        if desc_size == 0 || desc_size > 16 {
            return None;
        }
        // Synthetic addresses and ranges: not validated
        // (`crate::device::unvalidated`).
        let driver = |address: u64, range: u64| -> [u8; 16] {
            let mut out = [0u8; 16];
            crate::device::unvalidated(|| {
                driver_storage_desc(dbuf, address, range, &mut out[..desc_size])
            });
            out
        };
        let null = driver(0, 0);
        let max_range = max_range.min(u64::from(u32::MAX));
        const ADDRESSES: [u64; 5] = [
            0x0000_0010_0000_0000,
            0x0000_0001_2345_6780,
            0x0000_0000_0002_0010,
            0x0000_00ff_ffff_fff0,
            0x0000_0023_4567_89c0,
        ];
        let lens = [
            1u64,
            4,
            0x10,
            0x44,
            0x1000,
            0x1_0000,
            0x1_2345,
            0x4000_0000,
            max_range.saturating_sub(1).max(1),
            max_range.max(1),
        ];
        // Only `desc_size` bytes are ever copied into a set.
        let same = |address: u64, range: u64| {
            fast.pack(address, range)
                .is_some_and(|b| b[..desc_size] == driver(address, range)[..desc_size])
        };
        for &a in &ADDRESSES {
            for &l in &lens[..8] {
                if !same(a, l) {
                    return None;
                }
            }
        }
        // The large ranges (robust reads past the view's end): when one
        // differs, ranges are packed up to 1 GiB only.
        let max_ok = if ADDRESSES
            .iter()
            .all(|&a| lens[8..].iter().all(|&l| same(a, l)))
        {
            max_range.max(0x4000_0000)
        } else {
            0x4000_0000
        };
        let unaligned = ADDRESSES.iter().all(|&a| {
            [4u64, 8, 12]
                .iter()
                .all(|&d| [4u64, 0x44, 0x1_2345].iter().all(|&l| same(a + d, l)))
        });
        Some(RootViewFast {
            lo_mask: fast.lo_mask,
            hi_mask: fast.hi_mask,
            len_sub: fast.len_sub,
            null,
            unaligned,
            max_range: max_ok,
        })
    }

    /// The descriptor bytes for `[address, address + range)` (`range` 0:
    /// the null), when this packing covers them.
    #[inline]
    pub fn pack(&self, address: u64, range: u64) -> Option<[u8; 16]> {
        if range == 0 {
            return Some(self.null);
        }
        if range > self.max_range || (!self.unaligned && address % 16 != 0) {
            return None;
        }
        FastBufDesc {
            lo_mask: self.lo_mask,
            hi_mask: self.hi_mask,
            len_sub: self.len_sub,
        }
        .pack(address, range)
    }

    /// Whether unaligned addresses and ranges up to `maxStorageBufferRange`
    /// are packed too (the probe's findings, for the log).
    pub fn coverage(&self) -> (bool, u64) {
        (self.unaligned, self.max_range)
    }
}

/// Wave 28A: whether the last heap made verified [`RootViewFast`] (the
/// `vk w28a rec (10 s)` line).
static ROOT_VIEW_FAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Wave 28A: whether root-view descriptors are packed directly (verified).
pub fn root_view_fast_verified() -> bool {
    ROOT_VIEW_FAST.load(std::sync::atomic::Ordering::Relaxed)
}

/// The driver's storage-buffer descriptor for `[address, address + range)`
/// (`range` 0: the null descriptor) into `out` (the driver's size).
fn driver_storage_desc(
    dbuf: &ash::ext::descriptor_buffer::Device,
    address: vk::DeviceAddress,
    range: u64,
    out: &mut [u8],
) {
    let info = vk::DescriptorAddressInfoEXT::default()
        .address(address)
        .range(range);
    let get = vk::DescriptorGetInfoEXT::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .data(vk::DescriptorDataEXT {
            p_storage_buffer: if range > 0 { &info } else { std::ptr::null() },
        });
    // SAFETY: valid get info (`info` lives past the call; a null pointer
    // is the null descriptor, nullDescriptor is on); `out` is the driver's
    // size (the caller's contract).
    unsafe { dbuf.get_descriptor(&get, out) };
}

impl RootViewLayout {
    /// Wave 28A: writes binding `binding` as [`Self::write`] does, from the
    /// verified packing when it covers (`address`, `range`) (no driver
    /// call; true), else through the driver (false).
    #[inline]
    pub fn write_fast(
        &self,
        dbuf: &ash::ext::descriptor_buffer::Device,
        set: &mut [u8],
        binding: u32,
        address: vk::DeviceAddress,
        range: u64,
    ) -> bool {
        if let Some(bytes) = self.fast.as_ref().and_then(|f| f.pack(address, range)) {
            let at = self.offsets[binding as usize] as usize;
            set[at..at + self.desc_size].copy_from_slice(&bytes[..self.desc_size]);
            return true;
        }
        self.write(dbuf, set, binding, address, range);
        false
    }

    /// Wave 28A: the driver's bytes for (`address`, `range`) (the sampled
    /// check of [`Self::write_fast`]).
    pub fn driver_bytes(
        &self,
        dbuf: &ash::ext::descriptor_buffer::Device,
        address: vk::DeviceAddress,
        range: u64,
    ) -> [u8; 16] {
        let mut out = [0u8; 16];
        let n = self.desc_size.min(16);
        driver_storage_desc(dbuf, address, range, &mut out[..n]);
        out
    }

    /// Wave 28A: the byte span `[lo, hi)` of a set that holds the bindings
    /// of `mask` (bit `i` = binding `i`); `None` for an empty mask.
    #[inline]
    pub fn span(&self, mask: u32) -> Option<(usize, usize)> {
        if mask == 0 {
            return None;
        }
        let first = mask.trailing_zeros() as usize;
        let last = 31 - mask.leading_zeros() as usize;
        if self.ordered {
            return Some((
                self.offsets[first] as usize,
                self.offsets[last] as usize + self.desc_size,
            ));
        }
        let mut lo = usize::MAX;
        let mut hi = 0;
        let mut bits = mask;
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            lo = lo.min(self.offsets[i] as usize);
            hi = hi.max(self.offsets[i] as usize + self.desc_size);
        }
        Some((lo, hi))
    }

    /// Writes binding `binding`'s storage-buffer descriptor for
    /// `[address, address + range)` into `set` (one set's `size` bytes of a
    /// host-visible descriptor buffer). Reads past `range` return zero in a
    /// robust stage (robustBufferAccess2).
    pub fn write(
        &self,
        dbuf: &ash::ext::descriptor_buffer::Device,
        set: &mut [u8],
        binding: u32,
        address: vk::DeviceAddress,
        range: u64,
    ) {
        let at = self.offsets[binding as usize] as usize;
        let out = &mut set[at..at + self.desc_size];
        let info = vk::DescriptorAddressInfoEXT::default()
            .address(address)
            .range(range);
        let get = vk::DescriptorGetInfoEXT::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .data(vk::DescriptorDataEXT {
                p_storage_buffer: if range > 0 { &info } else { std::ptr::null() },
            });
        // SAFETY: valid get info (`info` lives past the call; a null pointer
        // is the null descriptor, nullDescriptor is on); `out` is the
        // driver's size.
        unsafe { dbuf.get_descriptor(&get, out) };
    }
}

/// The set layout of the bounded root views (D3), made once with the heaps.
pub struct RootViewSet {
    pub set_layout: vk::DescriptorSetLayout,
    pub layout: RootViewLayout,
    /// Wave 30: the sink's buffer ([`RootViewLayout::sink`]).
    sink: Option<crate::device::Buf>,
}

impl RootViewSet {
    pub fn new(dev: &Device) -> Result<RootViewSet> {
        use crate::shader::layout::ROOT_VIEW_BINDINGS;
        let d = &dev.device;
        let dbuf = dev
            .dbuf
            .as_ref()
            .ok_or(Error::Unsupported("VK_EXT_descriptor_buffer"))?;
        let bindings: Vec<_> = (0..ROOT_VIEW_BINDINGS)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::ALL)
            })
            .collect();
        // SAFETY: valid create info; destroyed by `destroy`.
        let set_layout = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
                    .bindings(&bindings),
                None,
            )
        }
        .map_err(|e| Error::vk("vkCreateDescriptorSetLayout (root views)", e))?;
        let props = dbuf_props(dev);
        let mut layout = RootViewLayout {
            desc_size: buffer_desc_size(
                dev,
                props.storage_buffer_descriptor_size,
                props.robust_storage_buffer_descriptor_size,
            ),
            align: props.descriptor_buffer_offset_alignment,
            ..Default::default()
        };
        // SAFETY: our layout.
        unsafe {
            layout.size = dbuf.get_descriptor_set_layout_size(set_layout);
            for (i, o) in layout.offsets.iter_mut().enumerate() {
                *o = dbuf.get_descriptor_set_layout_binding_offset(set_layout, i as u32);
            }
        }
        layout.ordered = layout.offsets.windows(2).all(|w| w[0] < w[1]);
        // Wave 30: the sink (256 bytes of card memory; without it no stage is
        // translated with room-checked root views).
        let sink = match dev.buffer(
            ROOT_VIEW_SINK_BYTES,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ) {
            Ok(b) => Some(b),
            Err(e) => {
                tracing::warn!(error = %e, "vk W30: no root-view sink; root views stay bounded");
                None
            }
        };
        layout.sink = sink.as_ref().map_or(0, |b| b.address);
        Ok(RootViewSet {
            set_layout,
            layout,
            sink,
        })
    }

    pub fn destroy(self, dev: &Device) {
        // SAFETY: ours; no pipeline layout made from it is in use (the
        // caller destroys the layouts first).
        unsafe {
            dev.device
                .destroy_descriptor_set_layout(self.set_layout, None)
        };
        if let Some(b) = &self.sink {
            dev.free(b);
        }
    }
}

impl HeapAddrs {
    /// D3 (WP-21): binds the resource heap (buffer 0, set 0), the sampler
    /// heap (buffer 1, set 1) and `root_view_sets` (buffer 2: a recording's
    /// host-visible buffer of root-view sets, usage
    /// `RESOURCE_DESCRIPTOR_BUFFER_EXT`) in one
    /// `vkCmdBindDescriptorBuffersEXT`, then sets 0 and 1 at offset 0 for
    /// `layout`. Set 2's offset is [`HeapAddrs::set_root_views`]'s. Binding
    /// buffers again forgets every set offset: call both again after it.
    pub fn bind_all(
        &self,
        dbuf: &ash::ext::descriptor_buffer::Device,
        cb: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        bind_point: vk::PipelineBindPoint,
        root_view_sets: vk::DeviceAddress,
    ) {
        let bindings = [
            vk::DescriptorBufferBindingInfoEXT::default()
                .address(self.resource)
                .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
            vk::DescriptorBufferBindingInfoEXT::default()
                .address(self.samplers)
                .usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
            vk::DescriptorBufferBindingInfoEXT::default()
                .address(root_view_sets)
                .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
        ];
        // The card's texture-header cache flush (`super::tic_flush`).
        let _flush = super::tic_flush::bind_guard(self.resource);
        // SAFETY: `cb` is recording; the three buffers are alive until the
        // submission completes (the caller's contract); set 0 is read from
        // binding 0 and set 1 from binding 1, both at offset 0. Set 2's
        // offset is `set_root_views`'s.
        unsafe {
            dbuf.cmd_bind_descriptor_buffers(cb, &bindings);
            dbuf.cmd_set_descriptor_buffer_offsets(cb, bind_point, layout, 0, &[0, 1], &[0, 0]);
        }
    }

    /// D3 (WP-21): set 2 at `offset` in buffer 2 (bound by `bind_all`),
    /// for `layout` at `bind_point`. `offset` is a multiple of
    /// `root_views.align`.
    pub fn set_root_views(
        &self,
        dbuf: &ash::ext::descriptor_buffer::Device,
        cb: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        bind_point: vk::PipelineBindPoint,
        offset: u64,
    ) {
        debug_assert!(
            self.root_views.align == 0 || offset % self.root_views.align == 0,
            "a root-view set's offset is a multiple of descriptorBufferOffsetAlignment"
        );
        // SAFETY: `cb` is recording and `bind_all` bound buffer 2 (the
        // caller's contract); `offset` is aligned and inside it.
        unsafe {
            dbuf.cmd_set_descriptor_buffer_offsets(cb, bind_point, layout, 2, &[2], &[offset]);
        }
    }

    /// Binds the resource heap (set 0) and the sampler heap (set 1) for
    /// `layout` at `bind_point`. After any pipeline-layout change and at the
    /// start of every command buffer.
    pub fn bind(
        &self,
        dbuf: &ash::ext::descriptor_buffer::Device,
        cb: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        bind_point: vk::PipelineBindPoint,
    ) {
        let bindings = [
            vk::DescriptorBufferBindingInfoEXT::default()
                .address(self.resource)
                .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
            vk::DescriptorBufferBindingInfoEXT::default()
                .address(self.samplers)
                .usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
        ];
        // The card's texture-header cache flush (`super::tic_flush`).
        let _flush = super::tic_flush::bind_guard(self.resource);
        // SAFETY: `cb` is recording; both buffers are alive until the
        // submission completes (the caller's contract); set 0 is read from
        // binding 0 and set 1 from binding 1, both at offset 0.
        unsafe {
            dbuf.cmd_bind_descriptor_buffers(cb, &bindings);
            dbuf.cmd_set_descriptor_buffer_offsets(cb, bind_point, layout, 0, &[0, 1], &[0, 0]);
        }
    }
}

/// Binding 2's shadow and its shard locks (vk-wave4: one `u32` a slot when
/// the driver's image descriptors are at most 4 bytes).
mod image_shadow;
/// AMD Blocker 1: wide slots (32/64-byte descriptors, `VICTORY_VK_FORCE_WIDE_DESC`).
pub mod wide;

pub use wide::{WIDE_MAX, force_wide_desc, wide_check_counts};

// ---- vk-desc-fast-wave8: write-combined store batches ----------------------
//
// uProf 1777 (canal pan): the descriptor sync's per-slot functions ran at
// IPC 0.4-0.7 (`put_buffer_fast` 50k samples, `leave_image` 21.7k at 0.42,
// `write_null_fast` 14k, `write_image_fast` 16k, `Rev::set` 7.9k at CPI 5.5)
// and WPR 1763 put 9% of `sync_page_fast` on an uncontended unlock. The heap
// is write-combined (ReBAR card memory): a locked instruction (a lock, an
// unlock, a `fetch_add`, XLAT-2's `compare_exchange`, a page pin) drains the
// core's write-combining buffers, and each changed slot stored 16 bytes
// (binding 0) right before one, so nearly every changed slot waited for a
// partial line to reach the card.
//
// A batch ([`Heap::wc_batch`], one a page in the sync) keeps binding 0's and
// binding 1's heap stores of its thread until it drops: the shadows take each
// write at once (every reader on the CPU reads them), the slots are listed,
// and the drop stores each listed slot's shadow value *now* into the heap, in
// slot order (whole lines combine), behind one `sfence`; then an `mfence` and
// a recheck stores again any slot whose shadow changed since (a writer on
// another thread). The image array (binding 2) is not batched: its writes
// keep the shard lock and store at once.
//
// What the card reads is unchanged: nothing reads binding 0/1 of the mapping
// on the CPU without B4 (`gpu`, which turns batches off), and the sync's
// pages are all settled before the submission that reads them (the batch is
// dropped at the end of its page). Two batches writing one slot: the last
// heap store of the slot is of its last shadow value, as with the image
// shadow's settle (`image_shadow` module notes): a batch's recheck runs
// after its stores are globally visible (and again after any store it made,
// until a pass makes none), so a batch whose shadow store it missed stores
// its own value after them. A batch reads the shadow when it settles, so a
// write another thread made meanwhile is stored by both. An unbatched write
// of a slot a batch writes too has the race two unbatched writes always had
// (its unfenced store can land late); title threads write disjoint slots.

/// Slots a thread's batch lists before it settles early (a page is at most
/// 256 records of 16 bytes; the texel array adds as many).
const WC_BATCH_MAX: usize = 1024;

/// `VICTORY_VK_DESC_WC_BATCH` (default on; `0`: every heap store at once,
/// as before).
fn wc_batch_allowed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_DESC_WC_BATCH").map_or(true, |v| v.trim() != "0"))
}

/// This thread's batch of binding 0/1/2 heap stores and strides stores
/// ([`Heap::wc_batch`]).
/// Wave H8d: `heap`, `strides`, and `images` live inside the same TLS struct
/// behind `UnsafeCell` so `Heap::store`, `store_texel`, `store_image_words`,
/// and `StridesTable::set` do 1 TLS lookup and zero `RefCell` borrow checks.
struct WcBatchState {
    /// The heap whose stores this thread batches (its address; 0: none).
    heap: usize,
    /// The strides table whose stores this thread batches (0: none).
    strides_ptr: usize,
    /// Whether this thread's batch takes binding 2's stores now (`image_defer`).
    images: bool,
    /// Binding 0's slots whose shadow changed (repeats are fine).
    slots: Vec<u32>,
    /// Binding 1's (the texel array).
    texel: Vec<u32>,
    /// The settle's scratch: what was stored, for the recheck.
    stored: Vec<(u32, u64, u64)>,
    /// The strides table's slots whose shadow changed ([`StridesTable::set`]).
    strides: Vec<u32>,
    /// Its settle's scratch.
    strides_stored: Vec<(u32, u32, u64)>,
    /// vk-xlat2-1200cyc: binding 2's (the image array) slots whose shadow
    /// changed under an [`image_defer`] guard.
    image: Vec<u32>,
    /// Wide slots: the settle's scratch (slot, tagged as `stored`'s, and
    /// the words stored), for the recheck ([`wide`]).
    wide_stored: Vec<(u32, wide::Words)>,
}

thread_local! {
    static WC_BATCH: std::cell::UnsafeCell<WcBatchState> = const {
        std::cell::UnsafeCell::new(WcBatchState {
            heap: 0,
            strides_ptr: 0,
            images: false,
            slots: Vec::new(),
            texel: Vec::new(),
            stored: Vec::new(),
            strides: Vec::new(),
            strides_stored: Vec::new(),
            image: Vec::new(),
            wide_stored: Vec::new(),
        })
    };
}

/// vk-xlat2-1200cyc: while the guard lives, binding 2's (the image array's)
/// stores this thread makes go into its write-combined batch, as binding 0's
/// and 1's do: the shadow takes the value at once (under its shard lock, as
/// before) and the heap's store waits for the batch's settle, where it is
/// made under the shard lock again, one lock a shard
/// (`image_shadow::ImageShadow::settle`). Before this each changed image slot
/// stored 4 bytes to the write-combined mapping and unlocked its shard right
/// after (a locked instruction): one partial line drained to the card a
/// slot. Inert outside a batch (`Heap::wc_batch`).
///
/// The sync takes a guard around a slot's own write only (the record it
/// reads names what the slot holds next): never around a retire's or a
/// repoint's nulls and stores, which keep storing at once.
#[must_use = "the deferral ends when the guard drops"]
pub struct ImageDefer(bool);

/// See [`ImageDefer`].
#[inline]
pub fn image_defer() -> ImageDefer {
    ImageDefer(
        WC_BATCH
            .try_with(|cell| {
                // SAFETY: thread-local, non-reentrant field swap.
                let b = unsafe { &mut *cell.get() };
                std::mem::replace(&mut b.images, true)
            })
            .unwrap_or(true),
    )
}

impl Drop for ImageDefer {
    #[inline]
    fn drop(&mut self) {
        let _ = WC_BATCH.try_with(|cell| {
            // SAFETY: thread-local, non-reentrant field write.
            unsafe { (*cell.get()).images = self.0 };
        });
    }
}

/// A thread's batch of binding 0/1 heap stores and strides-table stores
/// ([`Heap::wc_batch`]): the stores to the mapping happen when it drops.
#[must_use = "the batch settles when it drops"]
pub struct WcBatch<'a> {
    heap: &'a Heap,
    on: bool,
    strides: Option<&'a StridesTable>,
}

impl WcBatch<'_> {
    /// Whether this guard batches (inert: off, B4, or inside another batch).
    pub fn is_on(&self) -> bool {
        self.on
    }

    /// Whether it batches the strides table's stores too.
    pub fn strides_on(&self) -> bool {
        self.strides.is_some()
    }
}

impl Drop for WcBatch<'_> {
    fn drop(&mut self) {
        if !self.on {
            return;
        }
        let _ = WC_BATCH.try_with(|cell| {
            // SAFETY: thread-local; `settle_wc_with` never re-enters `WC_BATCH`.
            let b = unsafe { &mut *cell.get() };
            self.heap.settle_wc_with(b, self.strides);
            b.heap = 0;
            if self.strides.is_some() {
                b.strides_ptr = 0;
            }
        });
    }
}

/// `[settles, slots stored, slots stored again by a recheck]` of the
/// write-combined batches since the last [`wc_batch_counts`] (one add each
/// a settle, after its fences).
static WC_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// vk-desc-fast-wave8: the batches' `[settles, slots stored, stored again]`
/// since the last call (the sync's 10 s line).
pub fn wc_batch_counts() -> [u64; 3] {
    std::array::from_fn(|i| WC_COUNTS[i].swap(0, Ordering::Relaxed))
}

#[inline]
fn wc_count(stored: usize, again: usize) {
    WC_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    WC_COUNTS[1].fetch_add(stored as u64, Ordering::Relaxed);
    if again != 0 {
        WC_COUNTS[2].fetch_add(again as u64, Ordering::Relaxed);
    }
}

/// `sfence`: the write-combined stores issued before it are ordered before
/// those after it.
#[inline]
fn wc_sfence() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `sfence` has no operands and no preconditions.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(Ordering::SeqCst);
}

/// The first `stride` bytes (at most 8) of a slot's 16 as a little-endian
/// word: what the image array holds of a descriptor (diagnostics).
pub fn word_of(b: &[u8; 16], stride: u64) -> u64 {
    let n = stride.clamp(1, 8) as usize;
    let mut w = [0u8; 8];
    w[..n].copy_from_slice(&b[..n]);
    u64::from_le_bytes(w)
}

/// [`word_of`] of a descriptor's bytes (diagnostics).
pub fn desc_word(d: &crate::desc::DescBytes, stride: u64) -> Option<u64> {
    desc_bytes_16(d).map(|b| word_of(&b, stride))
}

/// A descriptor's bytes as a slot's 16 (zero past its length); `None` if it
/// is wider. Fixed-size loads and a mask (vk-desc-sync-opt: the copy of a
/// run-time length was a `memcpy` call on every image write).
#[inline]
fn desc_bytes_16(d: &crate::desc::DescBytes) -> Option<[u8; 16]> {
    let len = u32::from(d.len);
    if len > SLOT_BYTES as u32 {
        return None;
    }
    let mut head = [0u8; 16];
    head.copy_from_slice(&d.bytes[..16]);
    let mask = if len == 16 {
        u128::MAX
    } else {
        (1u128 << (len * 8)) - 1
    };
    Some((u128::from_le_bytes(head) & mask).to_le_bytes())
}

/// The resource heap.
pub struct Heap {
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    /// Set 2's layout, the bounded root views (D3); made with the heap so
    /// every [`crate::shader::pipeline::Layouts`] has it.
    pub root_views: RootViewSet,
    pub slots: u32,
    pub stride: u64,
    /// Set 0's layout: binding 0, `slots` × `MUTABLE_EXT` over the mutable
    /// list above, `DESCRIPTOR_BUFFER_EXT`, every stage. Made by `new`, so
    /// the heap's stride and its layout agree; [`crate::shader::pipeline::Layouts`]
    /// takes it.
    pub set_layout: vk::DescriptorSetLayout,
    /// The heap's memory (host visible, write-combined: written, never read;
    /// ReBAR card memory when `vram`, M9).
    buf: Buf,
    /// Whether `buf` is ReBAR card memory ([`desc_heap_vram`]).
    vram: bool,
    /// Byte offset of binding 0 in the buffer.
    base: usize,
    /// CPU shadow: two words per slot (the slot's 16 bytes).
    shadow: Box<[AtomicU64]>,
    /// Title range per slot: start, end (`end == 0`: none).
    titles: Box<[AtomicU64]>,
    /// One precomputed null per [`NullKind`] (indexed by `NullKind::index`).
    nulls: [[u8; 16]; 6],
    /// Descriptor sizes of the buffer types, from the driver.
    sizes: BufferSizes,
    /// Bytes of an acceleration-structure descriptor (0: not in the list).
    accel_size: usize,
    /// r1v: byte offset of binding 1, the texel array ([`TEXEL_BINDING`]),
    /// and its stride; `None` with `VICTORY_VK_TEXEL_ARRAY=0`.
    texel: Option<(usize, u64)>,
    /// CPU shadow of binding 1: two words per slot (empty without it).
    texel_shadow: Box<[AtomicU64]>,
    /// r1w: byte offset of binding 2, the image array ([`IMAGE_BINDING`]),
    /// and its stride; `None` with `VICTORY_VK_IMAGE_ARRAY=0`.
    image: Option<(usize, u64)>,
    /// CPU shadow of binding 2 (empty without it): one word a slot with a
    /// driver image stride of at most 4 bytes, two otherwise; with the
    /// page-aligned shard locks that serialize its writes with the WC
    /// `buf.mapped` ones ([`image_shadow`]).
    image_shadow: image_shadow::ImageShadow,
    /// Self-verified direct 16-byte descriptor packers for storage/uniform
    /// buffers (skipping `vkGetDescriptorEXT` per slot write).
    fast_storage: Option<FastBufDesc>,
    fast_uniform: Option<FastBufDesc>,
    /// B4 (`VICTORY_VK_GPU_DESC=1`): binding 0's plain buffer descriptors
    /// written on the card ([`crate::desc::gpu`]); `None` otherwise.
    gpu: Option<std::sync::Arc<crate::desc::gpu::GpuDesc>>,
    /// The TLAS slot refresh's tags and program ([`Heap::record_refresh_accel`]);
    /// `None` without acceleration structures in the heap.
    tags: Option<AccelTags>,
    /// AMD Blocker 1: the wide slots' tails and nulls ([`wide`]); `None` on
    /// a 16-byte heap (every write takes the 16-byte path).
    wide: Option<Box<wide::Wide>>,
}

/// Which acceleration structure each slot of binding 0 names, for the card's
/// TLAS slot refresh (`accel_refresh_spv::GLSL`): `tags[slot]` is the structure's
/// tag while the slot holds its descriptor, 0 otherwise. Every CPU store of a
/// slot clears its tag first and fences ([`Heap::untag`]), so a refresh
/// recorded earlier that runs after the store leaves the slot alone.
///
/// Why (run 1719, the stale-image device losses since run 1319): the refresh
/// was a `vkCmdUpdateBuffer` of every slot that named the structure when the
/// TLAS build was *recorded*. A slot the title gave to a texture between the
/// recording and the card running the list got the TLAS address over its
/// image descriptor; the texture unit read that as a texture header index,
/// which named a destroyed image whose memory the arena had given back.
struct AccelTags {
    buf: Buf,
    vram: bool,
    /// The CPU's copy of `buf` (read before a clear, so a slot without a tag
    /// costs no write-combined store).
    mirror: Box<[AtomicU32]>,
    /// Wave 31: one bit a slot, set (for good) before the slot's first
    /// nonzero tag: a slot whose bit is clear has a 0 in `mirror`. 152 KiB
    /// instead of `mirror`'s 4.75 MiB, so [`Heap::untag`]'s check of a slot
    /// never tagged (nearly all) reads a line in cache.
    ever: Box<[AtomicU64]>,
    /// Wave H8d: L1-resident coarse summary bitmask (1 bit per 4,096 slots =
    /// ~304 bytes) checked before `ever` so `Heap::untag` never misses L1 on
    /// the 152 KiB `ever` array for untagged regions.
    ever_coarse: Box<[AtomicU64]>,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    batch_pipeline: vk::Pipeline,
    batch_layout: vk::PipelineLayout,
}

// ---- Wave 31 (`VICTORY_VK_W31_DESC_OPT`, read in victory-gpu) -------------

/// Wave 31's switch as victory-gpu last set it ([`set_w31`]; on by default).
static W31_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Sets Wave 31's switch (victory-gpu's `VICTORY_VK_W31_DESC_OPT`, read a
/// page sync at a time so a lap A/B flips it). Stores only a change.
#[inline]
pub fn set_w31(on: bool) {
    if W31_ON.load(Ordering::Relaxed) != on {
        W31_ON.store(on, Ordering::Relaxed);
    }
}

#[inline]
fn w31() -> bool {
    W31_ON.load(Ordering::Relaxed)
}

/// The heap's Wave 31 counters ([`w31_take`]).
pub const W31_NAMES: [&str; 2] = ["untag_skips", "untag_reads"];

static W31_COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg(test)]
thread_local! {
    static W31_HERE: std::cell::Cell<([u32; 2], u32)> = const { std::cell::Cell::new(([0; 2], 0)) };
}

/// Counts one [`Heap::untag`] (its tag check skipped by `ever`, or read),
/// this thread's sums added to the shared ones every 4096.
#[cfg(test)]
#[inline]
fn w31_count(skipped: bool) {
    let _ = W31_HERE.try_with(|c| {
        let (mut v, mut n) = c.get();
        v[usize::from(!skipped)] += 1;
        n += 1;
        if n >= 4096 {
            for (g, x) in W31_COUNTS.iter().zip(&mut v) {
                g.fetch_add(u64::from(std::mem::take(x)), Ordering::Relaxed);
            }
            n = 0;
        }
        c.set((v, n));
    });
}

/// The heap's Wave 31 counters since the last call ([`W31_NAMES`]).
pub fn w31_take() -> [u64; 2] {
    std::array::from_fn(|i| W31_COUNTS[i].swap(0, Ordering::Relaxed))
}

/// Whether `slot` may hold a tag ([`AccelTags::ever`]; `true` past the
/// bits: the mirror says). Wave H8d checks the ~304-byte L1-resident
/// `ever_coarse` bitmask first.
#[inline(always)]
fn ever_has(ever: &[AtomicU64], ever_coarse: &[AtomicU64], slot: u32) -> bool {
    let w_idx = slot as usize / 64;
    if let Some(cw) = ever_coarse.get(w_idx / 64)
        && cw.load(Ordering::Relaxed) & (1u64 << (w_idx % 64)) == 0
    {
        return false;
    }
    ever.get(w_idx)
        .is_none_or(|w| w.load(Ordering::Relaxed) & (1u64 << (slot % 64)) != 0)
}

/// `slot` is about to hold a tag: its bit is set in `ever` and `ever_coarse`
/// (for good; a load first, so a slot tagged again costs no locked instruction).
#[inline]
fn ever_mark(ever: &[AtomicU64], ever_coarse: &[AtomicU64], slot: u32) {
    let w_idx = slot as usize / 64;
    if let Some(w) = ever.get(w_idx) {
        let bit = 1u64 << (slot % 64);
        if w.load(Ordering::Relaxed) & bit == 0 {
            w.fetch_or(bit, Ordering::Relaxed);
        }
    }
    if let Some(cw) = ever_coarse.get(w_idx / 64) {
        let cbit = 1u64 << (w_idx % 64);
        if cw.load(Ordering::Relaxed) & cbit == 0 {
            cw.fetch_or(cbit, Ordering::Relaxed);
        }
    }
}

/// `[slots tagged, tags cleared by a tag write of 0, tags cleared before a
/// CPU store]` since the last [`accel_tag_counts`].
static TAG_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The TLAS slot tags' `[tagged, set to 0, cleared before a store]` since the
/// last call (the RT 10 s line).
pub fn accel_tag_counts() -> [u64; 3] {
    std::array::from_fn(|i| TAG_COUNTS[i].swap(0, Ordering::Relaxed))
}

/// The refresh program's push constants (`accel_refresh_spv::GLSL`).
#[repr(C)]
#[derive(Clone, Copy)]
struct RefreshPush {
    heap: u64,
    tags: u64,
    lo: u64,
    hi: u64,
    id: u32,
    count: u32,
    slots: [u32; REFRESH_SLOTS],
}

/// Slots one refresh dispatch takes (its push constants: 120 bytes).
const REFRESH_SLOTS: usize = 20;

impl AccelTags {
    fn new(dev: &Device, slots: u32) -> std::result::Result<AccelTags, String> {
        let (buf, vram) = heap_buffer(
            dev,
            u64::from(slots) * 4,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            "acceleration-structure slot tags",
        )?;
        // SAFETY: mapped, `buf.size` bytes, ours.
        unsafe { std::ptr::write_bytes(buf.mapped, 0, buf.size as usize) };
        let free = |e: String| {
            free_heap_buffer(dev, &buf, vram);
            e
        };
        let d = &dev.device;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<RefreshPush>() as u32)];
        // SAFETY: valid create info; destroyed by `destroy`.
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|r| free(format!("vkCreatePipelineLayout (accel refresh): {r}")))?;
        // SAFETY: SPIR-V of `accel_refresh_spv::GLSL` (checked by its test).
        let module = unsafe {
            d.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&crate::desc::accel_refresh_spv::SPIRV),
                None,
            )
        };
        let module = match module {
            Ok(m) => m,
            Err(r) => {
                // SAFETY: ours, unused.
                unsafe { d.destroy_pipeline_layout(layout, None) };
                return Err(free(format!("vkCreateShaderModule (accel refresh): {r}")));
            }
        };
        // Not robust: the program reads and writes raw addresses, by design.
        let mut rob = crate::shader::pipeline::robustness(false);
        let flags = if dev.dbuf.is_some() {
            vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
        } else {
            vk::PipelineCreateFlags::empty()
        };
        let ci = [vk::ComputePipelineCreateInfo::default()
            .flags(flags)
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main")
                    .with_robustness(&mut rob),
            )
            .layout(layout)];
        // SAFETY: valid create info; the module and `rob` outlive the call.
        let made = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
        // SAFETY: the pipeline (if made) holds what it needs.
        unsafe { d.destroy_shader_module(module, None) };
        let (pipeline, layout) = match made {
            Ok(p) => (p[0], layout),
            Err((_, r)) => {
                // SAFETY: ours, unused.
                unsafe { d.destroy_pipeline_layout(layout, None) };
                return Err(free(format!(
                    "vkCreateComputePipelines (accel refresh): {r}"
                )));
            }
        };
        let bpush = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<crate::desc::accel_refresh_batch_spv::BatchRefreshPush>() as u32)];
        // SAFETY: valid create info; destroyed by `destroy`.
        let batch_layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&bpush),
                None,
            )
        }
        .map_err(|r| {
            // SAFETY: ours, unused.
            unsafe {
                d.destroy_pipeline(pipeline, None);
                d.destroy_pipeline_layout(layout, None);
            }
            free(format!("vkCreatePipelineLayout (accel refresh batch): {r}"))
        })?;
        let bcode = crate::desc::accel_refresh_batch_spv::program();
        // SAFETY: SPIR-V of `accel_refresh_batch_spv::program` (checked by its test).
        let bmodule = unsafe {
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&bcode), None)
        }
        .map_err(|r| {
            // SAFETY: ours, unused.
            unsafe {
                d.destroy_pipeline_layout(batch_layout, None);
                d.destroy_pipeline(pipeline, None);
                d.destroy_pipeline_layout(layout, None);
            }
            free(format!("vkCreateShaderModule (accel refresh batch): {r}"))
        })?;
        let mut brob = crate::shader::pipeline::robustness(false);
        let bci = [vk::ComputePipelineCreateInfo::default()
            .flags(flags)
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(bmodule)
                    .name(c"main")
                    .with_robustness(&mut brob),
            )
            .layout(batch_layout)];
        // SAFETY: valid create info; `bmodule` and `brob` outlive the call.
        let bmade = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &bci, None) };
        // SAFETY: the pipeline (if made) holds what it needs.
        unsafe { d.destroy_shader_module(bmodule, None) };
        let batch_pipeline = match bmade {
            Ok(p) => p[0],
            Err((_, r)) => {
                // SAFETY: ours, unused.
                unsafe {
                    d.destroy_pipeline_layout(batch_layout, None);
                    d.destroy_pipeline(pipeline, None);
                    d.destroy_pipeline_layout(layout, None);
                }
                return Err(free(format!(
                    "vkCreateComputePipelines (accel refresh batch): {r}"
                )));
            }
        };
        let ever_words = (slots as usize).div_ceil(64);
        Ok(AccelTags {
            buf,
            vram,
            mirror: (0..slots).map(|_| AtomicU32::new(0)).collect(),
            ever: zeroed_atomics(ever_words),
            ever_coarse: zeroed_atomics(ever_words.div_ceil(64)),
            pipeline,
            layout,
            batch_pipeline,
            batch_layout,
        })
    }

    /// The tag's word in the card's copy.
    fn word(&self, slot: u32) -> &AtomicU32 {
        // SAFETY: `slot < slots` (the heap's callers check), so the word is
        // inside the mapped buffer, 4-aligned; only stored and loaded whole.
        unsafe { AtomicU32::from_ptr(self.buf.mapped.add(slot as usize * 4).cast::<u32>()) }
    }

    fn destroy(&self, dev: &Device) {
        // SAFETY: the caller's contract: no work uses the heap any more.
        unsafe {
            dev.device.destroy_pipeline(self.batch_pipeline, None);
            dev.device.destroy_pipeline_layout(self.batch_layout, None);
            dev.device.destroy_pipeline(self.pipeline, None);
            dev.device.destroy_pipeline_layout(self.layout, None);
        }
        free_heap_buffer(dev, &self.buf, self.vram);
    }
}

/// Why the card's descriptor writers (B4 `VICTORY_VK_GPU_DESC=1`, true
/// Architecture A `VICTORY_VK_GPU_DESC_XLAT`) stay off on a card of
/// `vendor`, or `None` (NVIDIA). 12-16 audit: their programs (`xlat.comp`,
/// `gpu_desc`) store a verified 16-byte buffer packing, CPU-packed texel and
/// image descriptors and NVIDIA's null and header layout into the heap; they
/// were only ever checked against NVIDIA's descriptors. Elsewhere every slot
/// is written on the host through `vkGetDescriptorEXT` (the driver's own
/// writer). `VICTORY_VK_GPU_DESC_ANY_VENDOR=1` lifts it (bring-up on another
/// card).
fn gpu_desc_vendor_refusal(vendor: u32) -> Option<&'static str> {
    static ANY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let any = *ANY.get_or_init(|| {
        std::env::var("VICTORY_VK_GPU_DESC_ANY_VENDOR").is_ok_and(|v| v.trim() == "1")
    });
    gpu_desc_vendor_refusal_with(vendor, any)
}

fn gpu_desc_vendor_refusal_with(vendor: u32, any_vendor: bool) -> Option<&'static str> {
    (vendor != crate::device::NVIDIA && !any_vendor).then_some(
        "not an NVIDIA card: the card's descriptor programs are verified on NVIDIA's descriptors only; the host writes every slot through vkGetDescriptorEXT (VICTORY_VK_GPU_DESC_ANY_VENDOR=1 lifts this)",
    )
}

/// Verified direct 16-byte packer for `STORAGE_BUFFER` / `UNIFORM_BUFFER`
/// descriptors (`VICTORY_VK_FAST_BUF_DESC=0` disables).
#[derive(Clone, Copy, Debug)]
struct FastBufDesc {
    /// `lo = address | lo_mask`, `hi = ((len - len_sub) as u32 as u64) | hi_mask`.
    lo_mask: u64,
    hi_mask: u64,
    len_sub: u64,
}

impl FastBufDesc {
    fn enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("VICTORY_VK_FAST_BUF_DESC").map_or(true, |v| v != "0"))
    }

    #[inline]
    fn pack(self, address: u64, len: u64) -> Option<[u8; 16]> {
        if len == 0 || len > u32::MAX as u64 {
            return None;
        }
        let lo = address | self.lo_mask;
        let hi = ((len - self.len_sub) & 0xffff_ffff) | self.hi_mask;
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&lo.to_le_bytes());
        out[8..].copy_from_slice(&hi.to_le_bytes());
        Some(out)
    }

    /// The same packing, for the card's program (B4).
    fn packing(self) -> crate::desc::gpu::Packing {
        crate::desc::gpu::Packing {
            lo_mask: self.lo_mask,
            hi_mask: self.hi_mask,
            len_sub: self.len_sub,
        }
    }

    /// `strict` (off NVIDIA, 12-16 audit): the packing must also hold for
    /// odd ranges, addresses off 16 bytes and a high address, which the
    /// NVIDIA cases never asked (another driver may round a range or keep
    /// fields in the address word): a packing that misses one is refused
    /// and every write asks the driver.
    fn probe(
        dbuf: &ash::ext::descriptor_buffer::Device,
        ty: vk::DescriptorType,
        size: usize,
        strict: bool,
    ) -> (Option<Self>, [u8; 16]) {
        const CASES: [(u64, u64); 4] = [
            (0x0000_0010_0000_0000, 0x1000),
            (0x0000_0023_4567_89c0, 0x12340),
            (0x0000_0001_2345_6780, 0x4000_0000),
            (0x0000_0000_0002_0010, 0x10),
        ];
        const STRICT_CASES: [(u64, u64); 4] = [
            (0x0000_0010_0000_0004, 0x13),
            (0x0000_0023_4567_89c4, 0x7),
            (0x0000_7fff_fff0_0000, 0xffff_fff0),
            (0x0000_0000_0002_0014, 0x1),
        ];
        if !Self::enabled() || size == 0 || size > 16 {
            return (None, [0u8; 16]);
        }
        let driver = |address: u64, len: u64| -> [u8; 16] {
            let mut out = [0u8; 16];
            let info = vk::DescriptorAddressInfoEXT::default()
                .address(address)
                .range(len);
            let data = if ty == vk::DescriptorType::UNIFORM_BUFFER {
                vk::DescriptorDataEXT {
                    p_uniform_buffer: &info,
                }
            } else {
                vk::DescriptorDataEXT {
                    p_storage_buffer: &info,
                }
            };
            let get = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
            // SAFETY: valid get info; `size <= 16`. (Synthetic addresses:
            // not validated, `crate::device::unvalidated`.)
            crate::device::unvalidated(|| unsafe { dbuf.get_descriptor(&get, &mut out[..size]) });
            out
        };
        let got = CASES.map(|(address, len)| driver(address, len));
        let strict_ok = |cand: &FastBufDesc| {
            !strict
                || STRICT_CASES
                    .iter()
                    .all(|&(a, l)| cand.pack(a, l) == Some(driver(a, l)))
        };
        let lo0 = u64::from_le_bytes(got[0][..8].try_into().unwrap());
        let hi0 = u64::from_le_bytes(got[0][8..].try_into().unwrap());
        let (a0, l0) = CASES[0];
        for len_sub in [0u64, 1u64] {
            if lo0 & a0 != a0 {
                continue;
            }
            let lo_mask = lo0 ^ a0;
            let len_word = (l0 - len_sub) & 0xffff_ffff;
            if (hi0 & 0xffff_ffff) != len_word {
                continue;
            }
            let hi_mask = hi0 & !0xffff_ffffu64;
            let cand = FastBufDesc {
                lo_mask,
                hi_mask,
                len_sub,
            };
            if CASES
                .iter()
                .zip(got.iter())
                .all(|(&(a, l), expected)| cand.pack(a, l).as_ref() == Some(expected))
                && strict_ok(&cand)
            {
                return (Some(cand), got[0]);
            }
        }
        (None, got[0])
    }
}

/// `VICTORY_VK_CBV_ALIGN_PROBE=1` (cbv-ubo-lab REPORT §3): the driver's
/// uniform buffer descriptors for bases 0, 16, 32, 48 and 64 bytes past a
/// 64-byte line and two ranges, logged once, to settle the encoding's
/// address unit beyond the one sample (`u_sample`).
fn ubo_samples(dbuf: &ash::ext::descriptor_buffer::Device, size: usize) {
    if size == 0 || size > 16 {
        return;
    }
    for len in [0x100u64, 0x1_0000] {
        for off in [0u64, 0x10, 0x20, 0x30, 0x40] {
            let address = 0x0000_0010_0000_0000 + off;
            let mut out = [0u8; 16];
            let info = vk::DescriptorAddressInfoEXT::default()
                .address(address)
                .range(len);
            let get = vk::DescriptorGetInfoEXT::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .data(vk::DescriptorDataEXT {
                    p_uniform_buffer: &info,
                });
            // SAFETY: valid get info; `size <= 16`. (A synthetic address:
            // not validated, `crate::device::unvalidated`.)
            crate::device::unvalidated(|| unsafe { dbuf.get_descriptor(&get, &mut out[..size]) });
            tracing::info!(
                address = format_args!("{address:#x}"),
                len,
                bytes = %format_args!("{:02x?}", &out[..size]),
                "vk cbv align probe: uniform buffer descriptor"
            );
        }
    }
}

/// r1w (Neon's review 12-03, the device losses of runs 1226-1234): binding 2
/// of the view heap's set, an image per title slot. On NVIDIA an image
/// descriptor is a texture-header index; a buffer descriptor (an address)
/// in a slot a shader samples as an image is read as an index from the
/// address's low bits, into the header pool (every faulting address lay in
/// it). Translated shaders read textures here; a slot that holds anything
/// but an image holds the image null here, so such a read is dropped.
pub const IMAGE_BINDING: u32 = 2;

/// Whether the view heap has the image array ([`IMAGE_BINDING`]); on unless
/// `VICTORY_VK_IMAGE_ARRAY=0`. Needs the texel array (binding numbers).
pub fn image_array() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        texel_array() && std::env::var("VICTORY_VK_IMAGE_ARRAY").map_or(true, |v| v != "0")
    })
}

/// r1v (run 1142): binding 1 of the view heap's set, a texel buffer per
/// title slot beside binding 0's mutable one. Translated shaders read a heap
/// buffer raw (binding 0, a storage descriptor) or typed (`bufferLoad`,
/// `buffer_*_format`: binding 1, a texel descriptor of the view's format),
/// so a typed view is written to both; on NVIDIA one slot cannot be both
/// (a texel descriptor's first word is the address over the element size,
/// which a raw read took as an address: the 89d08e5 losses).
pub const TEXEL_BINDING: u32 = 1;

/// Whether the view heap has the texel array ([`TEXEL_BINDING`]); on unless
/// `VICTORY_VK_TEXEL_ARRAY=0` (then a typed view is a texel descriptor in
/// binding 0, as before r1u, and typed reads go there).
pub fn texel_array() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_TEXEL_ARRAY").map_or(true, |v| v != "0"))
}

/// Whether the heap's constant buffers are storage-buffer descriptors, read
/// by shaders as SSBOs (the bindless CBV SSBO emulation). On by
/// default (Stage 0 cleanup, runs 2072..2089); `VICTORY_VK_CBV_SSBO=0` is the
/// A/B. The console takes a constant buffer on 16 bytes;
/// a uniform-buffer descriptor needs minUniformBufferOffsetAlignment (64 on
/// NVIDIA), and VVL (run 1170) named heap CBVs on 32. A storage descriptor
/// needs 16.
pub fn cbv_ssbo() -> bool {
    true
}

/// The two texel types of the texel array's mutable list.
const TEXEL_TYPES: [vk::DescriptorType; 2] = [
    vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
    vk::DescriptorType::STORAGE_TEXEL_BUFFER,
];

/// The two image types of the image array's mutable list.
const IMAGE_TYPES: [vk::DescriptorType; 2] = [
    vk::DescriptorType::SAMPLED_IMAGE,
    vk::DescriptorType::STORAGE_IMAGE,
];

/// Descriptor sizes of the buffer types.
#[derive(Clone, Copy)]
struct BufferSizes {
    sampled: usize,
    storage_image: usize,
    uniform: usize,
    storage: usize,
    uniform_texel: usize,
    storage_texel: usize,
}

impl NullKind {
    const ALL: [NullKind; 6] = [
        NullKind::SampledImage,
        NullKind::StorageImage,
        NullKind::UniformTexel,
        NullKind::StorageTexel,
        NullKind::Uniform,
        NullKind::Storage,
    ];

    fn index(self) -> usize {
        self as usize
    }

    fn descriptor_type(self) -> vk::DescriptorType {
        match self {
            NullKind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
            NullKind::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
            NullKind::UniformTexel => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            NullKind::StorageTexel => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            NullKind::Uniform => vk::DescriptorType::UNIFORM_BUFFER,
            NullKind::Storage => vk::DescriptorType::STORAGE_BUFFER,
        }
    }
}

/// The six view types of the heap's mutable list.
const VIEW_TYPES: [vk::DescriptorType; 6] = [
    vk::DescriptorType::SAMPLED_IMAGE,
    vk::DescriptorType::STORAGE_IMAGE,
    vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
    vk::DescriptorType::STORAGE_TEXEL_BUFFER,
    vk::DescriptorType::UNIFORM_BUFFER,
    vk::DescriptorType::STORAGE_BUFFER,
];

impl Heap {
    /// The resource heap of `slots` title slots (wide slots when the card's
    /// descriptors pass 16 bytes, or with `VICTORY_VK_FORCE_WIDE_DESC`).
    pub fn new(dev: &Device, slots: u32) -> Result<Heap> {
        Self::new_with(dev, slots, force_wide_desc())
    }

    /// [`Self::new`] with wide shadows of `width` bytes (24..=64, a
    /// multiple of 8) whatever the card's descriptors (tests; what
    /// `VICTORY_VK_FORCE_WIDE_DESC` does).
    pub fn new_force_wide(dev: &Device, slots: u32, width: usize) -> Result<Heap> {
        if width <= 16 || width > WIDE_MAX || width % 8 != 0 {
            return Err(Error::Other(format!(
                "a forced wide heap slot of {width} bytes (want 24..={WIDE_MAX}, a multiple of 8)"
            )));
        }
        Self::new_with(dev, slots, Some(width))
    }

    fn new_with(dev: &Device, slots: u32, force: Option<usize>) -> Result<Heap> {
        let dbuf = dev
            .dbuf
            .as_ref()
            .ok_or(Error::Unsupported("VK_EXT_descriptor_buffer"))?;
        if dev.feats.robust2.null_descriptor == 0 {
            return Err(Error::Unsupported("robustness2 nullDescriptor"));
        }
        if slots == 0 {
            return Err(Error::Exhausted("descriptor heap slots"));
        }
        // T3.1 (`VICTORY_VK_BINDLESS_VIEWS=1`): the host view heap grows by
        // the view table's two banks per entry (`view_table::VT_SLOTS_END`).
        // Translated shaders clamp view indices to that end with the switch
        // on, so the heap must reach it: no fallback to the smaller heap.
        let asked = slots;
        let slots = crate::desc::view_table::heap_slots(slots);
        let props = dbuf_props(dev);
        let sizes = BufferSizes {
            sampled: props.sampled_image_descriptor_size,
            storage_image: props.storage_image_descriptor_size,
            uniform: buffer_desc_size(
                dev,
                props.uniform_buffer_descriptor_size,
                props.robust_uniform_buffer_descriptor_size,
            ),
            storage: buffer_desc_size(
                dev,
                props.storage_buffer_descriptor_size,
                props.robust_storage_buffer_descriptor_size,
            ),
            uniform_texel: buffer_desc_size(
                dev,
                props.uniform_texel_buffer_descriptor_size,
                props.robust_uniform_texel_buffer_descriptor_size,
            ),
            storage_texel: buffer_desc_size(
                dev,
                props.storage_texel_buffer_descriptor_size,
                props.robust_storage_texel_buffer_descriptor_size,
            ),
        };
        // The acceleration structure joins the list when the device has ray
        // query and its descriptor fits a slot (16 bytes on NVIDIA; up to
        // `WIDE_MAX` in a wide heap).
        let accel_size = props.acceleration_structure_descriptor_size;
        let with_accel = dev.feats.ray_query.ray_query != 0
            && dev.accel.is_some()
            && accel_size > 0
            && accel_size <= WIDE_MAX;
        let mut types: Vec<vk::DescriptorType> = VIEW_TYPES.to_vec();
        if with_accel {
            types.push(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR);
        }
        let widest = [
            sizes.sampled,
            sizes.storage_image,
            sizes.uniform_texel,
            sizes.storage_texel,
            sizes.uniform,
            sizes.storage,
            if with_accel { accel_size } else { 0 },
        ]
        .into_iter()
        .max()
        .unwrap_or(0) as u64;
        if widest > WIDE_MAX as u64 {
            // AMD (12-16 audit): image descriptors are 32 bytes (64 with
            // FMASK before RDNA3), lavapipe's 64: wide slots hold those
            // (`wide`); nothing wider is known.
            tracing::error!(
                vendor = format_args!("{:#06x}", dev.props.vendor_id),
                sampled = sizes.sampled,
                storage_image = sizes.storage_image,
                uniform = sizes.uniform,
                storage = sizes.storage,
                uniform_texel = sizes.uniform_texel,
                storage_texel = sizes.storage_texel,
                accel = accel_size,
                "vk: the resource heap's slots hold at most {WIDE_MAX} bytes; this card's view descriptors are wider"
            );
            eprintln!(
                "victory-vk: no resource heap: its slots hold at most {WIDE_MAX} bytes, this card's widest view descriptor is {widest} bytes (sampled image {}, storage image {}, buffers {}/{}, texel {}/{})",
                sizes.sampled,
                sizes.storage_image,
                sizes.uniform,
                sizes.storage,
                sizes.uniform_texel,
                sizes.storage_texel
            );
            return Err(Error::Unsupported(
                "a heap descriptor wider than the widest heap slot (64 bytes)",
            ));
        }
        let stride = widest.max(1);

        let d = &dev.device;
        let with_texel = texel_array();
        let texel_stride = sizes.uniform_texel.max(sizes.storage_texel).max(1) as u64;
        let with_image = with_texel && image_array();
        let image_stride = sizes.sampled.max(sizes.storage_image).max(1) as u64;
        // AMD Blocker 1 (`wide`): tail words a slot of bindings 0, 1, 2. A
        // card whose descriptors fit 16 bytes has none (the 16-byte paths),
        // unless `VICTORY_VK_FORCE_WIDE_DESC` asks for wide shadows.
        let natural = [
            wide::tail_words_for(stride),
            wide::tail_words_for(texel_stride),
            wide::tail_words_for(image_stride),
        ];
        let narrow_card = natural == [0; 3];
        let forced = force.filter(|_| narrow_card);
        if let Some(f) = force
            && !narrow_card
        {
            eprintln!(
                "victory-vk: VICTORY_VK_FORCE_WIDE_DESC={f} ignored: this card's descriptors are wide already (strides {stride}/{texel_stride}/{image_stride})"
            );
        }
        let tail_words = match forced {
            Some(f) => [(f - 16) / 8; 3],
            None => natural,
        };
        let wide_slots = forced.is_some() || !narrow_card;
        let n_bindings = if with_image {
            3
        } else if with_texel {
            2
        } else {
            1
        };
        let lists = [
            vk::MutableDescriptorTypeListEXT::default().descriptor_types(&types),
            vk::MutableDescriptorTypeListEXT::default().descriptor_types(&TEXEL_TYPES),
            vk::MutableDescriptorTypeListEXT::default().descriptor_types(&IMAGE_TYPES),
        ];
        let lists = &lists[..n_bindings];
        let mut m =
            vk::MutableDescriptorTypeCreateInfoEXT::default().mutable_descriptor_type_lists(lists);
        let all_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::MUTABLE_EXT)
                .descriptor_count(slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(TEXEL_BINDING)
                .descriptor_type(vk::DescriptorType::MUTABLE_EXT)
                .descriptor_count(slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(IMAGE_BINDING)
                .descriptor_type(vk::DescriptorType::MUTABLE_EXT)
                .descriptor_count(slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
        ];
        let binding = &all_bindings[..n_bindings];
        // SAFETY: valid create info; destroyed in `destroy` (or below on error).
        let set_layout = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
                    .bindings(binding)
                    .push_next(&mut m),
                None,
            )
        }
        .map_err(|e| Error::vk("vkCreateDescriptorSetLayout", e))?;
        // SAFETY: our layout.
        let (layout_size, base) = unsafe {
            (
                dbuf.get_descriptor_set_layout_size(set_layout),
                dbuf.get_descriptor_set_layout_binding_offset(set_layout, 0),
            )
        };
        let texel_base = with_texel.then(|| {
            // SAFETY: our layout, which has binding 1.
            unsafe { dbuf.get_descriptor_set_layout_binding_offset(set_layout, TEXEL_BINDING) }
        });
        let image_base = with_image.then(|| {
            // SAFETY: our layout, which has binding 2.
            unsafe { dbuf.get_descriptor_set_layout_binding_offset(set_layout, IMAGE_BINDING) }
        });
        let undo = |e: Error| {
            // SAFETY: made above, unused.
            unsafe { d.destroy_descriptor_set_layout(set_layout, None) };
            e
        };
        if layout_size < base + u64::from(slots) * stride {
            return Err(undo(Error::Unsupported(
                "the heap's layout is smaller than slots times the stride",
            )));
        }
        if slots != asked {
            let range = props.max_resource_descriptor_buffer_range;
            tracing::info!(
                asked,
                slots,
                layout_mb = layout_size >> 20,
                max_range_mb = range >> 20,
                "vk: the view heap grows for the bindless view table (VICTORY_VK_BINDLESS_VIEWS=1)"
            );
            eprintln!(
                "victory-vk: bindless view table: view heap {asked} -> {slots} slots, layout {} MB (device range limit {} MB)",
                layout_size >> 20,
                range >> 20
            );
            if layout_size > range {
                return Err(undo(Error::Unsupported(
                    "VICTORY_VK_BINDLESS_VIEWS=1: the grown view heap passes maxResourceDescriptorBufferRange",
                )));
            }
        }
        if texel_stride > WIDE_MAX as u64
            || texel_base.is_some_and(|t| layout_size < t + u64::from(slots) * texel_stride)
        {
            return Err(undo(Error::Unsupported(
                "the heap's texel array does not fit its layout",
            )));
        }
        if image_stride > WIDE_MAX as u64
            || image_base.is_some_and(|t| layout_size < t + u64::from(slots) * image_stride)
        {
            return Err(undo(Error::Unsupported(
                "the heap's image array does not fit its layout",
            )));
        }
        // B4: the card's program stores into binding 0 (through its device
        // address); only with the switch, so the default heap is as before.
        // The TLAS slot refresh (`accel_refresh_spv::GLSL`) stores into it too.
        let gpu_usage =
            if crate::desc::gpu::requested() || crate::desc::xlat::requested() || with_accel {
                vk::BufferUsageFlags::STORAGE_BUFFER
            } else {
                vk::BufferUsageFlags::empty()
            };
        // M9: in ReBAR card memory when it can be (`desc_heap_vram`): the
        // CPU only writes it (reads use the shadows).
        let (buf, vram) = heap_buffer(
            dev,
            layout_size.max(64),
            vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
                | vk::BufferUsageFlags::TRANSFER_DST
                | gpu_usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            "resource heap",
        )
        .map_err(|e| undo(buf_err(e)))?;
        // Every allocation is zero-filled before first use.
        // SAFETY: mapped, `buf.size` bytes, ours.
        unsafe { std::ptr::write_bytes(buf.mapped, 0, buf.size as usize) };
        let root_views = match RootViewSet::new(dev) {
            Ok(r) => r,
            Err(e) => {
                free_heap_buffer(dev, &buf, vram);
                return Err(undo(e));
            }
        };

        // Off NVIDIA the packing must hold for odd ranges too (12-16 audit).
        let strict = dev.props.vendor_id != crate::device::NVIDIA;
        let (fast_storage, s_sample) = FastBufDesc::probe(
            dbuf,
            vk::DescriptorType::STORAGE_BUFFER,
            sizes.storage,
            strict,
        );
        let (fast_uniform, u_sample) = FastBufDesc::probe(
            dbuf,
            vk::DescriptorType::UNIFORM_BUFFER,
            sizes.uniform,
            strict,
        );
        // Wave 28A: the root views' packing, verified for their addresses
        // and ranges (`RootViewFast::probe`).
        let mut root_views = root_views;
        root_views.layout.fast = fast_storage.and_then(|f| {
            RootViewFast::probe(
                dbuf,
                f,
                root_views.layout.desc_size,
                u64::from(dev.props.limits.max_storage_buffer_range),
            )
        });
        ROOT_VIEW_FAST.store(
            root_views.layout.fast.is_some(),
            std::sync::atomic::Ordering::Relaxed,
        );
        {
            static SAID: std::sync::Once = std::sync::Once::new();
            let fast = root_views.layout.fast;
            SAID.call_once(|| {
                let cover = fast.map(|f| f.coverage());
                tracing::info!(
                    verified = fast.is_some(),
                    coverage = ?cover,
                    "vk: root-view descriptor packing (W28A, VICTORY_VK_W28A_REC_OPT)"
                );
                eprintln!(
                    "victory-vk: W28A root-view descriptor packing: {}",
                    match cover {
                        Some((unaligned, max)) => format!(
                            "verified (unaligned addresses {unaligned}, ranges up to {max:#x})"
                        ),
                        None => "not verified: root views ask the driver".to_string(),
                    }
                );
            });
        }
        let mut heap = Heap {
            root_views,
            address: buf.address,
            buffer: buf.buffer,
            slots,
            stride,
            set_layout,
            buf,
            vram,
            base: base as usize,
            shadow: zeroed_atomics(slots as usize * 2),
            titles: zeroed_atomics(slots as usize * 2),
            nulls: [[0; 16]; 6],
            sizes,
            accel_size: if with_accel { accel_size } else { 0 },
            texel: texel_base.map(|t| (t as usize, texel_stride)),
            texel_shadow: zeroed_atomics(if with_texel { slots as usize * 2 } else { 0 }),
            image: image_base.map(|t| (t as usize, image_stride)),
            image_shadow: if with_image && wide_slots {
                image_shadow::ImageShadow::with_tail(slots, tail_words[2])
            } else if with_image {
                image_shadow::ImageShadow::new(slots, image_stride)
            } else {
                image_shadow::ImageShadow::empty()
            },
            // Wide slots: no direct packers (`write_storage_inline` and
            // `write_cbv_ssbo_inline` then refuse, and their callers ask
            // `write_buffer_fast`, which takes the wide path).
            fast_storage: fast_storage.filter(|_| !wide_slots),
            fast_uniform: fast_uniform.filter(|_| !wide_slots),
            gpu: None,
            tags: None,
            wide: wide_slots.then(|| {
                Box::new(wide::Wide::new(
                    slots,
                    tail_words,
                    with_texel,
                    forced.is_some(),
                ))
            }),
        };
        if wide_slots {
            heap.wide_nulls(dev);
            let w = heap
                .wide
                .as_deref()
                .map_or((0, [0; 3]), |w| (w.width, w.tw));
            tracing::info!(
                width = w.0,
                tail_words = ?w.1,
                forced = forced.is_some(),
                strides = ?(stride, texel_stride, image_stride),
                "vk: wide heap slots (AMD Blocker 1)"
            );
            eprintln!(
                "victory-vk: wide heap slots: {} B shadows (tail words {:?}), card strides {stride}/{texel_stride}/{image_stride} B (bindings 0/1/2){}",
                w.0,
                w.1,
                if forced.is_some() {
                    " [VICTORY_VK_FORCE_WIDE_DESC: sealed tails, checked at each heap store]"
                } else {
                    ""
                }
            );
        }
        // The TLAS slot refresh's program steps 16 bytes a slot: on a wide
        // card (binding 0 wider than that) it is not made, and a refresh is
        // refused (`record_refresh_accel`), as when it could not be made.
        if with_accel && stride == SLOT_BYTES {
            match AccelTags::new(dev, slots) {
                Ok(t) => heap.tags = Some(t),
                Err(e) => {
                    // No refresh: TLAS slots keep what the CPU wrote.
                    tracing::warn!(error = %e, "vk: no TLAS slot refresh (its tags or program)");
                    eprintln!("victory-vk: no TLAS slot refresh: {e}");
                }
            }
        }
        static PROBE_SAID: std::sync::Once = std::sync::Once::new();
        PROBE_SAID.call_once(|| {
            tracing::info!(
                fast_storage = ?fast_storage,
                fast_uniform = ?fast_uniform,
                s_sample = %format_args!("{s_sample:02x?}"),
                u_sample = %format_args!("{u_sample:02x?}"),
                "vk: fast buffer descriptor probe (VICTORY_VK_FAST_BUF_DESC)"
            );
            if crate::desc::cbv_vec4::align_probe() {
                ubo_samples(dbuf, sizes.uniform);
            }
        });
        for kind in NullKind::ALL {
            let mut tmp = [0u8; 16];
            heap.null_bytes(dev, kind, &mut tmp);
            heap.nulls[kind.index()] = tmp;
        }
        // Wide slots: the r1s / r1v / r1w fills below, through `wide`.
        let narrow = match heap.wide.as_deref() {
            Some(w) => {
                heap.fill_w(w, image_null_fill());
                false
            }
            None => true,
        };
        // r1s (runs 1120-1138, the device losses; the black composites): on
        // NVIDIA an image's null is ff ff ff ff then zeros, and zero bytes are
        // texture header 0, a real header. A slot nothing wrote (a title
        // record the mirror left, a table the title never filled) was read as
        // some image; robust buffer access did not help (1138). Every slot
        // starts as the image null instead: a buffer access through those
        // bytes is dropped too (vk_gpu_a_store_through_an_image_null_read_as_
        // a_buffer_is_dropped, both cards). `VICTORY_VK_IMAGE_NULL_FILL=0`
        // leaves zeros (the A/B).
        if narrow && image_null_fill() {
            let n = heap.nulls[NullKind::SampledImage.index()];
            if n != [0; 16] {
                for slot in 0..slots {
                    heap.store(slot, &n);
                }
            }
        }
        // r1v: the texel array starts as texel nulls (zero bytes on NVIDIA,
        // already there; another card's may not be).
        if narrow && heap.texel.is_some() {
            let n = heap.nulls[NullKind::UniformTexel.index()];
            if n != [0; 16] {
                for slot in 0..slots {
                    heap.store_texel(slot, &n);
                }
            }
        }
        // r1w: the image array starts as image nulls (always: zero bytes are
        // texture header 0 on NVIDIA).
        if heap.image.is_some() {
            if narrow {
                let n = heap.nulls[NullKind::SampledImage.index()];
                for slot in 0..slots {
                    heap.store_image(slot, &n);
                }
            }
            eprintln!(
                "victory-vk: the view heap has the image array (binding {IMAGE_BINDING}, VICTORY_VK_IMAGE_ARRAY); its shadow is {} ({} MiB, VICTORY_VK_IMAGE_SHADOW_NARROW)",
                if heap.image_shadow.is_narrow() {
                    "narrow, one u32 a slot".to_string()
                } else if heap.image_shadow.tail_words() > 0 {
                    format!(
                        "wide slots, two u64 and {} tail words a slot",
                        heap.image_shadow.tail_words()
                    )
                } else {
                    "wide, two u64 a slot".to_string()
                },
                heap.image_shadow.bytes() >> 20
            );
        }
        // r1s (runs 1137/1138: shaders read slots the mirror never wrote,
        // zero bytes): whether zero bytes are each kind's null on this card.
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            let nonzero: Vec<String> = NullKind::ALL
                .iter()
                .filter(|k| heap.nulls[k.index()] != [0; 16])
                .map(|k| format!("{k:?} {:02x?}", heap.nulls[k.index()]))
                .collect();
            eprintln!(
                "victory-vk: null descriptors that are not zero bytes on this card: {}",
                if nonzero.is_empty() {
                    "none".to_string()
                } else {
                    nonzero.join(", ")
                }
            );
        });
        super::tic_flush::register(dev, heap.address);
        Ok(heap)
    }

    /// The driver's null descriptor of `kind` (its first `out.len()` bytes:
    /// 16 for the 16-byte nulls, `WIDE_MAX` for a wide heap's).
    fn null_bytes(&self, dev: &Device, kind: NullKind, out: &mut [u8]) {
        let Some(dbuf) = dev.dbuf.as_ref() else {
            return;
        };
        // A null view (robustness2 nullDescriptor).
        let info = vk::DescriptorImageInfo::default()
            .image_view(vk::ImageView::null())
            .image_layout(if kind == NullKind::SampledImage {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            } else {
                vk::ImageLayout::GENERAL
            });
        let (data, size) = match kind {
            NullKind::SampledImage => (
                vk::DescriptorDataEXT {
                    p_sampled_image: &info,
                },
                self.sizes.sampled,
            ),
            NullKind::StorageImage => (
                vk::DescriptorDataEXT {
                    p_storage_image: &info,
                },
                self.sizes.storage_image,
            ),
            // A null pointer is the null descriptor of a buffer type.
            NullKind::UniformTexel => (
                vk::DescriptorDataEXT {
                    p_uniform_texel_buffer: std::ptr::null(),
                },
                self.sizes.uniform_texel,
            ),
            NullKind::StorageTexel => (
                vk::DescriptorDataEXT {
                    p_storage_texel_buffer: std::ptr::null(),
                },
                self.sizes.storage_texel,
            ),
            NullKind::Uniform => (
                vk::DescriptorDataEXT {
                    p_uniform_buffer: std::ptr::null(),
                },
                self.sizes.uniform,
            ),
            NullKind::Storage => (
                vk::DescriptorDataEXT {
                    p_storage_buffer: std::ptr::null(),
                },
                self.sizes.storage,
            ),
        };
        let get = vk::DescriptorGetInfoEXT::default()
            .ty(kind.descriptor_type())
            .data(data);
        let mut full = [0u8; WIDE_MAX];
        let size = size.min(WIDE_MAX);
        // SAFETY: valid get info (the image info above is alive here); `size`
        // is the driver's size for this type (at most `WIDE_MAX`, checked in
        // `new`); the 16-byte nulls of a wide heap keep its head.
        unsafe { dbuf.get_descriptor(&get, &mut full[..size]) };
        let n = size.min(out.len());
        out[..n].copy_from_slice(&full[..n]);
    }

    /// Stores 16 bytes into `slot`'s shadow and into the heap.
    #[inline]
    /// Wave 117: inline CBV-as-SSBO descriptor pack + store for the ultra-fast
    /// `sync_page_fast` CBV overwrite path (caller already verified `cbv_ssbo()`,
    /// `!was_image`, `!had_title`, and non-Section class).
    pub fn write_cbv_ssbo_inline(&self, slot: u32, address: u64, len: u64) -> bool {
        if slot >= self.slots || len == 0 || !cbv_ssbo() {
            return false;
        }
        // H19: on 16 bytes and whole rows for the shader's `uvec4` row loads.
        let (address, len) = crate::desc::cbv_vec4::cbv_range(address, len);
        let Some(packed) = self.fast_storage.and_then(|f| f.pack(address, len)) else {
            return false;
        };
        self.store(slot, &packed);
        true
    }

    #[inline]
    /// Wave F: inline storage buffer descriptor pack + store for `xlat_apply`'s
    /// unpinned non-image fast path (caller verified `address % 16 == 0`,
    /// `!was_image`, `!had_title`, and `pin.is_none()`).
    pub fn write_storage_inline(&self, slot: u32, address: u64, len: u64) -> bool {
        if slot >= self.slots || len == 0 {
            return false;
        }
        let Some(packed) = self.fast_storage.and_then(|f| f.pack(address, len)) else {
            return false;
        };
        self.store(slot, &packed);
        true
    }

    /// A hint: `slot`'s shadow line (four slots' 16 bytes) is wanted soon
    /// (the sync prefetches it ahead of the slots it is about to write; past
    /// the end, nothing). Never faults, changes nothing.
    #[inline(always)]
    pub fn prefetch_slot(&self, slot: u32) {
        #[cfg(target_arch = "x86_64")]
        if let Some(w) = self.shadow.get(slot as usize * 2) {
            // SAFETY: `prefetcht0` only hints the cache; it never faults.
            #[allow(unused_unsafe)]
            unsafe {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                    w.as_ptr().cast::<i8>().cast_const(),
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = slot;
    }

    /// vk-desc-micro-opt: [`Self::prefetch_slot`] of binding 1's shadow (the
    /// texel array's; nothing without it). Never faults, changes nothing.
    #[inline(always)]
    pub fn prefetch_texel_slot(&self, slot: u32) {
        #[cfg(target_arch = "x86_64")]
        if let Some(w) = self.texel_shadow.get(slot as usize * 2) {
            // SAFETY: `prefetcht0` only hints the cache; it never faults.
            #[allow(unused_unsafe)]
            unsafe {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                    w.as_ptr().cast::<i8>().cast_const(),
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = slot;
    }

    fn store(&self, slot: u32, bytes: &[u8; 16]) {
        debug_assert!(self.wide.is_none(), "a 16-byte store into a wide heap");
        self.untag(slot);
        let lo = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let hi = u64::from_le_bytes(bytes[8..].try_into().unwrap());
        let i = slot as usize * 2;
        // B4: a slot the card wrote (or will) is written in queue order
        // behind that write, or in place over a stale shadow.
        if let Some(g) = self.gpu.as_deref() {
            use crate::desc::gpu::CpuWrite;
            match g.core.cpu_write(slot, lo, hi) {
                CpuWrite::Plain => {}
                CpuWrite::Force => {
                    self.shadow[i].store(lo, Ordering::Relaxed);
                    self.shadow[i + 1].store(hi, Ordering::Relaxed);
                    self.store_heap(slot, lo, hi);
                    return;
                }
                CpuWrite::Routed => {
                    // What the slot will hold once the batch lands.
                    self.shadow[i].store(lo, Ordering::Relaxed);
                    self.shadow[i + 1].store(hi, Ordering::Relaxed);
                    return;
                }
            }
        }
        // The shadow always holds what the heap does (both start zeroed, and
        // every write goes through here, `copy` or `store_heap` with it): an
        // unchanged slot skips the write-combined heap memory.
        if self.shadow[i].load(Ordering::Relaxed) == lo
            && self.shadow[i + 1].load(Ordering::Relaxed) == hi
        {
            return;
        }
        self.shadow[i].store(lo, Ordering::Relaxed);
        self.shadow[i + 1].store(hi, Ordering::Relaxed);
        if !self.wc_defer(slot, false) {
            self.store_heap(slot, lo, hi);
        }
    }

    /// vk-desc-fast-wave8 / Wave H8d: whether this thread batches this heap's
    /// stores; if so `slot` (of binding 1 when `texel`, else 0) is listed for
    /// the batch's settle in a single TLS access with zero `RefCell` overhead.
    #[inline]
    fn wc_defer(&self, slot: u32, texel: bool) -> bool {
        let me = self as *const Heap as usize;
        WC_BATCH
            .try_with(|cell| {
                // SAFETY: thread-local; `settle_wc` never re-enters `WC_BATCH`.
                let b = unsafe { &mut *cell.get() };
                if b.heap != me {
                    return false;
                }
                if texel {
                    b.texel.push(slot);
                } else {
                    b.slots.push(slot);
                }
                if b.slots.len() + b.texel.len() + b.image.len() >= WC_BATCH_MAX {
                    self.settle_wc(b);
                }
                true
            })
            .unwrap_or(false)
    }

    /// The heap stores of this thread's batch: each listed slot's shadow
    /// value now, in list order, then a recheck after they are globally
    /// visible (the module notes above `WC_BATCH_MAX`). Binding 2's listed
    /// slots are stored under their shard locks (`ImageShadow::settle`; no
    /// recheck), after binding 0's and 1's.
    fn settle_wc(&self, b: &mut WcBatchState) {
        self.settle_wc_with(b, None);
    }

    /// Wave H14a: settles binding 0/1/2 heap stores and (when provided)
    /// `strides` stores together under a single `wc_sfence()` + `SeqCst`
    /// fence pair and a single `wc_count` update, cutting serializing fences
    /// in half on `WcBatch::drop`.
    fn settle_wc_with(&self, b: &mut WcBatchState, strides_tbl: Option<&StridesTable>) {
        if let Some(w) = self.wide.as_deref() {
            return self.settle_wc_w(w, b, strides_tbl);
        }
        let has_heap = !b.slots.is_empty() || !b.texel.is_empty() || !b.image.is_empty();
        let has_strides = strides_tbl.is_some() && !b.strides.is_empty();
        if !has_heap && !has_strides {
            return;
        }
        // This thread's earlier write-combined stores (an image store, a
        // store made at once) go out before the batch's.
        wc_sfence();
        let WcBatchState {
            slots,
            texel,
            stored,
            image,
            strides,
            strides_stored,
            ..
        } = b;
        const TEXEL: u32 = 1 << 31;
        stored.clear();
        for &s in slots.iter() {
            let i = s as usize * 2;
            let lo = self.shadow[i].load(Ordering::Relaxed);
            let hi = self.shadow[i + 1].load(Ordering::Relaxed);
            self.store_heap(s, lo, hi);
            stored.push((s, lo, hi));
        }
        let n0 = stored.len();
        if let Some((base, stride)) = self.texel {
            for &s in texel.iter() {
                let i = s as usize * 2;
                let lo = self.texel_shadow[i].load(Ordering::Relaxed);
                let hi = self.texel_shadow[i + 1].load(Ordering::Relaxed);
                self.store_texel_heap(base, stride, s, lo, hi);
                stored.push((s | TEXEL, lo, hi));
            }
        }
        if let Some(t) = strides_tbl
            && !strides.is_empty()
        {
            t.write_wc_entries(strides, strides_stored);
        } else {
            strides_stored.clear();
        }
        // vk-xlat2-1200cyc: binding 2's, under the shard locks (whose
        // unlocks drain them, and binding 0's and 1's before them).
        if let Some((base, stride)) = self.image {
            self.image_shadow.settle(image, |s, lo, hi| {
                self.store_texel_heap(base, stride, s, lo, hi)
            });
        } else {
            image.clear();
        }
        // The recheck: after the stores are globally visible (`mfence`), a
        // slot whose shadow moved on is stored again, until a pass stores
        // nothing (a store made by a pass could land after another writer's).
        // Wave H10d: read-only branchless fast scan on the 99.9999% case
        // where zero slots changed during the batch (~48M/10s, 0 retries).
        let first_heap = stored.len();
        let first_strides = strides_stored.len();
        let mut again = 0usize;
        if first_heap != 0 || first_strides != 0 {
            std::sync::atomic::fence(Ordering::SeqCst);
            if first_heap != 0 {
                let mut any_changed = false;
                for &(s, lo, hi) in &stored[..n0] {
                    let i = s as usize * 2;
                    if self.shadow[i].load(Ordering::Relaxed) != lo
                        || self.shadow[i + 1].load(Ordering::Relaxed) != hi
                    {
                        any_changed = true;
                        break;
                    }
                }
                if !any_changed && n0 < first_heap {
                    for &(tagged, lo, hi) in &stored[n0..] {
                        let i = (tagged & !TEXEL) as usize * 2;
                        if self.texel_shadow[i].load(Ordering::Relaxed) != lo
                            || self.texel_shadow[i + 1].load(Ordering::Relaxed) != hi
                        {
                            any_changed = true;
                            break;
                        }
                    }
                }
                if any_changed {
                    for pass in 0..64 {
                        if pass > 0 {
                            std::sync::atomic::fence(Ordering::SeqCst);
                        }
                        stored.retain_mut(|(tagged, lo, hi)| {
                            let s = *tagged & !TEXEL;
                            let i = s as usize * 2;
                            let sh = if *tagged & TEXEL == 0 {
                                &self.shadow
                            } else {
                                &self.texel_shadow
                            };
                            let now = (
                                sh[i].load(Ordering::Relaxed),
                                sh[i + 1].load(Ordering::Relaxed),
                            );
                            if now == (*lo, *hi) {
                                return false;
                            }
                            if *tagged & TEXEL == 0 {
                                self.store_heap(s, now.0, now.1);
                            } else if let Some((base, stride)) = self.texel {
                                self.store_texel_heap(base, stride, s, now.0, now.1);
                            }
                            (*lo, *hi) = now;
                            true
                        });
                        if stored.is_empty() {
                            break;
                        }
                        again += stored.len();
                    }
                    if !stored.is_empty() {
                        wc_sfence();
                    }
                }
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
        stored.clear();
        if strides_tbl.is_some() {
            strides.clear();
            strides_stored.clear();
        }
    }

    /// vk-desc-fast-wave8: until the guard drops, this thread's stores of
    /// this heap's binding 0 and binding 1 write the shadows at once and the
    /// heap at the guard's drop (in slot order, one fence pair), instead of
    /// a partial write-combined line drained by the next locked instruction
    /// every slot. The sync holds one per page. Inert with B4 (the card
    /// writes binding 0; its shadow is not the heap's), with
    /// `VICTORY_VK_DESC_WC_BATCH=0`, or inside another batch of this thread
    /// (the outer one settles).
    pub fn wc_batch(&self) -> WcBatch<'_> {
        self.wc_batch_with(None)
    }

    /// [`Self::wc_batch`], batching `strides`' stores too (its table's
    /// mapping is write-combined as the heap's: [`StridesTable::set`]).
    pub fn wc_batch_with<'a>(&'a self, strides: Option<&'a StridesTable>) -> WcBatch<'a> {
        let me = self as *const Heap as usize;
        let (on, strides) = if self.gpu.is_none() && wc_batch_allowed() {
            WC_BATCH
                .try_with(|cell| {
                    // SAFETY: thread-local, non-reentrant field updates.
                    let b = unsafe { &mut *cell.get() };
                    if b.heap != 0 {
                        return (false, None);
                    }
                    b.heap = me;
                    let s = strides.filter(|t| {
                        if b.strides_ptr != 0 {
                            return false;
                        }
                        b.strides_ptr = *t as *const StridesTable as usize;
                        true
                    });
                    (true, s)
                })
                .unwrap_or((false, None))
        } else {
            (false, None)
        };
        WcBatch {
            heap: self,
            on,
            strides,
        }
    }

    /// Before any CPU store of `slot`: its tag goes, and the clear reaches the
    /// card ahead of the store (a TLAS refresh recorded earlier must not see
    /// the store's bytes with the tag still set: `accel_refresh_spv::GLSL`).
    ///
    /// Every store of binding 0 comes here first ([`Heap::store`], which
    /// `write_buffer_fast`, `write_cbv_ssbo_inline`, `write_image_fast`,
    /// `write_null_fast` and `write_accel` use, and [`Heap::copy_slots`]),
    /// before the slot's shadow changes. A store the thread's
    /// write-combined batch defers reaches the heap at the settle, later
    /// still, so the cleared tag (drained by the `mfence` here) is ahead of
    /// it on the card as well.
    #[inline]
    fn untag(&self, slot: u32) {
        let Some(t) = &self.tags else {
            return;
        };
        // Wave 31 + Wave H8d: a slot never tagged has a 0 in `ever_coarse`
        // (~304 B L1-resident) and `ever` (152 KiB). Skip TLS `w31_count` in
        // non-diagnostic release builds so every `Heap::store` avoids a TLS guard.
        if w31() {
            let ever = ever_has(&t.ever, &t.ever_coarse, slot);
            #[cfg(test)]
            w31_count(!ever);
            if !ever {
                return;
            }
        }
        let m = &t.mirror[slot as usize];
        if m.load(Ordering::Relaxed) == 0 {
            return;
        }
        m.store(0, Ordering::Relaxed);
        t.word(slot).store(0, Ordering::Relaxed);
        // The write-combined clear is drained before the slot's store.
        std::sync::atomic::fence(Ordering::SeqCst);
        TAG_COUNTS[2].fetch_add(1, Ordering::Relaxed);
    }

    /// After the CPU stored an acceleration-structure descriptor into `slot`
    /// (its shadow): the slot names the structure tagged `tag` (0: none).
    ///
    /// The tag is set only after the slot's bytes are in the heap and drained
    /// ahead of it: a refresh that sees the tag must see the structure's
    /// bytes as `seen`, never the bytes the slot held before (an image's,
    /// which the refresh's compare-and-swap would otherwise replace with the
    /// TLAS address while the CPU's store is still on its way). So the
    /// shadow's bytes are stored here at once, even when this thread's
    /// write-combined batch ([`Heap::wc_batch`]) has the slot listed (its
    /// settle stores the same bytes again), and an `sfence` orders that
    /// write-combined store before the tag's (two write-combined stores to
    /// different lines may otherwise reach the card in either order).
    /// With B4 (`VICTORY_VK_GPU_DESC=1`) the card writes binding 0 in queue
    /// order; the tag only follows the CPU's request.
    #[inline]
    fn tag(&self, slot: u32, tag: u32) {
        let Some(t) = &self.tags else {
            return;
        };
        let m = &t.mirror[slot as usize];
        if m.load(Ordering::Relaxed) == tag {
            return;
        }
        if tag != 0 {
            // Wave 31 + Wave H8d: the slot's `ever` and `ever_coarse` bits
            // before its mirror holds a tag.
            ever_mark(&t.ever, &t.ever_coarse, slot);
            if let Some(w) = self.wide.as_deref() {
                self.tag_store_w(w, slot);
            } else if self.gpu.is_none() {
                let i = slot as usize * 2;
                let lo = self.shadow[i].load(Ordering::Relaxed);
                let hi = self.shadow[i + 1].load(Ordering::Relaxed);
                self.store_heap(slot, lo, hi);
            }
            wc_sfence();
        }
        m.store(tag, Ordering::Relaxed);
        t.word(slot).store(tag, Ordering::Relaxed);
        TAG_COUNTS[usize::from(tag == 0)].fetch_add(1, Ordering::Relaxed);
    }

    /// `slot`'s 16 bytes as the card has them (binding 0). Tests.
    #[cfg(test)]
    fn card_slot(&self, slot: u32) -> [u8; 16] {
        let mut b = [0u8; 16];
        // SAFETY: `slot < slots`; a plain copy out of the mapped heap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.buf
                    .mapped
                    .add(self.base + slot as usize * self.stride as usize),
                b.as_mut_ptr(),
                (self.stride as usize).min(16),
            )
        };
        b
    }

    /// The acceleration structure `slot` names (its tag; 0: none). Tests.
    pub fn accel_tag(&self, slot: u32) -> u32 {
        self.tags
            .as_ref()
            .and_then(|t| t.mirror.get(slot as usize))
            .map_or(0, |m| m.load(Ordering::Relaxed))
    }

    /// Writes a slot's two words to the heap's memory (only).
    #[inline]
    fn store_heap(&self, slot: u32, lo: u64, hi: u64) {
        let at = self.base + slot as usize * self.stride as usize;
        // SAFETY: `slot < slots` (callers check), and the layout is at least
        // `base + slots * stride` bytes, inside the mapped buffer; the
        // mapping is 16-aligned and `stride` is a whole number of bytes.
        // Title threads write disjoint slots; the stores are atomic words.
        unsafe {
            let p = self.buf.mapped.add(at);
            if self.stride == SLOT_BYTES {
                AtomicU64::from_ptr(p.cast::<u64>()).store(lo, Ordering::Relaxed);
                AtomicU64::from_ptr(p.add(8).cast::<u64>()).store(hi, Ordering::Relaxed);
            } else {
                let mut b = [0u8; 16];
                b[..8].copy_from_slice(&lo.to_le_bytes());
                b[8..].copy_from_slice(&hi.to_le_bytes());
                std::ptr::copy_nonoverlapping(b.as_ptr(), p, self.stride as usize);
            }
        }
    }

    /// Stores 16 bytes into `slot` of the texel array (shadow and heap); a
    /// heap without one ignores it.
    #[inline]
    fn store_texel(&self, slot: u32, bytes: &[u8; 16]) {
        debug_assert!(self.wide.is_none(), "a 16-byte store into a wide heap");
        let Some((base, stride)) = self.texel else {
            return;
        };
        let lo = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let hi = u64::from_le_bytes(bytes[8..].try_into().unwrap());
        let i = slot as usize * 2;
        // V3 (true Architecture A): a slot whose binding 1 the card wrote (or
        // will) is written in queue order behind that write, or in place over
        // a stale shadow.
        if let Some(g) = self.gpu.as_deref() {
            use crate::desc::gpu::CpuWrite;
            match g.core.cpu_write_texel(slot, lo, hi) {
                CpuWrite::Plain => {}
                CpuWrite::Force => {
                    self.texel_shadow[i].store(lo, Ordering::Relaxed);
                    self.texel_shadow[i + 1].store(hi, Ordering::Relaxed);
                    self.store_texel_heap(base, stride, slot, lo, hi);
                    return;
                }
                CpuWrite::Routed => {
                    // What the slot will hold once the batch lands.
                    self.texel_shadow[i].store(lo, Ordering::Relaxed);
                    self.texel_shadow[i + 1].store(hi, Ordering::Relaxed);
                    return;
                }
            }
        }
        if self.texel_shadow[i].load(Ordering::Relaxed) == lo
            && self.texel_shadow[i + 1].load(Ordering::Relaxed) == hi
        {
            return;
        }
        self.texel_shadow[i].store(lo, Ordering::Relaxed);
        self.texel_shadow[i + 1].store(hi, Ordering::Relaxed);
        if !self.wc_defer(slot, true) {
            self.store_texel_heap(base, stride, slot, lo, hi);
        }
    }

    /// Stores 16 bytes into `slot` of the image array (shadow and heap); a
    /// heap without one ignores it. Serialized per shard so `image_shadow` and
    /// the write-combined GPU buffer `buf.mapped` can never diverge.
    #[inline]
    fn store_image(&self, slot: u32, bytes: &[u8; 16]) {
        let lo = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let hi = u64::from_le_bytes(bytes[8..].try_into().unwrap());
        self.store_image_words(slot, lo, hi);
    }

    /// [`Self::store_image`] of a slot's two words (`image_shadow` decides
    /// whether it changed and runs the WC store under its shard lock).
    #[inline]
    fn store_image_words(&self, slot: u32, lo: u64, hi: u64) {
        debug_assert!(self.wide.is_none(), "a 16-byte store into a wide heap");
        let Some((base, stride)) = self.image else {
            return;
        };
        // V4 (true Architecture A): a slot whose binding 2 the card may write
        // (an image it holds, a drop or an IMG op pending) is written behind
        // the card's writes, whatever the shadow says.
        if let Some(g) = self.gpu.as_deref() {
            use crate::desc::gpu::CpuWrite;
            match g.core.cpu_write_image(slot, lo, hi) {
                CpuWrite::Plain => {}
                CpuWrite::Force => {
                    self.image_shadow.force(slot, lo, hi, |lo, hi| {
                        self.store_texel_heap(base, stride, slot, lo, hi)
                    });
                    return;
                }
                CpuWrite::Routed => {
                    // What the slot will hold once the batch lands.
                    self.image_shadow.set_shadow(slot, lo, hi);
                    return;
                }
            }
        }
        // vk-xlat2-1200cyc / Wave H8d: under an `image_defer` guard, inside this
        // heap's batch: single TLS lookup for both `images` and `heap`.
        let me = self as *const Heap as usize;
        let defer = WC_BATCH
            .try_with(|cell| {
                // SAFETY: thread-local field reads only.
                let b = unsafe { &*cell.get() };
                b.images && b.heap == me
            })
            .unwrap_or(false);
        if defer {
            if self.image_shadow.store_shadow(slot, lo, hi) {
                let _ = WC_BATCH.try_with(|cell| {
                    // SAFETY: thread-local; `settle_wc` never re-enters `WC_BATCH`.
                    let b = unsafe { &mut *cell.get() };
                    b.image.push(slot);
                    if b.slots.len() + b.texel.len() + b.image.len() >= WC_BATCH_MAX {
                        self.settle_wc(b);
                    }
                });
            }
            return;
        }
        self.image_shadow.store(slot, lo, hi, |lo, hi| {
            self.store_texel_heap(base, stride, slot, lo, hi)
        });
    }

    /// The image null into `slot` of the image array (a slot that now holds
    /// no image).
    #[inline]
    fn clear_image(&self, slot: u32) {
        if self.image.is_some() {
            self.store_image(slot, &self.nulls[NullKind::SampledImage.index()]);
        }
    }

    /// Ensures `slot` of the image array (binding 2) holds the image null.
    #[inline]
    pub fn clear_image_slot(&self, slot: u32) {
        if let Some(w) = self.wide.as_deref() {
            return self.clear_image_slot_w(w, slot);
        }
        if slot < self.slots {
            self.clear_image(slot);
        }
    }

    /// Diagnostic (`VICTORY_VK_AUDIT_RETIRE=1`): scans `image_shadow` for any
    /// slot still matching any descriptor in `targets`, returning matching slots.
    pub fn find_image_descriptors(&self, targets: &[crate::desc::DescBytes]) -> Vec<u32> {
        if self.image.is_none() || targets.is_empty() {
            return Vec::new();
        }
        let needles: Vec<(u64, u64)> = targets
            .iter()
            .map(|d| {
                // A wide slot's descriptor: its head (the shadow's two words;
                // the tails are not compared, a diagnostic).
                let s = &d.as_slice()[..d.as_slice().len().min(16)];
                let mut tmp = [0u8; 16];
                tmp[..s.len()].copy_from_slice(s);
                let lo = u64::from_le_bytes(tmp[..8].try_into().unwrap());
                let hi = u64::from_le_bytes(tmp[8..].try_into().unwrap());
                (lo, hi)
            })
            .collect();
        self.image_shadow.find(&needles)
    }

    /// Whether this heap has the image array ([`IMAGE_BINDING`]).
    pub fn has_image_array(&self) -> bool {
        self.image.is_some()
    }

    /// The image array's bytes at `slot` (the bindless checker); `None`
    /// without the array or past the end.
    pub fn image_slot_bytes(&self, slot: u32) -> Option<[u8; 16]> {
        self.image?;
        // V4: a slot whose binding 2 the card may have written: the heap.
        if slot < self.slots && self.gpu.as_deref().is_some_and(|g| g.core.owned(slot)) {
            return self.image_heap_bytes(slot);
        }
        self.image_shadow.slot_bytes(slot)
    }

    /// V4: the image array's bytes at `slot` as the card reads them (the
    /// mapped heap: an uncached read; checks and tests only); zeros past its
    /// stride. `None` without the array or past the end.
    pub fn image_heap_bytes(&self, slot: u32) -> Option<[u8; 16]> {
        let (base, stride) = self.image?;
        if slot >= self.slots || stride > 16 {
            return None;
        }
        // SAFETY: inside the mapped buffer (`store_texel_heap`'s bounds).
        Some(unsafe {
            read_mapped(
                self.buf.mapped.add(base + slot as usize * stride as usize),
                stride as usize,
            )
        })
    }

    /// V4: the image null as binding 2 holds it (its first stride bytes
    /// matter).
    pub fn image_null_bytes(&self) -> [u8; 16] {
        self.nulls[NullKind::SampledImage.index()]
    }

    /// Diagnostic (`VICTORY_VK_SLOT_AUDIT`): the image array's `slot` as the
    /// card reads it (the mapped heap, not the shadow), its first `stride`
    /// bytes (at most 8) as a word; `None` without the array or past the end.
    /// An uncached read of write-combined memory: slow, never on a hot path.
    pub fn image_slot_mapped(&self, slot: u32) -> Option<u64> {
        let (base, stride) = self.image?;
        if slot >= self.slots {
            return None;
        }
        let at = base + slot as usize * stride as usize;
        // SAFETY: `slot < slots`, and the binding holds `slots * stride`
        // bytes from `base` inside the mapped buffer (checked in `new`).
        let v = unsafe {
            let p = self.buf.mapped.add(at);
            match stride {
                4 => u64::from(p.cast::<u32>().read_volatile()),
                s if s >= 8 => p.cast::<u64>().read_unaligned(),
                s => {
                    let mut b = [0u8; 8];
                    std::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), s as usize);
                    u64::from_le_bytes(b)
                }
            }
        };
        Some(v)
    }

    /// Diagnostic (`VICTORY_VK_SLOT_AUDIT`): the image array's shadow of
    /// `slot` reduced as [`Self::image_slot_mapped`] reads the heap.
    pub fn image_slot_shadow_word(&self, slot: u32) -> Option<u64> {
        let (_, stride) = self.image?;
        let b = self.image_shadow.slot_bytes(slot)?;
        Some(word_of(&b, stride))
    }

    /// Diagnostic (`VICTORY_VK_SLOT_AUDIT`): the image array's stride and
    /// its two nulls (sampled, storage) as words ([`Self::image_slot_mapped`]).
    pub fn image_array_words(&self) -> Option<(u64, [u64; 2])> {
        let (_, stride) = self.image?;
        Some((
            stride,
            [
                word_of(&self.nulls[NullKind::SampledImage.index()], stride),
                word_of(&self.nulls[NullKind::StorageImage.index()], stride),
            ],
        ))
    }

    /// Writes a side-array slot's two words (binding 1 or 2) to the heap's
    /// memory (only).
    #[inline]
    fn store_texel_heap(&self, base: usize, stride: u64, slot: u32, lo: u64, hi: u64) {
        let at = base + slot as usize * stride as usize;
        // SAFETY: `slot < slots` (callers check), and the layout holds the
        // binding's `slots * stride` bytes from `base` (checked in `new`),
        // inside the mapped buffer. vk-desc-sync-opt (uProf 1737:
        // `store_image` IPC 0.53, misaligned-access heavy): the driver's
        // descriptor sizes (4 for images on NVIDIA, 16 for texels) are
        // single stores of the slot's first `stride` bytes (little-endian,
        // as the copy wrote them), not a `memcpy` call of a run-time length.
        unsafe {
            let p = self.buf.mapped.add(at);
            match stride {
                4 => p.cast::<u32>().write_unaligned(lo as u32),
                8 => p.cast::<u64>().write_unaligned(lo),
                16 => {
                    p.cast::<u64>().write_unaligned(lo);
                    p.add(8).cast::<u64>().write_unaligned(hi);
                }
                _ => {
                    let mut b = [0u8; 16];
                    b[..8].copy_from_slice(&lo.to_le_bytes());
                    b[8..].copy_from_slice(&hi.to_le_bytes());
                    std::ptr::copy_nonoverlapping(b.as_ptr(), p, stride as usize)
                }
            }
        };
    }

    /// The texel descriptor bytes of `address`/`len`/`format` (a null of the
    /// kind for an empty range or no format).
    fn texel_bytes(
        &self,
        dbuf: &ash::ext::descriptor_buffer::Device,
        address: vk::DeviceAddress,
        len: u64,
        format: vk::Format,
        writable: bool,
    ) -> [u8; 16] {
        if len == 0 || format == vk::Format::UNDEFINED {
            let kind = if writable {
                NullKind::StorageTexel
            } else {
                NullKind::UniformTexel
            };
            return self.nulls[kind.index()];
        }
        // Wave 19B: per-thread 256-entry direct-mapped cache (~10 KiB, L1-resident)
        // for `(address, len, format_raw, writable)` -> descriptor bytes, avoiding
        // repeated `vkGetDescriptorEXT` driver calls for hot typed buffer views.
        let key = (
            address,
            len,
            (format.as_raw() as u64) << 1 | u64::from(writable),
        );
        let idx = ((address >> 4) ^ (len >> 4) ^ key.2.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            as usize
            & 255;
        thread_local! {
            static TEXEL_CACHE: std::cell::RefCell<Box<[((u64, u64, u64), [u8; 16])]>> =
                std::cell::RefCell::new(vec![((0, 0, 0), [0u8; 16]); 256].into_boxed_slice());
        }
        let cached = TEXEL_CACHE
            .try_with(|c| {
                let e = c.borrow()[idx];
                (e.0 == key).then_some(e.1)
            })
            .ok()
            .flatten();
        if let Some(hit) = cached {
            return hit;
        }
        let mut tmp = [0u8; 16];
        let info = vk::DescriptorAddressInfoEXT::default()
            .address(address)
            .range(len)
            .format(format);
        if writable {
            let get = vk::DescriptorGetInfoEXT::default()
                .ty(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                .data(vk::DescriptorDataEXT {
                    p_storage_texel_buffer: &info,
                });
            // SAFETY: valid get info; the slice is the driver's size, at most 16.
            unsafe { dbuf.get_descriptor(&get, &mut tmp[..self.sizes.storage_texel]) };
        } else {
            let get = vk::DescriptorGetInfoEXT::default()
                .ty(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                .data(vk::DescriptorDataEXT {
                    p_uniform_texel_buffer: &info,
                });
            // SAFETY: as above.
            unsafe { dbuf.get_descriptor(&get, &mut tmp[..self.sizes.uniform_texel]) };
        }
        let _ = TEXEL_CACHE.try_with(|c| {
            c.borrow_mut()[idx] = (key, tmp);
        });
        tmp
    }

    /// Whether this heap has the texel array ([`TEXEL_BINDING`]).
    pub fn has_texel_array(&self) -> bool {
        self.texel.is_some()
    }

    /// r1v: `slot` of the texel array: a texel descriptor of `d` (a
    /// [`BufferDesc::Texel`]), or a texel null for `None` or any other desc.
    /// A heap without the array does nothing. `Exhausted` past the end.
    pub fn write_texel(&self, dev: &Device, slot: u32, d: Option<&BufferDesc>) -> Result<()> {
        if let Some(w) = self.wide.as_deref() {
            return self.write_texel_w(w, dev, slot, d);
        }
        self.check(slot)?;
        if self.texel.is_none() {
            return Ok(());
        }
        let bytes = match d {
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
                self.texel_bytes(dbuf, address, len, format, writable)
            }
            _ => self.nulls[NullKind::UniformTexel.index()],
        };
        self.store_texel(slot, &bytes);
        Ok(())
    }

    /// V3 (true Architecture A's dictionary): the texel descriptor bytes the
    /// CPU path writes in binding 1 for a typed view of `len` bytes at card
    /// `address` (a texel null for an empty range); `None` without the texel
    /// array or descriptor buffers.
    pub fn texel_desc_bytes(
        &self,
        dev: &Device,
        address: vk::DeviceAddress,
        len: u64,
        format: vk::Format,
        writable: bool,
    ) -> Option<[u8; 16]> {
        self.texel?;
        let dbuf = dev.dbuf.as_ref()?;
        Some(self.texel_bytes(dbuf, address, len, format, writable))
    }

    /// The texel null binding 1 holds for a slot with no typed view
    /// (`write_texel`'s `None`).
    pub fn texel_null_bytes(&self) -> [u8; 16] {
        self.nulls[NullKind::UniformTexel.index()]
    }

    /// Binding 1's bytes at `slot` as the heap's memory holds them (the
    /// first `stride` bytes; the card may have written them: VERIFY and
    /// tests; slow on write-combined memory). `None` without the array or
    /// past the end.
    pub fn texel_heap_bytes(&self, slot: u32) -> Option<[u8; 16]> {
        let (base, stride) = self.texel?;
        if slot >= self.slots || stride > 16 {
            return None;
        }
        // SAFETY: inside the mapped buffer (`store_texel_heap`'s bounds).
        Some(unsafe {
            read_mapped(
                self.buf.mapped.add(base + slot as usize * stride as usize),
                stride as usize,
            )
        })
    }

    /// The texel array's bytes at `slot` (tests, the fault note); `None`
    /// without the array or past the end.
    pub fn texel_slot_bytes(&self, slot: u32) -> Option<[u8; 16]> {
        self.texel?;
        // V3: a slot whose binding 1 the card may have written: the heap.
        if slot < self.slots && self.gpu.as_deref().is_some_and(|g| g.core.owned(slot)) {
            return self.texel_heap_bytes(slot);
        }
        let i = (slot as usize).checked_mul(2)?;
        let lo = self.texel_shadow.get(i)?.load(Ordering::Relaxed);
        let hi = self.texel_shadow.get(i + 1)?.load(Ordering::Relaxed);
        let mut b = [0u8; 16];
        b[..8].copy_from_slice(&lo.to_le_bytes());
        b[8..].copy_from_slice(&hi.to_le_bytes());
        Some(b)
    }

    /// Replaces `slot`'s title range, returning the old one.
    /// Wave H7b: short-circuit before `swap` (`LOCK XCHG`) when the slot already
    /// holds `(s, e)` (both `(0,0) -> (0,0)` and same-range Class B overwrites).
    #[inline]
    fn swap_title(&self, slot: u32, new: Option<victory_mem::Range>) -> Option<victory_mem::Range> {
        let i = slot as usize * 2;
        let (s, e) = new.map_or((0, 0), |r| (r.start, r.end));
        let cur_e = self.titles[i + 1].load(Ordering::Relaxed);
        let cur_s = self.titles[i].load(Ordering::Relaxed);
        if cur_e == e && cur_s == s {
            return (cur_e != 0).then_some(victory_mem::Range {
                start: cur_s,
                end: cur_e,
            });
        }
        let end = self.titles[i + 1].swap(e, Ordering::Relaxed);
        let start = self.titles[i].swap(s, Ordering::Relaxed);
        (end != 0).then_some(victory_mem::Range { start, end })
    }

    fn check(&self, slot: u32) -> Result<()> {
        if slot < self.slots {
            Ok(())
        } else {
            Err(Error::Exhausted("descriptor heap slots"))
        }
    }

    /// A buffer descriptor into `slot`; `title` is the title range it views
    /// (for class B pinning). Returns the title range the slot held before.
    /// `Exhausted` past the end (R11).
    pub fn write_buffer(
        &self,
        dev: &Device,
        slot: u32,
        d: &BufferDesc,
        title: Option<victory_mem::Range>,
    ) -> Result<Option<victory_mem::Range>> {
        self.write_buffer_fast(dev, slot, d, title, true, true)
    }

    /// Wave 9: fast path for descriptor sync where the caller already knows
    /// whether the slot previously held an image (`was_image`) or a pinned
    /// Class B title range (`had_title`). Skipping `clear_image` and
    /// `swap_title` when false avoids touching two 16 MiB shadow arrays per
    /// buffer descriptor write (keeping the hot working set inside L3 cache).
    pub fn write_buffer_fast(
        &self,
        dev: &Device,
        slot: u32,
        d: &BufferDesc,
        title: Option<victory_mem::Range>,
        was_image: bool,
        had_title: bool,
    ) -> Result<Option<victory_mem::Range>> {
        if let Some(w) = self.wide.as_deref() {
            return self.write_buffer_w(w, dev, slot, d, title, was_image, had_title);
        }
        self.check(slot)?;
        let dbuf = dev
            .dbuf
            .as_ref()
            .ok_or(Error::Unsupported("VK_EXT_descriptor_buffer"))?;
        let mut tmp = [0u8; 16];
        match *d {
            BufferDesc::Cbv { address, len } if len > 0 && cbv_ssbo() => {
                // H19: on 16 bytes and whole rows for the shader's `uvec4` row loads.
                let (address, len) = crate::desc::cbv_vec4::cbv_range(address, len);
                if let Some(packed) = self.fast_storage.and_then(|f| f.pack(address, len)) {
                    tmp = packed;
                } else {
                    let info = vk::DescriptorAddressInfoEXT::default()
                        .address(address)
                        .range(len);
                    let get = vk::DescriptorGetInfoEXT::default()
                        .ty(vk::DescriptorType::STORAGE_BUFFER)
                        .data(vk::DescriptorDataEXT {
                            p_storage_buffer: &info,
                        });
                    // SAFETY: valid get info; the slice is the driver's size, at most 16.
                    unsafe { dbuf.get_descriptor(&get, &mut tmp[..self.sizes.storage]) };
                }
            }
            BufferDesc::Cbv { .. } if cbv_ssbo() => tmp = self.nulls[NullKind::Storage.index()],
            BufferDesc::Cbv { address, len } if len > 0 => {
                if let Some(packed) = self.fast_uniform.and_then(|f| f.pack(address, len)) {
                    tmp = packed;
                } else {
                    let info = vk::DescriptorAddressInfoEXT::default()
                        .address(address)
                        .range(len);
                    let get = vk::DescriptorGetInfoEXT::default()
                        .ty(vk::DescriptorType::UNIFORM_BUFFER)
                        .data(vk::DescriptorDataEXT {
                            p_uniform_buffer: &info,
                        });
                    // SAFETY: valid get info; the slice is the driver's size, at most 16.
                    unsafe { dbuf.get_descriptor(&get, &mut tmp[..self.sizes.uniform]) };
                }
            }
            BufferDesc::Cbv { .. } => tmp = self.nulls[NullKind::Uniform.index()],
            BufferDesc::Storage {
                address,
                len,
                writable,
            } if len > 0 => {
                if address % 16 != 0 {
                    let i = usize::from(writable);
                    thread_local! {
                        static MISALIGN_LOCAL: std::cell::Cell<[u32; 2]> = const { std::cell::Cell::new([0, 0]) };
                    }
                    let flushed = MISALIGN_LOCAL
                        .try_with(|c| {
                            let mut v = c.get();
                            v[i] += 1;
                            if v[i] >= 256 {
                                let delta = u64::from(v[i]);
                                v[i] = 0;
                                c.set(v);
                                Some(
                                    MISALIGNED_SSBO[i]
                                        .fetch_add(delta, std::sync::atomic::Ordering::Relaxed),
                                )
                            } else {
                                c.set(v);
                                None
                            }
                        })
                        .ok()
                        .flatten();
                    if matches!(flushed, Some(n) if n < 8) {
                        tracing::warn!(
                            slot,
                            address = format_args!("{address:#x}"),
                            len,
                            writable,
                            "vk heap: a storage buffer descriptor below minStorageBufferOffsetAlignment (16)"
                        );
                    }
                }
                if let Some(packed) = self.fast_storage.and_then(|f| f.pack(address, len)) {
                    tmp = packed;
                } else {
                    let info = vk::DescriptorAddressInfoEXT::default()
                        .address(address)
                        .range(len);
                    let get = vk::DescriptorGetInfoEXT::default()
                        .ty(vk::DescriptorType::STORAGE_BUFFER)
                        .data(vk::DescriptorDataEXT {
                            p_storage_buffer: &info,
                        });
                    // SAFETY: as above.
                    unsafe { dbuf.get_descriptor(&get, &mut tmp[..self.sizes.storage]) };
                }
            }
            BufferDesc::Storage { .. } => tmp = self.nulls[NullKind::Storage.index()],
            BufferDesc::Texel {
                address,
                len,
                format,
                writable,
            } => tmp = self.texel_bytes(dbuf, address, len, format, writable),
        }
        self.store(slot, &tmp);
        if was_image {
            self.clear_image(slot);
        }
        let old = if title.is_some() || had_title {
            self.swap_title(slot, title)
        } else {
            None
        };
        Ok(old)
    }

    /// An image view's descriptor into `slot` (bytes cached by `ViewCache`,
    /// so a repeat is a 16-byte store, no driver call). Returns the title
    /// range the slot held before.
    pub fn write_image(
        &self,
        slot: u32,
        bytes: &crate::desc::DescBytes,
    ) -> Result<Option<victory_mem::Range>> {
        self.write_image_fast(slot, bytes, true)
    }

    /// Wave 19A: fast image descriptor write skipping `swap_title` on the 16 MiB
    /// `titles` array when the caller already knows `!had_title`.
    pub fn write_image_fast(
        &self,
        slot: u32,
        bytes: &crate::desc::DescBytes,
        had_title: bool,
    ) -> Result<Option<victory_mem::Range>> {
        if let Some(w) = self.wide.as_deref() {
            return self.write_image_w(w, slot, bytes, had_title);
        }
        self.check(slot)?;
        let tmp = desc_bytes_16(bytes).ok_or(Error::Unsupported(
            "a view descriptor wider than the heap stride",
        ))?;
        self.store(slot, &tmp);
        self.store_image(slot, &tmp);
        let old = if had_title {
            self.swap_title(slot, None)
        } else {
            None
        };
        Ok(old)
    }

    /// An acceleration structure (ray query) into `slot`.
    /// `tag`: the structure's tag for the card's refresh
    /// ([`Heap::record_refresh_accel`]; 0: none).
    pub fn write_accel(
        &self,
        dev: &Device,
        slot: u32,
        address: vk::DeviceAddress,
        tag: u32,
    ) -> Result<Option<victory_mem::Range>> {
        if let Some(w) = self.wide.as_deref() {
            return self.write_accel_w(w, dev, slot, address, tag);
        }
        self.check(slot)?;
        if self.accel_size == 0 {
            return Err(Error::Unsupported("acceleration structures in the heap"));
        }
        let dbuf = dev
            .dbuf
            .as_ref()
            .ok_or(Error::Unsupported("VK_EXT_descriptor_buffer"))?;
        let get = vk::DescriptorGetInfoEXT::default()
            .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .data(vk::DescriptorDataEXT {
                acceleration_structure: address,
            });
        let mut tmp = [0u8; 16];
        // SAFETY: valid get info; the slice is the driver's size, at most 16.
        unsafe { dbuf.get_descriptor(&get, &mut tmp[..self.accel_size]) };
        self.store(slot, &tmp);
        self.tag(slot, tag);
        self.clear_image(slot);
        Ok(self.swap_title(slot, None))
    }

    /// The card's TLAS slot refresh, recorded on `cb` (outside a render pass,
    /// after the build's barrier): each of `slots` whose tag is still `tag`
    /// when the card runs it gets the descriptor of the structure at
    /// `address` (`accel_refresh_spv::GLSL`; a slot the CPU has given to another
    /// view since is left alone). In-flight work never reads an unbuilt
    /// structure: the slots change on the card's timeline, after the build.
    /// Follow it with a barrier from `COMPUTE_SHADER` writes. `Ok(false)`:
    /// nothing recorded (no slots).
    pub fn record_refresh_accel(
        &self,
        dev: &Device,
        cb: vk::CommandBuffer,
        slots: &[u32],
        tag: u32,
        address: vk::DeviceAddress,
    ) -> Result<bool> {
        if slots.is_empty() {
            return Ok(false);
        }
        if self.accel_size == 0 {
            return Err(Error::Unsupported("acceleration structures in the heap"));
        }
        let Some(t) = &self.tags else {
            return Err(Error::Unsupported(
                "the TLAS slot refresh (no tags or program)",
            ));
        };
        if tag == 0 {
            return Err(Error::Other("a TLAS slot refresh without a tag".into()));
        }
        if self.stride != SLOT_BYTES {
            // The program's slots are 16 bytes apart.
            return Err(Error::Unsupported(
                "the TLAS slot refresh on a heap stride other than 16",
            ));
        }
        for &s in slots {
            self.check(s)?;
        }
        let dbuf = dev
            .dbuf
            .as_ref()
            .ok_or(Error::Unsupported("VK_EXT_descriptor_buffer"))?;
        let get = vk::DescriptorGetInfoEXT::default()
            .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .data(vk::DescriptorDataEXT {
                acceleration_structure: address,
            });
        let mut tmp = [0u8; 16];
        // SAFETY: valid get info; the slice is the driver's size, at most 16.
        unsafe { dbuf.get_descriptor(&get, &mut tmp[..self.accel_size]) };
        let mut pc = RefreshPush {
            heap: self.address + self.base as u64,
            tags: t.buf.address,
            lo: u64::from_le_bytes(tmp[..8].try_into().unwrap()),
            hi: u64::from_le_bytes(tmp[8..].try_into().unwrap()),
            id: tag,
            count: 0,
            slots: [0; REFRESH_SLOTS],
        };
        // SAFETY: recording outside a render pass (the caller's contract);
        // the pipeline and layout are ours and alive; `RefreshPush` is plain
        // data. The caller restores the compute state it had bound.
        unsafe {
            dev.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, t.pipeline);
        }
        for chunk in slots.chunks(REFRESH_SLOTS) {
            pc.count = chunk.len() as u32;
            pc.slots[..chunk.len()].copy_from_slice(chunk);
            // SAFETY: as above.
            unsafe {
                dev.device.cmd_push_constants(
                    cb,
                    t.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    crate::device::bytes_of(&pc),
                );
                dev.device.cmd_dispatch(cb, 1, 1, 1);
            }
        }
        Ok(true)
    }

    /// Returns the raw `(lo, hi)` descriptor words for an acceleration
    /// structure at `address` from `vkGetDescriptorEXT`.
    pub fn accel_descriptor_words(
        &self,
        dev: &Device,
        address: vk::DeviceAddress,
    ) -> Result<(u64, u64)> {
        if self.accel_size == 0 {
            return Err(Error::Unsupported("acceleration structures in the heap"));
        }
        let dbuf = dev
            .dbuf
            .as_ref()
            .ok_or(Error::Unsupported("VK_EXT_descriptor_buffer"))?;
        let get = vk::DescriptorGetInfoEXT::default()
            .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .data(vk::DescriptorDataEXT {
                acceleration_structure: address,
            });
        let mut tmp = [0u8; 16];
        // SAFETY: valid get info; the slice is the driver's size, at most 16.
        unsafe { dbuf.get_descriptor(&get, &mut tmp[..self.accel_size]) };
        Ok((
            u64::from_le_bytes(tmp[..8].try_into().unwrap()),
            u64::from_le_bytes(tmp[8..].try_into().unwrap()),
        ))
    }

    /// Batched TLAS slot refresh (`VICTORY_VK_RT_SLOT_BATCH`): refreshes all
    /// `count` [`crate::desc::accel_refresh_batch_spv::RefreshItem`] entries
    /// already staged at `items_va` (16-byte aligned) in a single compute
    /// dispatch (`ceil(count / 64)` workgroups). Follow it with a barrier from
    /// `COMPUTE_SHADER` writes.
    pub fn record_refresh_accel_batch(
        &self,
        dev: &Device,
        cb: vk::CommandBuffer,
        count: u32,
        items_va: vk::DeviceAddress,
    ) -> Result<bool> {
        use crate::desc::accel_refresh_batch_spv::{BatchRefreshPush, GROUP, MAX_GROUPS};
        if count == 0 {
            return Ok(false);
        }
        if self.accel_size == 0 {
            return Err(Error::Unsupported("acceleration structures in the heap"));
        }
        let Some(t) = &self.tags else {
            return Err(Error::Unsupported(
                "the TLAS slot refresh (no tags or program)",
            ));
        };
        if self.stride != SLOT_BYTES {
            return Err(Error::Unsupported(
                "the TLAS slot refresh on a heap stride other than 16",
            ));
        }
        if items_va & 15 != 0 {
            return Err(Error::Other(format!(
                "accel refresh batch: misaligned items address {items_va:#x}"
            )));
        }
        let groups = count.div_ceil(GROUP);
        if groups > MAX_GROUPS {
            return Err(Error::Exhausted("TLAS slot refresh batch (too many slots)"));
        }
        let pc = BatchRefreshPush {
            heap: self.address + self.base as u64,
            tags: t.buf.address,
            items: items_va,
            count,
            _pad: 0,
        };
        // SAFETY: recording outside a render pass (the caller's contract);
        // the pipeline and layout are ours and alive; `BatchRefreshPush` is
        // plain data. The caller restores the compute state it had bound.
        unsafe {
            dev.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, t.batch_pipeline);
            dev.device.cmd_push_constants(
                cb,
                t.batch_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                crate::device::bytes_of(&pc),
            );
            dev.device.cmd_dispatch(cb, groups, 1, 1);
        }
        Ok(true)
    }

    /// A null of `kind` into `slot` (the precomputed bytes; no device).
    /// Returns the title range the slot held before. `Exhausted` past the
    /// end.
    pub fn write_null(&self, slot: u32, kind: NullKind) -> Result<Option<victory_mem::Range>> {
        self.write_null_fast(slot, kind, true, true)
    }

    /// Wave 11: fast path for descriptor sync where the caller already knows
    /// whether the slot held an image (`was_image`) or a pinned Class B title
    /// range (`had_title`), avoiding touches to two 16 MiB shadow arrays on
    /// the ~2.5M null/not-ours slots per 10 s.
    pub fn write_null_fast(
        &self,
        slot: u32,
        kind: NullKind,
        was_image: bool,
        had_title: bool,
    ) -> Result<Option<victory_mem::Range>> {
        if let Some(w) = self.wide.as_deref() {
            return self.write_null_w(w, slot, kind, was_image, had_title);
        }
        self.check(slot)?;
        let kind = if kind == NullKind::Uniform && cbv_ssbo() {
            NullKind::Storage
        } else {
            kind
        };
        self.store(slot, &self.nulls[kind.index()]);
        if was_image && self.image.is_some() {
            let image = match kind {
                NullKind::StorageImage => NullKind::StorageImage,
                _ => NullKind::SampledImage,
            };
            self.store_image(slot, &self.nulls[image.index()]);
        }
        let old = if had_title {
            self.swap_title(slot, None)
        } else {
            None
        };
        Ok(old)
    }

    /// The title copied `count` records from `src` to `dst`: copy the slots
    /// (and their title ranges) from the shadow (16 B each; no driver call,
    /// no WC read). Returns the title ranges `dst..` held before; the
    /// caller pins the copies' ranges again (they are now named twice).
    /// `Exhausted` if either run passes the end (nothing copied).
    pub fn copy_slots(&self, dst: u32, src: u32, count: u32) -> Result<Vec<victory_mem::Range>> {
        self.copy_slots_skip(dst, src, count, &[])
    }

    /// [`Self::copy_slots`], leaving the destinations `dst + i` for each `i`
    /// in `skip` (ascending) as they are (vk-w20a: a young view's descriptor
    /// is not copied over a live slot that shows the same image).
    pub fn copy_slots_skip(
        &self,
        dst: u32,
        src: u32,
        count: u32,
        skip: &[u32],
    ) -> Result<Vec<victory_mem::Range>> {
        self.copy_slots_skip_fast(dst, src, count, skip, CopyFlags::ALL)
    }

    /// Wave H1b: [`Self::copy_slots_skip`] gated by [`CopyFlags`] (skipping
    /// the 16–20 MiB `titles`, `texel_shadow`, `image_shadow`, and
    /// `accel_tags` arrays when absent) and routing changed heap/texel stores
    /// through `wc_defer` when a [`WcBatch`] is active on the calling thread.
    pub fn copy_slots_skip_fast(
        &self,
        dst: u32,
        src: u32,
        count: u32,
        skip: &[u32],
        flags: CopyFlags,
    ) -> Result<Vec<victory_mem::Range>> {
        let slots = u64::from(self.slots);
        if u64::from(dst) + u64::from(count) > slots || u64::from(src) + u64::from(count) > slots {
            return Err(Error::Exhausted("descriptor heap slots"));
        }
        // B4: a source the card wrote has no shadow to copy from (the
        // caller decodes the copies' records instead: `gpu_owned_any`).
        if self.gpu_owned_any(src, count) {
            return Err(Error::Other(
                "a copy from heap slots the card wrote (B4)".into(),
            ));
        }
        if let Some(w) = self.wide.as_deref() {
            return Ok(self.copy_slots_w(w, dst, src, count, skip, flags));
        }
        let gpu = self.gpu.is_some();
        let mut held = Vec::new();
        let one = |i: u32| {
            if !skip.is_empty() && skip.binary_search(&i).is_ok() {
                return None;
            }
            let (d, s) = (dst + i, src + i);
            let (a, b) = (s as usize * 2, d as usize * 2);
            let lo = self.shadow[a].load(Ordering::Relaxed);
            let hi = self.shadow[a + 1].load(Ordering::Relaxed);
            // The source's tag goes with its bytes: cleared (and fenced)
            // before the store, set after it.
            let src_tag = if flags.any_accel {
                let t = self.accel_tag(s);
                self.untag(d);
                t
            } else {
                0
            };
            let (start, end) = if flags.any_title {
                (
                    self.titles[a].load(Ordering::Relaxed),
                    self.titles[a + 1].load(Ordering::Relaxed),
                )
            } else {
                (0, 0)
            };
            if gpu {
                // In queue order behind a pending card write of `d`.
                let mut tmp = [0u8; 16];
                tmp[..8].copy_from_slice(&lo.to_le_bytes());
                tmp[8..].copy_from_slice(&hi.to_le_bytes());
                self.store(d, &tmp);
            } else if self.shadow[b].load(Ordering::Relaxed) != lo
                || self.shadow[b + 1].load(Ordering::Relaxed) != hi
            {
                self.shadow[b].store(lo, Ordering::Relaxed);
                self.shadow[b + 1].store(hi, Ordering::Relaxed);
                if !self.wc_defer(d, false) {
                    self.store_heap(d, lo, hi);
                }
            }
            if src_tag != 0 {
                self.tag(d, src_tag);
            }
            // r1v: the texel array's slot goes with it.
            if flags.any_texel
                && let Some((base, stride)) = self.texel
            {
                let lo = self.texel_shadow[a].load(Ordering::Relaxed);
                let hi = self.texel_shadow[a + 1].load(Ordering::Relaxed);
                if self.texel_shadow[b].load(Ordering::Relaxed) != lo
                    || self.texel_shadow[b + 1].load(Ordering::Relaxed) != hi
                {
                    self.texel_shadow[b].store(lo, Ordering::Relaxed);
                    self.texel_shadow[b + 1].store(hi, Ordering::Relaxed);
                    if !self.wc_defer(d, true) {
                        self.store_texel_heap(base, stride, d, lo, hi);
                    }
                }
            }
            // r1w: and the image array's (serialized via `store_image` so
            // `image_shadow` and `buf.mapped` never diverge, and unchanged
            // image-null slots skip the WC write).
            if flags.any_image
                && self.image.is_some()
                && let Some((lo, hi)) = self.image_shadow.get(s)
            {
                self.store_image_words(d, lo, hi);
            }
            if flags.any_title && (end != 0 || self.titles[b + 1].load(Ordering::Relaxed) != 0) {
                let old_end = self.titles[b + 1].swap(end, Ordering::Relaxed);
                let old_start = self.titles[b].swap(start, Ordering::Relaxed);
                (old_end != 0).then_some(victory_mem::Range {
                    start: old_start,
                    end: old_end,
                })
            } else {
                None
            }
        };
        if dst <= src || u64::from(dst) >= u64::from(src) + u64::from(count) {
            // Forward is safe: a slot is read before the run reaches it.
            for i in 0..count {
                held.extend(one(i));
            }
        } else {
            // The runs overlap with `dst` above `src`: copy from the end.
            for i in (0..count).rev() {
                held.extend(one(i));
            }
            held.reverse();
        }
        Ok(held)
    }

    /// Wave H7b: zero-alloc variant of [`Self::copy_slots_skip_fast`] for
    /// `vkdesc::copy_views`. Appends only net changed `(pin, unpin)` title
    /// ranges into caller-owned scratch buffers and skips `LOCK XCHG` swaps
    /// whenever the destination slot already holds the exact same title range.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_slots_skip_fast_into(
        &self,
        dst: u32,
        src: u32,
        count: u32,
        skip: &[u32],
        flags: CopyFlags,
        check_gpu_owned: bool,
        pins: &mut Vec<victory_mem::Range>,
        unpins: &mut Vec<victory_mem::Range>,
    ) -> Result<()> {
        let slots = u64::from(self.slots);
        if u64::from(dst) + u64::from(count) > slots || u64::from(src) + u64::from(count) > slots {
            return Err(Error::Exhausted("descriptor heap slots"));
        }
        if check_gpu_owned && self.gpu_owned_any(src, count) {
            return Err(Error::Other(
                "a copy from heap slots the card wrote (B4)".into(),
            ));
        }
        if let Some(w) = self.wide.as_deref() {
            self.copy_slots_into_w(w, dst, src, count, skip, flags, pins, unpins);
            return Ok(());
        }
        let gpu = self.gpu.is_some();
        let mut one = |i: u32| {
            if !skip.is_empty() && skip.binary_search(&i).is_ok() {
                return;
            }
            let (d, s) = (dst + i, src + i);
            let (a, b) = (s as usize * 2, d as usize * 2);
            let lo = self.shadow[a].load(Ordering::Relaxed);
            let hi = self.shadow[a + 1].load(Ordering::Relaxed);
            let src_tag = if flags.any_accel {
                let t = self.accel_tag(s);
                self.untag(d);
                t
            } else {
                0
            };
            let (start, end) = if flags.any_title {
                (
                    self.titles[a].load(Ordering::Relaxed),
                    self.titles[a + 1].load(Ordering::Relaxed),
                )
            } else {
                (0, 0)
            };
            if gpu {
                let mut tmp = [0u8; 16];
                tmp[..8].copy_from_slice(&lo.to_le_bytes());
                tmp[8..].copy_from_slice(&hi.to_le_bytes());
                self.store(d, &tmp);
            } else if self.shadow[b].load(Ordering::Relaxed) != lo
                || self.shadow[b + 1].load(Ordering::Relaxed) != hi
            {
                self.shadow[b].store(lo, Ordering::Relaxed);
                self.shadow[b + 1].store(hi, Ordering::Relaxed);
                if !self.wc_defer(d, false) {
                    self.store_heap(d, lo, hi);
                }
            }
            if src_tag != 0 {
                self.tag(d, src_tag);
            }
            if flags.any_texel
                && let Some((base, stride)) = self.texel
            {
                let lo = self.texel_shadow[a].load(Ordering::Relaxed);
                let hi = self.texel_shadow[a + 1].load(Ordering::Relaxed);
                if self.texel_shadow[b].load(Ordering::Relaxed) != lo
                    || self.texel_shadow[b + 1].load(Ordering::Relaxed) != hi
                {
                    self.texel_shadow[b].store(lo, Ordering::Relaxed);
                    self.texel_shadow[b + 1].store(hi, Ordering::Relaxed);
                    if !self.wc_defer(d, true) {
                        self.store_texel_heap(base, stride, d, lo, hi);
                    }
                }
            }
            if flags.any_image
                && self.image.is_some()
                && let Some((lo, hi)) = self.image_shadow.get(s)
            {
                self.store_image_words(d, lo, hi);
            }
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
        };
        if dst <= src || u64::from(dst) >= u64::from(src) + u64::from(count) {
            for i in 0..count {
                one(i);
            }
        } else {
            for i in (0..count).rev() {
                one(i);
            }
        }
        Ok(())
    }

    /// The title range `slot` names (`None`: not a buffer over title memory).
    pub fn title_of(&self, slot: u32) -> Option<victory_mem::Range> {
        let i = (slot as usize).checked_mul(2)?;
        let end = self.titles.get(i + 1)?.load(Ordering::Relaxed);
        let start = self.titles[i].load(Ordering::Relaxed);
        (end != 0).then_some(victory_mem::Range { start, end })
    }

    /// The slot's descriptor bytes as the card sees them: the 16 bytes last
    /// stored in `slot` (its shadow; zeros for a slot never written; `None`
    /// past the end). A diagnostic and test read (the tests compare them with
    /// the descriptor of the view a slot should hold); not for hot paths.
    pub fn slot_bytes(&self, slot: u32) -> Option<[u8; 16]> {
        // B4: a slot the card wrote has a stale shadow: read the heap.
        if slot < self.slots && self.gpu.as_deref().is_some_and(|g| g.core.owned(slot)) {
            return Some(self.mapped_bytes(slot));
        }
        let i = (slot as usize).checked_mul(2)?;
        let lo = self.shadow.get(i)?.load(Ordering::Relaxed);
        let hi = self.shadow.get(i + 1)?.load(Ordering::Relaxed);
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&lo.to_le_bytes());
        out[8..].copy_from_slice(&hi.to_le_bytes());
        Some(out)
    }

    /// Binds the resource heap (set 0) and the sampler heap (set 1).
    pub fn bind(
        &self,
        dev: &Device,
        samplers: &SamplerHeap,
        cb: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        bind_point: vk::PipelineBindPoint,
    ) {
        if let Some(dbuf) = dev.dbuf.as_ref() {
            self.addrs(samplers).bind(dbuf, cb, layout, bind_point);
        }
    }

    /// Both heaps' addresses, for a recorder to bind with (vk-lead, 12-02).
    pub fn addrs(&self, samplers: &SamplerHeap) -> HeapAddrs {
        HeapAddrs {
            resource: self.address,
            samplers: samplers.address,
            root_views: self.root_views.layout,
        }
    }

    pub fn destroy(self, dev: &Device) {
        super::tic_flush::unregister(self.address);
        if let Some(g) = &self.gpu {
            g.destroy(dev);
        }
        if let Some(t) = &self.tags {
            t.destroy(dev);
        }
        // SAFETY: the caller's contract: no work uses the heap any more.
        unsafe {
            dev.device
                .destroy_descriptor_set_layout(self.set_layout, None)
        };
        free_heap_buffer(dev, &self.buf, self.vram);
        self.root_views.destroy(dev);
    }

    // ---- B4 (`VICTORY_VK_GPU_DESC=1`) ----

    /// Turns on the card's writes of plain buffer descriptors when
    /// `VICTORY_VK_GPU_DESC=1` and the heap can have them (16-byte slots,
    /// constant buffers as storage descriptors, a verified packing, the
    /// submitter's prelude waits). `sems`: the submitter's three timelines
    /// (their values say when a batch landed). False: off (said why).
    pub fn enable_gpu_desc(
        &mut self,
        dev: &Device,
        sems: [vk::Semaphore; 3],
        strides: Option<&StridesTable>,
    ) -> Result<bool> {
        let xlat = crate::desc::xlat::requested() && strides.is_some();
        if !(crate::desc::gpu::requested() || xlat) || self.gpu.is_some() {
            return Ok(self.gpu.is_some());
        }
        // True Architecture A needs the heap in card memory (ReBAR: the
        // program's stores stay on the card) besides what B4 needs.
        if xlat && !crate::desc::gpu::requested() && !self.vram && !crate::desc::xlat::forced() {
            tracing::info!(
                "vk: VICTORY_VK_GPU_DESC_XLAT is off: the view heap is not in card memory (desc_heap_vram=false)"
            );
            eprintln!(
                "victory-vk: VICTORY_VK_GPU_DESC_XLAT is off: the view heap is not in card memory"
            );
            return Ok(false);
        }
        let what = if xlat {
            "VICTORY_VK_GPU_DESC_XLAT"
        } else {
            "VICTORY_VK_GPU_DESC=1"
        };
        let why = if let Some(why) = gpu_desc_vendor_refusal(dev.props.vendor_id) {
            Some(why)
        } else if self.wide.is_some() {
            // (VICTORY_VK_FORCE_WIDE_DESC on NVIDIA lands here: the card's
            // programs would write heads without their tails.)
            Some(
                "wide heap slots (AMD Blocker 1 / VICTORY_VK_FORCE_WIDE_DESC): the card's descriptor programs write 16-byte slots",
            )
        } else if self.stride != SLOT_BYTES {
            Some("the heap's stride is not 16 bytes")
        } else if !cbv_ssbo() {
            Some("needs VICTORY_VK_CBV_SSBO on (constant buffers as storage descriptors)")
        } else if crate::desc::cbv_vec4::heap_cbv_vec4() && !xlat {
            // (B4's packer would bind a CBV off 16 bytes as given:
            // `cbv_vec4::cbv_range`; true Architecture A's program makes its
            // rows as that does: `xlat::cbv_rows`)
            Some("VICTORY_VK_HEAP_CBV_VEC4 is on (heap CBVs need 16-byte bases; set it =0)")
        } else if self.fast_storage.is_none() {
            Some("no verified storage descriptor packing (VICTORY_VK_FAST_BUF_DESC)")
        } else if !crate::submit::prep_wait_on() {
            Some("needs VICTORY_VK_PREP_WAIT (other queues wait on the prelude)")
        } else if self.base % 16 != 0 {
            Some("binding 0 is not 16-aligned")
        } else {
            None
        };
        if let Some(why) = why {
            tracing::info!(why, "vk: {what} is off");
            eprintln!("victory-vk: {what} is off: {why}");
            return Ok(false);
        }
        let Some(pk) = self.fast_storage.map(FastBufDesc::packing) else {
            return Ok(false);
        };
        let setup = match (xlat, strides) {
            (true, Some(st)) => Some(crate::desc::xlat::XlatSetup {
                b0: self.address + self.base as u64,
                slots: self.slots.min(crate::desc::TITLE_SLOTS),
                strides: st.address,
                strides_buffer: st.buffer,
                packing: pk,
                null_storage: self.nulls[NullKind::Storage.index()],
                lazy: std::env::var("VICTORY_VK_DESC_LAZY_NOT_OURS")
                    .map_or(true, |v| v.trim() != "0"),
                cbv_vec4: crate::desc::cbv_vec4::heap_cbv_vec4(),
                heap_buffer: self.buffer,
                b1: self.texel.map_or(0, |(base, _)| self.address + base as u64),
                b1_offset: self.texel.map_or(0, |(base, _)| base as u64),
                b1_stride: self.texel.map_or(0, |(_, stride)| stride as u32),
                texel_null: self.nulls[NullKind::UniformTexel.index()],
                b2: self.image.map_or(0, |(base, _)| self.address + base as u64),
                b2_offset: self.image.map_or(0, |(base, _)| base as u64),
                b2_stride: self.image.map_or(0, |(_, stride)| stride as u32),
                image_null: self.nulls[NullKind::SampledImage.index()],
            }),
            _ => None,
        };
        let g = crate::desc::gpu::GpuDesc::new(
            dev,
            self.buffer,
            self.address + self.base as u64,
            self.base as u64,
            self.slots,
            pk,
            &self.nulls,
            NullKind::Storage.index() as u32,
            sems,
            setup.as_ref(),
        )?;
        let g = std::sync::Arc::new(g);
        if let (true, Some(st)) = (xlat, strides) {
            st.attach_gpu(g.clone());
        }
        self.gpu = Some(g);
        tracing::info!(
            packing = ?pk,
            check = crate::desc::gpu::check_requested(),
            "vk: {what}: plain buffer descriptors are written on the card"
        );
        eprintln!("victory-vk: {what}: plain buffer descriptors are written on the card");
        Ok(true)
    }

    /// True Architecture A: the slot no longer names a class B title range
    /// (handed to the card; with create-time pins the range is the view
    /// handle's, not the slot's).
    pub fn clear_title(&self, slot: u32) {
        if slot < self.slots {
            let _ = self.swap_title(slot, None);
        }
    }

    /// Whether binding 0 is in card memory (ReBAR).
    pub fn in_vram(&self) -> bool {
        self.vram
    }

    /// The card's descriptor writer, when on.
    pub fn gpu_desc(&self) -> Option<&crate::desc::gpu::GpuDesc> {
        self.gpu.as_deref()
    }

    /// Whether any of `count` slots from `from` was written by the card
    /// since the CPU last wrote it (its shadow is stale: no slot copy from
    /// it).
    pub fn gpu_owned_any(&self, from: u32, count: u32) -> bool {
        self.gpu
            .as_deref()
            .is_some_and(|g| (from..from.saturating_add(count)).any(|s| g.core.owned(s)))
    }

    /// The null index the card writes for `kind` in binding 0 (a constant
    /// buffer's null is the storage one with `cbv_ssbo`).
    pub fn gpu_null_index(&self, kind: NullKind) -> u32 {
        let kind = if kind == NullKind::Uniform && cbv_ssbo() {
            NullKind::Storage
        } else {
            kind
        };
        kind.index() as u32
    }

    /// The null bytes of `kind` as binding 0 holds them (CHECK).
    pub fn null_slot_bytes(&self, kind: NullKind) -> [u8; 16] {
        self.nulls[self.gpu_null_index(kind) as usize]
    }

    /// The storage descriptor the CPU path writes for `[address, address +
    /// len)` on the card (CHECK).
    pub fn pack_storage(&self, address: u64, len: u64) -> Option<[u8; 16]> {
        self.fast_storage.and_then(|f| f.pack(address, len))
    }

    /// The card's descriptor writer, shared (the submitter records its
    /// batches into each release's prelude: [`crate::desc::gpu::GpuDesc::record`]).
    pub fn gpu_desc_shared(&self) -> Option<std::sync::Arc<crate::desc::gpu::GpuDesc>> {
        self.gpu.clone()
    }

    /// CHECK: the samples whose batch landed, against binding 0 as the card
    /// sees it (a write-combined read; diagnostics only). The mismatches.
    pub fn gpu_desc_check(&self) -> Vec<(u32, [u8; 16], [u8; 16])> {
        let Some(g) = self.gpu.as_deref() else {
            return Vec::new();
        };
        g.refresh_done();
        g.core.check(|slot| {
            if slot < self.slots {
                self.mapped_bytes(slot)
            } else {
                [0u8; 16]
            }
        })
    }

    /// Binding 0's 16 bytes at `slot < slots`, read from the mapping (a
    /// write-combined read: diagnostics only).
    fn mapped_bytes(&self, slot: u32) -> [u8; 16] {
        let at = self.base + slot as usize * self.stride as usize;
        // SAFETY: inside binding 0 of the mapping (`slot < slots`, callers).
        unsafe { read_mapped(self.buf.mapped.add(at), self.stride as usize) }
    }
}

/// The first `n` (at most 16) bytes at `p` in the mapped heap, zeros past
/// them, in the largest loads they allow: the card's memory is uncached here,
/// so every load is a trip over PCIe of about a microsecond, and a descriptor
/// read byte by byte took sixteen. Volatile: the card writes it.
///
/// # Safety
/// `n` bytes readable at `p`.
unsafe fn read_mapped(p: *const u8, n: usize) -> [u8; 16] {
    let mut out = [0u8; 16];
    let n = n.min(16);
    let mut at = 0;
    while at < n {
        // SAFETY: inside the caller's `n` bytes, aligned for each load.
        unsafe {
            let q = p.add(at);
            if n - at >= 8 && (q as usize).is_multiple_of(8) {
                out[at..at + 8].copy_from_slice(&q.cast::<u64>().read_volatile().to_ne_bytes());
                at += 8;
            } else if n - at >= 4 && (q as usize).is_multiple_of(4) {
                out[at..at + 4].copy_from_slice(&q.cast::<u32>().read_volatile().to_ne_bytes());
                at += 4;
            } else {
                out[at] = q.read_volatile();
                at += 1;
            }
        }
    }
    out
}

/// Whether a new view heap's slots start as the image null (r1s; on unless
/// `VICTORY_VK_IMAGE_NULL_FILL=0`).
pub fn image_null_fill() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_IMAGE_NULL_FILL").is_ok_and(|v| v != "0")
            || std::env::var_os("VICTORY_VK_IMAGE_NULL_FILL").is_none()
    })
}

/// The sampler heap (set 1): the title's samplers and every static sampler
/// of every program (deduplicated by words *and* comparison: upstream
/// #1477), so pipeline layouts don't depend on static samplers.
///
/// Title slot i = host slot i for the title's samplers. Static samplers take
/// slots from the top down. Their slot numbers are baked into translated
/// SPIR-V and its cache keys, so the assignment **is kept on disk**
/// (`static-samplers.bin` in the cache dir, loaded at `new`, appended on
/// each new sampler): the same sampler gets the same slot every run, or the
/// translation cache would miss every launch (re-review 2 C-new-4).
pub struct SamplerHeap {
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    pub slots: u32,
    /// Set 1's layout: binding 0, `slots` × `SAMPLER`,
    /// `DESCRIPTOR_BUFFER_EXT`, every stage. Made by `new`.
    pub set_layout: vk::DescriptorSetLayout,
    buf: Buf,
    /// Whether `buf` is ReBAR card memory ([`desc_heap_vram`]).
    vram: bool,
    /// Byte offset of binding 0 in the buffer, and bytes per slot.
    base: usize,
    stride: usize,
    /// One past the highest slot the title wrote.
    title_top: AtomicU32,
    /// The lowest static slot (`slots` when there is none); title writes
    /// stay below it.
    static_low: AtomicU32,
    statics: Mutex<StaticSamplers>,
}

/// The kept static-sampler assignment.
struct StaticSamplers {
    /// Sampler → (slot, written to the heap in this run).
    map: HashMap<crate::desc::SamplerDesc, (u32, bool)>,
    /// The lowest assigned slot (`slots` when none).
    low: u32,
    /// `static-samplers.bin`, opened for appending (`None`: it could not
    /// be; the assignment then lasts only for this run).
    file: Option<std::fs::File>,
    warned: bool,
}

/// `static-samplers.bin`: `MAGIC`, `VERSION`, then records of [`RECORD_WORDS`]
/// little-endian `u32`s (the sampler's fields, then its slot).
const FILE_MAGIC: u32 = u32::from_le_bytes(*b"VKSS");
const FILE_VERSION: u32 = 1;
const RECORD_WORDS: usize = 20;

fn encode_sampler(d: &crate::desc::SamplerDesc, slot: u32) -> [u32; RECORD_WORDS] {
    let rgba = d.border_rgba.unwrap_or([0; 4]);
    [
        d.mag.as_raw() as u32,
        d.min.as_raw() as u32,
        d.mip.as_raw() as u32,
        d.address[0].as_raw() as u32,
        d.address[1].as_raw() as u32,
        d.address[2].as_raw() as u32,
        d.mip_bias,
        d.max_anisotropy,
        d.compare.map_or(0, |c| c.as_raw() as u32 + 1),
        d.min_lod,
        d.max_lod,
        d.border.as_raw() as u32,
        u32::from(d.border_rgba.is_some()),
        rgba[0],
        rgba[1],
        rgba[2],
        rgba[3],
        d.reduction.as_raw() as u32,
        u32::from(d.unnormalized),
        slot,
    ]
}

fn decode_sampler(w: &[u32; RECORD_WORDS]) -> (crate::desc::SamplerDesc, u32) {
    let d = crate::desc::SamplerDesc {
        mag: vk::Filter::from_raw(w[0] as i32),
        min: vk::Filter::from_raw(w[1] as i32),
        mip: vk::SamplerMipmapMode::from_raw(w[2] as i32),
        address: [
            vk::SamplerAddressMode::from_raw(w[3] as i32),
            vk::SamplerAddressMode::from_raw(w[4] as i32),
            vk::SamplerAddressMode::from_raw(w[5] as i32),
        ],
        mip_bias: w[6],
        max_anisotropy: w[7],
        compare: (w[8] != 0).then(|| vk::CompareOp::from_raw(w[8] as i32 - 1)),
        min_lod: w[9],
        max_lod: w[10],
        border: vk::BorderColor::from_raw(w[11] as i32),
        border_rgba: (w[12] != 0).then_some([w[13], w[14], w[15], w[16]]),
        reduction: vk::SamplerReductionMode::from_raw(w[17] as i32),
        unnormalized: w[18] != 0,
    };
    (d, w[19])
}

impl StaticSamplers {
    /// Loads the kept assignment (records past the heap, repeats and a torn
    /// tail are dropped) and rewrites the file when anything was dropped.
    fn load(slots: u32, path: &std::path::Path) -> StaticSamplers {
        let mut map = HashMap::new();
        let mut low = slots;
        let mut kept: Vec<u8> = [FILE_MAGIC, FILE_VERSION]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let bytes = std::fs::read(path).unwrap_or_default();
        if bytes.len() >= 8
            && bytes[..4] == FILE_MAGIC.to_le_bytes()
            && bytes[4..8] == FILE_VERSION.to_le_bytes()
        {
            for rec in bytes[8..].chunks_exact(RECORD_WORDS * 4) {
                let mut w = [0u32; RECORD_WORDS];
                for (o, c) in w.iter_mut().zip(rec.chunks_exact(4)) {
                    *o = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
                let (d, slot) = decode_sampler(&w);
                let taken = map.values().any(|&(s, _)| s == slot);
                if slot < slots && !taken && !map.contains_key(&d) {
                    map.insert(d, (slot, false));
                    low = low.min(slot);
                    kept.extend_from_slice(rec);
                }
            }
        }
        if kept != bytes {
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let _ = std::fs::write(path, &kept);
        }
        let file = std::fs::OpenOptions::new().append(true).open(path).ok();
        StaticSamplers {
            map,
            low,
            file,
            warned: false,
        }
    }

    fn append(&mut self, d: &crate::desc::SamplerDesc, slot: u32) {
        use std::io::Write;
        let rec: Vec<u8> = encode_sampler(d, slot)
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let ok = self
            .file
            .as_mut()
            .is_some_and(|f| f.write_all(&rec).and_then(|()| f.flush()).is_ok());
        if !ok && !self.warned {
            // The slot stands for this run; the next run may assign it
            // differently (a translation-cache miss, nothing worse).
            self.warned = true;
            eprintln!("victory-vk: static-samplers.bin could not be written");
        }
    }
}

impl SamplerHeap {
    /// `cache_dir`: where the static-sampler assignment is kept.
    pub fn new(dev: &Device, slots: u32, cache_dir: &std::path::Path) -> Result<SamplerHeap> {
        let dbuf = dev
            .dbuf
            .as_ref()
            .ok_or(Error::Unsupported("VK_EXT_descriptor_buffer"))?;
        if slots == 0 {
            return Err(Error::Exhausted("sampler heap slots"));
        }
        let stride = dbuf_props(dev).sampler_descriptor_size.max(1);
        let d = &dev.device;
        let binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .descriptor_count(slots)
            .stage_flags(vk::ShaderStageFlags::ALL)];
        // SAFETY: valid create info; destroyed in `destroy` (or below on error).
        let set_layout = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
                    .bindings(&binding),
                None,
            )
        }
        .map_err(|e| Error::vk("vkCreateDescriptorSetLayout", e))?;
        // SAFETY: our layout.
        let (layout_size, base) = unsafe {
            (
                dbuf.get_descriptor_set_layout_size(set_layout),
                dbuf.get_descriptor_set_layout_binding_offset(set_layout, 0),
            )
        };
        let undo = |e: Error| {
            // SAFETY: made above, unused.
            unsafe { d.destroy_descriptor_set_layout(set_layout, None) };
            e
        };
        if layout_size < base + u64::from(slots) * stride as u64 {
            return Err(undo(Error::Unsupported(
                "the sampler heap's layout is smaller than slots times the stride",
            )));
        }
        // M9: write-only from the CPU (`write_raw`), so ReBAR when it can be.
        let (buf, vram) = heap_buffer(
            dev,
            layout_size.max(64),
            vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            "sampler heap",
        )
        .map_err(|e| undo(buf_err(e)))?;
        // SAFETY: mapped, `buf.size` bytes, ours.
        unsafe { std::ptr::write_bytes(buf.mapped, 0, buf.size as usize) };
        let statics = StaticSamplers::load(slots, &cache_dir.join("static-samplers.bin"));
        Ok(SamplerHeap {
            buffer: buf.buffer,
            address: buf.address,
            slots,
            set_layout,
            base: base as usize,
            stride,
            title_top: AtomicU32::new(0),
            static_low: AtomicU32::new(slots),
            statics: Mutex::new(statics),
            buf,
            vram,
        })
    }

    /// Writes `sampler`'s descriptor at `slot` (no range check).
    fn write_raw(&self, dev: &Device, slot: u32, sampler: vk::Sampler) -> Result<()> {
        let dbuf = dev
            .dbuf
            .as_ref()
            .ok_or(Error::Unsupported("VK_EXT_descriptor_buffer"))?;
        let get = vk::DescriptorGetInfoEXT::default()
            .ty(vk::DescriptorType::SAMPLER)
            .data(vk::DescriptorDataEXT {
                p_sampler: &sampler,
            });
        let at = self.base + slot as usize * self.stride;
        // SAFETY: `slot < slots` (callers check) and the layout is at least
        // `base + slots * stride` bytes, inside the mapped buffer; slots
        // written at once are different ones.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.buf.mapped.add(at), self.stride) };
        // SAFETY: valid get info; `dst` is the driver's descriptor size.
        unsafe { dbuf.get_descriptor(&get, dst) };
        Ok(())
    }

    pub fn write(&self, dev: &Device, slot: u32, sampler: vk::Sampler) -> Result<()> {
        // The title's samplers stay below the static ones (a static slot is
        // taken only above `title_top`, see `static_slot`).
        if slot >= self.static_low.load(Ordering::Relaxed) {
            return Err(Error::Exhausted("sampler heap slots"));
        }
        self.title_top.fetch_max(slot + 1, Ordering::Relaxed);
        self.write_raw(dev, slot, sampler)
    }

    /// The slot of a static sampler: the kept assignment, or the next free
    /// one from the top (made, written and appended to the file on first
    /// ask). `Exhausted` when the static range meets the title's samplers.
    pub fn static_slot(
        &self,
        dev: &Device,
        cache: &crate::desc::ViewCache,
        d: &crate::desc::SamplerDesc,
    ) -> Result<u32> {
        let mut st = self.statics.lock().unwrap_or_else(|e| e.into_inner());
        let known = st.map.get(d).copied();
        if let Some((slot, true)) = known {
            return Ok(slot);
        }
        let sampler = cache.sampler(dev, d)?;
        if let Some((slot, false)) = known {
            // Assigned by an earlier run: the descriptor is written now.
            self.write_raw(dev, slot, sampler)?;
            st.map.insert(*d, (slot, true));
            return Ok(slot);
        }
        let slot = match st.low.checked_sub(1) {
            Some(s) if s >= self.title_top.load(Ordering::Relaxed) => s,
            _ => return Err(Error::Exhausted("sampler heap slots")),
        };
        self.write_raw(dev, slot, sampler)?;
        st.append(d, slot);
        st.low = slot;
        self.static_low.store(slot, Ordering::Relaxed);
        st.map.insert(*d, (slot, true));
        Ok(slot)
    }

    pub fn destroy(self, dev: &Device) {
        // SAFETY: the caller's contract: no work uses the heap any more.
        unsafe {
            dev.device
                .destroy_descriptor_set_layout(self.set_layout, None)
        };
        free_heap_buffer(dev, &self.buf, self.vram);
    }
}

/// victory-shader's t255 (`SLOT_STRIDES`): per heap slot, the stride and
/// 40-bit title address of a buffer view, read by shaders that index
/// buffer descriptors dynamically (`victory-shader/src/emit/shader.rs`).
/// Filled when buffer descriptors are written; bound as a root view.
///
/// The layout is the shader's, fixed (re-review 2 D6): `[u32; 1 << 21]`
/// strides at byte 0 (`SLOT_STRIDES_COUNT`), then `[u64; 1 << 21]` title
/// addresses at byte 8 MiB (`SLOT_ADDRESSES_AT`): 24 MiB in all. The later
/// tables of that file (`SLOT_VIEW_AT`, ...) are D3D12-path options and are
/// not built here (title slot = host slot). The buffer's usage includes
/// `TRANSFER_SRC` (the test reads it back by copy).
///
/// M9: the buffer is ReBAR card memory when it can be ([`desc_heap_vram`]),
/// write-combined for the CPU, so `set`'s unchanged-skip and `copy_slots`
/// read a cached shadow of the same layout (`shadow`, 24 MiB of host RAM)
/// and only write the mapping. Every store goes to both, shadow first.
pub struct StridesTable {
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    buf: Buf,
    /// Whether `buf` is ReBAR card memory.
    vram: bool,
    /// Bytes of the buffer: [`STRIDES_BYTES`], or with the bindless view
    /// table its records after the tables
    /// (`view_table::STRIDES_BYTES_VT`, `VICTORY_VK_BINDLESS_VIEWS=1`).
    bytes: u64,
    /// The CPU's copy of the strides (`STRIDES_COUNT`).
    strides_shadow: Box<[AtomicU32]>,
    /// The CPU's copy of the title addresses (`STRIDES_COUNT`).
    addresses_shadow: Box<[AtomicU64]>,
    /// True Architecture A: the card writes entries too; a CPU write of a
    /// slot the card owns or may still write goes through its batch
    /// ([`crate::desc::gpu::Core::cpu_write_stride`]).
    gpu: std::sync::OnceLock<std::sync::Arc<crate::desc::gpu::GpuDesc>>,
}

/// Entries in each table (victory-shader `SLOT_STRIDES_COUNT`).
pub const STRIDES_COUNT: u32 = 1 << 21;
/// Byte offset of the address table (victory-shader `SLOT_ADDRESSES_AT`).
pub const ADDRESSES_AT: u64 = (STRIDES_COUNT as u64) * 4;
/// Bytes of the whole buffer.
pub const STRIDES_BYTES: u64 = ADDRESSES_AT + (STRIDES_COUNT as u64) * 8;

impl StridesTable {
    pub fn new(dev: &Device) -> Result<StridesTable> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        // T3.1: the view table's records follow the tables with the switch
        // on (`STRIDES_BYTES` otherwise, as before).
        let bytes = crate::desc::view_table::strides_bytes();
        // M9: ReBAR when it can be; else system memory, HOST_CACHED if the
        // card has it (the CPU reads the shadow either way).
        let (buf, vram) = if rebar(dev) {
            heap_buffer(dev, bytes, usage, host, "strides table")
        } else {
            match dev.buffer(bytes, usage, host | vk::MemoryPropertyFlags::HOST_CACHED) {
                Ok(b) => Ok((b, false)),
                Err(_) => heap_buffer(dev, bytes, usage, host, "strides table"),
            }
        }
        .map_err(buf_err)?;
        // Every allocation is zero-filled before first use.
        // SAFETY: mapped, `bytes` bytes, ours.
        unsafe { std::ptr::write_bytes(buf.mapped, 0, bytes as usize) };
        Ok(StridesTable {
            buffer: buf.buffer,
            address: buf.address,
            buf,
            vram,
            bytes,
            strides_shadow: zeroed_atomics32(STRIDES_COUNT as usize),
            addresses_shadow: zeroed_atomics(STRIDES_COUNT as usize),
            gpu: std::sync::OnceLock::new(),
        })
    }

    /// True Architecture A: the card's writer, whose batches order this
    /// table's CPU writes behind the card's (once, at start-up).
    pub fn attach_gpu(&self, g: std::sync::Arc<crate::desc::gpu::GpuDesc>) {
        let _ = self.gpu.set(g);
    }

    /// `slot`'s entry as the card has it (the mapping; a slow read of card
    /// memory: tests and the oracle).
    pub fn mapped_entry(&self, slot: u32) -> (u32, u64) {
        if slot >= STRIDES_COUNT {
            return (0, 0);
        }
        (
            self.stride_word(slot).load(Ordering::Relaxed),
            self.address_word(slot).load(Ordering::Relaxed),
        )
    }

    /// The stride word of `slot` in the shadow.
    #[inline]
    fn stride_shadow(&self, slot: u32) -> &AtomicU32 {
        &self.strides_shadow[slot as usize]
    }

    /// The title-address word of `slot` in the shadow.
    #[inline]
    fn address_shadow(&self, slot: u32) -> &AtomicU64 {
        &self.addresses_shadow[slot as usize]
    }

    /// The stride word of `slot` in the mapping (stored, never read).
    fn stride_word(&self, slot: u32) -> &AtomicU32 {
        debug_assert!(slot < STRIDES_COUNT);
        // SAFETY: `slot < STRIDES_COUNT` (callers check), so the word is
        // inside the first 8 MiB of the mapped buffer; the mapping is 4-aligned
        // and lives as long as `self`. Atomic stores keep title threads that
        // write one slot at once race-free.
        unsafe { AtomicU32::from_ptr(self.buf.mapped.cast::<u32>().add(slot as usize)) }
    }

    /// The title-address word of `slot` in the mapping (stored, never read).
    fn address_word(&self, slot: u32) -> &AtomicU64 {
        debug_assert!(slot < STRIDES_COUNT);
        // SAFETY: as `stride_word`: inside the table at `ADDRESSES_AT`
        // (8 MiB, so 8-aligned).
        unsafe {
            AtomicU64::from_ptr(
                self.buf
                    .mapped
                    .add(ADDRESSES_AT as usize)
                    .cast::<u64>()
                    .add(slot as usize),
            )
        }
    }

    /// vk-desc-micro-opt: a hint that `slot`'s shadow words are read soon
    /// (the sync, with the heap's shadow lines): their lines are prefetched.
    /// Never faults, changes nothing.
    #[inline(always)]
    pub fn prefetch_slot(&self, slot: u32) {
        #[cfg(target_arch = "x86_64")]
        if let (Some(s), Some(a)) = (
            self.strides_shadow.get(slot as usize),
            self.addresses_shadow.get(slot as usize),
        ) {
            // SAFETY: `prefetcht0` only hints the cache; it never faults.
            #[allow(unused_unsafe)]
            unsafe {
                use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                _mm_prefetch::<{ _MM_HINT_T0 }>(s.as_ptr().cast::<i8>().cast_const());
                _mm_prefetch::<{ _MM_HINT_T0 }>(a.as_ptr().cast::<i8>().cast_const());
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = slot;
    }

    pub fn set(&self, slot: u32, stride: u32, title_address: u64) {
        if slot >= STRIDES_COUNT {
            return;
        }
        let ss = self.stride_shadow(slot);
        let sa = self.address_shadow(slot);
        // True Architecture A: an entry the card wrote (or will) is written
        // behind it in queue order, or in place over a stale shadow.
        if let Some(g) = self.gpu.get() {
            use crate::desc::gpu::CpuWrite;
            match g.core.cpu_write_stride(slot, stride, title_address) {
                CpuWrite::Plain => {}
                CpuWrite::Force => {
                    ss.store(stride, Ordering::Relaxed);
                    sa.store(title_address, Ordering::Relaxed);
                    self.stride_word(slot).store(stride, Ordering::Relaxed);
                    self.address_word(slot)
                        .store(title_address, Ordering::Relaxed);
                    return;
                }
                CpuWrite::Routed => {
                    ss.store(stride, Ordering::Relaxed);
                    sa.store(title_address, Ordering::Relaxed);
                    return;
                }
            }
        }
        // Title threads write disjoint slots: load, compare, store is enough
        // (and keeps an unchanged slot read-only in the cache).
        let new_stride = ss.load(Ordering::Relaxed) != stride;
        let new_address = sa.load(Ordering::Relaxed) != title_address;
        if !(new_stride || new_address) {
            return;
        }
        if new_stride {
            ss.store(stride, Ordering::Relaxed);
        }
        if new_address {
            sa.store(title_address, Ordering::Relaxed);
        }
        // vk-desc-fast-wave8 + Wave H14a: inside this thread's batch the
        // mapping's words are stored when it drops, tagged with which half
        // actually changed so `settle_wc` skips unchanged stride/address words.
        if self.wc_defer(slot, new_stride, new_address) {
            return;
        }
        if new_stride {
            self.stride_word(slot).store(stride, Ordering::Relaxed);
        }
        if new_address {
            self.address_word(slot)
                .store(title_address, Ordering::Relaxed);
        }
    }

    const STRIDE_DIRTY: u32 = 1 << 30;
    const ADDR_DIRTY: u32 = 1 << 31;
    const SLOT_MASK: u32 = (1 << 30) - 1;

    /// vk-desc-fast-wave8 / Wave H8d / Wave H14a: whether this thread batches
    /// this table's stores ([`Heap::wc_batch_with`]) in a single TLS access.
    #[inline]
    fn wc_defer(&self, slot: u32, new_stride: bool, new_address: bool) -> bool {
        debug_assert!(slot <= Self::SLOT_MASK);
        let me = self as *const StridesTable as usize;
        let tagged = slot
            | if new_stride { Self::STRIDE_DIRTY } else { 0 }
            | if new_address { Self::ADDR_DIRTY } else { 0 };
        WC_BATCH
            .try_with(|cell| {
                // SAFETY: thread-local; `settle_wc` never re-enters `WC_BATCH`.
                let b = unsafe { &mut *cell.get() };
                if b.strides_ptr != me {
                    return false;
                }
                b.strides.push(tagged);
                if b.strides.len() >= WC_BATCH_MAX {
                    self.settle_wc(b);
                }
                true
            })
            .unwrap_or(false)
    }

    /// Writes only the changed half(ves) of each tagged slot in `strides` to
    /// the write-combined mapping and records them into `strides_stored`.
    #[inline]
    fn write_wc_entries(&self, strides: &[u32], strides_stored: &mut Vec<(u32, u32, u64)>) {
        strides_stored.clear();
        for &tagged in strides.iter() {
            let s = tagged & Self::SLOT_MASK;
            let st = if tagged & Self::STRIDE_DIRTY != 0 {
                let v = self.stride_shadow(s).load(Ordering::Relaxed);
                self.stride_word(s).store(v, Ordering::Relaxed);
                v
            } else {
                0
            };
            let ad = if tagged & Self::ADDR_DIRTY != 0 {
                let v = self.address_shadow(s).load(Ordering::Relaxed);
                self.address_word(s).store(v, Ordering::Relaxed);
                v
            } else {
                0
            };
            strides_stored.push((tagged, st, ad));
        }
    }

    /// Rechecks `strides_stored` after a `SeqCst` fence; returns the number of
    /// entries re-stored due to concurrent writers.
    fn recheck_wc_entries(&self, strides_stored: &mut Vec<(u32, u32, u64)>) -> usize {
        let mut any_changed = false;
        for &(tagged, st, ad) in strides_stored.iter() {
            let s = tagged & Self::SLOT_MASK;
            if (tagged & Self::STRIDE_DIRTY != 0
                && self.stride_shadow(s).load(Ordering::Relaxed) != st)
                || (tagged & Self::ADDR_DIRTY != 0
                    && self.address_shadow(s).load(Ordering::Relaxed) != ad)
            {
                any_changed = true;
                break;
            }
        }
        if !any_changed {
            return 0;
        }
        let mut again = 0usize;
        for pass in 0..64 {
            if pass > 0 {
                std::sync::atomic::fence(Ordering::SeqCst);
            }
            strides_stored.retain_mut(|(tagged, st, ad)| {
                let s = *tagged & Self::SLOT_MASK;
                let mut changed = false;
                if *tagged & Self::STRIDE_DIRTY != 0 {
                    let nst = self.stride_shadow(s).load(Ordering::Relaxed);
                    if nst != *st {
                        self.stride_word(s).store(nst, Ordering::Relaxed);
                        *st = nst;
                        changed = true;
                    }
                }
                if *tagged & Self::ADDR_DIRTY != 0 {
                    let nad = self.address_shadow(s).load(Ordering::Relaxed);
                    if nad != *ad {
                        self.address_word(s).store(nad, Ordering::Relaxed);
                        *ad = nad;
                        changed = true;
                    }
                }
                changed
            });
            if strides_stored.is_empty() {
                break;
            }
            again += strides_stored.len();
        }
        if !strides_stored.is_empty() {
            wc_sfence();
        }
        again
    }

    /// The mapping's stores of this thread's listed slots: each slot's
    /// shadow words now, then a recheck once they are globally visible (as
    /// [`Heap`]'s settle).
    fn settle_wc(&self, b: &mut WcBatchState) {
        if b.strides.is_empty() {
            return;
        }
        wc_sfence();
        let WcBatchState {
            strides,
            strides_stored,
            ..
        } = b;
        self.write_wc_entries(strides, strides_stored);
        let first = strides_stored.len();
        let mut again = 0usize;
        if first != 0 {
            std::sync::atomic::fence(Ordering::SeqCst);
            again = self.recheck_wc_entries(strides_stored);
        }
        wc_count(first, again);
        strides.clear();
        strides_stored.clear();
    }

    /// A slot that is no longer a buffer reads 0 stride, 0 address.
    pub fn clear(&self, slot: u32) {
        self.set(slot, 0, 0);
    }

    /// Bytes of the buffer (what a root view of it binds).
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// `slot`'s stride and title address (the shadow; 0, 0 past the table).
    pub fn get(&self, slot: u32) -> (u32, u64) {
        if slot >= STRIDES_COUNT {
            return (0, 0);
        }
        // True Architecture A: the card's entry where the shadow is stale.
        if self
            .gpu
            .get()
            .and_then(|g| g.core.x.as_ref())
            .is_some_and(|x| x.st_stale(slot))
        {
            return self.mapped_entry(slot);
        }
        (
            self.stride_shadow(slot).load(Ordering::Relaxed),
            self.address_shadow(slot).load(Ordering::Relaxed),
        )
    }

    /// The bindless view table's records in this buffer, if it has them
    /// (`VICTORY_VK_BINDLESS_VIEWS=1`).
    pub fn vt_records(&self) -> Option<crate::desc::view_table::Records> {
        use crate::desc::view_table::{STRIDES_BYTES_VT, abi};
        if self.bytes < STRIDES_BYTES_VT || self.buf.mapped.is_null() {
            return None;
        }
        // SAFETY: the buffer is mapped for `bytes >= VT_REC_AT + VT_CAP * 16`
        // bytes and lives as long as `self` (the backend's, for the process;
        // the caller keeps the records no longer). `VT_REC_AT` is 16-aligned.
        Some(unsafe {
            crate::desc::view_table::Records::from_mapping(
                self.buf.mapped.add(abi::VT_REC_AT as usize),
                abi::VT_CAP,
            )
        })
    }

    /// Mirrors [`Heap::copy_slots`] (a copied buffer record keeps its stride).
    pub fn copy_slots(&self, dst: u32, src: u32, count: u32) {
        // Whatever fits in the table (a title slot is below it).
        let room = STRIDES_COUNT - dst.max(src).min(STRIDES_COUNT);
        let count = count.min(room);
        if count == 0 || dst == src {
            return;
        }
        // True Architecture A: each destination through `set` (its ordering
        // behind the card's writes), from the source's entry as the card has
        // it where the shadow is stale.
        if self.gpu.get().is_some_and(|g| g.core.x.is_some()) {
            let one = |i: u32| {
                let (sv, av) = self.get(src + i);
                self.set(dst + i, sv, av);
            };
            if dst <= src || u64::from(dst) >= u64::from(src) + u64::from(count) {
                (0..count).for_each(one);
            } else {
                (0..count).rev().for_each(one);
            }
            return;
        }
        let one = |i: u32| {
            let (d, s) = (dst + i, src + i);
            let sv = self.stride_shadow(s).load(Ordering::Relaxed);
            let av = self.address_shadow(s).load(Ordering::Relaxed);
            let ds = self.stride_shadow(d);
            let da = self.address_shadow(d);
            let new_s = ds.load(Ordering::Relaxed) != sv;
            let new_a = da.load(Ordering::Relaxed) != av;
            if !(new_s || new_a) {
                return;
            }
            if new_s {
                ds.store(sv, Ordering::Relaxed);
            }
            if new_a {
                da.store(av, Ordering::Relaxed);
            }
            if self.wc_defer(d, new_s, new_a) {
                return;
            }
            if new_s {
                self.stride_word(d).store(sv, Ordering::Relaxed);
            }
            if new_a {
                self.address_word(d).store(av, Ordering::Relaxed);
            }
        };
        if dst <= src || u64::from(dst) >= u64::from(src) + u64::from(count) {
            (0..count).for_each(one);
        } else {
            (0..count).rev().for_each(one);
        }
    }

    pub fn destroy(self, dev: &Device) {
        free_heap_buffer(dev, &self.buf, self.vram);
    }
}

/// True Architecture A's card tests (the heap's fields).
#[cfg(test)]
#[path = "xlat_e2e.rs"]
mod xlat_e2e;

#[cfg(test)]
mod tests {
    use super::*;

    /// Every length at every alignment: the bytes there, zeros past them.
    #[test]
    fn vk_cpu_mapped_descriptors_are_read_whole() {
        #[repr(align(16))]
        struct Mapped([u8; 48]);
        let m = Mapped(std::array::from_fn(|i| i as u8 + 1));
        for at in 0..16 {
            for n in 0..=16 {
                // SAFETY: at most 32 bytes into the array.
                let got = unsafe { read_mapped(m.0.as_ptr().add(at), n) };
                let mut want = [0u8; 16];
                want[..n].copy_from_slice(&m.0[at..at + n]);
                assert_eq!(got, want, "{n} bytes at {at}");
            }
        }
    }
    use crate::desc::TITLE_SLOTS;
    use crate::desc::test_shaders::{HEAP_READ, HEAP_STORE};
    use crate::error::Error;
    use crate::testkit::Kit;
    use victory_mem::Range;

    /// Sampler slots for the tests (the D3D12 sampler heap's size).
    const SAMPLERS: u32 = 2048;

    fn cache_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("vk-heap-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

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

    #[test]
    fn vk_gpu_buffer_descriptors_and_nulls_are_read_through_the_heap() {
        // A compute program reading a raw SRV, a CBV and a typed SRV at heap slots
        // 1,245,180.. (the top, as probe Q5), a null of each kind reading zero, and a
        // slot copied with copy_slots reading the same as its source.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let d = &dev.device;
        let heap = Heap::new(dev, TITLE_SLOTS).unwrap();
        assert_eq!((heap.slots, heap.stride), (TITLE_SLOTS, 16));
        let dir = cache_dir("read");
        let samplers = SamplerHeap::new(dev, SAMPLERS, &dir).unwrap();

        let raw = dev.buffer(64, usage(), host()).unwrap();
        raw.words()[..4].copy_from_slice(&[10, 11, 12, 13]);
        let cbv = dev.buffer(256, usage(), host()).unwrap();
        cbv.words()[..4].copy_from_slice(&[20, 21, 22, 23]);
        let typed = dev.buffer(64, usage(), host()).unwrap();
        typed.words()[..4].copy_from_slice(&[30, 31, 32, 33]);
        let out = dev.buffer(64, usage(), host()).unwrap();
        out.words().fill(0);

        let (raw_s, cbv_s, typed_s, out_s) = (1_245_180, 1_245_181, 1_245_182, TITLE_SLOTS - 1);
        let copy_s = 20;
        let nulls = [
            (10, NullKind::Storage),
            (11, NullKind::Uniform),
            (12, NullKind::UniformTexel),
            (13, NullKind::StorageTexel),
            (14, NullKind::SampledImage),
            (15, NullKind::StorageImage),
        ];
        let title = Range::new(0x2_0000_0000, 64);
        let held = heap
            .write_buffer(
                dev,
                raw_s,
                &BufferDesc::Storage {
                    address: raw.address,
                    len: 64,
                    writable: false,
                },
                Some(title),
            )
            .unwrap();
        assert_eq!(held, None, "a fresh slot holds no title range");
        heap.write_buffer(
            dev,
            cbv_s,
            &BufferDesc::Cbv {
                address: cbv.address,
                len: 256,
            },
            None,
        )
        .unwrap();
        heap.write_buffer(
            dev,
            typed_s,
            &BufferDesc::Texel {
                address: typed.address,
                len: 64,
                format: vk::Format::R32_UINT,
                writable: false,
            },
            None,
        )
        .unwrap();
        heap.write_buffer(
            dev,
            out_s,
            &BufferDesc::Storage {
                address: out.address,
                len: 64,
                writable: true,
            },
            None,
        )
        .unwrap();
        for (s, kind) in nulls {
            heap.write_null(s, kind).unwrap();
        }
        assert_eq!(heap.copy_slots(copy_s, raw_s, 1).unwrap(), vec![]);
        assert_eq!(heap.title_of(raw_s), Some(title));
        assert_eq!(
            heap.title_of(copy_s),
            Some(title),
            "a copy keeps the title range"
        );
        assert_eq!(heap.title_of(cbv_s), None);
        // Past the end: Exhausted (R11), never a write out of the buffer.
        assert!(matches!(
            heap.write_null(TITLE_SLOTS, NullKind::Storage),
            Err(Error::Exhausted(_))
        ));

        // The program: sets 0 and 1 from the heaps, the slots as push constants.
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
        // SAFETY: SPIR-V checked by spirv-val (test_shaders.rs).
        let module = unsafe {
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(HEAP_READ), None)
        }
        .unwrap();
        let ci = [vk::ComputePipelineCreateInfo::default()
            .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main"),
            )
            .layout(layout)];
        // D3: not robust. The chain is added on the stage (it is only read
        // by the create call below, while `rob` is alive).
        let mut rob = crate::shader::pipeline::robustness(false);
        let mut ci = ci;
        ci[0].stage.p_next = crate::shader::pipeline::robustness_p_next(&mut rob);
        // SAFETY: as above.
        let pipe = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) }
            .map_err(|(_, e)| e)
            .unwrap()[0];
        // SAFETY: the pipeline holds what it needs.
        unsafe { d.destroy_shader_module(module, None) };

        let slots: [u32; 11] = [raw_s, cbv_s, typed_s, out_s, copy_s, 10, 11, 12, 13, 14, 15];
        let bytes: Vec<u8> = slots.iter().flat_map(|s| s.to_le_bytes()).collect();
        dev.once(|cb| {
            // SAFETY: recording into `cb`; every object is alive until the wait.
            unsafe { d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe) };
            heap.bind(dev, &samplers, cb, layout, vk::PipelineBindPoint::COMPUTE);
            // SAFETY: as above; the range is the layout's.
            unsafe {
                d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                d.cmd_dispatch(cb, 1, 1, 1);
            }
            dev.host_read_barrier(cb);
        })
        .unwrap();
        let got = out.words()[..11].to_vec();
        k.vvl_check().unwrap();
        assert_eq!(&got[..4], &[11, 21, 32, 11], "raw, CBV, typed, copied slot");
        assert_eq!(&got[4..10], &[0; 6], "a null of each kind reads zero");
        assert_eq!(got[10], 0xC0FFEE);

        // SAFETY: idle (`once` waited).
        unsafe {
            d.destroy_pipeline(pipe, None);
            d.destroy_pipeline_layout(layout, None);
        }
        for b in [&raw, &cbv, &typed, &out] {
            dev.free(b);
        }
        heap.destroy(dev);
        samplers.destroy(dev);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Run 1118 (rung 1): a title compute program stored through heap UAV
    /// slots the vk heap never got (H08) and the card faulted writing
    /// 0x0..0x1000. Runs `HEAP_STORE` (not robust, as a title program
    /// without bounded root views) storing through slot 1000 (an SSBO) and
    /// 1001 (a storage texel buffer) after `prepare`, and returns whether the
    /// card finished and what the marker slot holds.
    fn store_through(k: &Kit, prepare: impl FnOnce(&Heap)) -> (bool, u32) {
        let dev = &k.dev;
        let d = &dev.device;
        let heap = Heap::new(dev, TITLE_SLOTS).unwrap();
        let dir = cache_dir("store");
        let samplers = SamplerHeap::new(dev, SAMPLERS, &dir).unwrap();
        let out = dev.buffer(64, usage(), host()).unwrap();
        out.words().fill(0);
        let (ssbo_s, texel_s, out_s) = (1000u32, 1001u32, 1002u32);
        heap.write_buffer(
            dev,
            out_s,
            &BufferDesc::Storage {
                address: out.address,
                len: 64,
                writable: true,
            },
            None,
        )
        .unwrap();
        prepare(&heap);
        let sets = [heap.set_layout, samplers.set_layout];
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(3 * 4)];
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
        // SAFETY: SPIR-V checked by spirv-val (test_shaders.rs).
        let module = unsafe {
            d.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(HEAP_STORE),
                None,
            )
        }
        .unwrap();
        let mut ci = [vk::ComputePipelineCreateInfo::default()
            .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main"),
            )
            .layout(layout)];
        // Not robust, as the title's heap-only programs (D3).
        let mut rob = crate::shader::pipeline::robustness(false);
        ci[0].stage.p_next = crate::shader::pipeline::robustness_p_next(&mut rob);
        // SAFETY: as above; `rob` is alive for the call.
        let pipe = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) }
            .map_err(|(_, e)| e)
            .unwrap()[0];
        // SAFETY: the pipeline holds what it needs.
        unsafe { d.destroy_shader_module(module, None) };
        let bytes: Vec<u8> = [ssbo_s, texel_s, out_s]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let ran = dev.once(|cb| {
            // SAFETY: recording into `cb`; every object is alive until the wait.
            unsafe { d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe) };
            heap.bind(dev, &samplers, cb, layout, vk::PipelineBindPoint::COMPUTE);
            // SAFETY: as above; the range is the layout's.
            unsafe {
                d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                d.cmd_dispatch(cb, 1, 1, 1);
            }
            dev.host_read_barrier(cb);
        });
        let finished = ran.is_ok();
        if let Err(e) = &ran {
            eprintln!("store_through: the dispatch did not finish: {e}");
        }
        let marker = out.words()[0];
        if finished {
            // SAFETY: idle (`once` waited).
            unsafe {
                d.destroy_pipeline(pipe, None);
                d.destroy_pipeline_layout(layout, None);
            }
            dev.free(&out);
            heap.destroy(dev);
            samplers.destroy(dev);
        }
        let _ = std::fs::remove_dir_all(&dir);
        (finished, marker)
    }

    /// Run 1719: the TLAS slot refresh writes the slots that still name its
    /// structure when the card runs it, and leaves one the CPU has given to
    /// another view (or another structure) since the refresh was recorded.
    #[test]
    fn vk_gpu_the_tlas_refresh_writes_only_slots_still_tagged() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let heap = Heap::new(dev, TITLE_SLOTS).unwrap();
        if heap.accel_size == 0 || heap.tags.is_none() {
            eprintln!("skipped: no acceleration structures or TLAS slot tags in the heap");
            heap.destroy(dev);
            return;
        }
        let (kept, given, other, probe, copy) = (100u32, 101u32, 102u32, 103u32, 104u32);
        let (tag, other_tag) = (0x015d_3ef0u32, 0x99u32);
        heap.write_accel(dev, kept, 0, tag).unwrap();
        heap.write_accel(dev, given, 0, tag).unwrap();
        heap.write_accel(dev, other, 0, other_tag).unwrap();
        // The title gives `given` to another view before the card runs the refresh.
        heap.write_null(given, NullKind::SampledImage).unwrap();
        assert_eq!(heap.accel_tag(given), 0, "a CPU store clears the tag");
        // A copy of a tagged slot names its structure too.
        heap.copy_slots(copy, kept, 1).unwrap();
        assert_eq!(heap.accel_tag(copy), tag);
        let (given_before, other_before) = (heap.card_slot(given), heap.card_slot(other));
        // The new structure's descriptor, as the CPU would write it.
        let address = 0x0000_0042_0000_0100u64;
        heap.write_accel(dev, probe, address, 0).unwrap();
        let want = heap.card_slot(probe);
        assert_ne!(
            want,
            heap.card_slot(kept),
            "the structure's descriptor is new"
        );
        dev.once(|cb| {
            assert!(
                heap.record_refresh_accel(dev, cb, &[kept, given, other, copy], tag, address)
                    .unwrap()
            );
        })
        .unwrap();
        assert_eq!(
            heap.card_slot(kept),
            want,
            "a slot still naming the structure"
        );
        assert_eq!(heap.card_slot(copy), want, "a copy of one");
        assert_eq!(
            heap.card_slot(given),
            given_before,
            "a slot given to a null since"
        );
        assert_eq!(
            heap.card_slot(other),
            other_before,
            "a slot naming another structure"
        );
        heap.destroy(dev);
    }

    /// The card's copy of `slot`'s tag (not the mirror). Tests.
    fn card_tag(heap: &Heap, slot: u32) -> u32 {
        heap.tags
            .as_ref()
            .map_or(0, |t| t.word(slot).load(Ordering::Relaxed))
    }

    /// vk-tlas-cas-fix (runs 1807/1813/1814): the write-combined batch
    /// (vk-desc-fast-wave8) defers a slot's heap store to its settle. A
    /// tagged slot the batch overwrites has its tag cleared on the card at
    /// once, so a refresh that runs before the settle leaves the slot alone
    /// (and the settle's bytes win); a slot the batch tags gets its
    /// structure's bytes in the heap before the tag, so a refresh never
    /// swaps out the bytes the slot held before.
    #[test]
    fn vk_gpu_a_wc_batch_overwrite_of_a_tagged_slot_beats_the_tlas_refresh() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let heap = Heap::new(dev, TITLE_SLOTS).unwrap();
        if heap.accel_size == 0 || heap.tags.is_none() {
            eprintln!("skipped: no acceleration structures or TLAS slot tags in the heap");
            heap.destroy(dev);
            return;
        }
        let (given, retagged, copied, kept) = (200u32, 201u32, 202u32, 203u32);
        let tag = 0x0042_1234u32;
        let address = 0x0000_0042_0000_0200u64;
        // The structure's old build (an address, so its bytes are not a null's).
        let old = 0x0000_0041_0000_0100u64;
        heap.write_accel(dev, given, old, tag).unwrap();
        heap.write_accel(dev, kept, old, tag).unwrap();
        heap.write_null(retagged, NullKind::Storage).unwrap();
        heap.write_null(copied, NullKind::Storage).unwrap();
        let accel_old = heap.card_slot(kept);
        let null_image = heap.nulls[NullKind::SampledImage.index()];
        assert_ne!(accel_old, null_image);
        // The new structure's descriptor, as the CPU would write it.
        let probe = 210u32;
        heap.write_accel(dev, probe, address, 0).unwrap();
        let want = heap.card_slot(probe);
        assert_ne!(want, accel_old);
        {
            let batch = heap.wc_batch();
            if !batch.is_on() {
                eprintln!("skipped: the write-combined batch is off");
                drop(batch);
                heap.destroy(dev);
                return;
            }
            // Given to an image view: the store waits for the settle, the
            // tag's clear does not.
            heap.write_null(given, NullKind::SampledImage).unwrap();
            assert_eq!(heap.card_slot(given), accel_old, "the store is deferred");
            assert_eq!(card_tag(&heap, given), 0, "the clear is not");
            // A null overwritten (deferred), then the structure written over
            // it in the same batch: its bytes land before its tag.
            heap.write_null(retagged, NullKind::SampledImage).unwrap();
            heap.write_accel(dev, retagged, old, tag).unwrap();
            assert_eq!(card_tag(&heap, retagged), tag);
            assert_eq!(
                heap.card_slot(retagged),
                accel_old,
                "tagged with its bytes in the heap"
            );
            // A copy of a tagged slot over a slot the batch has pending.
            heap.write_null(copied, NullKind::SampledImage).unwrap();
            heap.copy_slots(copied, kept, 1).unwrap();
            assert_eq!(card_tag(&heap, copied), tag);
            assert_eq!(
                heap.card_slot(copied),
                accel_old,
                "the copy's bytes before its tag"
            );
            // The refresh runs on the card before the batch settles.
            dev.once(|cb| {
                assert!(
                    heap.record_refresh_accel(
                        dev,
                        cb,
                        &[given, retagged, copied, kept],
                        tag,
                        address
                    )
                    .unwrap()
                );
            })
            .unwrap();
            assert_eq!(
                heap.card_slot(kept),
                want,
                "a slot still naming the structure"
            );
            assert_eq!(heap.card_slot(retagged), want, "re-tagged in the batch");
            assert_eq!(heap.card_slot(copied), want, "copied in the batch");
            assert_eq!(heap.card_slot(given), accel_old, "given away: left alone");
        }
        // The settle stores the image null over `given`.
        assert_eq!(heap.card_slot(given), null_image, "the batch's store wins");
        assert_eq!(card_tag(&heap, given), 0);
        heap.destroy(dev);
    }

    #[test]
    fn vk_gpu_a_store_through_a_null_heap_slot_is_dropped() {
        // vk-lead 12-02 (run 1118): D3D12 null descriptors drop stores; with
        // nullDescriptor ours must too, also in a program that is not robust.
        let Some(k) = Kit::for_test() else { return };
        let (finished, marker) = store_through(k, |heap| {
            heap.write_null(1000, NullKind::Storage).unwrap();
            heap.write_null(1001, NullKind::StorageTexel).unwrap();
            eprintln!(
                "null descriptor bytes: storage {:02x?} storage texel {:02x?}",
                heap.nulls[NullKind::Storage.index()],
                heap.nulls[NullKind::StorageTexel.index()]
            );
        });
        assert!(finished, "a store through a null slot lost the device");
        assert_eq!(marker, 0xC0FFEE);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_a_store_through_a_never_written_heap_slot_is_dropped() {
        // vk-lead 12-02 (run 1118): a slot the heap never wrote (H08: the
        // title wrote its record as raw bytes nobody saw) must not take the
        // card down. Run alone: a failure loses the device.
        let Some(k) = Kit::for_test() else { return };
        let (finished, marker) = store_through(k, |_| {});
        assert!(
            finished,
            "a store through a never-written slot lost the device (run 1118)"
        );
        assert_eq!(marker, 0xC0FFEE);
    }

    /// 12-16 audit: the card's descriptor writers (B4, true Architecture A)
    /// stay off on any card but NVIDIA (AMD's descriptors are not what their
    /// programs pack), unless `VICTORY_VK_GPU_DESC_ANY_VENDOR=1`.
    #[test]
    fn vk_cpu_gpu_desc_is_refused_off_nvidia() {
        assert_eq!(gpu_desc_vendor_refusal_with(0x10de, false), None);
        assert_eq!(gpu_desc_vendor_refusal_with(0x10de, true), None);
        for vendor in [0x1002, 0x8086, 0x13b5, 0] {
            let why = gpu_desc_vendor_refusal_with(vendor, false);
            assert!(why.is_some_and(|w| w.contains("not an NVIDIA card")));
            assert_eq!(gpu_desc_vendor_refusal_with(vendor, true), None);
        }
    }

    /// 12-16 audit: the strict probe's cases are ones the plain packing
    /// model can state (a range that fits the 32-bit length word, an
    /// address under 48 bits, 4-byte aligned as a raw view's).
    #[test]
    fn vk_cpu_fast_buf_desc_strict_cases_fit_the_packing() {
        let f = FastBufDesc {
            lo_mask: 0xabcd_0000_0000_0000,
            hi_mask: 0x1234_5678_0000_0000,
            len_sub: 1,
        };
        for (address, len) in [
            (0x0000_0010_0000_0004u64, 0x13u64),
            (0x0000_0023_4567_89c4, 0x7),
            (0x0000_7fff_fff0_0000, 0xffff_fff0),
            (0x0000_0000_0002_0014, 0x1),
        ] {
            assert_eq!(address % 4, 0);
            assert!(address < 1 << 48);
            let b = f.pack(address, len).unwrap();
            assert_eq!(
                u64::from_le_bytes(b[..8].try_into().unwrap()),
                address | f.lo_mask
            );
            assert_eq!(
                u64::from_le_bytes(b[8..].try_into().unwrap()),
                (len - 1) | f.hi_mask
            );
        }
    }

    /// vk-desc-sync-opt: a descriptor's bytes as a slot's 16 are its own
    /// bytes, zero past its length, whatever the rest of its buffer holds;
    /// a wider one is refused.
    #[test]
    fn desc_bytes_16_keeps_the_descriptor_and_zeroes_the_rest() {
        let bytes: [u8; crate::desc::DESC_BYTES_MAX] = std::array::from_fn(|k| 0xA0 ^ k as u8);
        for len in 0..=32u8 {
            let d = crate::desc::DescBytes { bytes, len };
            let got = desc_bytes_16(&d);
            if len > 16 {
                assert_eq!(got, None, "len {len}");
                continue;
            }
            let mut want = [0u8; 16];
            want[..usize::from(len)].copy_from_slice(&bytes[..usize::from(len)]);
            assert_eq!(got, Some(want), "len {len}");
        }
    }

    /// Wave 31: `Heap::tag`/`Heap::untag`'s mirror and `ever` bits as they
    /// use them, with or without the filter: a slot whose bit is clear has
    /// a 0 in the mirror, so the filtered untag clears exactly the tags the
    /// plain one does. Four threads on disjoint slots (title threads write
    /// disjoint slots) sharing the bits' words, as on a heap.
    #[test]
    fn vk_cpu_w31_untag_filter_clears_what_the_mirror_says() {
        const SLOTS: u32 = 4096;
        let mirror: Vec<AtomicU32> = (0..SLOTS).map(|_| AtomicU32::new(0)).collect();
        let plain: Vec<AtomicU32> = (0..SLOTS).map(|_| AtomicU32::new(0)).collect();
        let ever = zeroed_atomics((SLOTS as usize).div_ceil(64));
        let ever_coarse = zeroed_atomics(ever.len().div_ceil(64));
        let skips = AtomicU64::new(0);
        std::thread::scope(|s| {
            for t in 0..4u32 {
                let (mirror, plain, ever, ever_coarse, skips) =
                    (&mirror, &plain, &ever, &ever_coarse, &skips);
                s.spawn(move || {
                    let mut x = 0x9E37_79B9u32.wrapping_mul(t + 1) | 1;
                    for _ in 0..200_000 {
                        x ^= x << 13;
                        x ^= x >> 17;
                        x ^= x << 5;
                        // Slot `4k + t`: thread `t`'s own; their bit words
                        // are shared with the other threads'.
                        let slot = (x % (SLOTS / 4)) * 4 + t;
                        let i = slot as usize;
                        if x % 7 == 0 {
                            // `tag(slot, n)`, n != 0 (or 0: a clear).
                            let tag = (x >> 8) % 3;
                            if tag != 0 {
                                ever_mark(ever, ever_coarse, slot);
                            }
                            mirror[i].store(tag, Ordering::Relaxed);
                            plain[i].store(tag, Ordering::Relaxed);
                        } else {
                            // `untag(slot)`: filtered, and as before.
                            if ever_has(ever, ever_coarse, slot) {
                                mirror[i].store(0, Ordering::Relaxed);
                            } else {
                                assert_eq!(mirror[i].load(Ordering::Relaxed), 0, "slot {slot}");
                                skips.fetch_add(1, Ordering::Relaxed);
                            }
                            plain[i].store(0, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        for i in 0..SLOTS as usize {
            assert_eq!(
                mirror[i].load(Ordering::Relaxed),
                plain[i].load(Ordering::Relaxed),
                "slot {i}"
            );
            if mirror[i].load(Ordering::Relaxed) != 0 {
                assert!(
                    ever_has(&ever, &ever_coarse, i as u32),
                    "slot {i}: tagged, bit clear"
                );
            }
        }
        assert!(skips.load(Ordering::Relaxed) > 0);
        // Past the bits, the mirror decides.
        assert!(ever_has(&ever, &ever_coarse, SLOTS * 64));
    }

    /// Binding 1's (`image: false`) or 2's slot `slot`, read from the
    /// mapping: its stride's bytes (a write-combined read: tests only).
    fn side_mapped(heap: &Heap, image: bool, slot: u32) -> Vec<u8> {
        let (base, stride) = if image { heap.image } else { heap.texel }.unwrap();
        let at = base + slot as usize * stride as usize;
        // SAFETY: inside the binding (`slot < slots`), in the mapping.
        (0..stride as usize)
            .map(|k| unsafe { std::ptr::read_volatile(heap.buf.mapped.add(at + k)) })
            .collect()
    }

    /// vk-desc-sync-opt: the side arrays' stores (one store of the driver's
    /// descriptor size, no `memcpy`) put each slot's descriptor bytes in the
    /// mapping, as its shadow holds them, and leave the neighbours alone:
    /// image writes, image nulls over them, texels and texel nulls.
    #[test]
    fn vk_gpu_side_array_stores_put_the_shadows_bytes_in_the_mapping() {
        let Some(k) = Kit::for_test() else { return };
        let heap = Heap::new(&k.dev, crate::desc::HOST_VIEW_SLOTS).unwrap();
        let (Some((_, image_stride)), Some((_, texel_stride))) = (heap.image, heap.texel) else {
            return; // no side arrays (`VICTORY_VK_TEXEL_ARRAY=0`)
        };
        eprintln!("side strides: image {image_stride}, texel {texel_stride}");
        let shadow = |s: &[AtomicU64], slot: u32, n: u64| {
            let i = slot as usize * 2;
            let mut b = [0u8; 16];
            b[..8].copy_from_slice(&s[i].load(Ordering::Relaxed).to_le_bytes());
            b[8..].copy_from_slice(&s[i + 1].load(Ordering::Relaxed).to_le_bytes());
            b[..n as usize].to_vec()
        };
        let slots = [500u32, 501, 502, 77_777, TITLE_SLOTS - 1];
        let neighbour = side_mapped(&heap, true, 503);
        // A made-up image descriptor (its size the driver's): bytes the
        // card never reads, written and read back from the mapping only.
        let len = heap.sizes.sampled.max(heap.sizes.storage_image) as u8;
        for (n, &slot) in slots.iter().enumerate() {
            let bytes: [u8; crate::desc::DESC_BYTES_MAX] =
                std::array::from_fn(|j| 0x31 + j as u8 + n as u8 * 7);
            let d = crate::desc::DescBytes { bytes, len };
            heap.write_image(slot, &d).unwrap();
            let got = side_mapped(&heap, true, slot);
            assert_eq!(
                got,
                heap.image_shadow.slot_bytes(slot).unwrap()[..image_stride as usize].to_vec(),
                "image {slot}"
            );
            assert_eq!(&got[..usize::from(len)], &bytes[..usize::from(len)]);
            assert_eq!(heap.slot_bytes(slot).unwrap(), desc_bytes_16(&d).unwrap());
        }
        // Slot 503, after 502, was not written by 502's store.
        assert_eq!(side_mapped(&heap, true, 503), neighbour, "a neighbour");
        for &slot in &slots {
            heap.write_null(slot, NullKind::Storage).unwrap();
            assert_eq!(
                side_mapped(&heap, true, slot),
                heap.nulls[NullKind::SampledImage.index()][..image_stride as usize],
                "the image null over {slot}"
            );
        }
        let d = BufferDesc::Texel {
            address: 0x1_0000,
            len: 256,
            format: vk::Format::R32_UINT,
            writable: false,
        };
        for &slot in &slots {
            heap.write_texel(&k.dev, slot, Some(&d)).unwrap();
            let got = side_mapped(&heap, false, slot);
            assert_eq!(
                got,
                shadow(&heap.texel_shadow, slot, texel_stride),
                "texel {slot}"
            );
            heap.write_texel(&k.dev, slot, None).unwrap();
            assert_eq!(
                side_mapped(&heap, false, slot),
                heap.nulls[NullKind::UniformTexel.index()][..texel_stride as usize],
                "the texel null over {slot}"
            );
        }
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_a_slot_nothing_wrote_holds_the_image_null_not_texture_header_0() {
        // r1s (runs 1120-1138): zero bytes are texture header 0 on NVIDIA; a
        // slot nothing wrote must read as a null image. The old heap left zeros.
        let Some(k) = Kit::for_test() else { return };
        // r1u: the host heap is the title's slots and the null slot view
        // indices clamp to, past them.
        let heap = Heap::new(&k.dev, crate::desc::HOST_VIEW_SLOTS).unwrap();
        let null = heap.nulls[NullKind::SampledImage.index()];
        for slot in [0, 1, 340_852, TITLE_SLOTS - 1, crate::desc::NULL_VIEW_SLOT] {
            assert_eq!(heap.slot_bytes(slot), Some(null), "slot {slot}");
        }
        // A buffer null written over one is the buffer's own null again.
        heap.write_null(7, NullKind::Storage).unwrap();
        assert_eq!(
            heap.slot_bytes(7),
            Some(heap.nulls[NullKind::Storage.index()])
        );
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_a_texel_descriptor_does_not_name_its_buffer_as_a_storage_one_does() {
        // r1u (run 1142): 89d08e5 read its StorageTexel slot 933861 raw and the card
        // faulted at the slot's first word, 0xd71d5260, a quarter of the R32 buffer's
        // address 0x35c754980. A slot's kind must be the kind the shader reads: the
        // descriptor bytes of a texel buffer are not those of a storage buffer of the
        // same range, so translated shaders (raw reads) need storage descriptors.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let heap = Heap::new(dev, TITLE_SLOTS).unwrap();
        let buf = dev.buffer(4096, usage(), host()).unwrap();
        let address = buf.address + 256;
        heap.write_buffer(
            dev,
            1,
            &BufferDesc::Storage {
                address,
                len: 1024,
                writable: true,
            },
            None,
        )
        .unwrap();
        heap.write_buffer(
            dev,
            2,
            &BufferDesc::Texel {
                address,
                len: 1024,
                format: vk::Format::R32_UINT,
                writable: true,
            },
            None,
        )
        .unwrap();
        let (storage, texel) = (heap.slot_bytes(1).unwrap(), heap.slot_bytes(2).unwrap());
        let first = |b: [u8; 16]| u64::from_le_bytes(b[..8].try_into().unwrap());
        eprintln!(
            "address {address:#x}: storage first word {:#x}, R32_UINT texel first word {:#x}",
            first(storage),
            first(texel)
        );
        assert_ne!(storage, texel);
        dev.free(&buf);
        heap.destroy(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_w28a_root_view_packing_is_the_drivers_bytes() {
        // Wave 28A: every root-view descriptor `RootViewLayout::write_fast`
        // packs directly is bit-exact `vkGetDescriptorEXT`'s (what
        // `RootViewLayout::write` gives): nulls, a real buffer's addresses,
        // 4-aligned addresses, every range class up to
        // maxStorageBufferRange, in every binding.
        let Some(k) = Kit::for_test() else { return };
        // Earlier tests' messages are theirs.
        let _ = k.vvl_check();
        let dev = &k.dev;
        let heap = Heap::new(dev, TITLE_SLOTS).unwrap();
        let dbuf = dev.dbuf.as_ref().unwrap();
        let layout = heap.root_views.layout;
        eprintln!("root-view packing: {:?}", layout.fast);
        let buf = dev.buffer(1 << 20, usage(), host()).unwrap();
        let max = u64::from(dev.props.limits.max_storage_buffer_range);
        let mut cases: Vec<(u64, u64)> = vec![
            (0, 0),
            (buf.address, 0),
            (buf.address, 1),
            (buf.address, 16),
            (buf.address + 16, 1 << 20),
            (buf.address + 4, 12),
            (buf.address + 8, 100),
            (buf.address + 12, 0xFFFF),
            (buf.address, max),
            (buf.address, max - 1),
            (buf.address + 64, 1 << 16),
        ];
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for i in 0..20_000u32 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let align = if i % 2 == 0 { 16 } else { 4 };
            let address = (x & 0x0000_00FF_FFFF_FFFF) / align * align;
            let range = match i % 5 {
                0 => (x >> 40) & 0xFF,
                1 => (x >> 32) & 0xF_FFFF,
                2 => ((x >> 20) & 0xFFFF_FFFF).min(max),
                3 => max,
                _ => 16 * ((x >> 50) & 0x3FF),
            };
            cases.push((if range == 0 { 0 } else { address }, range));
        }
        let (mut fast, mut total) = (0usize, 0usize);
        for (i, &(address, range)) in cases.iter().enumerate() {
            let binding = (i % crate::shader::layout::ROOT_VIEW_BINDINGS as usize) as u32;
            let mut want = vec![0xAAu8; layout.size as usize];
            let mut got = want.clone();
            // Synthetic addresses and ranges past the buffer: the driver
            // packs them; VVL would report them (as for the heap's probes).
            let (direct, again) = crate::device::unvalidated(|| {
                layout.write(dbuf, &mut want, binding, address, range);
                (
                    layout.write_fast(dbuf, &mut got, binding, address, range),
                    layout.driver_bytes(dbuf, address, range),
                )
            });
            assert_eq!(
                got, want,
                "binding {binding} address {address:#x} range {range:#x} (direct {direct})"
            );
            assert_eq!(
                again[..layout.desc_size],
                want[layout.offsets[binding as usize] as usize..][..layout.desc_size]
            );
            fast += usize::from(direct);
            total += 1;
        }
        eprintln!("root-view packing: {fast} of {total} packed directly, all bit-exact");
        if layout.fast.is_some() {
            assert!(fast * 2 > total, "most root views are packed directly");
        }
        dev.free(&buf);
        heap.destroy(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_cpu_w28a_root_view_span_and_packing() {
        // Wave 28A: a record's copied span covers exactly its bindings, and
        // the packing's limits send the rest to the driver.
        let mut l = RootViewLayout {
            size: 512,
            desc_size: 16,
            align: 64,
            ordered: true,
            ..Default::default()
        };
        for (i, o) in l.offsets.iter_mut().enumerate() {
            *o = i as u64 * 16;
        }
        assert_eq!(l.span(0), None);
        assert_eq!(l.span(0b1), Some((0, 16)));
        assert_eq!(l.span(0b1010_0000), Some((80, 128)));
        assert_eq!(l.span(1 << 31), Some((496, 512)));
        // Unordered offsets: the loop finds the same span.
        l.ordered = false;
        l.offsets.swap(5, 7);
        assert_eq!(l.span(0b1010_0000), Some((80, 128)));
        assert_eq!(l.span(0b0010_0000), Some((112, 128)));
        let f = RootViewFast {
            lo_mask: 0,
            hi_mask: 0x0000_0001_0000_0000,
            len_sub: 0,
            null: [7; 16],
            unaligned: false,
            max_range: 0x4000_0000,
        };
        assert_eq!(f.pack(0x1234_0000, 0), Some([7; 16]), "range 0: the null");
        assert_eq!(f.pack(0x1234_0004, 16), None, "unaligned: the driver");
        assert_eq!(
            f.pack(0x1234_0000, 0x4000_0001),
            None,
            "past the verified range"
        );
        let b = f.pack(0x1234_0000, 0x40).unwrap();
        assert_eq!(u64::from_le_bytes(b[..8].try_into().unwrap()), 0x1234_0000);
        assert_eq!(
            u64::from_le_bytes(b[8..].try_into().unwrap()),
            0x0000_0001_0000_0040
        );
        let f = RootViewFast {
            unaligned: true,
            ..f
        };
        assert!(f.pack(0x1234_0004, 16).is_some());
    }

    #[test]
    fn vk_gpu_storage_descriptor_bytes_of_misaligned_addresses() {
        // Neon 12-03 (run 1231: misaligned_ssbo_ro 238k, the geometry spikes): whether
        // a storage descriptor below minStorageBufferOffsetAlignment keeps the
        // address's low bits, or the card rounds them away.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let heap = Heap::new(dev, TITLE_SLOTS).unwrap();
        let buf = dev.buffer(4096, usage(), host()).unwrap();
        for (i, off) in [256u64, 260, 264, 268, 272].into_iter().enumerate() {
            let address = buf.address + off;
            heap.write_buffer(
                dev,
                i as u32 + 1,
                &BufferDesc::Storage {
                    address,
                    len: 1024,
                    writable: false,
                },
                None,
            )
            .unwrap();
            eprintln!(
                "storage {address:#x} (+{}): {:02x?}",
                off - 256,
                heap.slot_bytes(i as u32 + 1).unwrap()
            );
        }
        dev.free(&buf);
        heap.destroy(dev);
    }

    #[test]
    fn vk_gpu_a_store_through_an_image_null_read_as_a_buffer_is_dropped() {
        // r1s (runs 1137/1138): on the 5070 Ti an image's null descriptor is
        // ff ff ff ff then zeros, and zero bytes are texture header 0, not a
        // null, so a slot the mirror never wrote reads as some image. If a
        // buffer read of the image-null bytes is safe too, never-written slots
        // can hold them. Run alone (t3 first): a failure loses the device.
        let Some(k) = Kit::for_test() else { return };
        let (finished, marker) = store_through(k, |heap| {
            let n = heap.nulls[NullKind::SampledImage.index()];
            eprintln!("image null bytes: {n:02x?}");
            heap.store(1000, &n);
            heap.store(1001, &n);
        });
        assert!(
            finished,
            "a store through an image-null slot read as a buffer lost the device"
        );
        assert_eq!(marker, 0xC0FFEE);
        k.vvl_check().unwrap();
    }

    /// vk-w20a: a copy that skips destinations leaves them (bytes and title
    /// range) as they were and copies the rest.
    #[test]
    fn vk_gpu_a_copy_leaves_the_skipped_destinations_as_they_are() {
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let heap = Heap::new(dev, TITLE_SLOTS).unwrap();
        let buf = dev.buffer(1 << 12, usage(), host()).unwrap();
        let base = 0x3_0000_0000u64;
        for s in 0..16u32 {
            let d = BufferDesc::Storage {
                address: buf.address + u64::from(s) * 16,
                len: 16,
                writable: false,
            };
            heap.write_buffer(dev, s, &d, Some(Range::new(base + u64::from(s) * 16, 16)))
                .unwrap();
        }
        let before: Vec<_> = (8..12).map(|s| heap.slot_bytes(s)).collect();
        let held = heap.copy_slots_skip(8, 0, 4, &[1, 3]).unwrap();
        // The two copied destinations give back what they named.
        assert_eq!(
            held,
            vec![
                Range::new(base + 8 * 16, 16),
                Range::new(base + 10 * 16, 16)
            ]
        );
        assert_eq!(heap.slot_bytes(8), heap.slot_bytes(0));
        assert_eq!(heap.slot_bytes(10), heap.slot_bytes(2));
        assert_eq!(heap.slot_bytes(9), before[1], "skipped");
        assert_eq!(heap.slot_bytes(11), before[3], "skipped");
        assert_eq!(heap.title_of(9), Some(Range::new(base + 9 * 16, 16)));
        assert_eq!(heap.title_of(8), Some(Range::new(base, 16)));
        // No skips: the plain copy.
        heap.copy_slots_skip(8, 0, 4, &[]).unwrap();
        assert!((0..4).all(|i| heap.slot_bytes(8 + i) == heap.slot_bytes(i)));
        dev.free(&buf);
        heap.destroy(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_a_million_writes_and_100k_slot_copies_with_times() {
        // The title's table fillers write and copy records at this rate. Times are
        // printed; their bounds hold on Windows only (t3's card is another one).
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let heap = Heap::new(dev, TITLE_SLOTS).unwrap();
        let buf = dev.buffer(1 << 16, usage(), host()).unwrap();
        let base = 0x3_0000_0000u64;
        const N: u32 = 1_000_000;
        const C: u32 = 100_000;
        let t = std::time::Instant::now();
        for s in 0..N {
            let d = BufferDesc::Storage {
                address: buf.address + u64::from(s % 4096) * 16,
                len: 16,
                writable: false,
            };
            heap.write_buffer(dev, s, &d, Some(Range::new(base + u64::from(s) * 16, 16)))
                .unwrap();
        }
        let writes = t.elapsed();
        let t = std::time::Instant::now();
        let held = heap.copy_slots(N, 0, C).unwrap();
        let copies = t.elapsed();
        assert!(held.is_empty(), "the copies' slots held nothing before");
        for s in [0, 1, C / 2, C - 1] {
            assert_eq!(heap.title_of(N + s), heap.title_of(s));
            assert_eq!(
                heap.title_of(s),
                Some(Range::new(base + u64::from(s) * 16, 16))
            );
        }
        // Copying over them again returns what they held, for the caller to unpin.
        let held = heap.copy_slots(N, C, C).unwrap();
        assert_eq!(held.len(), C as usize);
        assert_eq!(held[0], Range::new(base, 16));
        assert_eq!(
            heap.title_of(N),
            Some(Range::new(base + u64::from(C) * 16, 16))
        );
        // A write over a buffer slot returns its range; a null drops it.
        assert_eq!(
            heap.write_null(7, NullKind::Storage).unwrap(),
            Some(Range::new(base + 7 * 16, 16))
        );
        assert_eq!(heap.title_of(7), None);
        assert!(matches!(
            heap.copy_slots(TITLE_SLOTS - 10, 0, 11),
            Err(Error::Exhausted(_))
        ));
        eprintln!(
            "heap: {N} writes {:?} ({:.0} ns each), {C} copies {:?} ({:.0} ns each)",
            writes,
            writes.as_nanos() as f64 / f64::from(N),
            copies,
            copies.as_nanos() as f64 / f64::from(C),
        );
        if cfg!(windows) {
            // Probe Q5: vkGetDescriptorEXT 31-37 ns warm; a shadow copy is two
            // atomic loads and a 16 B store. This test build is opt-level 0
            // for workspace crates, so the bounds only catch the gross
            // mistakes: a lock, an allocation or a WC read per slot.
            assert!(
                writes.as_nanos() / u128::from(N) < 3000,
                "writes {writes:?}"
            );
            assert!(
                copies.as_nanos() / u128::from(C) < 1500,
                "copies {copies:?}"
            );
        }
        dev.free(&buf);
        heap.destroy(dev);
        k.vvl_check().unwrap();
    }

    #[test]
    fn vk_gpu_strides_table_has_the_shaders_layout() {
        // victory-shader's t255: [u32; 1<<21] strides at 0, [u64; 1<<21] title
        // addresses at 8 MiB (re-review 2 D6). Read back by copy.
        let Some(k) = Kit::for_test() else { return };
        let dev = &k.dev;
        let t = StridesTable::new(dev).unwrap();
        assert_eq!(ADDRESSES_AT, 8 << 20);
        assert_eq!(STRIDES_BYTES, 24 << 20);
        t.set(5, 12, 0x12_3456_7890);
        t.set(STRIDES_COUNT - 1, 4, 0xFF_0000_0000);
        t.copy_slots(100, 5, 1);
        t.set(6, 16, 0x40);
        t.clear(6);
        let back = dev
            .buffer(STRIDES_BYTES, vk::BufferUsageFlags::TRANSFER_DST, host())
            .unwrap();
        dev.once(|cb| {
            let r = [vk::BufferCopy::default().size(STRIDES_BYTES)];
            // SAFETY: both buffers alive until the wait; sizes match.
            unsafe { dev.device.cmd_copy_buffer(cb, t.buffer, back.buffer, &r) };
            dev.host_read_barrier(cb);
        })
        .unwrap();
        let w = back.words();
        let stride = |s: u32| w[s as usize];
        let addr = |s: u32| {
            let i = (ADDRESSES_AT / 4) as usize + s as usize * 2;
            u64::from(w[i]) | (u64::from(w[i + 1]) << 32)
        };
        assert_eq!((stride(5), addr(5)), (12, 0x12_3456_7890));
        assert_eq!((stride(100), addr(100)), (12, 0x12_3456_7890), "copied");
        assert_eq!((stride(6), addr(6)), (0, 0), "cleared");
        assert_eq!((stride(7), addr(7)), (0, 0), "never set");
        assert_eq!(
            (stride(STRIDES_COUNT - 1), addr(STRIDES_COUNT - 1)),
            (4, 0xFF_0000_0000)
        );
        dev.free(&back);
        t.destroy(dev);
        k.vvl_check().unwrap();
    }

    /// vk-desc-fast-wave8: the strides table read back from the mapping (a
    /// write-combined read: tests only): `slot`'s stride and title address.
    fn strides_mapped(t: &StridesTable, slot: u32) -> (u32, u64) {
        (
            t.stride_word(slot).load(Ordering::Relaxed),
            t.address_word(slot).load(Ordering::Relaxed),
        )
    }

    /// vk-desc-fast-wave8: inside a thread's batch, binding 0's, binding 1's
    /// and the strides table's shadows take each write at once and the
    /// mapping keeps its old bytes; when the batch drops the mapping holds
    /// every slot's shadow. A nested batch is inert; another thread's stores
    /// are not batched by this thread's guard.
    #[test]
    fn vk_gpu_a_wc_batch_stores_the_mapping_when_it_drops() {
        let Some(k) = Kit::for_test() else { return };
        let heap = Heap::new(&k.dev, crate::desc::HOST_VIEW_SLOTS).unwrap();
        let t = StridesTable::new(&k.dev).unwrap();
        let slots = [600u32, 601, 602, 603, 9_999, TITLE_SLOTS - 1];
        let desc = |n: u64| BufferDesc::Storage {
            address: 0x10_0000 + n * 0x100,
            len: 64,
            writable: false,
        };
        let texel = BufferDesc::Texel {
            address: 0x2_0000,
            len: 256,
            format: vk::Format::R32_UINT,
            writable: false,
        };
        let before: Vec<[u8; 16]> = slots.iter().map(|&s| heap.mapped_bytes(s)).collect();
        let texel_before: Option<Vec<Vec<u8>>> = heap.texel.map(|_| {
            slots
                .iter()
                .map(|&s| side_mapped(&heap, false, s))
                .collect()
        });
        {
            let batch = heap.wc_batch_with(Some(&t));
            if !batch.is_on() {
                eprintln!("write-combined batches are off (VICTORY_VK_DESC_WC_BATCH=0)");
            }
            assert!(!batch.is_on() || batch.strides_on());
            for (n, &s) in slots.iter().enumerate() {
                heap.write_buffer(&k.dev, s, &desc(n as u64), None).unwrap();
                heap.write_texel(&k.dev, s, Some(&texel)).unwrap();
                t.set(s, 4 + n as u32, 0x5000 + n as u64);
            }
            // The shadows took the writes; the mapping waits.
            for (n, &s) in slots.iter().enumerate() {
                assert_ne!(heap.slot_bytes(s).unwrap(), [0u8; 16]);
                assert_eq!(t.get(s), (4 + n as u32, 0x5000 + n as u64));
                if batch.is_on() {
                    assert_eq!(heap.mapped_bytes(s), before[n], "binding 0 {s} waits");
                    assert_eq!(strides_mapped(&t, s), (0, 0), "strides {s} wait");
                    if let Some(tb) = &texel_before {
                        assert_eq!(side_mapped(&heap, false, s), tb[n], "texel {s} waits");
                    }
                }
            }
            // Nested batches do nothing; the outer one settles.
            let inner = heap.wc_batch_with(Some(&t));
            assert!(!inner.is_on());
            drop(inner);
            if batch.is_on() {
                assert_eq!(heap.mapped_bytes(slots[0]), before[0], "an inner drop");
            }
            // Another thread stores at once.
            std::thread::scope(|sc| {
                sc.spawn(|| {
                    heap.write_buffer(&k.dev, 700, &desc(70), None).unwrap();
                    assert_eq!(heap.mapped_bytes(700), heap.slot_bytes(700).unwrap());
                });
            });
        }
        for (n, &s) in slots.iter().enumerate() {
            assert_eq!(
                heap.mapped_bytes(s),
                heap.slot_bytes(s).unwrap(),
                "binding 0 {s}"
            );
            assert_eq!(strides_mapped(&t, s), (4 + n as u32, 0x5000 + n as u64));
            if let Some((_, stride)) = heap.texel {
                assert_eq!(
                    side_mapped(&heap, false, s),
                    heap.texel_slot_bytes(s).unwrap()[..stride as usize].to_vec(),
                    "texel {s}"
                );
            }
        }
        // After the batch, stores go out at once again.
        heap.write_null(slots[0], NullKind::Storage).unwrap();
        assert_eq!(
            heap.mapped_bytes(slots[0]),
            heap.slot_bytes(slots[0]).unwrap()
        );
        t.clear(slots[0]);
        assert_eq!(strides_mapped(&t, slots[0]), (0, 0));
        t.destroy(&k.dev);
        k.vvl_check().unwrap();
    }

    /// vk-desc-fast-wave8: a batch longer than `WC_BATCH_MAX` settles early
    /// and ends whole, and a slot written twice in one batch ends as its
    /// last write.
    #[test]
    fn vk_gpu_a_long_wc_batch_settles_early_and_keeps_the_last_write() {
        let Some(k) = Kit::for_test() else { return };
        let heap = Heap::new(&k.dev, crate::desc::HOST_VIEW_SLOTS).unwrap();
        let n = (WC_BATCH_MAX * 3 + 17) as u32;
        let desc = |a: u64| BufferDesc::Storage {
            address: 0x40_0000 + a * 0x40,
            len: 32,
            writable: true,
        };
        {
            let batch = heap.wc_batch();
            for s in 0..n {
                heap.write_buffer(&k.dev, 20_000 + s, &desc(u64::from(s)), None)
                    .unwrap();
            }
            for s in (0..n).step_by(7) {
                heap.write_buffer(&k.dev, 20_000 + s, &desc(u64::from(s) + 1), None)
                    .unwrap();
            }
            if batch.is_on() {
                // The first WC_BATCH_MAX slots settled when the list filled.
                assert_eq!(
                    heap.mapped_bytes(20_001),
                    heap.slot_bytes(20_001).unwrap(),
                    "settled early"
                );
            }
        }
        for s in 0..n {
            let slot = 20_000 + s;
            assert_eq!(
                heap.mapped_bytes(slot),
                heap.slot_bytes(slot).unwrap(),
                "{slot}"
            );
        }
        k.vvl_check().unwrap();
    }

    /// vk-desc-fast-wave8: batches on many threads (64-slot pages, as the
    /// sync's) over the same slots (even ones), and an immediate writer of
    /// their neighbours in the same lines (odd ones), leave binding 0's
    /// mapping equal to its shadow everywhere.
    #[test]
    fn vk_gpu_wc_batches_and_immediate_writers_leave_the_mapping_as_the_shadow() {
        let Some(k) = Kit::for_test() else { return };
        let heap = Heap::new(&k.dev, crate::desc::HOST_VIEW_SLOTS).unwrap();
        const FROM: u32 = 30_000;
        const N: u32 = 4096;
        let desc = |a: u64| BufferDesc::Storage {
            address: 0x80_0000 + (a & 0xffff) * 0x10,
            len: 16,
            writable: a & 1 == 0,
        };
        std::thread::scope(|sc| {
            for t in 0..6u32 {
                let heap = &heap;
                let dev = &k.dev;
                sc.spawn(move || {
                    let mut x = 0x2545_f491_4f6c_dd1du64.wrapping_mul(u64::from(t) + 1);
                    for _ in 0..400 {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        let first = (FROM + (x % u64::from(N - 128)) as u32) & !1;
                        let _batch = heap.wc_batch();
                        for i in 0..64 {
                            x ^= x << 13;
                            x ^= x >> 7;
                            x ^= x << 17;
                            let slot = first + 2 * i;
                            if x & 3 == 0 {
                                heap.write_null(slot, NullKind::Storage).unwrap();
                            } else {
                                heap.write_buffer(dev, slot, &desc(x >> 40), None).unwrap();
                            }
                        }
                    }
                });
            }
            // An unbatched writer of a slot a batch writes too is the
            // binding's old race (an unfenced write-combined store can land
            // after anyone's recheck; title threads write disjoint slots):
            // this one writes the odd slots, in the batches' lines.
            for t in 0..2u32 {
                let heap = &heap;
                let dev = &k.dev;
                sc.spawn(move || {
                    let mut x = 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(u64::from(t) + 7);
                    for _ in 0..20_000 {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        // Thread t's odd slots: 4k + 1 + 2t.
                        let slot = FROM + ((x % u64::from(N / 4)) as u32) * 4 + 1 + 2 * t;
                        heap.write_buffer(dev, slot, &desc(x >> 33), None).unwrap();
                    }
                });
            }
        });
        for slot in FROM..FROM + N {
            assert_eq!(
                heap.mapped_bytes(slot),
                heap.slot_bytes(slot).unwrap(),
                "{slot}"
            );
        }
        k.vvl_check().unwrap();
    }
}
