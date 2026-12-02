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

use ash::vk;

use crate::device::Device;
use crate::error::Result;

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

/// The resource heap.
pub struct Heap {
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    pub slots: u32,
    pub stride: u64,
    /// Set 0's layout: binding 0, `slots` × `MUTABLE_EXT` over the mutable
    /// list above, `DESCRIPTOR_BUFFER_EXT`, every stage. Made by `new`, so
    /// the heap's stride and its layout agree; [`crate::shader::pipeline::Layouts`]
    /// takes it.
    pub set_layout: vk::DescriptorSetLayout,
    // (implementation: WP-05; mapped pointer, CPU shadow)
}

impl Heap {
    pub fn new(dev: &Device, slots: u32) -> Result<Heap> {
        todo!("WP-05")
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
        todo!("WP-05")
    }

    /// An image view's descriptor into `slot` (bytes cached by `ViewCache`,
    /// so a repeat is a 16-byte store, no driver call). Returns the title
    /// range the slot held before.
    pub fn write_image(
        &self,
        slot: u32,
        bytes: &crate::desc::DescBytes,
    ) -> Result<Option<victory_mem::Range>> {
        todo!("WP-05")
    }

    /// An acceleration structure (ray query) into `slot`.
    pub fn write_accel(
        &self,
        dev: &Device,
        slot: u32,
        address: vk::DeviceAddress,
    ) -> Result<Option<victory_mem::Range>> {
        todo!("WP-05 (used after M2: WP-16)")
    }

    /// A null of `kind` into `slot` (the precomputed bytes; no device).
    /// Returns the title range the slot held before. `Exhausted` past the
    /// end.
    pub fn write_null(&self, slot: u32, kind: NullKind) -> Result<Option<victory_mem::Range>> {
        todo!("WP-05")
    }

    /// The title copied `count` records from `src` to `dst`: copy the slots
    /// (and their title ranges) from the shadow (16 B each; no driver call,
    /// no WC read). Returns the title ranges `dst..` held before; the
    /// caller pins the copies' ranges again (they are now named twice).
    /// `Exhausted` if either run passes the end (nothing copied).
    pub fn copy_slots(&self, dst: u32, src: u32, count: u32) -> Result<Vec<victory_mem::Range>> {
        todo!("WP-05")
    }

    /// The title range `slot` names (`None`: not a buffer over title memory).
    pub fn title_of(&self, slot: u32) -> Option<victory_mem::Range> {
        todo!("WP-05")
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
        todo!("WP-05")
    }

    pub fn destroy(self, dev: &Device) {
        todo!("WP-05")
    }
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
    // (implementation: WP-05)
}

impl SamplerHeap {
    /// `cache_dir`: where the static-sampler assignment is kept.
    pub fn new(dev: &Device, slots: u32, cache_dir: &std::path::Path) -> Result<SamplerHeap> {
        todo!("WP-05")
    }

    pub fn write(&self, dev: &Device, slot: u32, sampler: vk::Sampler) -> Result<()> {
        todo!("WP-05")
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
        todo!("WP-05")
    }

    pub fn destroy(self, dev: &Device) {
        todo!("WP-05")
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
pub struct StridesTable {
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    // (implementation: WP-05)
}

/// Entries in each table (victory-shader `SLOT_STRIDES_COUNT`).
pub const STRIDES_COUNT: u32 = 1 << 21;
/// Byte offset of the address table (victory-shader `SLOT_ADDRESSES_AT`).
pub const ADDRESSES_AT: u64 = (STRIDES_COUNT as u64) * 4;
/// Bytes of the whole buffer.
pub const STRIDES_BYTES: u64 = ADDRESSES_AT + (STRIDES_COUNT as u64) * 8;

impl StridesTable {
    pub fn new(dev: &Device) -> Result<StridesTable> {
        todo!("WP-05")
    }

    pub fn set(&self, slot: u32, stride: u32, title_address: u64) {
        todo!("WP-05")
    }

    /// A slot that is no longer a buffer reads 0 stride, 0 address.
    pub fn clear(&self, slot: u32) {
        todo!("WP-05")
    }

    /// Mirrors [`Heap::copy_slots`] (a copied buffer record keeps its stride).
    pub fn copy_slots(&self, dst: u32, src: u32, count: u32) {
        todo!("WP-05")
    }

    pub fn destroy(self, dev: &Device) {
        todo!("WP-05")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::desc::TITLE_SLOTS;
    use crate::desc::test_shaders::HEAP_READ;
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
    #[ignore = "WP-05: not built yet (vk_gpu; t3-OK)"]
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

    #[test]
    #[ignore = "WP-05: not built yet (vk_gpu; t3-OK)"]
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
    #[ignore = "WP-05: not built yet (vk_gpu; t3-OK)"]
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
}
