//! Content-keyed image views and samplers (WP-06, Haiku, t3-OK).
//!
//! - One `VkImageView` per distinct [`ViewDesc`]; its descriptor bytes are
//!   kept, so writing it to another slot is a small store.
//! - **Reverse index** image → heap slots. Before a view or image dies (evicted,
//!   destroyed, re-created by `residency`), every slot naming it gets a
//!   same-kind null *first*; then the view is handed to the retire queue
//!   (review B1; L7/L12: PLACED_SHELLS' use-after-free).
//! - Views of ring memory get a new address each time the ring moves: a
//!   view is retired when a newer view overlaps it or it ages out (L12).
//!   A view of title memory carries its range ([`ViewDesc::ring`]);
//!   [`ViewCache::retire_overlapping`] and [`ViewCache::age_out`] retire
//!   them, returning the slots to null first.
//! - Thread use: title threads call [`ViewCache::get`] and
//!   [`ViewCache::note_slot`] at once. Hits take no exclusive lock;
//!   descriptor bytes come back **by value** ([`DescBytes`], 32 bytes), so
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

use ash::vk;

use crate::desc::heap::NullKind;
use crate::device::Device;
use crate::error::Result;

/// A descriptor's bytes, copied out (the largest descriptor this card
/// writes into the heap fits: 16 B mutable stride on NVIDIA; 32 B room).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescBytes {
    pub bytes: [u8; 32],
    pub len: u8,
}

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

pub struct ViewCache {
    // (implementation: WP-06; sharded map, lock-light hits)
}

impl ViewCache {
    pub fn new() -> ViewCache {
        todo!("WP-06")
    }

    /// The view for `key` and its descriptor bytes, made on first use;
    /// `frame` stamps it for [`ViewCache::age_out`].
    pub fn get(
        &self,
        dev: &Device,
        key: &ViewDesc,
        frame: u32,
    ) -> Result<(vk::ImageView, DescBytes)> {
        todo!("WP-06")
    }

    /// Notes that heap `slot` now names a view of `image`, read as `kind`
    /// (the reverse index; `kind` is the null it gets if the image goes).
    /// A slot names one thing: noting it again moves it.
    pub fn note_slot(&self, image: vk::Image, slot: u32, kind: NullKind) {
        todo!("WP-06")
    }

    /// `slot` was overwritten with something that is not a view of an image
    /// (a buffer record, a null, a copy): it leaves the reverse index.
    pub fn slot_cleared(&self, slot: u32) {
        todo!("WP-06")
    }

    /// The sampler for `d`, made on first use.
    pub fn sampler(&self, dev: &Device, d: &SamplerDesc) -> Result<vk::Sampler> {
        todo!("WP-06")
    }

    /// `image` is going: returns the heap slots that name it with the null
    /// each needs (the caller writes them *before* anything is destroyed),
    /// and hands its views to the retire queue after `last`.
    pub fn forget_image(
        &self,
        image: vk::Image,
        retire: &crate::submit::Retire,
        last: victory_mem::GpuEpoch,
    ) -> Vec<(u32, NullKind)> {
        todo!("WP-06")
    }

    /// A new view over `r` was made: every older ring view overlapping `r`
    /// is retired (its slots returned, to be nulled first, as
    /// [`ViewCache::forget_image`]).
    pub fn retire_overlapping(
        &self,
        r: victory_mem::Range,
        retire: &crate::submit::Retire,
        last: victory_mem::GpuEpoch,
    ) -> Vec<(u32, NullKind)> {
        todo!("WP-06")
    }

    /// Ring views not used since `frame - max_age` are retired (same contract).
    pub fn age_out(
        &self,
        frame: u32,
        max_age: u32,
        retire: &crate::submit::Retire,
        last: victory_mem::GpuEpoch,
    ) -> Vec<(u32, NullKind)> {
        todo!("WP-06")
    }

    /// (views, samplers) alive.
    pub fn counts(&self) -> (usize, usize) {
        todo!("WP-06")
    }

    pub fn destroy(self, dev: &Device) {
        todo!("WP-06")
    }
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
    #[ignore = "WP-06: not built yet (vk_gpu; t3-OK)"]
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
        let mut slots = cache.forget_image(a.0, &retire, epoch);
        slots.sort_by_key(|&(s, _)| s);
        assert_eq!(
            slots,
            vec![(10, NullKind::SampledImage), (11, NullKind::StorageImage)]
        );
        assert_eq!(
            retire.pending(),
            3,
            "a's three views go to the retire queue"
        );
        assert_eq!(cache.counts().0, 1, "b's view stays");
        assert!(
            cache.forget_image(a.0, &retire, epoch).is_empty(),
            "forgotten once"
        );
        // A new image may reuse the handle value: it starts with no slots and views.
        assert_eq!(
            retire.reached(GpuEpoch([8, 0, 0])),
            0,
            "not before its epoch"
        );
        assert_eq!(retire.reached(epoch), 3);
        assert_eq!(
            cache.forget_image(b.0, &retire, epoch),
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
    #[ignore = "WP-06: not built yet (vk_gpu; t3-OK)"]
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
    #[ignore = "WP-06: not built yet (vk_gpu; t3-OK)"]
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
        let got = cache.retire_overlapping(Range::new(0x20_800, 0x1000), &retire, e);
        assert_eq!(got, vec![(2, NullKind::SampledImage)]);
        assert_eq!((cache.counts().0, retire.pending()), (2, 1));
        // a used at frame 8; aging at 10 with max 5 keeps it, at 20 retires it.
        cache.get(dev, &ring(a.0, 0x10_000), 8).unwrap();
        assert!(cache.age_out(10, 5, &retire, e).is_empty());
        assert_eq!(
            cache.age_out(20, 5, &retire, e),
            vec![(1, NullKind::SampledImage)]
        );
        assert_eq!(cache.counts().0, 1, "the fixed view stays");
        assert!(cache.age_out(1000, 5, &retire, e).is_empty());
        retire.run_all();
        cache.destroy(dev);
        for i in [a, b, c] {
            free_image(dev, i);
        }
        k.vvl_check().unwrap();
    }

    #[test]
    #[ignore = "WP-06: not built yet (vk_gpu; t3-OK)"]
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
}
