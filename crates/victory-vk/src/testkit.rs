//! vk_gpu test kit: runs one translated compute program on the card through
//! Vulkan, as victory-shader's D3D12 `Host::dispatch` does through D3D12, so
//! the translator's card suites (valu, wave64, compute pairs) can run on both
//! (`VICTORY_SHADER_TEST_BACKEND=vk` in victory-shader's tests).
//!
//! This is the compute half of the backend's binding model, in small:
//! - the program: SPIR-V words that follow [`crate::shader::layout`]'s binding
//!   model (from victory-shader's direct emitter, or assembled by the test)
//!   -> compute pipeline with descriptor-buffer set layouts;
//! - the view heap: one mutable descriptor array (set 0, binding 0) in a
//!   host-visible descriptor buffer, written with `vkGetDescriptorEXT`;
//! - root views: device addresses, then user data, in the push block.
//!
//! Card use only through gpu-test.sh (`VICTORY_GPU_LOCK=1`).

use ash::vk;

use crate::device::{Buf, Device, Options};
use crate::shader::layout::{HEAP_SET, RootLayout};
use crate::shader::pipeline::WithRobustness;
use crate::shader::reflect;

/// A view at a heap index.
#[derive(Clone, Copy, Debug)]
pub enum TestView<'a> {
    /// A raw buffer UAV of this many dwords, zeroed.
    RawUav(u32),
    /// A buffer of `total` dwords, zeroed, under a UAV of its first `view` dwords; all read back.
    RawUavPart { total: u32, view: u32 },
    /// A read-only buffer of these dwords.
    Buffer { data: &'a [u32], kind: BufferKind },
    /// An RGBA32F texture (width, height, texels row by row).
    Texture(u32, u32, &'a [[f32; 4]]),
    /// An RGBA32F storage image (width, height), zeroed.
    TextureUav(u32, u32),
    /// An R32_UINT storage image (width, height), zeroed.
    UintTextureUav(u32, u32),
    /// A typed buffer UAV of `elements` in `format` of `bytes` each, zeroed.
    TypedUav {
        format: vk::Format,
        bytes: u32,
        elements: u32,
    },
    /// A constant buffer of these dwords.
    Cbv(&'a [u32]),
    /// H19: a constant buffer as the backend makes one with `cbv_ssbo`: these dwords from
    /// byte 0 of a buffer of their own (16 zero bytes after them), its storage descriptor at
    /// `offset` bytes into it and `len` bytes long, as given (no alignment applied).
    CbvSsbo {
        data: &'a [u32],
        offset: u32,
        len: u32,
    },
}

/// How a read-only buffer is viewed.
#[derive(Clone, Copy, Debug)]
pub enum BufferKind {
    Raw,
    Structured(u32),
    /// Typed, elements in this format of this many bytes.
    Typed(vk::Format, u32),
}

impl TestView<'_> {
    fn is_uav(&self) -> bool {
        matches!(
            self,
            TestView::RawUav(_)
                | TestView::RawUavPart { .. }
                | TestView::TextureUav(..)
                | TestView::UintTextureUav(..)
                | TestView::TypedUav { .. }
        )
    }
}

/// A compute program made by [`Kit::compute`].
pub struct Program {
    dev: ash::Device,
    pipe: vk::Pipeline,
    layout: vk::PipelineLayout,
    sets: Vec<vk::DescriptorSetLayout>,
    root: RootLayout,
    heap_slots: u32,
    pub spirv_words: usize,
}

pub struct Kit {
    pub dev: Device,
    props: vk::PhysicalDeviceDescriptorBufferPropertiesEXT<'static>,
    /// The card's subgroup sizes (min, max).
    subgroups: (u32, u32),
    /// One dispatch at a time (one command pool).
    lock: std::sync::Mutex<()>,
}

// SAFETY: `props.p_next` is null; dispatches are serialised by `lock`.
unsafe impl Send for Kit {}
// SAFETY: as above.
unsafe impl Sync for Kit {}

impl Drop for Program {
    fn drop(&mut self) {
        // SAFETY: ours; no dispatch of it is pending (`Kit::dispatch` waits).
        unsafe {
            self.dev.destroy_pipeline(self.pipe, None);
            self.dev.destroy_pipeline_layout(self.layout, None);
            for &s in &self.sets {
                self.dev.destroy_descriptor_set_layout(s, None);
            }
        }
    }
}

/// The heap binding's descriptor types (all views alias at set 0 binding 0).
const HEAP_TYPES: [vk::DescriptorType; 6] = [
    vk::DescriptorType::SAMPLED_IMAGE,
    vk::DescriptorType::STORAGE_IMAGE,
    vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
    vk::DescriptorType::STORAGE_TEXEL_BUFFER,
    vk::DescriptorType::UNIFORM_BUFFER,
    vk::DescriptorType::STORAGE_BUFFER,
];

impl Kit {
    /// The process's one kit (one instance and device for every test, as the
    /// backend has one per process: a new instance per test runs the NVIDIA
    /// Linux driver out after a few dozen). Never dropped.
    pub fn shared() -> Result<&'static Kit, String> {
        static KIT: std::sync::OnceLock<Result<Kit, String>> = std::sync::OnceLock::new();
        KIT.get_or_init(Kit::new).as_ref().map_err(Clone::clone)
    }

    fn gpu_lock_ok() -> bool {
        match std::env::var_os("VICTORY_GPU_LOCK") {
            Some(v) => v == "1",
            None => !std::path::Path::new(r"D:\src\victory-notes\tools\runq").exists(),
        }
    }

    /// The kit for a `vk_gpu_` test: `None` without the GPU lock (the test
    /// prints that it skipped and returns; the gates always run with the
    /// lock), a panic on any other failure.
    pub fn for_test() -> Option<&'static Kit> {
        match Kit::shared() {
            Ok(k) => Some(k),
            Err(e) if !Self::gpu_lock_ok() => {
                eprintln!("SKIPPED (no GPU lock): {e}");
                None
            }
            Err(e) => panic!("{e}"),
        }
    }

    /// `Err` with the first messages if the validation layer reported an
    /// error since the last check (or since the device was made). Every
    /// `vk_gpu_` test ends with it; [`Kit::dispatch`] runs it too. Without
    /// `VICTORY_VK_VVL=1` there are no messages and it passes.
    pub fn vvl_check(&self) -> Result<(), String> {
        let (errors, _warnings, first) = crate::device::take_messages();
        if errors == 0 {
            Ok(())
        } else {
            Err(format!(
                "{errors} validation error(s):
{}",
                first
                    .iter()
                    .filter(|m| m.starts_with("ERROR"))
                    .take(5)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(
                        "
"
                    )
            ))
        }
    }

    /// Creates and destroys a `VkShaderModule` for `words`, returning any VVL
    /// (`spirv-val`) error reported for that shader stage (VS/PS/CS/GS/MS).
    pub fn validate_spirv_module(&self, words: &[u32]) -> Result<(), String> {
        let ci = vk::ShaderModuleCreateInfo::default().code(words);
        let res = unsafe { self.dev.device.create_shader_module(&ci, None) };
        if let Ok(m) = res {
            unsafe { self.dev.device.destroy_shader_module(m, None) };
        }
        self.vvl_check()?;
        res.map(|_| ())
            .map_err(|e| format!("vkCreateShaderModule: {e:?}"))
    }

    /// The card. Refuses outside gpu-test.sh when `tools/runq` is present.
    pub fn new() -> Result<Kit, String> {
        if !Self::gpu_lock_ok() {
            return Err(
                "a vk_gpu test opens the card: run it through gpu-test.sh (VICTORY_GPU_LOCK=1)"
                    .into(),
            );
        }
        let dev = Device::new(Options {
            heap: false,
            ..Default::default()
        })?;
        let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut v13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut props)
            .push_next(&mut v13);
        // SAFETY: plain query.
        unsafe {
            dev.instance
                .get_physical_device_properties2(dev.pdev, &mut p2)
        };
        props.p_next = std::ptr::null_mut();
        let subgroups = (v13.min_subgroup_size, v13.max_subgroup_size);
        Ok(Kit {
            dev,
            props,
            subgroups,
            lock: std::sync::Mutex::new(()),
        })
    }

    /// Bytes of one heap slot (the largest of the heap's types).
    fn slot_stride(&self) -> u64 {
        let p = &self.props;
        [
            p.sampled_image_descriptor_size,
            p.storage_image_descriptor_size,
            p.uniform_texel_buffer_descriptor_size,
            p.storage_texel_buffer_descriptor_size,
            p.uniform_buffer_descriptor_size,
            p.storage_buffer_descriptor_size,
        ]
        .into_iter()
        .max()
        .unwrap_or(16) as u64
    }

    /// A pipeline from SPIR-V words that follow [`crate::shader::layout`]'s binding model.
    pub fn compute_spirv(&self, words: &[u32], root: &RootLayout) -> Result<Program, String> {
        self.compute_waved(words, root, 0)
    }

    /// H19: [`Kit::compute_spirv`] with the storage buffers robust (`robustBufferAccess2`,
    /// as the backend makes a stage that reads a bounded root view).
    pub fn compute_robust(&self, words: &[u32], root: &RootLayout) -> Result<Program, String> {
        self.compute_inner(words, root, 0, true)
    }

    /// [`Kit::compute_spirv`] for a program that needs a wave of `wave_size`
    /// lanes (0: any). Refused when the card has no such subgroup size.
    pub fn compute_waved(
        &self,
        words: &[u32],
        root: &RootLayout,
        wave_size: u32,
    ) -> Result<Program, String> {
        self.compute_inner(words, root, wave_size, false)
    }

    fn compute_inner(
        &self,
        words: &[u32],
        root: &RootLayout,
        wave_size: u32,
        robust: bool,
    ) -> Result<Program, String> {
        let (lo, hi) = self.subgroups;
        if wave_size != 0 && !(lo..=hi).contains(&wave_size) {
            return Err(format!(
                "the program needs a wave of {wave_size}; the card's are {lo}..={hi}"
            ));
        }
        let r = reflect::reflect(words)?;
        if let Some(&(s, b)) = r.bindings.keys().find(|&&(s, b)| s != HEAP_SET || b != 0) {
            return Err(format!(
                "test kit: binding (set {s}, binding {b}) outside the heap is not supported"
            ));
        }
        let d = &self.dev.device;
        let heap_slots = r
            .bindings
            .get(&(HEAP_SET, 0))
            .map_or(1, |(_, n)| if *n == u32::MAX { 4096 } else { (*n).max(1) });
        let lists = [vk::MutableDescriptorTypeListEXT::default().descriptor_types(&HEAP_TYPES)];
        let mut m =
            vk::MutableDescriptorTypeCreateInfoEXT::default().mutable_descriptor_type_lists(&lists);
        let binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::MUTABLE_EXT)
            .descriptor_count(heap_slots)
            .stage_flags(vk::ShaderStageFlags::ALL)];
        // SAFETY: valid create info.
        let heap = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
                    .bindings(&binding)
                    .push_next(&mut m),
                None,
            )
        }
        .map_err(|e| e.to_string())?;
        let sets = vec![heap];
        let push_bytes = root.push_bytes().max(4).next_multiple_of(4);
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(push_bytes)];
        // SAFETY: valid create info.
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&sets)
                    .push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|e| e.to_string())?;
        // SAFETY: valid SPIR-V words.
        let module = unsafe {
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
        }
        .map_err(|e| e.to_string())?;
        let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(wave_size);
        // The kit's programs read the heap and raw addresses: not robust (D3), unless asked.
        let mut rob = crate::shader::pipeline::robustness(robust);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main")
            .with_robustness(&mut rob);
        if wave_size != 0 {
            stage = stage.push_next(&mut size);
        }
        let ci = [vk::ComputePipelineCreateInfo::default()
            .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
            .stage(stage)
            .layout(layout)];
        // SAFETY: valid create info.
        let pipe = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) };
        // SAFETY: done with it.
        unsafe { d.destroy_shader_module(module, None) };
        let pipe = pipe.map_err(|(_, e)| format!("compute pipeline: {e}"))?[0];
        Ok(Program {
            dev: d.clone(),
            pipe,
            layout,
            sets,
            root: root.clone(),
            heap_slots,
            spirv_words: words.len(),
        })
    }

    /// Runs `p` once: `views` at heap indices 0.., `root_views` the data of
    /// each root view in [`RootLayout::root_views`] order, `user_data` the
    /// user-data words. Returns each UAV's contents in heap order (texels as
    /// dwords, row by row).
    pub fn dispatch(
        &self,
        p: &Program,
        views: &[TestView<'_>],
        root_views: &[Vec<u32>],
        user_data: &[u32],
        groups: [u32; 3],
    ) -> Result<Vec<Vec<u32>>, String> {
        if views.len() as u32 > p.heap_slots {
            return Err(format!("{} views, heap of {}", views.len(), p.heap_slots));
        }
        if root_views.len() != p.root.root_views.len() {
            return Err(format!(
                "{} root views given, {} expected",
                root_views.len(),
                p.root.root_views.len()
            ));
        }
        let _one = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut owned = Owned::default();
        let r = self.dispatch_inner(p, views, root_views, user_data, groups, &mut owned);
        owned.free(&self.dev);
        let checked = self.vvl_check();
        let r = r?;
        checked?;
        Ok(r)
    }

    fn dispatch_inner(
        &self,
        p: &Program,
        views: &[TestView<'_>],
        root_views: &[Vec<u32>],
        user_data: &[u32],
        groups: [u32; 3],
        owned: &mut Owned,
    ) -> Result<Vec<Vec<u32>>, String> {
        let dev = &self.dev;
        let d = &dev.device;
        let dbuf = dev.dbuf.as_ref().ok_or("no descriptor buffer")?;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
            | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        // SAFETY: our layout.
        let (heap_size, heap_offset) = unsafe {
            (
                dbuf.get_descriptor_set_layout_size(p.sets[0]),
                dbuf.get_descriptor_set_layout_binding_offset(p.sets[0], 0),
            )
        };
        let desc = owned.buf(dev.buffer(
            heap_size.max(64),
            vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT,
            host,
        )?);
        let desc_mapped = owned.get(desc).mapped;
        let stride = self.slot_stride();
        // Per view: what to read back after the dispatch.
        enum Back {
            Buffer(usize),
            Image {
                image: vk::Image,
                w: u32,
                h: u32,
                texel: u32,
            },
        }
        let mut backs: Vec<Back> = Vec::new();
        let mut uploads: Vec<(vk::Image, usize, u32, u32)> = Vec::new();
        let mut storage_images: Vec<vk::Image> = Vec::new();
        for (i, v) in views.iter().enumerate() {
            let at = (heap_offset + i as u64 * stride) as usize;
            let write = |ty: vk::DescriptorType, data: vk::DescriptorDataEXT<'_>, size: usize| {
                let get = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
                // SAFETY: mapped descriptor memory in range of the layout; size as the driver says.
                let dst = unsafe { std::slice::from_raw_parts_mut(desc_mapped.add(at), size) };
                // SAFETY: valid get info.
                unsafe { dbuf.get_descriptor(&get, dst) };
            };
            match *v {
                TestView::RawUav(n) | TestView::RawUavPart { total: n, .. } => {
                    let view_dwords = if let TestView::RawUavPart { view, .. } = *v {
                        view
                    } else {
                        n
                    };
                    let b = owned.buf(dev.buffer(u64::from(n.max(1)) * 4, usage, host)?);
                    owned.get(b).words().fill(0);
                    let info = vk::DescriptorAddressInfoEXT::default()
                        .address(owned.get(b).address)
                        .range(u64::from(view_dwords.max(1)) * 4);
                    write(
                        vk::DescriptorType::STORAGE_BUFFER,
                        vk::DescriptorDataEXT {
                            p_storage_buffer: &info,
                        },
                        self.props.storage_buffer_descriptor_size,
                    );
                    backs.push(Back::Buffer(b));
                }
                TestView::Buffer { data, kind } => {
                    let b = owned.buf(dev.buffer((data.len().max(1) * 4) as u64, usage, host)?);
                    owned.get(b).words()[..data.len()].copy_from_slice(data);
                    let mut info = vk::DescriptorAddressInfoEXT::default()
                        .address(owned.get(b).address)
                        .range((data.len().max(1) * 4) as u64);
                    match kind {
                        BufferKind::Raw | BufferKind::Structured(_) => write(
                            vk::DescriptorType::STORAGE_BUFFER,
                            vk::DescriptorDataEXT {
                                p_storage_buffer: &info,
                            },
                            self.props.storage_buffer_descriptor_size,
                        ),
                        BufferKind::Typed(format, bytes) => {
                            info = info.format(format).range(
                                (data.len() as u64 * 4 / u64::from(bytes)) * u64::from(bytes),
                            );
                            write(
                                vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                                vk::DescriptorDataEXT {
                                    p_uniform_texel_buffer: &info,
                                },
                                self.props.uniform_texel_buffer_descriptor_size,
                            );
                        }
                    }
                }
                TestView::Cbv(data) => {
                    let bytes = (data.len().max(1) * 4).next_multiple_of(16) as u64;
                    let b = owned.buf(dev.buffer(bytes, usage, host)?);
                    owned.get(b).words()[..data.len()].copy_from_slice(data);
                    let info = vk::DescriptorAddressInfoEXT::default()
                        .address(owned.get(b).address)
                        .range(bytes);
                    write(
                        vk::DescriptorType::UNIFORM_BUFFER,
                        vk::DescriptorDataEXT {
                            p_uniform_buffer: &info,
                        },
                        self.props.uniform_buffer_descriptor_size,
                    );
                }
                TestView::CbvSsbo { data, offset, len } => {
                    let bytes = (data.len() * 4 + 16).next_multiple_of(16) as u64;
                    let b = owned.buf(dev.buffer(bytes, usage, host)?);
                    owned.get(b).words().fill(0);
                    owned.get(b).words()[..data.len()].copy_from_slice(data);
                    let info = vk::DescriptorAddressInfoEXT::default()
                        .address(owned.get(b).address + u64::from(offset))
                        .range(u64::from(len.max(1)));
                    write(
                        vk::DescriptorType::STORAGE_BUFFER,
                        vk::DescriptorDataEXT {
                            p_storage_buffer: &info,
                        },
                        self.props.storage_buffer_descriptor_size,
                    );
                }
                TestView::TypedUav {
                    format,
                    bytes,
                    elements,
                } => {
                    let size = u64::from(bytes) * u64::from(elements.max(1));
                    let b = owned.buf(dev.buffer(size.next_multiple_of(4), usage, host)?);
                    owned.get(b).words().fill(0);
                    let info = vk::DescriptorAddressInfoEXT::default()
                        .address(owned.get(b).address)
                        .range(size)
                        .format(format);
                    write(
                        vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                        vk::DescriptorDataEXT {
                            p_storage_texel_buffer: &info,
                        },
                        self.props.storage_texel_buffer_descriptor_size,
                    );
                    backs.push(Back::Buffer(b));
                }
                TestView::Texture(w, h, texels) => {
                    let (image, view) = owned.image(
                        dev,
                        w,
                        h,
                        vk::Format::R32G32B32A32_SFLOAT,
                        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    )?;
                    let staging =
                        owned.buf(dev.buffer((texels.len().max(1) * 16) as u64, usage, host)?);
                    let words: Vec<u32> = texels.iter().flat_map(|t| t.map(f32::to_bits)).collect();
                    owned.get(staging).words()[..words.len()].copy_from_slice(&words);
                    uploads.push((image, staging, w, h));
                    let info = vk::DescriptorImageInfo::default()
                        .image_view(view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                    write(
                        vk::DescriptorType::SAMPLED_IMAGE,
                        vk::DescriptorDataEXT {
                            p_sampled_image: &info,
                        },
                        self.props.sampled_image_descriptor_size,
                    );
                }
                TestView::TextureUav(w, h) | TestView::UintTextureUav(w, h) => {
                    let (format, texel) = if matches!(v, TestView::TextureUav(..)) {
                        (vk::Format::R32G32B32A32_SFLOAT, 4)
                    } else {
                        (vk::Format::R32_UINT, 1)
                    };
                    let (image, view) = owned.image(
                        dev,
                        w,
                        h,
                        format,
                        vk::ImageUsageFlags::STORAGE
                            | vk::ImageUsageFlags::TRANSFER_SRC
                            | vk::ImageUsageFlags::TRANSFER_DST,
                    )?;
                    storage_images.push(image);
                    let info = vk::DescriptorImageInfo::default()
                        .image_view(view)
                        .image_layout(vk::ImageLayout::GENERAL);
                    write(
                        vk::DescriptorType::STORAGE_IMAGE,
                        vk::DescriptorDataEXT {
                            p_storage_image: &info,
                        },
                        self.props.storage_image_descriptor_size,
                    );
                    backs.push(Back::Image { image, w, h, texel });
                }
            }
        }
        // Root views (device addresses), then user data.
        let mut push: Vec<u8> = Vec::new();
        for data in root_views {
            let b = owned.buf(dev.buffer(
                (data.len().max(1) * 4).next_multiple_of(16) as u64,
                usage,
                host,
            )?);
            owned.get(b).words()[..data.len()].copy_from_slice(data);
            push.extend_from_slice(&owned.get(b).address.to_le_bytes());
        }
        for w in user_data.iter().take(p.root.user_data_words as usize) {
            push.extend_from_slice(&w.to_le_bytes());
        }
        push.resize(p.root.push_bytes().max(4).next_multiple_of(4) as usize, 0);
        // Image readback buffers.
        let mut image_backs = Vec::new();
        for b in &backs {
            if let Back::Image { w, h, texel, .. } = *b {
                image_backs.push(owned.buf(dev.buffer(
                    u64::from(w * h * texel * 4),
                    usage,
                    host,
                )?));
            }
        }
        let desc_address = owned.get(desc).address;
        dev.once(|cb| {
            let range = full_range();
            for &(image, staging, w, h) in &uploads {
                barrier_image(
                    dev,
                    cb,
                    image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                );
                let region = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    })];
                // SAFETY: recording; ours.
                unsafe {
                    d.cmd_copy_buffer_to_image(
                        cb,
                        owned.get(staging).buffer,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &region,
                    )
                };
                barrier_image(
                    dev,
                    cb,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
            }
            for &image in &storage_images {
                barrier_image(
                    dev,
                    cb,
                    image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                );
                let zero = vk::ClearColorValue { uint32: [0; 4] };
                // SAFETY: recording; ours, in GENERAL.
                unsafe {
                    d.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &zero, &[range])
                };
            }
            dev.barrier(cb);
            let bind = [vk::DescriptorBufferBindingInfoEXT::default()
                .address(desc_address)
                .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT)];
            // SAFETY: recording; all bound objects are ours and alive.
            unsafe {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipe);
                dbuf.cmd_bind_descriptor_buffers(cb, &bind);
                dbuf.cmd_set_descriptor_buffer_offsets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    p.layout,
                    0,
                    &[0],
                    &[0],
                );
                d.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                d.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
            }
            dev.barrier(cb);
            let mut k = 0;
            for b in &backs {
                if let Back::Image { image, w, h, .. } = *b {
                    let region = [vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: w,
                            height: h,
                            depth: 1,
                        })];
                    // SAFETY: recording; ours.
                    unsafe {
                        d.cmd_copy_image_to_buffer(
                            cb,
                            image,
                            vk::ImageLayout::GENERAL,
                            owned.get(image_backs[k]).buffer,
                            &region,
                        )
                    };
                    k += 1;
                }
            }
            dev.barrier(cb);
        })?;
        let mut out = Vec::new();
        let mut k = 0;
        for (v, b) in views.iter().filter(|v| v.is_uav()).zip(&backs) {
            match *b {
                Back::Buffer(i) => {
                    let all = owned.get(i).words();
                    let n = match *v {
                        TestView::RawUav(n) | TestView::RawUavPart { total: n, .. } => n as usize,
                        TestView::TypedUav {
                            bytes, elements, ..
                        } => (bytes * elements / 4) as usize,
                        _ => all.len(),
                    };
                    out.push(all[..n.min(all.len())].to_vec());
                }
                Back::Image { w, h, texel, .. } => {
                    out.push(
                        owned.get(image_backs[k]).words()[..(w * h * texel) as usize].to_vec(),
                    );
                    k += 1;
                }
            }
        }
        Ok(out)
    }
}

/// Wave 30: one root view of [`Kit::dispatch_rooms`].
pub struct RoomView {
    /// The view's buffer contents; `None`: a null view (address 0).
    pub data: Option<Vec<u32>>,
    /// The room word pushed for it (32-bit words; for a room-checked view
    /// it may be shorter than `data`, to test the check; ignored for others).
    pub room_words: u32,
}

/// Wave 30: words of [`ROOM_GUARD`] after each [`RoomView`]'s data, and the
/// value they and the sink start with (a write past a room would change them).
pub const ROOM_PAD: usize = 64;
pub const ROOM_GUARD: u32 = 0xA5A5_A5A5;

impl Kit {
    /// Wave 30: runs `p` once with no heap views and the push block of a
    /// layout with room-checked root views (`RootLayout::bda_rooms`):
    /// addresses, user data, the static base word (0), each room-checked
    /// view's room word, then the sink's address. Each non-null view's buffer
    /// holds its data and [`ROOM_PAD`] guard words after it. Returns each
    /// view's buffer after the dispatch (data and guard; empty for a null
    /// view) and the sink's first [`ROOM_PAD`] words.
    pub fn dispatch_rooms(
        &self,
        p: &Program,
        root_views: &[RoomView],
        user_data: &[u32],
        groups: [u32; 3],
    ) -> Result<(Vec<Vec<u32>>, Vec<u32>), String> {
        if root_views.len() != p.root.root_views.len() {
            return Err(format!(
                "{} root views given, {} expected",
                root_views.len(),
                p.root.root_views.len()
            ));
        }
        let _one = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut owned = Owned::default();
        let r = self.dispatch_rooms_inner(p, root_views, user_data, groups, &mut owned);
        owned.free(&self.dev);
        let checked = self.vvl_check();
        let r = r?;
        checked?;
        Ok(r)
    }

    fn dispatch_rooms_inner(
        &self,
        p: &Program,
        root_views: &[RoomView],
        user_data: &[u32],
        groups: [u32; 3],
        owned: &mut Owned,
    ) -> Result<(Vec<Vec<u32>>, Vec<u32>), String> {
        let dev = &self.dev;
        let d = &dev.device;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let root = &p.root;
        let size = root.push_bytes().max(4).next_multiple_of(4) as usize;
        let mut push = vec![0u8; size];
        let base = root.push_base as usize;
        let mut bufs = Vec::new();
        for (i, v) in root_views.iter().enumerate() {
            let address = match &v.data {
                Some(data) => {
                    let b =
                        owned.buf(dev.buffer(((data.len() + ROOM_PAD) * 4) as u64, usage, host)?);
                    let words = owned.get(b).words();
                    words.fill(ROOM_GUARD);
                    words[..data.len()].copy_from_slice(data);
                    bufs.push(Some(b));
                    owned.get(b).address
                }
                None => {
                    bufs.push(None);
                    0
                }
            };
            push[base + i * 8..][..8].copy_from_slice(&address.to_le_bytes());
        }
        let user = base + root.root_views.len() * 8;
        for (i, w) in user_data
            .iter()
            .take(root.user_data_words as usize)
            .enumerate()
        {
            push[user + i * 4..][..4].copy_from_slice(&w.to_le_bytes());
        }
        let sink = owned.buf(dev.buffer((ROOM_PAD * 4) as u64, usage, host)?);
        owned.get(sink).words().fill(ROOM_GUARD);
        if let Some(sink_at) = root.sink_at() {
            let mut at = base + root.rooms_at() as usize;
            let rooms = root.room_views();
            for (i, v) in root_views.iter().enumerate() {
                if i < 32 && rooms & (1 << i) != 0 {
                    push[at..][..4].copy_from_slice(&v.room_words.to_le_bytes());
                    at += 4;
                }
            }
            debug_assert_eq!(at, base + sink_at as usize);
            push[base + sink_at as usize..][..8]
                .copy_from_slice(&owned.get(sink).address.to_le_bytes());
        }
        dev.once(|cb| {
            // SAFETY: recording; the pipeline and every buffer its push block
            // names are ours and alive.
            unsafe {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipe);
                d.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                d.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
            }
            dev.barrier(cb);
        })?;
        let views = bufs
            .iter()
            .map(|b| b.map_or_else(Vec::new, |b| owned.get(b).words().to_vec()))
            .collect();
        Ok((views, owned.get(sink).words().to_vec()))
    }
}

fn full_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

fn barrier_image(
    dev: &Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
) {
    let b = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(from)
        .new_layout(to)
        .image(image)
        .subresource_range(full_range())];
    // SAFETY: recording command buffer.
    unsafe {
        dev.device
            .cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b))
    };
}

/// Everything one dispatch made, freed after it.
#[derive(Default)]
struct Owned {
    bufs: Vec<Buf>,
    images: Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
}

impl Owned {
    fn buf(&mut self, b: Buf) -> usize {
        self.bufs.push(b);
        self.bufs.len() - 1
    }
    fn get(&self, i: usize) -> &Buf {
        &self.bufs[i]
    }
    fn image(
        &mut self,
        dev: &Device,
        w: u32,
        h: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Result<(vk::Image, vk::ImageView), String> {
        let d = &dev.device;
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage);
        // SAFETY: valid create info; memory bound below.
        let image = unsafe { d.create_image(&ici, None) }.map_err(|e| e.to_string())?;
        // SAFETY: our image.
        let req = unsafe { d.get_image_memory_requirements(image) };
        let ty = dev
            .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .ok_or("no device memory")?;
        // SAFETY: valid allocate info.
        let mem = unsafe {
            d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty),
                None,
            )
        }
        .map_err(|e| e.to_string())?;
        // SAFETY: fresh image and memory.
        unsafe { d.bind_image_memory(image, mem, 0) }.map_err(|e| e.to_string())?;
        // SAFETY: valid create info.
        let view = unsafe {
            d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(full_range()),
                None,
            )
        }
        .map_err(|e| e.to_string())?;
        self.images.push((image, mem, view));
        Ok((image, view))
    }
    fn free(&mut self, dev: &Device) {
        for b in self.bufs.drain(..) {
            dev.free(&b);
        }
        for (image, mem, view) in self.images.drain(..) {
            // SAFETY: idle (the dispatch was waited for); ours.
            unsafe {
                dev.device.destroy_image_view(view, None);
                dev.device.destroy_image(image, None);
                dev.device.free_memory(mem, None);
            }
        }
    }
}
