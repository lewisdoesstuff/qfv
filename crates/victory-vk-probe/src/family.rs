//! V0.1 functional checks:
//! - two descriptor families in one dispatch: images through a descriptor
//!   buffer (mutable-type binding, written with `vkGetDescriptorEXT`), buffers
//!   through device addresses only;
//! - title-style host memory imported with VK_EXT_external_memory_host, written
//!   by the card and read by the CPU (and back), plain and write-watched.

use ash::vk;

use crate::ctx::{Buf, Ctx, bytes_of};
use crate::{report, spv};

const IMAGES: u32 = 8;
const SLOTS: u32 = 4096;

pub fn two_family(c: &Ctx) -> Result<(), String> {
    let d = &c.device;
    let dbuf = c.dbuf.as_ref().ok_or("no VK_EXT_descriptor_buffer")?;
    // Descriptor sizes.
    let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
    // SAFETY: plain query.
    unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut p2) };
    let mutable = c
        .enabled
        .iter()
        .any(|e| e == "VK_EXT_mutable_descriptor_type");
    let types = [
        vk::DescriptorType::SAMPLED_IMAGE,
        vk::DescriptorType::STORAGE_IMAGE,
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        vk::DescriptorType::STORAGE_TEXEL_BUFFER,
    ];
    let lists = [vk::MutableDescriptorTypeListEXT::default().descriptor_types(&types)];
    let mut mlci =
        vk::MutableDescriptorTypeCreateInfoEXT::default().mutable_descriptor_type_lists(&lists);
    let binding = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(if mutable {
            vk::DescriptorType::MUTABLE_EXT
        } else {
            vk::DescriptorType::SAMPLED_IMAGE
        })
        .descriptor_count(SLOTS)
        .stage_flags(vk::ShaderStageFlags::ALL)];
    let mut lci = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
        .bindings(&binding);
    if mutable {
        lci = lci.push_next(&mut mlci);
    }
    // SAFETY: valid create info.
    let layout =
        unsafe { d.create_descriptor_set_layout(&lci, None) }.map_err(|e| e.to_string())?;
    // SAFETY: our layout.
    let (size, offset) = unsafe {
        (
            dbuf.get_descriptor_set_layout_size(layout),
            dbuf.get_descriptor_set_layout_binding_offset(layout, 0),
        )
    };
    let stride = if mutable {
        [
            props.sampled_image_descriptor_size,
            props.storage_image_descriptor_size,
            props.uniform_texel_buffer_descriptor_size,
            props.storage_texel_buffer_descriptor_size,
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    } else {
        props.sampled_image_descriptor_size
    };
    report("family.mutable", mutable);
    report("family.layout_size", size);
    report("family.slot_stride", stride);
    report(
        "family.layout_bytes_per_slot",
        (size - offset) / SLOTS as u64,
    );
    let push = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(16)];
    let layouts = [layout];
    // SAFETY: valid create info.
    let pl = unsafe {
        d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&layouts)
                .push_constant_ranges(&push),
            None,
        )
    }
    .map_err(|e| e.to_string())?;
    let module = c.shader_module(spv::twofamily())?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let ci = [vk::ComputePipelineCreateInfo::default()
        .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
        .stage(stage)
        .layout(pl)];
    // SAFETY: valid create info.
    let pipe = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) }
        .map_err(|(_, e)| e.to_string())?[0];

    // Images: 1x1, each cleared to its own colour.
    let mut images = Vec::new();
    for i in 0..IMAGES {
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST);
        // SAFETY: valid create info; memory bound right after.
        let image = unsafe { d.create_image(&ici, None) }.map_err(|e| e.to_string())?;
        // SAFETY: our image.
        let req = unsafe { d.get_image_memory_requirements(image) };
        let ty = c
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
        let vci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(range());
        // SAFETY: valid create info.
        let view = unsafe { d.create_image_view(&vci, None) }.map_err(|e| e.to_string())?;
        images.push((image, mem, view, colour(i)));
    }
    c.once(|cb| {
        for (image, _, _, col) in &images {
            transition(
                c,
                *image,
                cb,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            let v = vk::ClearColorValue {
                float32: col.map(|x| x as f32 / 255.0),
            };
            // SAFETY: recording; image in transfer layout.
            unsafe {
                d.cmd_clear_color_image(
                    cb,
                    *image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &v,
                    &[range()],
                )
            };
            transition(
                c,
                *image,
                cb,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        }
    })?;

    // The descriptor buffer (host-visible, written by memcpy).
    let desc = c.buffer(
        size,
        vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    let started = std::time::Instant::now();
    for (i, (_, _, view, _)) in images.iter().enumerate() {
        let info = vk::DescriptorImageInfo::default()
            .image_view(*view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let get = vk::DescriptorGetInfoEXT::default()
            .ty(vk::DescriptorType::SAMPLED_IMAGE)
            .data(vk::DescriptorDataEXT {
                p_sampled_image: &info,
            });
        let at = (offset + i as u64 * stride as u64) as usize;
        // SAFETY: mapped descriptor memory, in range of the layout size.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(desc.mapped.add(at), props.sampled_image_descriptor_size)
        };
        // SAFETY: valid get info; destination sized as the driver says.
        unsafe { dbuf.get_descriptor(&get, dst) };
    }
    report(
        "family.write_ns_per_descriptor",
        started.elapsed().as_nanos() / IMAGES as u128,
    );

    // Output through a device address only.
    let n: u32 = 4096;
    let out = c.buffer(
        n as u64 * 16,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED,
    )?;
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct P {
        out: u64,
        count: u32,
        images: u32,
    }
    let pc = P {
        out: out.address,
        count: n,
        images: IMAGES,
    };
    c.once(|cb| {
        let bind = [vk::DescriptorBufferBindingInfoEXT::default()
            .address(desc.address)
            .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT)];
        // SAFETY: recording; everything bound is ours and alive.
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            dbuf.cmd_bind_descriptor_buffers(cb, &bind);
            dbuf.cmd_set_descriptor_buffer_offsets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                pl,
                0,
                &[0],
                &[0],
            );
            d.cmd_push_constants(cb, pl, vk::ShaderStageFlags::COMPUTE, 0, bytes_of(&pc));
            d.cmd_dispatch(cb, n.div_ceil(64), 1, 1);
        }
        c.barrier(cb);
    })?;
    let w = out.words();
    let mut bad = 0;
    for i in 0..n as usize {
        let want = colour(i as u32 % IMAGES);
        if w[i * 4..i * 4 + 4] != want {
            if bad < 4 {
                eprintln!(
                    "family: lane {i} got {:?} want {:?}",
                    &w[i * 4..i * 4 + 4],
                    want
                );
            }
            bad += 1;
        }
    }
    report("family.lanes_wrong", bad);
    // SAFETY: idle; ours.
    unsafe {
        d.destroy_pipeline(pipe, None);
        d.destroy_shader_module(module, None);
        d.destroy_pipeline_layout(pl, None);
        d.destroy_descriptor_set_layout(layout, None);
        for (image, mem, view, _) in images {
            d.destroy_image_view(view, None);
            d.destroy_image(image, None);
            d.free_memory(mem, None);
        }
    }
    c.free(&desc);
    c.free(&out);
    if bad > 0 {
        return Err(format!("{bad} lanes read the wrong image"));
    }
    Ok(())
}

fn colour(i: u32) -> [u32; 4] {
    [
        (i * 37 + 11) & 0xff,
        (i * 91 + 7) & 0xff,
        (i * 13 + 200) & 0xff,
        255,
    ]
}

fn range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

pub fn transition(
    c: &Ctx,
    image: vk::Image,
    cb: vk::CommandBuffer,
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
        .subresource_range(range())];
    // SAFETY: recording command buffer.
    unsafe {
        c.device
            .cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b))
    };
}

/// A compute pipeline for `fill.comp` (push constants only).
pub struct Fill {
    pub layout: vk::PipelineLayout,
    pub pipe: vk::Pipeline,
    module: vk::ShaderModule,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FillArgs {
    pub addr: u64,
    pub count: u32,
    pub seed: u32,
    pub stride: u32,
}

impl Fill {
    pub fn new(c: &Ctx) -> Result<Fill, String> {
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<FillArgs>() as u32 + 4)];
        // SAFETY: valid create info.
        let layout = unsafe {
            c.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|e| e.to_string())?;
        let module = c.shader_module(spv::fill())?;
        let ci = [vk::ComputePipelineCreateInfo::default()
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main"),
            )
            .layout(layout)];
        // SAFETY: valid create info.
        let pipe = unsafe {
            c.device
                .create_compute_pipelines(vk::PipelineCache::null(), &ci, None)
        }
        .map_err(|(_, e)| e.to_string())?[0];
        Ok(Fill {
            layout,
            pipe,
            module,
        })
    }

    pub fn record(&self, c: &Ctx, cb: vk::CommandBuffer, a: FillArgs) {
        let mut bytes = [0u8; 24];
        bytes[..20].copy_from_slice(&bytes_of(&a)[..20]);
        // SAFETY: recording; the pipeline and layout are ours.
        unsafe {
            c.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipe);
            c.device
                .cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            c.device.cmd_dispatch(cb, a.count.div_ceil(64), 1, 1);
        }
    }

    pub fn destroy(&self, c: &Ctx) {
        // SAFETY: idle; ours.
        unsafe {
            c.device.destroy_pipeline(self.pipe, None);
            c.device.destroy_pipeline_layout(self.layout, None);
            c.device.destroy_shader_module(self.module, None);
        }
    }
}

pub fn expected(seed: u32, i: u32) -> u32 {
    seed ^ i.wrapping_mul(2_654_435_761)
}

/// Title-style memory (VirtualAlloc, cached, 4 KiB pages; optionally
/// MEM_WRITE_WATCH as our watched title memory is) imported as a Vulkan
/// buffer: the card writes, the CPU reads; the CPU writes, the card copies.
#[cfg(windows)]
pub fn host_import(c: &Ctx, watch: bool) -> Result<(), String> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x0020_0000;
    let hm = c
        .host_mem
        .as_ref()
        .ok_or("no VK_EXT_external_memory_host")?;
    let d = &c.device;
    let tag = if watch { "host_watch" } else { "host_plain" };
    let size: usize = 4 << 20;
    let flags = MEM_COMMIT | MEM_RESERVE | if watch { MEM_WRITE_WATCH } else { 0 };
    // SAFETY: a fresh private allocation, freed below.
    let ptr = unsafe { VirtualAlloc(std::ptr::null(), size, flags, PAGE_READWRITE) };
    if ptr.is_null() {
        return Err("VirtualAlloc failed".into());
    }
    let result = (|| -> Result<(), String> {
        let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: our pointer; valid out structure.
        unsafe {
            (hm.fp().get_memory_host_pointer_properties_ext)(
                d.handle(),
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                ptr,
                &mut hp,
            )
        }
        .result()
        .map_err(|e| format!("host pointer properties: {e}"))?;
        let types: Vec<String> = (0..c.mem.memory_type_count)
            .filter(|t| hp.memory_type_bits & (1 << t) != 0)
            .map(|t| format!("{t}:{:?}", c.mem.memory_types[t as usize].property_flags))
            .collect();
        report(&format!("{tag}.memory_types"), types.join(" "));
        let ty = (0..c.mem.memory_type_count)
            .find(|t| hp.memory_type_bits & (1 << t) != 0)
            .ok_or("no memory type takes the host pointer")?;
        let mut ext = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let bci = vk::BufferCreateInfo::default()
            .size(size as u64)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .push_next(&mut ext);
        // SAFETY: valid create info.
        let buffer = unsafe { d.create_buffer(&bci, None) }.map_err(|e| e.to_string())?;
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
            .host_pointer(ptr);
        let mut fl =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let ai = vk::MemoryAllocateInfo::default()
            .allocation_size(size as u64)
            .memory_type_index(ty)
            .push_next(&mut import)
            .push_next(&mut fl);
        let t0 = std::time::Instant::now();
        // SAFETY: valid allocate info; the pointer outlives the memory.
        let memory = unsafe { d.allocate_memory(&ai, None) }.map_err(|e| format!("import: {e}"))?;
        report(
            &format!("{tag}.import_us_per_4MiB"),
            t0.elapsed().as_micros(),
        );
        // SAFETY: fresh buffer and memory.
        unsafe { d.bind_buffer_memory(buffer, memory, 0) }.map_err(|e| e.to_string())?;
        // SAFETY: device-address usage.
        let address = unsafe {
            d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        let words = (size / 4) as u32;
        let fill = Fill::new(c)?;
        let seed = 0x5eed_1234;
        c.once(|cb| {
            fill.record(
                c,
                cb,
                FillArgs {
                    addr: address,
                    count: words,
                    seed,
                    stride: 1,
                },
            );
            c.barrier(cb);
        })?;
        // SAFETY: our host memory, the card is done.
        let host = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u32>(), words as usize) };
        let card_to_cpu = (0..words)
            .filter(|&i| host[i as usize] != expected(seed, i))
            .count();
        report(&format!("{tag}.card_to_cpu_wrong_words"), card_to_cpu);
        // CPU writes; the card copies to its own memory; read back.
        for (i, w) in host.iter_mut().enumerate() {
            *w = !(i as u32);
        }
        let back = c.buffer(
            size as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED,
        )?;
        c.once(|cb| {
            let r = [vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: size as u64,
            }];
            // SAFETY: recording; both buffers ours.
            unsafe { d.cmd_copy_buffer(cb, buffer, back.buffer, &r) };
            c.barrier(cb);
        })?;
        let cpu_to_card = back
            .words()
            .iter()
            .enumerate()
            .filter(|&(i, &w)| w != !(i as u32))
            .count();
        report(&format!("{tag}.cpu_to_card_wrong_words"), cpu_to_card);
        c.free(&back);
        fill.destroy(c);
        // SAFETY: idle; ours.
        unsafe {
            d.destroy_buffer(buffer, None);
            d.free_memory(memory, None);
        }
        if card_to_cpu + cpu_to_card > 0 {
            return Err(format!("{tag}: {card_to_cpu} + {cpu_to_card} words wrong"));
        }
        Ok(())
    })();
    // SAFETY: ours; the import is gone.
    unsafe { VirtualFree(ptr, 0, MEM_RELEASE) };
    result
}

#[cfg(not(windows))]
pub fn host_import(_c: &Ctx, _watch: bool) -> Result<(), String> {
    Err("Windows only".into())
}

/// Keeps a buffer type in scope for callers.
pub type Buffer = Buf;
