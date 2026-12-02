//! V0.4: ray tracing through Vulkan. Builds 64 bottom levels (a 5,400-
//! triangle grid each, as the D3D12 rt_build_bench), a top level of ~2,000
//! instances, and the house's shape (5 top levels of 6,271 instances), timed
//! with card timestamps; then traces one ray per instance with a ray-query
//! compute shader and checks every hit (instance id, t).

use ash::vk;

use crate::ctx::{Buf, Ctx, bytes_of};
use crate::{report, spv};

const BLAS: usize = 64;
const GRID: (u32, u32) = (30, 90); // 5,400 triangles
const SPACING: f32 = 2.0;

struct As {
    handle: vk::AccelerationStructureKHR,
    buf: Buf,
    address: u64,
}

fn new_as(c: &Ctx, ty: vk::AccelerationStructureTypeKHR, size: u64) -> Result<As, String> {
    let accel = c.accel.as_ref().ok_or("no acceleration structures")?;
    let buf = c.buffer(
        size,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    // SAFETY: valid create info on our buffer.
    let handle = unsafe {
        accel.create_acceleration_structure(
            &vk::AccelerationStructureCreateInfoKHR::default()
                .buffer(buf.buffer)
                .size(size)
                .ty(ty),
            None,
        )
    }
    .map_err(|e| e.to_string())?;
    // SAFETY: ours.
    let address = unsafe {
        accel.get_acceleration_structure_device_address(
            &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                .acceleration_structure(handle),
        )
    };
    Ok(As {
        handle,
        buf,
        address,
    })
}

fn free_as(c: &Ctx, a: &As) {
    if let Some(accel) = &c.accel {
        // SAFETY: idle; ours.
        unsafe { accel.destroy_acceleration_structure(a.handle, None) };
    }
    c.free(&a.buf);
}

struct Timer {
    pool: vk::QueryPool,
    n: u32,
}
impl Timer {
    fn new(c: &Ctx, n: u32) -> Result<Timer, String> {
        // SAFETY: valid create info.
        let pool = unsafe {
            c.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(n),
                None,
            )
        }
        .map_err(|e| e.to_string())?;
        Ok(Timer { pool, n })
    }
    fn reset(&self, c: &Ctx, cb: vk::CommandBuffer) {
        // SAFETY: recording.
        unsafe { c.device.cmd_reset_query_pool(cb, self.pool, 0, self.n) };
    }
    fn mark(&self, c: &Ctx, cb: vk::CommandBuffer, i: u32) {
        // SAFETY: recording.
        unsafe {
            c.device
                .cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, self.pool, i)
        };
    }
    /// Milliseconds between marks.
    fn read(&self, c: &Ctx) -> Result<Vec<f64>, String> {
        let mut v = vec![0u64; self.n as usize];
        // SAFETY: our pool, the work is done.
        unsafe {
            c.device.get_query_pool_results(
                self.pool,
                0,
                &mut v,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .map_err(|e| e.to_string())?;
        let period = c.props.limits.timestamp_period as f64;
        Ok(v.windows(2)
            .map(|w| (w[1].wrapping_sub(w[0])) as f64 * period / 1e6)
            .collect())
    }
    fn destroy(&self, c: &Ctx) {
        // SAFETY: ours.
        unsafe { c.device.destroy_query_pool(self.pool, None) };
    }
}

fn instances_buffer(c: &Ctx, n: u32, blas: &[As]) -> Result<Buf, String> {
    let b = c.buffer(
        n as u64 * size_of::<vk::AccelerationStructureInstanceKHR>() as u64,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    let side = side(n);
    // SAFETY: mapped, sized for n instances.
    let inst = unsafe {
        std::slice::from_raw_parts_mut(
            b.mapped.cast::<vk::AccelerationStructureInstanceKHR>(),
            n as usize,
        )
    };
    for (i, slot) in inst.iter_mut().enumerate() {
        let x = (i as u32 % side) as f32 * SPACING;
        let y = (i as u32 / side) as f32 * SPACING;
        *slot = vk::AccelerationStructureInstanceKHR {
            transform: vk::TransformMatrixKHR {
                matrix: [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, 0.0],
            },
            instance_custom_index_and_mask: vk::Packed24_8::new(i as u32, 0xff),
            instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                0,
                vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
            ),
            acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                device_handle: blas[i % blas.len()].address,
            },
        };
    }
    Ok(b)
}

fn side(n: u32) -> u32 {
    (n as f64).sqrt().ceil() as u32
}

/// Builds `count` top levels of `n` instances each in one command; card ms.
fn top_levels(
    c: &Ctx,
    blas: &[As],
    n: u32,
    count: usize,
    align: u64,
) -> Result<(Vec<As>, f64, Buf), String> {
    let accel = c.accel.as_ref().ok_or("no acceleration structures")?;
    let inst = instances_buffer(c, n, blas)?;
    let geom = [vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
        .geometry(vk::AccelerationStructureGeometryDataKHR {
            instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                .array_of_pointers(false)
                .data(vk::DeviceOrHostAddressConstKHR {
                    device_address: inst.address,
                }),
        })];
    let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(&geom);
    let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
    // SAFETY: valid query.
    unsafe {
        accel.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &info,
            &[n],
            &mut sizes,
        )
    };
    let tlas: Vec<As> = (0..count)
        .map(|_| {
            new_as(
                c,
                vk::AccelerationStructureTypeKHR::TOP_LEVEL,
                sizes.acceleration_structure_size,
            )
        })
        .collect::<Result<_, _>>()?;
    let scratch_each = sizes.build_scratch_size.next_multiple_of(align);
    let scratch = c.buffer(
        scratch_each * count as u64 + align,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let base = scratch.address.next_multiple_of(align);
    let infos: Vec<vk::AccelerationStructureBuildGeometryInfoKHR> = tlas
        .iter()
        .enumerate()
        .map(|(k, t)| {
            info.dst_acceleration_structure(t.handle)
                .scratch_data(vk::DeviceOrHostAddressKHR {
                    device_address: base + k as u64 * scratch_each,
                })
        })
        .collect();
    let range = [vk::AccelerationStructureBuildRangeInfoKHR {
        primitive_count: n,
        primitive_offset: 0,
        first_vertex: 0,
        transform_offset: 0,
    }];
    let ranges: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> =
        (0..count).map(|_| &range[..]).collect();
    let timer = Timer::new(c, 2)?;
    c.once(|cb| {
        timer.reset(c, cb);
        timer.mark(c, cb, 0);
        // SAFETY: recording; inputs, scratch and destinations are ours.
        unsafe { accel.cmd_build_acceleration_structures(cb, &infos, &ranges) };
        c.barrier(cb);
        timer.mark(c, cb, 1);
    })?;
    let ms = timer.read(c)?[0];
    timer.destroy(c);
    c.free(&scratch);
    report(
        &format!("rt.tlas.{count}x{n}"),
        format!(
            "{ms:.3} ms card, {} KiB each",
            sizes.acceleration_structure_size >> 10
        ),
    );
    Ok((tlas, ms, inst))
}

pub fn run(c: &Ctx) -> Result<(), String> {
    let accel = c.accel.as_ref().ok_or("no VK_KHR_acceleration_structure")?;
    let d = &c.device;
    let mut ap = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut ap);
    // SAFETY: plain query.
    unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut p2) };
    let align = ap
        .min_acceleration_structure_scratch_offset_alignment
        .max(256) as u64;
    // One grid mesh over [0,1]^2 at z = 0, shared by every bottom level.
    let (gx, gy) = GRID;
    let mut verts: Vec<f32> = Vec::new();
    for y in 0..=gy {
        for x in 0..=gx {
            verts.extend([x as f32 / gx as f32, y as f32 / gy as f32, 0.0]);
        }
    }
    let mut idx: Vec<u32> = Vec::new();
    for y in 0..gy {
        for x in 0..gx {
            let a = y * (gx + 1) + x;
            let b = a + 1;
            let cc = a + gx + 1;
            let dd = cc + 1;
            idx.extend([a, b, cc, b, dd, cc]);
        }
    }
    let tris = (idx.len() / 3) as u32;
    let input = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
        | vk::BufferUsageFlags::STORAGE_BUFFER;
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let vb = c.buffer((verts.len() * 4) as u64, input, host)?;
    let ib = c.buffer((idx.len() * 4) as u64, input, host)?;
    vb.words()
        .copy_from_slice(&verts.iter().map(|f| f.to_bits()).collect::<Vec<_>>());
    ib.words().copy_from_slice(&idx);
    let geom = [vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
        .flags(vk::GeometryFlagsKHR::OPAQUE)
        .geometry(vk::AccelerationStructureGeometryDataKHR {
            triangles: vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                .vertex_format(vk::Format::R32G32B32_SFLOAT)
                .vertex_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: vb.address,
                })
                .vertex_stride(12)
                .max_vertex((verts.len() / 3 - 1) as u32)
                .index_type(vk::IndexType::UINT32)
                .index_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: ib.address,
                }),
        })];
    let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
        .flags(
            vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
                | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE,
        )
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(&geom);
    let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
    // SAFETY: valid query.
    unsafe {
        accel.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &info,
            &[tris],
            &mut sizes,
        )
    };
    report(
        "rt.blas.size",
        format!(
            "{tris} triangles: {} KiB ({:.0} B/triangle), scratch {} KiB, update scratch {} KiB",
            sizes.acceleration_structure_size >> 10,
            sizes.acceleration_structure_size as f64 / tris as f64,
            sizes.build_scratch_size >> 10,
            sizes.update_scratch_size >> 10
        ),
    );
    let blas: Vec<As> = (0..BLAS)
        .map(|_| {
            new_as(
                c,
                vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
                sizes.acceleration_structure_size,
            )
        })
        .collect::<Result<_, _>>()?;
    let scratch_each = sizes
        .build_scratch_size
        .max(sizes.update_scratch_size)
        .next_multiple_of(align);
    let scratch = c.buffer(
        scratch_each * BLAS as u64 + align,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let sbase = scratch.address.next_multiple_of(align);
    let range = [vk::AccelerationStructureBuildRangeInfoKHR {
        primitive_count: tris,
        primitive_offset: 0,
        first_vertex: 0,
        transform_offset: 0,
    }];
    let ranges: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> =
        (0..BLAS).map(|_| &range[..]).collect();
    let builds: Vec<_> = blas
        .iter()
        .enumerate()
        .map(|(k, b)| {
            info.dst_acceleration_structure(b.handle)
                .scratch_data(vk::DeviceOrHostAddressKHR {
                    device_address: sbase + k as u64 * scratch_each,
                })
        })
        .collect();
    let refits: Vec<_> = blas
        .iter()
        .enumerate()
        .map(|(k, b)| {
            info.mode(vk::BuildAccelerationStructureModeKHR::UPDATE)
                .src_acceleration_structure(b.handle)
                .dst_acceleration_structure(b.handle)
                .scratch_data(vk::DeviceOrHostAddressKHR {
                    device_address: sbase + k as u64 * scratch_each,
                })
        })
        .collect();
    let timer = Timer::new(c, 3)?;
    c.once(|cb| {
        timer.reset(c, cb);
        timer.mark(c, cb, 0);
        // SAFETY: recording; inputs, scratch and destinations are ours.
        unsafe { accel.cmd_build_acceleration_structures(cb, &builds, &ranges) };
        c.barrier(cb);
        timer.mark(c, cb, 1);
        // SAFETY: as above; refit in place.
        unsafe { accel.cmd_build_acceleration_structures(cb, &refits, &ranges) };
        c.barrier(cb);
        timer.mark(c, cb, 2);
    })?;
    let t = timer.read(c)?;
    timer.destroy(c);
    report(
        "rt.blas.build",
        format!(
            "{BLAS} x {tris} triangles: build {:.3} ms, refit {:.3} ms (card)",
            t[0], t[1]
        ),
    );
    // Top levels: ~2,000 instances (the task's size), then the house's 5 x 6,271.
    let (tlas, _, inst2k) = top_levels(c, &blas, 2048, 1, align)?;
    let (house, _, inst_house) = top_levels(c, &blas, 6271, 5, align)?;
    // Trace: one ray per instance of the 2,048 top level.
    let n = 2048u32;
    let out = c.buffer(
        n as u64 * 8,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED,
    )?;
    let push = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(32)];
    // SAFETY: valid create info.
    let pl = unsafe {
        d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
            None,
        )
    }
    .map_err(|e| e.to_string())?;
    let module = c.shader_module(spv::rayq())?;
    let ci = [vk::ComputePipelineCreateInfo::default()
        .stage(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main"),
        )
        .layout(pl)];
    // SAFETY: valid create info.
    let pipe = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) }
        .map_err(|(_, e)| format!("ray query pipeline: {e}"))?[0];
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct P {
        tlas: u64,
        out: u64,
        count: u32,
        side: u32,
        spacing: f32,
        pad: u32,
    }
    let pc = P {
        tlas: tlas[0].address,
        out: out.address,
        count: n,
        side: side(n),
        spacing: SPACING,
        pad: 0,
    };
    let timer = Timer::new(c, 2)?;
    c.once(|cb| {
        timer.reset(c, cb);
        timer.mark(c, cb, 0);
        // SAFETY: recording; everything is ours.
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            d.cmd_push_constants(cb, pl, vk::ShaderStageFlags::COMPUTE, 0, bytes_of(&pc));
            d.cmd_dispatch(cb, n.div_ceil(64), 1, 1);
        }
        c.barrier(cb);
        timer.mark(c, cb, 1);
    })?;
    let ms = timer.read(c)?[0];
    timer.destroy(c);
    let w = out.words();
    let mut wrong = 0;
    for i in 0..n as usize {
        let (id, t) = (w[i * 2], f32::from_bits(w[i * 2 + 1]));
        if id != i as u32 || (t - 10.0).abs() > 1e-3 {
            if wrong < 4 {
                eprintln!("rt: ray {i} got instance {id} t {t}");
            }
            wrong += 1;
        }
    }
    report(
        "rt.rayquery",
        format!("{n} rays, {wrong} wrong, {ms:.3} ms card"),
    );
    // SAFETY: idle; ours.
    unsafe {
        d.destroy_pipeline(pipe, None);
        d.destroy_pipeline_layout(pl, None);
        d.destroy_shader_module(module, None);
    }
    for a in tlas.iter().chain(&house).chain(&blas) {
        free_as(c, a);
    }
    for b in [&out, &inst2k, &inst_house, &scratch, &vb, &ib] {
        c.free(b);
    }
    if wrong > 0 {
        return Err(format!("{wrong} rays wrong"));
    }
    Ok(())
}
