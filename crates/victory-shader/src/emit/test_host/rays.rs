//! Rays on the card: a compute program with a ray query over a few triangles.

use ash::vk;
use victory_vk::device::Device;
use victory_vk::rt;

use super::vulkan::Made;
use super::{HostShader, root_layout, spirv};
use crate::emit::shader::SLOT_TLAS_BASE;

/// The triangles a query runs over: `count` of (0,0,z) (1,0,z) (0,1,z), at z = 0, 1, ...
#[derive(Clone, Copy)]
pub struct Triangles {
    pub count: u32,
    pub opaque: bool,
}

/// Runs `cs` in one group over `there`. Its root views: the structure at [`SLOT_TLAS_BASE`], a raw
/// buffer of `rays` at SRV 1 and a raw UAV of `words` dwords at 0, which is given back; `None` on a
/// card without ray queries.
pub(super) fn trace(
    dev: &'static Device,
    cs: &HostShader,
    there: Triangles,
    rays: &[u32],
    words: usize,
) -> Result<Option<Vec<u32>>, String> {
    if !rt::supported(dev) {
        eprintln!("no ray queries on this card: not run");
        return Ok(None);
    }
    let root = root_layout(cs);
    let (module, _) = spirv(cs, &root)?;
    let mut made = Made::new(dev);
    made.layout(&[], root.push_bytes())?;
    made.compute(&module, vk::PipelineCreateFlags::empty())?;
    let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let input = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
    let corners: Vec<u32> = (0..there.count)
        .map(|z| z as f32)
        .flat_map(|z| [0., 0., z, 1., 0., z, 0., 1., z].map(f32::to_bits))
        .collect();
    let corners = made.buffer(corners.len() * 4, input | storage, &corners)?;
    let rays = made.buffer(rays.len() * 4, storage, rays)?;
    let out = made.buffer(words * 4, storage, &[])?;
    let geometry = [rt::Geometry {
        vertices: made.buffers[corners].address,
        vertex_stride: 12,
        vertex_format: vk::Format::R32G32B32_SFLOAT,
        max_vertex: 3 * there.count - 1,
        indices: None,
        triangles: there.count,
        opaque: there.opaque,
        no_duplicate_any_hit: false,
        transform: None,
    }];
    let mut scratch = rt::BuildScratch::new(dev);
    let mut built = None;
    dev.once(|cb| {
        let mut record = || -> victory_vk::error::Result<_> {
            let blas = rt::build_blas(dev, cb, &mut scratch, &geometry)?;
            rt::barrier(dev, cb);
            let instance = rt::Instance {
                transform: [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
                custom_index: 0,
                contribution: 0,
                mask: 0xFF,
                flags: vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE,
                blas: blas.address,
            };
            let tlas = rt::build_tlas(dev, cb, &mut scratch, &[instance])?;
            rt::barrier(dev, cb);
            Ok((blas, tlas))
        };
        let r = record();
        if let Ok((_, tlas)) = &r {
            let at = |b: usize| made.buffers[b].address;
            let push: Vec<u8> = root
                .root_views
                .iter()
                .flat_map(|&(slot, _)| {
                    let address = match slot as u8 {
                        SLOT_TLAS_BASE => tlas.address,
                        1 => at(rays),
                        _ => at(out),
                    };
                    address.to_le_bytes()
                })
                .collect();
            // SAFETY: recording; what is bound is ours and lives until the run is over.
            unsafe {
                let compute = vk::PipelineBindPoint::COMPUTE;
                dev.device.cmd_bind_pipeline(cb, compute, made.pipeline);
                let all = vk::ShaderStageFlags::ALL;
                dev.device
                    .cmd_push_constants(cb, made.layout, all, 0, &push);
                dev.device.cmd_dispatch(cb, 1, 1, 1);
            }
            dev.host_read_barrier(cb);
        }
        built = Some(r);
    })?;
    let (blas, tlas) = built.expect("recorded").map_err(|e| e.to_string())?;
    rt::destroy(dev, tlas);
    rt::destroy(dev, blas);
    scratch.destroy(dev);
    Ok(Some(made.buffers[out].words()[..words].to_vec()))
}
