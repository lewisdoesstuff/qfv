//! vk_rt: acceleration structures for the title's ray queries.
//!
//! M0 V0.4: TLAS of 2,048 instances 0.118 ms; 5×6,271 0.23 ms; 64×5.4k
//! BLAS build 0.61 / refit 0.26 ms; ray query correct; three spliced title
//! programs create VVL-clean. victory-vk-probe's `rt.rs` is the starting
//! point.
//!
//! The title's console BVH records are decoded by victory-gpu into
//! [`Geometry`] and [`Instance`] lists; this builds and refits.
//!
//! Package: WP-16, **deferred past M2** (vk_gpu; t3-OK). Scratch comes from
//! the staging/scratch allocator the caller passes; nothing leaks.

use ash::vk;

use crate::device::Device;
use crate::error::Result;

/// One triangle geometry of a BLAS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub vertices: vk::DeviceAddress,
    pub vertex_stride: u64,
    pub vertex_format: vk::Format,
    pub max_vertex: u32,
    pub indices: Option<(vk::DeviceAddress, vk::IndexType)>,
    pub triangles: u32,
    pub opaque: bool,
}

/// One TLAS instance (the console record, decoded).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Instance {
    pub transform: [[f32; 4]; 3],
    pub custom_index: u32,
    pub mask: u8,
    pub flags: vk::GeometryInstanceFlagsKHR,
    pub blas: vk::DeviceAddress,
}

/// A built acceleration structure and its buffer.
pub struct Accel {
    pub handle: vk::AccelerationStructureKHR,
    /// The buffer's memory (freed with it, through the retire queue).
    pub memory: vk::DeviceMemory,
    pub address: vk::DeviceAddress,
    pub buffer: vk::Buffer,
    pub size: u64,
}

/// Builds (or, with `refit`, updates) a BLAS on `cb`.
pub fn build_blas(
    dev: &Device,
    cb: vk::CommandBuffer,
    geometry: &[Geometry],
    refit: Option<&Accel>,
) -> Result<Accel> {
    todo!("WP-16")
}

/// Builds a TLAS over `instances` on `cb`.
pub fn build_tlas(dev: &Device, cb: vk::CommandBuffer, instances: &[Instance]) -> Result<Accel> {
    todo!("WP-16")
}

pub fn destroy(dev: &Device, a: Accel) {
    todo!("WP-16")
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "WP-16: not built yet (vk_gpu; t3-OK)"]
    fn vk_gpu_ray_query_hits_the_built_triangle() {
        // WP-16: the probe's V0.4 ray-query check through build_blas/build_tlas.
        todo!("WP-16")
    }
}
