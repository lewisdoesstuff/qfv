//! E8: index and vertex buffer views (the title's `#[repr(C)]` layouts) and
//! the console's primitive topologies mapped to the host's.

/// A vertex buffer view as the title sets it: the buffer's address, its size
/// in bytes and its stride. The console's layout, 16 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VertexView {
    /// The buffer's address (title memory).
    pub address: u64,
    /// The buffer's size in bytes.
    pub size: u32,
    /// The stride in bytes.
    pub stride: u32,
}

/// An index buffer view as the title sets it: address, size in bytes and the
/// index format. The console's layout, 16 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct IndexView {
    /// The buffer's address (title memory).
    pub address: u64,
    /// The buffer's size in bytes.
    pub size: u32,
    /// The index format.
    pub format: u32,
}

/// Console triangle fan: drawn as a triangle list.
const TRIANGLE_FAN: u32 = 6;
/// Console rectangle list: drawn as a triangle list of 4 per rectangle.
pub const RECTANGLES: u32 = 17;
/// Console line loop.
const LINE_LOOP: u32 = 18;
/// Console quad list.
const QUADS: u32 = 19;
/// Console quad strip.
const QUAD_STRIP: u32 = 20;

/// The host's topology code for a title topology. The console-only ones map
/// to a triangle list (4), the other codes pass.
pub fn host_topology(topology: u32) -> u32 {
    match topology {
        RECTANGLES | TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => 4,
        t => t,
    }
}

/// Whether `topology` is a console topology drawn as a triangle list that
/// the host does not have (the rectangle list is not one of these).
pub fn drawn_as_triangles(topology: u32) -> bool {
    matches!(topology, TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// draw.rs `State::set_topology`: console topologies map to host ones.
    #[test]
    fn vk_cpu_console_topologies_map_to_host_ones() {
        assert_eq!(host_topology(RECTANGLES), 4);
        for t in [TRIANGLE_FAN, LINE_LOOP, QUADS, QUAD_STRIP] {
            assert_eq!(host_topology(t), 4, "topology {t}");
            assert!(drawn_as_triangles(t), "topology {t}");
        }
        assert!(!drawn_as_triangles(RECTANGLES), "rectangles are not logged");
        // Host topologies pass: point list 1, triangle list 4, triangle strip 5.
        assert_eq!([1, 4, 5].map(host_topology), [1, 4, 5]);
        assert_eq!(host_topology(99), 99, "unknown code passes");
    }

    /// draw.rs: the view layouts the title writes (16 bytes each).
    #[test]
    fn vk_cpu_views_are_the_console_layout() {
        assert_eq!(size_of::<VertexView>(), 16);
        assert_eq!(size_of::<IndexView>(), 16);
        let zero = VertexView::default();
        assert_eq!((zero.address, zero.size, zero.stride), (0, 0, 0));
    }
}
