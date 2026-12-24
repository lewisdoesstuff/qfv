//! What a buffer, constant or ray-tracing view record asks of the heap,
//! decided without touching it.

use super::*;

// ---- decoding (pure) ---------------------------------------------------

/// How a buffer view's descriptor is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    /// A raw or structured buffer: a storage buffer descriptor.
    Storage,
    /// A typed buffer: a texel buffer descriptor of this format.
    Texel(Format),
}

/// What a view record asks of the heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plan {
    /// A constant buffer view: title address and size.
    Cbv { address: u64, size: u32 },
    /// A buffer shader or unordered view of `len` bytes at `address`.
    Buffer {
        address: u64,
        len: u64,
        shape: Shape,
        writable: bool,
        stride: u32,
    },
    /// A texture view (P2's).
    Texture { unordered: bool },
    /// A sampler.
    Sampler,
    /// Nothing that can be written: a null of this kind.
    Null(NullKind),
    /// A ray-tracing acceleration structure view (SRV dimension 11): the
    /// title's location is a console BVH we do not build, so the slot gets
    /// a null acceleration structure and every ray misses, as on D3D12 with
    /// ray tracing off (main 12-03, run 1254: the GI chain came out black).
    /// With `VICTORY_VK_HW_RT=1` ([`crate::vkrt`]): the console structure's
    /// address the title's description holds (`tlas_view_va`; 0: none), whose
    /// host structure the slot names.
    Accel(u64),
}

/// The console structure's address in a ray-tracing structure's view
/// description (words 4 and 5: the `Location`), 0 when it holds none.
fn tlas_view_va(d: &[u32; 10]) -> u64 {
    u64::from(d[4]) | u64::from(d[5]) << 32
}

/// `VICTORY_VK_NULL_ACCEL=0`: the old null sampled image instead.
fn null_accel() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_NULL_ACCEL").map_or(true, |v| v != "0"))
}

/// Acceleration-structure views written as null ones, and their failures.
pub(crate) static ACCEL_VIEWS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The null kind a buffer view of `shape` has.
pub(super) fn buffer_kind(shape: Shape, writable: bool) -> NullKind {
    match (shape, writable) {
        (Shape::Storage, _) => NullKind::Storage,
        (Shape::Texel(_), true) => NullKind::StorageTexel,
        (Shape::Texel(_), false) => NullKind::UniformTexel,
    }
}

/// The plan of a buffer view over the buffer at `base` (a title address):
/// `words` its ten description words (the PC layout), `unordered` for an
/// unordered access view.
/// r1u (run 1142): a typed buffer view is written as a storage (raw)
/// descriptor, not a texel one. Translated shaders read buffers raw
/// (`rawBufferLoad`, raw atomics; the four faulting shaders have no typed
/// buffer op), and on NVIDIA a texel descriptor's first word is the address
/// divided by the element size, so a raw read of it went to a card address
/// nothing is bound at (0xd71d5260 for a buffer at 0x35c754980, 89d08e5's
/// StorageTexel slot 933861). Typed reads (`bufferLoad`, `buffer_*_format`)
/// of such a slot are then wrong instead, until the heap has a texel array
/// beside the mutable one. `VICTORY_VK_TYPED_AS_RAW=0` writes texel ones.
///
/// r1v: with the texel array (`victory_vk::desc::texel_array`, on by
/// default) a typed view is planned as texel and written to both bindings
/// (`write_view`), so this applies only with `VICTORY_VK_TEXEL_ARRAY=0`.
pub(crate) fn typed_as_raw() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !victory_vk::desc::texel_array()
            && std::env::var("VICTORY_VK_TYPED_AS_RAW").map_or(true, |v| v != "0")
    })
}

pub(crate) fn buffer_plan(base: u64, words: &[u32; 10], unordered: bool) -> Plan {
    buffer_plan_as(base, words, unordered, typed_as_raw())
}

/// [`buffer_plan`] with the typed-as-raw choice given.
pub(super) fn buffer_plan_as(
    base: u64,
    words: &[u32; 10],
    unordered: bool,
    typed_raw: bool,
) -> Plan {
    let bv = if unordered {
        victory_decode::view::uav_buffer(words)
    } else {
        victory_decode::view::srv_buffer(words)
    };
    let Some((address, len)) = bv.range(base) else {
        return Plan::Null(NullKind::Storage);
    };
    let shape = if bv.stride > 0 || bv.raw {
        Shape::Storage
    } else {
        // A typed view: a color format of one texel per element.
        match victory_vk::fmt::from_dxgi(bv.format) {
            Some(f) if f.aspect == vk::ImageAspectFlags::COLOR && f.block == (1, 1) => {
                if typed_raw {
                    Shape::Storage
                } else {
                    Shape::Texel(f.vk)
                }
            }
            _ => {
                return Plan::Null(if unordered {
                    NullKind::StorageTexel
                } else {
                    NullKind::UniformTexel
                });
            }
        }
    };
    // Match D3D12 `descriptor::host::view_stride`: non-zero stride tells
    // `lower/handles.rs` (`slot_stride`, e.g. `BatchCullMeshlets`) that this heap slot
    // holds a buffer view (raw = 1, typed = element bytes) rather than a CBV (0).
    let stride = if bv.stride > 0 {
        bv.stride
    } else if bv.raw {
        1
    } else {
        crate::resource::element(bv.format).map_or(0, |(bytes, _)| bytes as u32)
    };
    Plan::Buffer {
        address,
        len,
        shape,
        writable: unordered,
        stride,
    }
}

/// What `view` asks of the heap. `buffer_base` gives the title address of a
/// resource object that is a buffer (`None`: a texture, or no resource).
pub(crate) fn plan(view: &View, buffer_base: impl Fn(usize) -> Option<u64>) -> Plan {
    const BUFFER: u32 = 1;
    const ACCEL: u32 = 11;
    if let View::Shader(_, Some(d)) = view {
        if d[1] == ACCEL && (null_accel() || crate::vkrt::requested()) {
            return Plan::Accel(tlas_view_va(d));
        }
    }
    match view {
        View::Constant(address, size) => Plan::Cbv {
            address: *address,
            size: *size,
        },
        View::Shader(r, desc) | View::Unordered(r, _, desc) => {
            let unordered = matches!(view, View::Unordered(..));
            match (buffer_base(*r), desc) {
                (Some(base), Some(d)) => buffer_plan(base, d, unordered),
                // A buffer with no description of its own: nothing says how
                // to read it.
                (Some(_), None) => Plan::Null(NullKind::Storage),
                (None, Some(d)) if d[1] == BUFFER => Plan::Null(NullKind::Storage),
                (None, _) if *r == 0 => Plan::Null(if unordered {
                    NullKind::StorageImage
                } else {
                    NullKind::SampledImage
                }),
                (None, _) => Plan::Texture { unordered },
            }
        }
        View::Placed(unordered, resource, desc) => {
            if resource[0] == BUFFER {
                let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
                buffer_plan(base, words, *unordered)
            } else {
                Plan::Texture {
                    unordered: *unordered,
                }
            }
        }
        View::Sampler(_) | View::ConsoleSampler(_) => Plan::Sampler,
    }
}
