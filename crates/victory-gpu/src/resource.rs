//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use victory_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
// `descriptor::placed_resource_words` zeroes the words on either side of
// these (1 and 13: padding).
const _: () = assert!(std::mem::offset_of!(ResourceDesc, alignment) == 8);
const _: () = assert!(std::mem::offset_of!(ResourceDesc, flags) == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

impl ResourceDesc {
    /// The plain fields the decoders in `victory-decode` read.
    pub(crate) fn plain(&self) -> victory_decode::texture::Desc {
        victory_decode::texture::Desc {
            dimension: self.dimension,
            alignment: self.alignment,
            width: self.width,
            height: self.height,
            depth_or_array_size: self.depth_or_array_size,
            mip_levels: self.mip_levels,
            format: self.format,
            sample_count: self.sample_count,
            layout: self.layout,
            flags: self.flags,
        }
    }
}

pub(crate) use victory_decode::format::{DEPTH_FORMATS, SRGB, family, pc_format};
pub(crate) use victory_decode::texture::{BUFFER, element};

/// A texture's layout in console memory ([`victory_decode::texture::layout`]).
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    victory_decode::texture::layout(&desc.plain())
}

/// Bytes and alignment a resource takes ([`victory_decode::texture::footprint`]).
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    let a = victory_decode::texture::footprint(&desc.plain())?;
    Some(AllocationInfo {
        size: a.size,
        alignment: a.alignment,
    })
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format` ([`victory_decode::format::target_format`],
/// which has the stand-in table and its reasons). The host's refusals are
/// asked once, here.
pub(crate) fn target_format(format: u32) -> u32 {
    if !victory_decode::format::STAND_INS
        .iter()
        .any(|&(f, _)| f == format)
    {
        return format;
    }
    victory_decode::format::target_format(format, refusals())
}

/// Which of the stand-ins of [`victory_decode::format::STAND_INS`] the host
/// refuses as targets, asked once.
#[cfg(windows)]
fn refusals() -> [bool; 3] {
    use windows::Win32::Graphics::Direct3D12::*;
    static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
    *REFUSED.get_or_init(|| {
        victory_decode::format::STAND_INS.map(|(f, to)| {
            let Some(host) = crate::host::host() else {
                return false;
            };
            let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                ..Default::default()
            };
            // SAFETY: a plain query into our own structure.
            let asked = unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_FORMAT_SUPPORT,
                    (&raw mut support).cast(),
                    size_of_val(&support) as u32,
                )
            };
            let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
            let refused = asked.is_err() || support.Support1.0 & both != both;
            if refused {
                tracing::info!(
                    format = f,
                    stand_in = to,
                    "the host does not render to this format: a stand-in is used"
                );
            }
            refused
        })
    })
}

/// Without the host there are no refusals to ask about.
#[cfg(not(windows))]
fn refusals() -> [bool; 3] {
    [false; 3]
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
#[cfg(windows)]
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    let target = target_format(own);
    target != own
        && host_described(this).is_some_and(|(host, stored)| {
            let host = crate::desc_cache::resource_desc!(&host, Some(stored))
                .Format
                .0 as u32;
            victory_decode::format::stands_in(own, target, host)
        })
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
#[cfg(windows)]
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// when a side is used after the other was written
/// (`HostList::twin_use`).
/// shortcut: whole textures are copied, not the mips and slices written.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::pass_plane`). Unordered access views of a multisampled
/// texture stay null.
#[cfg(windows)]
pub(crate) struct Twin {
    /// The colour texture and the state it is in, as a host copy's.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// Which side lacks what the other was written last, after the lists
    /// submitted so far: bit 0 the depth texture, bit 1 the twin.
    pub(crate) behind: std::sync::atomic::AtomicU32,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
}

#[cfg(windows)]
impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
#[cfg(windows)]
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it), and how often a
/// depth plane was used in the list that had written its twin, before the
/// pass (which runs when the list closes).
#[cfg(windows)]
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The colour twin of title texture `this`, if it has one.
#[cfg(windows)]
pub(crate) fn twin(this: This) -> Option<std::sync::Arc<Twin>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).and_then(|made| made.1)
}

/// The twin's texture, for the unordered access views of `this`.
#[cfg(windows)]
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it.
    hosted_read(this, true, |(_, twin)| {
        twin.as_ref()
            .map(|t| unsafe { &*std::ptr::from_ref(&t.colour.texture) })
    })?
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
#[cfg(windows)]
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    // SAFETY: as in `twin_resource`.
    hosted_read(this, true, |(_, twin)| {
        twin.as_ref()?
            .plane
            .as_ref()
            .map(|p| unsafe { &*std::ptr::from_ref(&p.texture) })
    })?
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. `VICTORY_DEPTH_TWINS=0` makes none (such views stay null),
/// `VICTORY_DEPTH_TWINS=stencil` only those of formats with a stencil
/// plane, `VICTORY_DEPTH_TWINS=nodepth` none for the depth planes of such
/// formats.
#[cfg(windows)]
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_none_or(|v| v != "0")) {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    static STENCIL_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let stencil_only = *STENCIL_ONLY
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "stencil"));
    if !stencil && stencil_only {
        return None;
    }
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let through = if stencil {
        let of = crate::desc_cache::resource_desc!(&depth);
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut bytes = 0;
        // SAFETY: a plain query; the out pointer is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                None,
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        Some(buffer)
    } else {
        None
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    static NO_PLANE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let no_plane = *NO_PLANE
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "nodepth"));
    let plane = if stencil && !no_plane {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: as for the first twin.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                None,
                &mut texture,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
        }
        texture.map(|texture| {
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS))
        })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS)),
        behind: std::sync::atomic::AtomicU32::new(0),
        through,
        plane,
    }))
}

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed ([`victory_decode::format::view_format`]).
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let (host, stored) = host_described(this)?;
    let own = pc_format(resource(this).desc.format);
    let format = crate::desc_cache::resource_desc!(&host, Some(stored))
        .Format
        .0 as u32;
    // A stand-in target is typed. The target is asked only for a host copy
    // that is not in the title's own format.
    if format == own {
        return None;
    }
    victory_decode::format::view_format(own, format, target_format(own))
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    pub(crate) format: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) row_pitch: u32,
}

impl PlacedFootprint {
    /// The bytes it spans in a buffer: every row pitched but the last
    /// ([`victory_decode::texture::placed_bytes`]).
    pub(crate) fn bytes(&self) -> Option<u64> {
        victory_decode::texture::placed_bytes(
            self.format,
            self.width,
            self.height,
            self.depth,
            self.row_pitch,
        )
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them, then the sizes
    /// ([`victory_decode::texture::host_rows`]).
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (row_pitch, sizes) = victory_decode::texture::host_rows(
            self.format,
            self.width,
            self.height,
            self.depth,
            self.row_pitch,
        )?;
        Some((
            PlacedFootprint {
                offset: 0,
                row_pitch,
                ..*self
            },
            sizes,
        ))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's size in an upload buffer: footprint (offset 0), rows
/// and bytes per row. Planes of depth-stencil formats are not told apart.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    let (one, rows, row_size) = victory_decode::texture::subresource(&desc.plain(), index)?;
    let footprint = PlacedFootprint {
        offset: 0,
        format: one.format,
        width: one.width,
        height: one.height,
        depth: one.depth,
        row_pitch: one.row_pitch,
    };
    Some((footprint, rows, row_size))
}

/// Device method: where each subresource goes in an upload buffer, rows
/// 256-byte and subresources 512-byte aligned, as on PC. Unknown sizes give
/// the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                footprint.offset = end.next_multiple_of(PLACEMENT);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = footprint.offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one, then a sampler feedback mip
/// region (width, height, depth).
#[repr(C)]
pub(crate) struct ResourceDesc1 {
    desc: ResourceDesc,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
    /// Set when the memory is a block of the vk title heap (WP-M18): it goes
    /// back there.
    #[allow(dead_code)]
    heap: bool,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Maps the physical pages behind one range of title memory at another,
/// `(to, from, len)` (`from` 0 unmaps); false on failure.
pub type PageMapper = fn(u64, u64, u64) -> bool;
static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

/// The runtime's page mapper, for the queues' page-mapping copies (memory
/// is the runtime's, as on the console).
pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32, buffer: bool) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        // Under vk the hook may fall through to `XMemAllocDefault`, which
        // takes the title heap's memory: for a buffer (the card names it) or
        // other memory (a texture's bytes), WP-M18.
        #[cfg(all(windows, feature = "vk"))]
        let vk = crate::vk_tex::active();
        #[cfg(all(windows, feature = "vk"))]
        let raw = if vk {
            let purpose = if buffer {
                crate::vk_heap::Purpose::Buffer
            } else {
                crate::vk_heap::Purpose::Other
            };
            crate::vk_heap::with_purpose(purpose, || alloc(layout.size(), attributes))
        } else {
            alloc(layout.size(), attributes)
        };
        #[cfg(not(all(windows, feature = "vk")))]
        let raw = {
            let _ = buffer;
            alloc(layout.size(), attributes)
        };
        let ptr = NonNull::new(raw.cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // A block of the title heap that was never used is zero already:
        // touching all of it would make every page resident.
        #[cfg(all(windows, feature = "vk"))]
        let fresh = vk && {
            crate::vk_heap::note(
                crate::vk_heap::Probe::ForResource,
                layout.size() as u64,
                ptr.as_ptr() as u64,
                attributes,
                crate::vk_heap::owns(ptr.as_ptr() as u64),
            );
            crate::vk_heap::fresh_covers(ptr.as_ptr() as u64, layout.size() as u64)
        };
        #[cfg(not(all(windows, feature = "vk")))]
        let fresh = false;
        if !fresh {
            // SAFETY: the allocator handed out `size` bytes.
            unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
            heap: false,
        })
    }

    /// A heap's memory (`create_heap`): under vk a block of the title heap
    /// (the card names placed buffers in it), else `Memory::new`.
    fn for_heap(info: AllocationInfo) -> Result<Memory, HRESULT> {
        #[cfg(all(windows, feature = "vk"))]
        if crate::vk_tex::active() && info.size > 0 {
            let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
                .map_err(|_| E_INVALIDARG)?;
            if let Some(b) =
                crate::vk_heap::alloc(info.size, info.alignment, crate::vk_heap::Purpose::Buffer)
                && let Some(ptr) = NonNull::new(b.at as *mut u8)
            {
                if !b.fresh {
                    // SAFETY: the heap handed out `size` bytes.
                    unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
                }
                crate::vk_heap::note(crate::vk_heap::Probe::CreateHeap, info.size, b.at, 0, true);
                return Ok(Memory {
                    ptr,
                    layout,
                    attributes: None,
                    heap: true,
                });
            }
        }
        let memory = Memory::new(info)?;
        #[cfg(all(windows, feature = "vk"))]
        if crate::vk_tex::active() {
            crate::vk_heap::note(
                crate::vk_heap::Probe::CreateHeap,
                info.size,
                memory.address(),
                0,
                false,
            );
        }
        Ok(memory)
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::info!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
            heap: false,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            _ => {
                #[cfg(all(windows, feature = "vk"))]
                if self.heap && crate::vk_heap::free(self.ptr.as_ptr() as u64) {
                    return;
                }
                // SAFETY: allocated in `new` with this layout.
                unsafe { dealloc(self.ptr.as_ptr(), self.layout) }
            }
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heap"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    #[cfg(all(windows, feature = "vk"))]
    if crate::vk_tex::active() {
        crate::vk_tex::note_heap(desc.size);
    }
    let memory = match Memory::for_heap(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
/// `crate::trace`: where a heap's memory is.
pub(crate) fn heap_address(this: This) -> u64 {
    // SAFETY: `this` is one of our heaps.
    unsafe { &*this.cast::<Heap>() }.memory.address()
}

pub(crate) extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    #[cfg(windows)]
    host: Hosted,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
#[cfg(windows)]
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    /// `texture`'s description, kept (`crate::desc_cache`).
    pub(crate) desc: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    pub(crate) state: std::sync::atomic::AtomicU32,
    /// The bytes the host gives it.
    bytes: u64,
    /// Whether its contents come from title memory ([`fills`]): counted in
    /// [`KINDS`] while it lives.
    filled: bool,
    /// Made without memory of its own (`crate::tiles`): the tiles its
    /// levels have been given. Its `bytes` are 0: what it holds of the card
    /// is counted there.
    pub(crate) tiled: Option<crate::tiles::Tiled>,
    /// Submissions begun when it was made (`crate::host::started`): those
    /// may still run, and read by index slots that come to show it
    /// (`VICTORY_SHOW_NEW_LATER`).
    pub(crate) made_at: u64,
    /// Its number among host textures made (from 1): what a T1 entry
    /// holds instead of a reference (`descriptor::host::fill_index`), so a
    /// copy made later at the same address is not taken for it.
    pub(crate) generation: u64,
    /// A target's copy on the pool of physical pages (`crate::alias_targets`):
    /// its tiles, given back with it.
    pooled: Option<crate::alias_targets::Pooled>,
}

#[cfg(windows)]
impl HostTexture {
    /// Whether it is a target's copy on the pool of physical pages.
    pub(crate) fn is_pooled(&self) -> bool {
        self.pooled.is_some()
    }

    /// Its tiles of the pool of physical pages, if it is on it.
    pub(crate) fn pooled(&self) -> Option<&crate::alias_targets::Pooled> {
        self.pooled.as_ref()
    }
}

/// Host textures made since the start ([`HostTexture::generation`]).
#[cfg(windows)]
static HOST_GENERATIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(windows)]
fn next_generation() -> u64 {
    HOST_GENERATIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
#[cfg(windows)]
type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds (run 23), on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
#[cfg(windows)]
struct Hosted {
    /// The host copy (and twin) once made. Taken out again only by
    /// [`let_go_idle`] and when the title releases the resource.
    made: std::sync::Mutex<Option<Made>>,
    /// The state and clear value the title created the texture with.
    state: u32,
    clear: Option<[u32; 5]>,
    /// When the host copy was last asked for (`crate::host::moment`),
    /// written under `made`'s lock.
    used: std::sync::atomic::AtomicU64,
    /// The host refused to make it: not tried again.
    refused: std::sync::atomic::AtomicBool,
    /// Its host copy was let go as idle once.
    gone: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// This resource among all made (from 1): an address the title used
    /// again names another one ([`serial`]).
    serial: u64,
    /// The [`TARGETS_AT`] change count of its memory's bucket when
    /// [`alias_of`] last found no texture the host writes to show through
    /// it: while the count is the same, it still finds none, without the
    /// table's lock (`VICTORY_ALIAS_QUICK=1`; 0: not looked for yet).
    no_target_seen: std::sync::atomic::AtomicU64,
}

/// Counts for the memory line: host copies of textures the title fills
/// alive and their bytes; such copies let go as idle since the start and
/// their bytes; made again after that and their bytes; and host copies made
/// since the start.
#[cfg(windows)]
pub(crate) static KINDS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Every title texture alive (not buffers), by address: for the sweep and
/// the memory line. A texture leaves the table before it is freed.
#[cfg(windows)]
static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

#[cfg(windows)]
fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

/// A title texture held alive ([`hold`]).
#[cfg(windows)]
pub(crate) struct HeldTexture(This);

#[cfg(windows)]
impl Drop for HeldTexture {
    fn drop(&mut self) {
        crate::object::release_boxed::<Resource>(self.0);
    }
}

/// Holds title texture `this` alive, for work on a thread the title knows
/// nothing of. `None` if it is no texture, or is being released.
#[cfg(windows)]
pub(crate) fn hold(this: This) -> Option<HeldTexture> {
    // A texture leaves the table before it is freed, under this lock.
    let all = textures();
    (all.contains(&(this as usize)) && crate::object::add_ref_alive(this))
        .then(|| HeldTexture(this))
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
#[cfg(windows)]
static TARGETS_AT: std::sync::Mutex<std::collections::BTreeMap<u64, Vec<usize>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Whether [`alias_of`] knows a texture has no target to show without
/// [`TARGETS_AT`]' lock (`VICTORY_ALIAS_QUICK`; on by default since run 397,
/// `=0` off). After
/// upstream #3274, re-made for our table: every shader view of a placed
/// texture a draw reads asks, on all the recording threads at once.
#[cfg(windows)]
fn alias_quick() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::switches::on_unless_0(std::env::var_os("VICTORY_ALIAS_QUICK").as_deref())
    })
}

/// Changes to [`TARGETS_AT`], counted in buckets of memory addresses (made
/// under its lock): what [`alias_of`] found for a texture holds while its
/// memory's bucket has not changed since. Starts at 1 (a texture's 0 is
/// "not looked for").
#[cfg(windows)]
static TARGETS_AT_CHANGES: [std::sync::atomic::AtomicU64; 1024] =
    [const { std::sync::atomic::AtomicU64::new(1) }; 1024];

/// The change count of the bucket of memory `at`.
#[cfg(windows)]
fn targets_at_changes(at: u64) -> &'static std::sync::atomic::AtomicU64 {
    // Title memory is page aligned: the page number, spread over the buckets.
    let bucket = (at >> 12).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - 10);
    &TARGETS_AT_CHANGES[bucket as usize]
}

/// A title texture held alive by a reference of ours, let go on drop
/// ([`alias_of`]).
#[cfg(windows)]
pub(crate) struct Held(This);

#[cfg(windows)]
impl Held {
    pub(crate) fn get(&self) -> This {
        self.0
    }
}

#[cfg(windows)]
impl Drop for Held {
    fn drop(&mut self) {
        resource_release(self.0);
    }
}

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other was filled from title memory, which nothing
/// writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light (run 88).
/// `VICTORY_ALIAS_COPY=0`: none is found, as before; `=1`: only textures
/// of one level and one layer, as at first.
#[cfg(windows)]
///
/// The texture comes held ([`Held`]): `draw` copies from it after the
/// table's lock is let go, and the title's recording threads may drop
/// their last reference to it meanwhile (fxceless a463dcb1, #1336: a copy
/// from a freed texture, or from the next one made at its address). One
/// whose last reference is already gone is not found.
pub(crate) fn alias_of(this: This) -> Option<Held> {
    alias_find(this, alias_quick())
}

/// [`alias_of`]; `quick`: with [`alias_quick`]'s known "none".
#[cfg(windows)]
fn alias_find(this: This, quick: bool) -> Option<Held> {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if this.is_null()
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "0"))
    {
        return None;
    }
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole =
        *WHOLE.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "1"));
    let r = resource(this);
    // A level count of 0 asks for a full chain: not counted here.
    let one = |d: &ResourceDesc| {
        d.dimension != BUFFER
            && d.mip_levels >= 1
            && d.depth_or_array_size >= 1
            && (whole || (d.mip_levels == 1 && d.depth_or_array_size == 1))
            && d.sample_count <= 1
    };
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one(&r.desc) {
        return None;
    }
    use std::sync::atomic::Ordering::Acquire;
    let changes = targets_at_changes(r.data() as u64);
    if quick && r.host.no_target_seen.load(Relaxed) == changes.load(Acquire) {
        return None;
    }
    // Only R9G9B9E5 views are counted (`alias_note`).
    let rgb = pc_format(r.desc.format) == RGB9E5;
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    // None found, or one not to show: so while the bucket does not change
    // (under the lock, its count is the table's).
    let none = |why: usize| {
        if quick {
            r.host.no_target_seen.store(changes.load(Relaxed), Relaxed);
        }
        if rgb {
            alias_note(why);
        }
        None
    };
    let Some(at) = targets.get(&(r.data() as u64)).filter(|v| !v.is_empty()) else {
        return none(ALIAS_NONE_THERE);
    };
    const DEPTH: u32 = 0x2;
    let same = |o: &ResourceDesc| {
        one(o)
            && o.dimension == r.desc.dimension
            && o.width == r.desc.width
            && o.height == r.desc.height
            && o.mip_levels == r.desc.mip_levels
            && o.depth_or_array_size == r.desc.depth_or_array_size
            && o.flags & DEPTH == 0
            && target_format(o.format) == o.format
            && element(o.format).is_some_and(|e| e.1 == 1 && Some(e) == element(r.desc.format))
    };
    // The latest target made there first, then (`all_targets`) the older
    // ones still alive there.
    let latest = at.len() - 1;
    let looked = if all_targets() { at.len() } else { 1 };
    let mut matched = false;
    for (k, &other) in at.iter().rev().take(looked).enumerate() {
        let other = other as This;
        if !same(&resource(other).desc) {
            continue;
        }
        matched = true;
        // Pinned under the lock: once it is let go, the title can drop its
        // last reference, and the caller's alias copy still needs the texture.
        if crate::object::add_ref_alive(other) {
            if rgb {
                alias_note(if k == 0 { ALIAS_LATEST } else { ALIAS_OLDER });
            }
            return Some(Held(other));
        }
    }
    if matched {
        return None;
    }
    if rgb {
        alias_say_unmatched(this, &at[..=latest]);
    }
    none(ALIAS_NONE_MATCH)
}

/// Whether [`alias_of`] looks at every title target made in the memory, not
/// only the latest (`VICTORY_ALIAS_ALL_TARGETS`, launch time, on; `=0` the
/// latest only, as before). vk-submit-opt 12-07, runs 1605/1624: an
/// R9G9B9E5 view in the city (2560x1440, one level) read a texture of its
/// own, filled from title memory and uploaded again (14 MB) on every frame,
/// instead of the R32_UINT texture the title's shaders write there. The
/// title's transient heaps put several targets in one memory; the table
/// kept only the latest made there, so a view over an older one found a
/// target of another shape and none. (The lines of [`alias_note`] say which
/// it was.)
#[cfg(windows)]
fn all_targets() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_ALL_TARGETS").is_none_or(|v| v != "0"))
}

/// R9G9B9E5 views' look-ups of [`alias_find`] since the last line: found
/// the latest target there, found an older one (`all_targets`), no target
/// in the memory, targets there but none of the view's shape.
#[cfg(windows)]
static ALIAS_LOOKS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];
#[cfg(windows)]
const ALIAS_LATEST: usize = 0;
#[cfg(windows)]
const ALIAS_OLDER: usize = 1;
#[cfg(windows)]
const ALIAS_NONE_THERE: usize = 2;
#[cfg(windows)]
const ALIAS_NONE_MATCH: usize = 3;

/// Counts a look-up (see [`ALIAS_LOOKS`]); a line every ~10 s.
#[cfg(windows)]
fn alias_note(what: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    ALIAS_LOOKS[what].fetch_add(1, Relaxed);
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let Ok(mut g) = LAST.try_lock() else {
        return;
    };
    let now = std::time::Instant::now();
    let Some(at) = *g else {
        *g = Some(now);
        return;
    };
    let secs = now.duration_since(at).as_secs_f64();
    if secs < 10.0 {
        return;
    }
    *g = Some(now);
    drop(g);
    let c: [u64; 4] = std::array::from_fn(|i| ALIAS_LOOKS[i].swap(0, Relaxed));
    tracing::info!(
        "R9G9B9E5 views over written textures (VICTORY_ALIAS_ALL_TARGETS) per second: {:.1} found the latest target there, {:.1} an older one, {:.1} found no target in the memory, {:.1} only targets of another shape",
        c[0] as f64 / secs,
        c[1] as f64 / secs,
        c[2] as f64 / secs,
        c[3] as f64 / secs,
    );
}

/// The first 16 distinct R9G9B9E5 views with targets in their memory but
/// none of their shape: the view and each target there (oldest first).
#[cfg(windows)]
fn alias_say_unmatched(view: This, at: &[usize]) {
    static SEEN: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
    let address = resource(view).data() as u64;
    {
        let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if g.len() >= 16 || g.contains(&address) {
            return;
        }
        g.push(address);
    }
    let targets: Vec<String> = at.iter().map(|&o| cast_describe(o as This)).collect();
    tracing::info!(
        view = %cast_describe(view),
        targets = ?targets,
        "an R9G9B9E5 view over title targets of another shape reads a texture of its own (first 16)"
    );
}

/// Whether views placed in another format over textures the host writes
/// are read through the source's host copy cast to their format instead of
/// copied into a texture of their own (`VICTORY_ALIAS_CAST`, launch time,
/// on; `=0` off; card plan #2, GPU agent 12-01; on by default since the
/// house PGO pair 1025/1029: card queued 40.5 -> 37.9 ms, wall 48.9 -> 46.9,
/// picture clean; 1019's 15 captures clean). Run 999: all 91 alias copies a frame
/// at the house are `R32_UINT` written and read as `R9G9B9E5_SHAREDEXP`
/// (the packed light: sky, probes, bounce), 1.95 ms in timing mode, each
/// two copies through a buffer and three barriers. Host copies made as
/// `R32_UINT` then carry `R9G9B9E5_SHAREDEXP` among their castable formats
/// (relaxed format casting; `cast_probe_tests`).
#[cfg(windows)]
pub(crate) fn cast_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_CAST").is_none_or(|v| v != "0"))
}

#[cfg(windows)]
const R32_UINT: u32 = 42;
#[cfg(windows)]
const RGB9E5: u32 = 67;

/// The private-data key that marks a host copy made with
/// `R9G9B9E5_SHAREDEXP` castable.
#[cfg(windows)]
const CASTABLE: windows::core::GUID =
    windows::core::GUID::from_u128(0x5f1c_2a3e_8b4d_4c1e_9a7f_2d6e_0b3c_9a51);

/// Since the line: host copies made castable, views made cast, reads of
/// cast views in lists, and views whose source's copy was not castable
/// (made before the switch's textures, or refused a layout); then draws
/// and dispatches that read a cast view of a texture they also write
/// (unordered access or target), and such textures (`draw`
/// `cast_draw_use`): the copy gave those a snapshot of their own; then
/// look-ups of views left to the copy because their source has several
/// levels.
#[cfg(windows)]
pub(crate) static CASTS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Texture `this` as the title describes it, for the cast count's log.
#[cfg(windows)]
pub(crate) fn cast_describe(this: This) -> String {
    if this.is_null() {
        return "none".into();
    }
    let d = &resource(this).desc;
    format!(
        "{}x{}x{} levels {} format {} flags {:#x} at {:#x}",
        d.width,
        d.height,
        d.depth_or_array_size,
        d.mip_levels,
        d.format,
        d.flags,
        resource(this).data() as u64
    )
}

/// The barrier layout a texture made in legacy state `state` starts in, for
/// the legacy states with one (`cast_probe_tests`: such a texture then
/// takes legacy barriers from that state).
#[cfg(windows)]
fn layout_for(state: u32) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT> {
    use windows::Win32::Graphics::Direct3D12::*;
    const SHADER_READS: u32 = 0x40 | 0x80;
    Some(match state {
        0 => D3D12_BARRIER_LAYOUT_COMMON,
        0x4 => D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        0x8 => D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        0x400 => D3D12_BARRIER_LAYOUT_COPY_DEST,
        0x800 => D3D12_BARRIER_LAYOUT_COPY_SOURCE,
        s if s != 0 && s & !SHADER_READS == 0 => D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        _ => return None,
    })
}

/// For a view the title placed as `R9G9B9E5_SHAREDEXP` over a texture the
/// host writes ([`alias_of`]): that texture, held, and its host copy, if
/// the copy was made castable ([`cast_on`]).
#[cfg(windows)]
pub(crate) fn cast_source(
    placed: This,
) -> Option<(Held, windows::Win32::Graphics::Direct3D12::ID3D12Resource)> {
    use std::sync::atomic::Ordering::Relaxed;
    if !cast_on() || placed.is_null() || pc_format(resource(placed).desc.format) != RGB9E5 {
        return None;
    }
    let held = alias_of(placed)?;
    // A source of several levels keeps the copy: run 1016 found draws that
    // read one level of such a texture through a cast view while writing
    // another (the 2048x456 four-level atlas, ~1 a frame), which the copy
    // gives a snapshot of its own (main 12-01, card plan #2 (b)).
    if resource(held.get()).desc.mip_levels > 1 {
        CASTS[6].fetch_add(1, Relaxed);
        return None;
    }
    let texture = host_resource(held.get())?.clone();
    let mut size = 1u32;
    let mut mark = 0u8;
    // SAFETY: a live texture; one byte asked into ours.
    let marked =
        unsafe { texture.GetPrivateData(&CASTABLE, &mut size, Some((&raw mut mark).cast())) }
            .is_ok();
    if !marked {
        CASTS[3].fetch_add(1, Relaxed);
        return None;
    }
    Some((held, texture))
}

/// vk (main 12-03, run 1227: the sky tables were written but every reader
/// saw black): for a texture placed as `R9G9B9E5_SHAREDEXP` over one the
/// title writes ([`alias_of`]), that texture, held. vk reads its image
/// through a view in the placed texture's format (the image is made
/// mutable; R32 and R9G9B9E5 share a size class), as the console does.
#[cfg(windows)]
pub(crate) fn rgb9e5_alias(placed: This) -> Option<Held> {
    if !cast_on() || placed.is_null() || pc_format(resource(placed).desc.format) != RGB9E5 {
        return None;
    }
    alias_of(placed)
}

/// The line of [`CASTS`] (with [`cast_on`]).
#[cfg(windows)]
pub(crate) fn cast_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if !cast_on() {
        return;
    }
    let c: [u64; 7] = std::array::from_fn(|i| CASTS[i].swap(0, Relaxed));
    let f = frames.max(1.0);
    tracing::info!(
        "alias views read cast (VICTORY_ALIAS_CAST): host copies made castable {}, views made cast {:.1} a frame, reads of them in lists {:.1} a frame, views over copies not castable {:.1} a frame; draws reading a cast view of a texture they also write {:.1} a frame ({:.1} such textures); look-ups left to the copy (source of several levels) {:.1} a frame",
        c[0],
        c[1] as f64 / f,
        c[2] as f64 / f,
        c[3] as f64 / f,
        c[4] as f64 / f,
        c[5] as f64 / f,
        c[6] as f64 / f,
    );
}

/// Whether host copies are made on first use. On by default;
/// `VICTORY_LAZY_TEXTURES=0` makes each when the title creates its texture,
/// as before.
#[cfg(windows)]
fn lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_TEXTURES").is_none_or(|v| v != "0"))
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
#[cfg(windows)]
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
#[cfg(windows)]
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// Whether a texture described by `desc` gets its host copy when a view of
/// it is written into a view heap, instead of on its first use: one the
/// host writes through unordered access alone (no target or depth flag)
/// whose texels take `most` bytes or fewer.
///
/// A host copy is made when a list names its texture. A target or a depth
/// texture is always named, by the list that binds it. A texture written
/// through unordered access may never be: the title's programs can take
/// both the view they write and the view they read from the view heap by an
/// index they read from a buffer, and then no list names it. The terrain's
/// virtual texture does: its page table (256x256 R16_UINT, six levels) is
/// written by `terrain_indirection_texture:CS_UpdateIndirection` and read
/// by the tessellated terrain's `PS_TexturedDeferred` that way. Its slot
/// waited for a whole run and read as nothing, so every lookup gave page 0:
/// one tile of the atlas repeated over the ground next to water, and
/// changed as the title drew that page again.
///
/// The size keeps this to tables. Of the 39 such textures nothing else had
/// made after 4,200 frames at a beach, 33 were under 1 MiB (1.9 MiB
/// together, the page table among them); the other six took 91 MiB.
#[cfg(windows)]
fn made_with_view(desc: &ResourceDesc, most: u64) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    const UNORDERED: u32 = 0x4;
    if desc.dimension == BUFFER || desc.flags & TARGET_DEPTH_UNORDERED != UNORDERED {
        return false;
    }
    let Some((bytes, block)) = element(desc.format) else {
        return false;
    };
    let first = desc.width.div_ceil(block)
        * u64::from(desc.height).div_ceil(block)
        * bytes
        * u64::from(desc.depth_or_array_size.max(1))
        * u64::from(desc.sample_count.max(1));
    // (All levels are a third more than the first.)
    let all = if desc.mip_levels == 1 {
        first
    } else {
        first + first / 3
    };
    all <= most
}

/// Whether texture `this` gets its host copy when a view of it is written
/// into a view heap ([`made_with_view`]). `VICTORY_UNORDERED_NOW_KB` is the
/// most its texels take (foxhound's default: 1024). Unset or 0: none does,
/// as before; off here until a picture run has shown the ground fixed.
#[cfg(windows)]
pub(crate) fn made_with_its_view(this: This) -> bool {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_UNORDERED_NOW_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0)
            << 10
    });
    !this.is_null() && most > 0 && made_with_view(&resource(this).desc, most)
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be): a descriptor slot written with a view of it waits
/// (`crate::descriptor::make_waiting`).
#[cfg(windows)]
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() || !lazy() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && r.host
            .made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none()
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
#[cfg(windows)]
fn hosted(this: This, make: bool) -> Option<Made> {
    hosted_in(this, make, Made::clone)
}

/// Lock audit (`VICTORY_HOSTED_BORROW`, on by default since run 707, `=0`
/// off; flips with the in-run A/B):
/// the callers of [`hosted`] that only read the host copy look at it under
/// its lock instead of taking two shared reference counts (the host copy's
/// and its twin's) and dropping them again, and the copy's `used` moment is
/// written only when it changed (a tenth of a second). Run 688's trace:
/// `hosted` 1.1 of its 2.1 ms a frame on the recording threads right after
/// its locked instructions, 0.73 of it the reference count.
#[cfg(windows)]
fn hosted_borrow() -> bool {
    crate::toggled!("VICTORY_HOSTED_BORROW", on)
}

/// `f` on title texture `this`'s host side ([`hosted`]), under its lock:
/// with [`hosted_borrow`], else on a clone as before.
#[cfg(windows)]
fn hosted_read<R>(this: This, make: bool, f: impl FnOnce(&Made) -> R) -> Option<R> {
    if hosted_borrow() {
        hosted_in(this, make, f)
    } else {
        hosted(this, make).map(|made| f(&made))
    }
}

/// [`hosted`], with `f` on what it found, under the texture's lock.
#[cfg(windows)]
fn hosted_in<R>(this: This, make: bool, f: impl FnOnce(&Made) -> R) -> Option<R> {
    use std::sync::atomic::Ordering::Relaxed;
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if made.is_none() {
        if !make || r.host.refused.load(Relaxed) {
            return None;
        }
        let clear = r
            .host
            .clear
            .as_ref()
            .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
        // Levels on demand (`crate::tiles`): a texture the title places in
        // memory and fills, of a megabyte or more, that does not hold all
        // its levels now, is made without memory and given it level by
        // level. It does not hold them all if its memory is not all
        // mapped, if the next texture starts inside its span, or if a
        // view of it starts below level 0. Every other texture, and this
        // one if the card will not have it so, is made as before.
        const TEXTURE_2D: u32 = 3;
        let mut tiled = None;
        let mut texture = None;
        let shape_fits = fills(&r.desc)
            && r.desc.dimension == TEXTURE_2D
            && r.desc.depth_or_array_size == 1
            && r.desc.mip_levels > 1
            && r.desc.sample_count <= 1;
        if shape_fits && r.host.placed.load(Relaxed) && crate::tiles::wanted() {
            let bytes = footprint(&r.desc).map_or(0, |f| f.size);
            let start = r.data() as u64;
            // What the upload can read: a console layout, no XOR mode
            // (`crate::texture` `staging`).
            let readable =
                texture_layout(&r.desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor());
            let partly = readable
                && bytes >= crate::tiles::floor()
                && (!crate::texture::committed(r.data().cast_const(), bytes as usize)
                    || crate::descriptor::host::next_start(start, start.saturating_add(bytes))
                        .is_some()
                    || crate::descriptor::host::first_viewed(start).is_some_and(|first| first > 0));
            let reserved = if partly {
                host_texture_as(&r.desc, r.host.state, clear, true)
            } else {
                None
            };
            let cut = reserved
                .as_ref()
                .zip(crate::host::host())
                .and_then(|(t, host)| {
                    crate::tiles::Tiled::make(&host.device, t, u32::from(r.desc.mip_levels))
                });
            // (Both or neither: a reserved texture the card will not cut
            // into tiles is dropped here, and the old kind is made below.)
            if cut.is_some() {
                tiled = cut;
                texture = reserved;
            }
        }
        // A target over the title's physical pages: on the pool, sharing
        // tiles where the title's pages are shared (`crate::alias_targets`).
        let mut pooled = None;
        // (Not a depth texture shaders also write: its colour twin is copied
        // into it in the prelude, ahead of the pool's barriers.)
        if texture.is_none()
            && !fills(&r.desc)
            && r.desc.flags & 6 != 6
            && crate::alias_targets::shape_fits(
                r.desc.dimension,
                r.desc.mip_levels,
                r.desc.depth_or_array_size,
                r.desc.sample_count,
            )
            && crate::alias_targets::on()
            && let Some(info) = footprint(&r.desc)
        {
            match host_texture_as(&r.desc, r.host.state, clear, true) {
                Some(reserved) => {
                    if let Some(p) =
                        crate::alias_targets::pool(&reserved, r.data() as u64, info.size)
                    {
                        pooled = Some(p);
                        texture = Some(reserved);
                    }
                }
                None => crate::alias_targets::refused(),
            }
        }
        let texture = match texture {
            Some(texture) => Some(texture),
            None => host_texture(&r.desc, r.host.state, clear),
        };
        let Some(texture) = texture else {
            r.host.refused.store(true, Relaxed);
            return None;
        };
        let twin = twin_texture(&r.desc, &texture);
        // One line per depth texture with unordered access: its address is
        // the one target dumps and the captured frame's list of commands
        // name.
        if r.desc.flags & 6 == 6 {
            tracing::info!(
                resource = ?this,
                desc = ?r.desc,
                twin = twin.is_some(),
                "depth texture with unordered access"
            );
        }
        let state = crate::host::legal_state(&texture, crate::host::texture_state(r.host.state));
        let mut host = match tiled {
            Some(tiled) => HostTexture::new_tiled(texture, state, tiled),
            None => HostTexture::new(texture, state),
        };
        host.pooled = pooled;
        host.filled = fills(&r.desc);
        if host.filled {
            KINDS[0].fetch_add(1, Relaxed);
            KINDS[1].fetch_add(host.bytes, Relaxed);
        }
        if r.host.gone.load(Relaxed) {
            KINDS[4].fetch_add(1, Relaxed);
            KINDS[5].fetch_add(host.bytes, Relaxed);
            #[cfg(windows)]
            if tex_budget_evict() {
                budget_made_again(this as usize);
            }
        }
        KINDS[6].fetch_add(1, Relaxed);
        *made = Some((std::sync::Arc::new(host), twin));
        // Slots the title wrote with views of it while it had no host copy
        // are made before the next submission runs.
        crate::descriptor::texture_made(this as usize);
    }
    let now = crate::host::moment();
    if !hosted_borrow() || r.host.used.load(Relaxed) != now {
        r.host.used.store(now, Relaxed);
    }
    made.as_ref().map(f)
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, false)?;
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Whether more host copies of textures the title fills may be made for
/// shaders that pick textures by index (`draw.rs` `heap_textures`): always
/// up to `FLOOR` bytes of them, beyond that while the card's memory in use
/// by this process is under nine tenths of the budget the system gives it
/// ([`room_percent`] says another share; `VICTORY_TEXTURE_BUDGET_MB` sets a
/// limit on those copies' bytes instead). Past the budget the system moves
/// the card's memory into the PC's, which ended runs 20 and 24.
#[cfg(windows)]
pub(crate) fn room() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    const FLOOR: u64 = 2 << 30;
    const WITHOUT_BUDGET: u64 = 4 << 30;
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        let mb = std::env::var("VICTORY_TEXTURE_BUDGET_MB").ok()?;
        mb.trim().parse::<u64>().ok().map(|mb| mb << 20)
    });
    // (With the tiles of the copies made level by level, whose own bytes
    // count as none: `crate::tiles`.)
    let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
    if let Some(limit) = limit {
        return filled < limit;
    }
    if filled < FLOOR {
        return true;
    }
    match crate::host::host().and_then(|h| h.video_memory()) {
        // What is kept for card copies of title buffers not made yet
        // (`crate::shadow::card_room_kept`) and for the render targets a
        // world makes in its first frame ([`targets_room_kept`]) counts as
        // used.
        // Free slots of the texture heaps are room for textures, though the
        // card counts them as in use (`crate::texheap`).
        Some([budget, used, ..]) => {
            used.saturating_sub(crate::texheap::slack())
                + crate::shadow::card_room_kept()
                + targets_room_kept()
                < budget / 100 * room_percent()
        }
        None => filled < WITHOUT_BUDGET,
    }
}

/// The bytes of the card's memory the texture queue leaves free for
/// render targets and other host copies the host itself writes that are
/// not made yet: `VICTORY_CARD_ROOM_FOR_TARGETS_MB` (3,072; 0: none, as
/// before) less what such copies hold now.
///
/// Measured (runs 193, 197, 198): 652 MB of them before the world, 2,255
/// to 2,352 MB right after its first frame, 2,800 to 3,100 MB two minutes
/// on, none of them idle (run 198's census). They are made with no room
/// test, in the same frame as the card copies of title buffers (762 MB),
/// after the texture queue has filled the card to its line with textures
/// written while the world loaded (7.3 GB of them at the first world frame
/// of run 193, of which 2.3 GB were let go again within 13 seconds). The
/// card then stood at 99 to 100.5 % of its budget, buffer copies were
/// turned down for good (31 of 95 made: the frame 355 ms where 95 give
/// 238), and the queue was refused from the first world frame on. With
/// their room kept, the queue stops that much earlier while the world
/// loads and gets it back as the targets are made.
#[cfg(windows)]
pub(crate) fn targets_room_kept() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_ROOM_FOR_TARGETS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(3072 << 20, |mb| mb.min(8192) << 20)
    });
    // Every host texture's bytes less those of the copies the title fills,
    // and the pool the copies of targets on physical pages share
    // (`crate::alias_targets`; theirs count as none).
    let targets = HOST_TEXTURES[1]
        .load(Relaxed)
        .saturating_sub(KINDS[1].load(Relaxed))
        + crate::alias_targets::heap_bytes();
    most.saturating_sub(targets)
}

/// [`room`] as it was at most a tenth of a second ago, for a question
/// asked of many textures a frame ([`room`] asks the system each time).
#[cfg(windows)]
pub(crate) fn room_lately() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    // The tenth of a second of the last asking, counted from 1, and its
    // answer in the lowest bit.
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = LAST.load(Relaxed);
    if last >> 1 == tenth {
        return last & 1 != 0;
    }
    let room = room();
    LAST.store((tenth << 1) | u64::from(room), Relaxed);
    room
}

/// The share of the card's budget, in percent, up to which host copies of
/// textures picked by index are made ([`room`]): 90 unless
/// `VICTORY_TEXTURE_ROOM_PERCENT` says another (50 to 97). At 90 about a
/// tenth of the budget, 1,020 MB of 10,200, stays unused while thousands of
/// textures wait (runs 170-174); the card copies of title buffers from
/// 1 MiB up take 449 MB more of the card than before (941 against 492),
/// and 94 gives the textures about that much back.
#[cfg(windows)]
fn room_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_ROOM_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(90, |percent| percent.clamp(50, 97))
    })
}

/// For the card accounting line ([`card_accounting`]): the title texture
/// made for a view of memory at `address` with the resource description
/// `desc`, if there is one ([`texture_at`] makes it; this does not).
#[cfg(windows)]
pub(crate) fn placed_known(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Without the filler words and with them: whichever `texture_at` keeps.
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    map.get(&(address, key))
        .or_else(|| map.get(&(address, *desc)))
        .map(|&r| r as This)
}

/// For the card accounting line: whether title texture `this` has a host
/// copy now (2), had one that was let go and not made again (1), or never
/// had one (0); the bytes (its host copy's on the card, or without one
/// what its console layout takes in title memory); and where its title
/// memory is. `None` for buffers. Not a use of the texture.
#[cfg(windows)]
pub(crate) fn copy_state(this: This) -> Option<(u8, u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let memory = r.data() as u64;
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    Some(match made.as_ref() {
        Some((host, _)) => (2, host.bytes, memory),
        None => (
            u8::from(r.host.gone.load(Relaxed)),
            footprint(&r.desc).map_or(0, |f| f.size),
            memory,
        ),
    })
}

/// One line of where the card's memory is and what the queue of textures
/// picked by index would need (`VICTORY_CARD_ACCOUNTING=1`; `draw.rs`
/// `card_accounting` says when, and hands over the queue's side: `room`
/// as the pass found it, `due` its counts, `never` and `gone` the memory
/// of the due textures without a host copy). The line holds
/// - the host copies of textures the title fills that are alive: how
///   many, their bytes, and the bytes of the levels whose title memory is
///   not mapped (a host copy is made with every level of the description;
///   a texture streaming in has its small levels only). A copy's bytes
///   are shared out to its levels by their texels, so that part is an
///   estimate;
/// - the due slots: how many, and their textures by what they have on
///   the card (a host copy alive: no card memory needed; never one; one
///   that was let go), with the bytes the last two would need and how
///   much of their memory is mapped now;
/// - the host copies let go, made again and made since the line before.
///
/// The textures are noted under the table's lock (their memory, their
/// description, their copy's bytes: about a millisecond for 18,000) and
/// the kernel is asked about their memory on a thread of its own, after
/// the lock is given back: one question for a texture that is all there
/// (up to 256 pages each; 18,000 textures of 5.5 GB are 1.4 million
/// pages, some 20,000 questions), one per level and array slice more for
/// one that is not. Not measured: a tenth to half a second is expected,
/// and the line says what it took. No line is begun while one is walking.
#[cfg(windows)]
pub(crate) fn card_accounting(
    room: bool,
    due: [u64; 5],
    never: Vec<(u64, u64)>,
    gone: Vec<(u64, u64)>,
) {
    use std::sync::atomic::Ordering::Relaxed;
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // Host copies let go and their bytes, made again and their bytes, and
    // made in all, at the line before.
    static BEFORE: [std::sync::atomic::AtomicU64; 5] =
        [const { std::sync::atomic::AtomicU64::new(0) }; 5];
    if WALKING.swap(true, Relaxed) {
        return;
    }
    let began = std::time::Instant::now();
    // (The last: made level by level, its bytes are those of its tiles.)
    let mut copies: Vec<(usize, ResourceDesc, u64, bool)> = Vec::new();
    // Textures the title fills without a host copy: never one, one let go.
    let mut without = [0u64; 2];
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: as in `let_go_idle`.
            let r = unsafe { &*(at as *const Resource) };
            if !fills(&r.desc) {
                continue;
            }
            let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            match made.as_ref() {
                Some((host, _)) => copies.push(match &host.tiled {
                    Some(tiled) => (r.data() as usize, r.desc, tiled.given_bytes(), true),
                    None => (r.data() as usize, r.desc, host.bytes, false),
                }),
                None => without[usize::from(r.host.gone.load(Relaxed))] += 1,
            }
        }
    }
    let kinds = KINDS.each_ref().map(|k| k.load(Relaxed));
    let mut since = [0u64; 5];
    for ((slot, now), before) in since
        .iter_mut()
        .zip([kinds[2], kinds[3], kinds[4], kinds[5], kinds[6]])
        .zip(&BEFORE)
    {
        *slot = now.saturating_sub(before.swap(now, Relaxed));
    }
    let video = crate::host::host().and_then(|h| h.video_memory());
    let noted_us = began.elapsed().as_micros() as u64;
    let walk = move || {
        fn texels(m: &texture::Mip) -> u64 {
            u64::from(m.width) * u64::from(m.height) * u64::from(m.depth)
        }
        let began = std::time::Instant::now();
        // Copies; their bytes; the bytes of levels not mapped; copies with
        // a level not mapped; with the largest level not mapped; with no
        // level mapped; copies without a console layout (not asked).
        let mut c = [0u64; 7];
        // Of the copies: made level by level, and the bytes of their tiles.
        let mut on_demand = [0u64; 2];
        for &(memory, desc, bytes, by_level) in &copies {
            c[0] += 1;
            c[1] += bytes;
            if by_level {
                on_demand[0] += 1;
                on_demand[1] += bytes;
                continue;
            }
            let Some(layout) = texture_layout(&desc).map(|t| t.planes[0].layout.clone()) else {
                c[6] += 1;
                continue;
            };
            if layout.size == 0
                || crate::texture::committed(memory as *const u8, layout.size as usize)
            {
                continue;
            }
            c[3] += 1;
            // Every slice holds the whole chain: the levels of the tail in
            // its first block, the others after it from the smallest up
            // (`victory_formats::texture::Layout`).
            let mips = &layout.mips;
            let tail = (layout.first_tail_mip as usize).min(mips.len());
            let there = |from: u64, to: u64| {
                (0..u64::from(layout.slices)).all(|slice| {
                    let at = memory as u64 + slice * layout.slice_size + from;
                    crate::texture::committed(at as *const u8, (to - from) as usize)
                })
            };
            let all: u64 = mips.iter().map(texels).sum::<u64>().max(1);
            let (mut missing, mut any) = (0u64, false);
            for (level, m) in mips.iter().enumerate().take(tail) {
                let end = if level == 0 {
                    layout.slice_size
                } else {
                    mips[level - 1].offset
                };
                if end <= m.offset {
                    continue;
                }
                if there(m.offset, end) {
                    any = true;
                } else {
                    missing += texels(m);
                    c[4] += u64::from(level == 0);
                }
            }
            if tail < mips.len() {
                if there(0, layout.alignment.min(layout.slice_size).max(1)) {
                    any = true;
                } else {
                    missing += mips[tail..].iter().map(texels).sum::<u64>();
                }
            }
            c[2] += (u128::from(bytes) * u128::from(missing) / u128::from(all)) as u64;
            c[5] += u64::from(!any);
        }
        // Of the due textures without a host copy: how many; the bytes of
        // their memory; with all of it mapped, and those bytes; with part
        // of it mapped, and the bytes that are; with none of it mapped.
        let mapped = |list: &[(u64, u64)]| {
            let mut n = [0u64; 7];
            for &(at, len) in list {
                n[0] += 1;
                n[1] += len;
                let there = crate::texture::mapped_bytes(at as *const u8, len as usize);
                if len > 0 && there >= len {
                    n[2] += 1;
                    n[3] += len;
                } else if there > 0 {
                    n[4] += 1;
                    n[5] += there;
                } else {
                    n[6] += 1;
                }
            }
            n
        };
        let (never, gone) = (mapped(&never), mapped(&gone));
        let [budget_mb, used_mb] = video.map_or([0, 0], |v| [v[0] >> 20, v[1] >> 20]);
        let [
            copies_n,
            copies_mb,
            unmapped_mb,
            partly,
            largest,
            nothing,
            unknown,
        ] = [c[0], c[1] >> 20, c[2] >> 20, c[3], c[4], c[5], c[6]];
        let [without_never, without_gone] = without;
        let [due_slots, due_uploaded, due_other, alive_n, alive_mb] =
            [due[0], due[1], due[2], due[3], due[4] >> 20];
        let [
            never_n,
            never_mb,
            never_whole,
            never_whole_mb,
            never_part,
            never_part_mb,
            never_none,
        ] = [
            never[0],
            never[1] >> 20,
            never[2],
            never[3] >> 20,
            never[4],
            never[5] >> 20,
            never[6],
        ];
        let [
            gone_n,
            gone_mb,
            gone_whole,
            gone_whole_mb,
            gone_part,
            gone_part_mb,
            gone_none,
        ] = [
            gone[0],
            gone[1] >> 20,
            gone[2],
            gone[3] >> 20,
            gone[4],
            gone[5] >> 20,
            gone[6],
        ];
        let [let_go, let_go_mb, again, again_mb, made] =
            [since[0], since[1] >> 20, since[2], since[3] >> 20, since[4]];
        let walk_ms = began.elapsed().as_millis() as u64;
        let [by_level_n, by_level_mb] = [on_demand[0], on_demand[1] >> 20];
        tracing::info!(
            "card accounting: room {room}, the card {used_mb} MB in use of a budget of {budget_mb} MB; host copies of textures the title \
             fills: {copies_n} alive {copies_mb} MB, of which {unmapped_mb} MB are levels whose title memory is not mapped ({partly} copies \
             with such a level, {largest} of them the largest level, {nothing} with no level mapped; {unknown} without a console layout, not \
             asked); title textures without a host copy: {without_never} never had one, {without_gone} had one let go; due slots: \
             {due_slots} ({due_uploaded} uploaded before, {due_other} of nothing the title fills), their textures: {alive_n} with a host \
             copy alive ({alive_mb} MB, no card memory needed); {never_n} that never had one ({never_mb} MB of title memory: {never_whole} \
             all mapped {never_whole_mb} MB, {never_part} in part {never_part_mb} MB mapped, {never_none} not mapped); {gone_n} whose host \
             copy was let go ({gone_mb} MB: {gone_whole} all mapped {gone_whole_mb} MB, {gone_part} in part {gone_part_mb} MB mapped, \
             {gone_none} not mapped); since the line before: {let_go} host copies let go {let_go_mb} MB, {again} made again {again_mb} MB, \
             {made} made in all; noting took {noted_us} us on the frame's thread, the walk {walk_ms} ms on its own; of the host \
             copies {by_level_n} are made level by level and hold {by_level_mb} MB of tiles (in the MB alive, not in the levels not mapped)"
        );
        WALKING.store(false, Relaxed);
    };
    if std::thread::Builder::new()
        .name("card accounting".into())
        .spawn(walk)
        .is_err()
    {
        WALKING.store(false, Relaxed);
    }
}

/// Lets go of the host copies of textures the title fills that nothing
/// names any more: placed textures were never released (one host texture
/// per address and description ever viewed: 18,639 of them, 2.5 GB, after
/// nine minutes of run 24), nor those of texture objects before the title
/// released them. A host copy goes when
/// - the title fills the texture ([`fills`]) and the host never copied
///   into it: its contents are in title memory;
/// - only the resource holds it: no list not yet reset names it (a list
///   holds the copies of the textures it uses, `HostList::transition`);
/// - only the host copy holds the host texture: no descriptor slot views
///   it (a slot keeps what it views, `HostHeap::kept`), so no shader can
///   read it through a slot made earlier, by a table or by an index;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next use makes the host copy anew and uploads the title's memory
/// again (its staging state goes with it). The title resource stays: its
/// address is what views and lists name.
/// shortcut: [`host_resource`] hands out the host texture without holding
/// it; a thread that asked for it and has not yet recorded its use (which
/// makes the list or the slot hold it) is protected by that idle time alone.
/// Every caller uses it at once, within the title's call.
/// Called before a submission starts, by the thread that submits.
/// `VICTORY_TEXTURE_SWEEP=0` lets nothing go.
/// The shortest idle time a copy may be let go after by [`sweep_target`]'s
/// age-ordered pass (the old rule's cliff at >= 85 %).
const FLOOR_MS: u64 = 1_000;

/// With `VICTORY_SWEEP_TARGET` on (on by default since run 540, `=0` off;
/// flippable, `crate::toggled!`; the target
/// in percent of the card's budget from `VICTORY_SWEEP_TARGET_PCT`, 80 by
/// default): the sweep no longer lets every copy idle for 1 s go at once
/// when the card is at >= 85 % (3,271 copies in one sweep, 11,125 in the
/// release that ended run 438's slide; 13-16 % of copies made again).
/// Idle copies go after 5 s, or 2.5 s at >= 75 %; over the target, the
/// oldest copies idle for 1 s go next, oldest first, until the card is
/// projected under it. inplace/M1-VRAM-CHURN.md cut 2; structural review 5.
#[cfg(windows)]
fn sweep_target() -> Option<u64> {
    if !crate::toggled!("VICTORY_SWEEP_TARGET", on) {
        return None;
    }
    static PCT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    Some(*PCT.get_or_init(|| {
        std::env::var("VICTORY_SWEEP_TARGET_PCT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&p: &u64| (50..=100).contains(&p))
            .unwrap_or(80)
    }))
}

/// [`sweep_target`]'s age-ordered passes since the start: passes, copies
/// let go, their bytes.
#[cfg(windows)]
pub(crate) static SWEPT_BY_AGE: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `VICTORY_TEX_BUDGET` (gpu/tex-budget-design.md): `count` counts, at each
/// sweep, the bytes of host copies of textures the title fills by how long
/// ago they were last used and by what holds them ([`BUDGET_AGES`]). Read
/// once.
#[cfg(windows)]
pub(crate) fn tex_budget_count() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_TEX_BUDGET").is_ok_and(|v| matches!(v.trim(), "count" | "1" | "why"))
    })
}

/// Stages bound since the last texture budget line that may read title
/// view slots by an index outside tables: 0 the whole view heap (dynamic
/// resources), 1 view records (`SLOT_RECORDS`), 2 the record map
/// (`SLOT_RECORD_MAP`), 3 buffers by stride only (`SLOT_STRIDES`, none of
/// the others: buffer pickers, which still set off the texture pass); 4
/// all stages bound. And the shaders of the first three, with stages.
#[cfg(windows)]
static INDEX_READERS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];
#[cfg(windows)]
static INDEX_READER_SHADERS: std::sync::Mutex<
    Option<std::collections::HashMap<String, (u8, u64)>>,
> = std::sync::Mutex::new(None);

/// A stage bound ([`INDEX_READERS`]): which of the index paths it has.
#[cfg(windows)]
pub(crate) fn index_readers_stage(heap: bool, records: bool, map: bool, strides: bool, hash: &str) {
    use std::sync::atomic::Ordering::Relaxed;
    INDEX_READERS[4].fetch_add(1, Relaxed);
    let kinds = u8::from(heap) | u8::from(records) << 1 | u8::from(map) << 2;
    if kinds == 0 {
        if strides {
            INDEX_READERS[3].fetch_add(1, Relaxed);
        }
        return;
    }
    for (i, on) in [heap, records, map].into_iter().enumerate() {
        if on {
            INDEX_READERS[i].fetch_add(1, Relaxed);
        }
    }
    let mut g = INDEX_READER_SHADERS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(Default::default);
    if m.len() < 4096 || m.contains_key(hash) {
        let e = m.entry(hash.to_string()).or_insert((kinds, 0));
        e.1 += 1;
    }
}

/// The index readers' part of the texture budget line, counts since the
/// last (then cleared).
#[cfg(windows)]
fn index_readers_text() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let c = INDEX_READERS.each_ref().map(|c| c.swap(0, Relaxed));
    let mut top: Vec<(String, (u8, u64))> = INDEX_READER_SHADERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .unwrap_or_default()
        .into_iter()
        .collect();
    top.sort_unstable_by(|a, b| b.1.1.cmp(&a.1.1));
    let n = top.len();
    let names: Vec<String> = top
        .iter()
        .take(16)
        .map(|(h, (k, s))| {
            let kind = [(1, "heap"), (2, "records"), (4, "record map")]
                .iter()
                .filter(|(b, _)| k & b != 0)
                .map(|(_, w)| *w)
                .collect::<Vec<_>>()
                .join("+");
            format!("{} ({kind}) {s}", &h[..h.len().min(12)])
        })
        .collect();
    format!(
        "; stages that may read title slots by index, since the last line, of {} bound: the view heap {}, view records {}, the record map {}; buffer pickers only (set off the texture pass) {}; {} such shaders, most stages first: {}",
        c[4],
        c[0],
        c[1],
        c[2],
        c[3],
        n,
        names.join(", ")
    )
}

/// At the last look (`VICTORY_TEX_BUDGET=why`): slot-held copies used
/// lately, their bytes, and of them those a dynamic slot holds (an entry's,
/// run 931), their bytes.
#[cfg(windows)]
static BUDGET_RECENT: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `VICTORY_TEX_BUDGET=why` (926: stage B refused all 670k candidates):
/// the count, and every 10 s why each slot-held copy idle for
/// [`budget_idle_ms`] would be refused ([`BUDGET_WHY`]), letting nothing
/// go.
#[cfg(windows)]
fn tex_budget_why() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TEX_BUDGET").is_ok_and(|v| v.trim() == "why"))
}

/// At the last look ([`budget_unhold`]), slot-held copies idle for
/// [`budget_idle_ms`] by why their slots would refuse them (the worst
/// slot counts): 0 every slot read through a table long ago (taken),
/// 1 in a table long ago and not read, 2 in a table lately and not read,
/// 3 read through a table lately, 4 never in a table (picked by index
/// only, or never read), 5 held by no slot (a keep), 6 held by a dynamic
/// slot (an entry's, or a table made afresh); copies, then bytes.
#[cfg(windows)]
pub(crate) static BUDGET_WHY: [std::sync::atomic::AtomicU64; 14] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 14];

/// Stage B's line: what the budget made null, and copies made again soon.
#[cfg(windows)]
fn budget_b_text() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let b = BUDGET_B.each_ref().map(|c| c.load(Relaxed));
    format!(
        "; stage B (VICTORY_TEX_BUDGET=1, evict {}) since the start: {} passes, {} textures' slots made null ({} slots, {} MB), {} refused (a slot not only a table's, or read lately), made again within 1 s {}, within 10 s {}",
        u8::from(tex_budget_evict()),
        b[0],
        b[1],
        b[2],
        b[3] >> 20,
        b[4],
        b[5],
        b[6]
    ) + &{
        let w = BUDGET_WHY.each_ref().map(|c| c.load(Relaxed));
        format!(
            "; slot-held idle copies by why (last look): read through a table long ago {} ({} MB), in a table long ago not read {} ({} MB), in a table lately not read {} ({} MB), read through a table lately {} ({} MB), never in a table {} ({} MB), no slot (a keep) {} ({} MB), held by a dynamic slot (an entry's) {} ({} MB)",
            w[0],
            w[7] >> 20,
            w[1],
            w[8] >> 20,
            w[2],
            w[9] >> 20,
            w[3],
            w[10] >> 20,
            w[4],
            w[11] >> 20,
            w[5],
            w[12] >> 20,
            w[6],
            w[13] >> 20
        ) + &{
            let r = BUDGET_RECENT.each_ref().map(|c| c.load(Relaxed));
            format!(
                "; slot-held copies used lately {} ({} MB), of them held by a dynamic slot {} ({} MB)",
                r[0],
                r[1] >> 20,
                r[2],
                r[3] >> 20
            )
        }
    }
}

/// `VICTORY_TEX_BUDGET=1` (stage B; with the count): over the card's budget
/// less [`budget_headroom`], host copies of filled textures that only
/// descriptor slots hold, unused for [`budget_idle_ms`], have their slots
/// made null again, oldest first, when every slot holding one is a table's
/// that no draw read for as long ([`budget_unhold`]); the sweep then lets
/// them go. In-run: `VICTORY_TEX_EVICT` (`toggled!`, on).
#[cfg(windows)]
pub(crate) fn tex_budget_evict() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TEX_BUDGET").is_ok_and(|v| v.trim() == "1"))
        && crate::toggled!("VICTORY_TEX_EVICT", on)
}

/// The room left free under the card's budget (`VICTORY_TEX_BUDGET_MB`,
/// 1024 by default), in bytes.
#[cfg(windows)]
fn budget_headroom() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("VICTORY_TEX_BUDGET_MB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1024)
    }) << 20
}

/// How long a copy is unused before the budget takes it
/// (`VICTORY_TEX_BUDGET_IDLE_S`, 30 by default), in milliseconds; and the
/// frames its slots' tables must be unread for (as many at 30 frames a
/// second).
#[cfg(windows)]
fn budget_idle_ms() -> (u64, u64) {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let s = *S.get_or_init(|| {
        std::env::var("VICTORY_TEX_BUDGET_IDLE_S")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(30)
    });
    (s * 1000, s * 30)
}

/// Stage B since the start: unhold passes, textures whose slots were made
/// null, slots made null, their bytes, textures refused (a slot held them
/// that is not only a table's, or was read lately), copies the budget let
/// go that were made again within 1 s, within 10 s.
#[cfg(windows)]
pub(crate) static BUDGET_B: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Title textures whose slots the budget made null, and when
/// (`crate::host::coarse_ms`): a copy made again soon after is counted
/// ([`BUDGET_B`] 5, 6). Kept a minute.
#[cfg(windows)]
static BUDGET_LET: std::sync::Mutex<Option<std::collections::HashMap<usize, u64>>> =
    std::sync::Mutex::new(None);

/// A copy of title texture `at` was made again (after being let go).
#[cfg(windows)]
fn budget_made_again(at: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut let_go = BUDGET_LET.lock().unwrap_or_else(|e| e.into_inner());
    let Some(when) = let_go.as_mut().and_then(|m| m.remove(&at)) else {
        return;
    };
    let ago = crate::host::coarse_ms().saturating_sub(when);
    if ago <= 1_000 {
        BUDGET_B[5].fetch_add(1, Relaxed);
    }
    if ago <= 10_000 {
        BUDGET_B[6].fetch_add(1, Relaxed);
    }
}

/// Whether the unhold thread is at work.
#[cfg(windows)]
static UNHOLDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Stage B, on a thread of its own: `candidates` (title texture, raw host
/// texture, bytes; oldest first) whose every holding slot is a table's
/// unread for the idle frames have those slots made null, until `over`
/// bytes are covered.
#[cfg(windows)]
fn budget_unhold(candidates: Vec<(usize, usize, u64)>, over: u64, recent: Vec<(usize, u64)>) {
    use std::sync::atomic::Ordering::Relaxed;
    if (candidates.is_empty() && recent.is_empty()) || UNHOLDING.swap(true, Relaxed) {
        return;
    }
    let work = move || {
        let wanted: std::collections::HashSet<usize> = candidates
            .iter()
            .map(|&(_, raw, _)| raw)
            .chain(recent.iter().map(|&(raw, _)| raw))
            .collect();
        let (_, idle_frames) = budget_idle_ms();
        let frame = crate::frame::current();
        let mut found = std::collections::HashMap::new();
        crate::descriptor::each_host_heap(|h| {
            h.budget_holders(&wanted, frame, idle_frames, &mut found)
        });
        let mut why = [0u64; 14];
        for &(_, raw, size) in &candidates {
            let w = found.get(&raw).map_or(5, |&(w, _)| usize::from(w));
            why[w] += 1;
            why[7 + w] += size;
        }
        for (c, n) in BUDGET_WHY.iter().zip(why) {
            c.store(n, Relaxed);
        }
        // Used lately (`VICTORY_TEX_BUDGET=why`): those a dynamic slot holds.
        let (mut n, mut b) = (0u64, 0u64);
        for &(raw, size) in &recent {
            if found.get(&raw).is_some_and(|&(w, _)| w == 6) {
                n += 1;
                b += size;
            }
        }
        BUDGET_RECENT[0].store(recent.len() as u64, Relaxed);
        BUDGET_RECENT[1].store(recent.iter().map(|r| r.1).sum(), Relaxed);
        BUDGET_RECENT[2].store(n, Relaxed);
        BUDGET_RECENT[3].store(b, Relaxed);
        let mut take = std::collections::HashSet::new();
        let (mut bytes, mut refused) = (0u64, 0u64);
        let mut let_go = Vec::new();
        for &(at, raw, size) in &candidates {
            if bytes >= over {
                break;
            }
            match found.get(&raw) {
                Some(&(0, _)) => {
                    take.insert(raw);
                    bytes += size;
                    let_go.push(at);
                }
                _ => refused += 1,
            }
        }
        let mut slots = 0u64;
        if !take.is_empty() {
            crate::descriptor::each_host_heap(|h| slots += u64::from(h.budget_unhold(&take)));
            let now = crate::host::coarse_ms();
            let mut map = BUDGET_LET.lock().unwrap_or_else(|e| e.into_inner());
            let map = map.get_or_insert_with(Default::default);
            map.retain(|_, &mut t| now.saturating_sub(t) < 60_000);
            for at in let_go {
                map.insert(at, now);
            }
        }
        BUDGET_B[0].fetch_add(u64::from(over > 0), Relaxed);
        BUDGET_B[1].fetch_add(take.len() as u64, Relaxed);
        BUDGET_B[2].fetch_add(slots, Relaxed);
        BUDGET_B[3].fetch_add(bytes, Relaxed);
        BUDGET_B[4].fetch_add(refused, Relaxed);
        UNHOLDING.store(false, Relaxed);
    };
    if std::thread::Builder::new()
        .name("texture budget".into())
        .spawn(work)
        .is_err()
    {
        UNHOLDING.store(false, Relaxed);
    }
}

/// Ages since last use the budget's count splits by: at least these
/// milliseconds (and [`BUDGET_AGE_FRAMES`] frames) ago.
#[cfg(windows)]
const BUDGET_AGES_MS: [u64; 5] = [0, 1_000, 5_000, 30_000, 120_000];
#[cfg(windows)]
const BUDGET_AGE_FRAMES: u64 = 4;

/// The last sweep's count ([`tex_budget_count`]): per age bucket (the
/// longest of [`BUDGET_AGES_MS`] the copy is idle for) and holder (0: the
/// title texture alone, the sweep's to let go; 1: a descriptor slot or a
/// list's keep, no list's states; 2: a list's states), copies then bytes.
#[cfg(windows)]
pub(crate) static BUDGET_AGES: [std::sync::atomic::AtomicU64; 30] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 30];

/// The last sweep's count of the host copies the host renders to or
/// writes (targets, depth, unordered access, written fills; card cut #1,
/// gpu 12-01: fork B5's transient-target aliasing, 964's 4.4 GB of them):
/// copies and bytes alive; bytes idle at least 4 frames, 1 s, 5 s, 30 s;
/// then of those whose title memory overlaps another's: copies, their
/// bytes, the bytes of the title memory they span together, what sharing
/// that memory would save ([`shared_memory`]), and the groups.
#[cfg(windows)]
pub(crate) static TARGET_COUNTS: [std::sync::atomic::AtomicU64; 11] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// The physical pages a title range shows, from the kernel side (xmem's
/// page table; set by victory-hle): appends each page's key (section,
/// page) under `[address, address + len)`, in order, for those mapped.
/// The console aliases transient targets by mapping the same physical
/// pages at several addresses, so sharing is found by page, not address.
static PHYSICAL_OF: std::sync::OnceLock<fn(usize, usize, &mut Vec<(usize, usize)>)> =
    std::sync::OnceLock::new();

/// Set by victory-hle's xmem module (as `set_title_alias_writer`).
pub fn set_physical_pages_of(of: fn(usize, usize, &mut Vec<(usize, usize)>)) {
    let _ = PHYSICAL_OF.set(of);
}

/// The physical pages under `[start, start + len)`, a key each for those
/// mapped (none without the kernel side's hook).
#[cfg(windows)]
pub(crate) fn physical_pages(start: u64, len: u64) -> Vec<(usize, usize)> {
    let mut pages = Vec::new();
    if let Some(of) = PHYSICAL_OF.get() {
        of(start as usize, len as usize, &mut pages);
    }
    pages
}

/// The last sweep's copies the host renders to or writes, as `(title
/// start, title end, host bytes)`, for the line's grouping by physical page
/// (done there, outside the textures' lock).
#[cfg(windows)]
static TARGET_RANGES: std::sync::Mutex<Vec<(u64, u64, u64)>> = std::sync::Mutex::new(Vec::new());

/// Of copies each over a set of physical pages `(page keys, host bytes)`:
/// those sharing a page with another, grouped (transitively). Returns as
/// [`shared_memory`]: copies in such groups, their host bytes, the bytes
/// of the distinct pages the groups span (`page` bytes each), what one
/// host allocation per group as big as its pages (never below its largest
/// copy) would save, and the groups.
pub(crate) fn shared_pages(copies: &[(Vec<(usize, usize)>, u64)], page: u64) -> [u64; 5] {
    let n = copies.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut first: std::collections::HashMap<(usize, usize), usize> =
        std::collections::HashMap::new();
    for (i, (pages, _)) in copies.iter().enumerate() {
        for &key in pages {
            match first.get(&key) {
                Some(&j) => {
                    let (a, b) = (root(&mut parent, i), root(&mut parent, j));
                    if a != b {
                        parent[a] = b;
                    }
                }
                None => {
                    first.insert(key, i);
                }
            }
        }
    }
    // Per group: copies, bytes, largest, distinct pages.
    let mut groups: std::collections::HashMap<
        usize,
        (u64, u64, u64, std::collections::HashSet<(usize, usize)>),
    > = std::collections::HashMap::new();
    for (i, (pages, bytes)) in copies.iter().enumerate() {
        let g = groups.entry(root(&mut parent, i)).or_default();
        g.0 += 1;
        g.1 += bytes;
        g.2 = g.2.max(*bytes);
        g.3.extend(pages.iter().copied());
    }
    let mut out = [0u64; 5];
    for (copies, bytes, largest, pages) in groups.into_values() {
        if copies > 1 {
            let span = pages.len() as u64 * page;
            out[0] += copies;
            out[1] += bytes;
            out[2] += span;
            out[3] += bytes.saturating_sub(span.max(largest));
            out[4] += 1;
        }
    }
    out
}

/// Of copies over title memory `(start, end, host bytes)`: those whose
/// memory overlaps another's, grouped by overlap. Returns copies in such
/// groups, their host bytes, the bytes of title memory the groups span,
/// what the groups would save with one host allocation each as big as
/// the memory they span (never below their largest copy), and the groups.
pub(crate) fn shared_memory(mut ranges: Vec<(u64, u64, u64)>) -> [u64; 5] {
    ranges.sort_unstable();
    let mut out = [0u64; 5];
    let mut i = 0;
    while i < ranges.len() {
        let (start, mut end, first) = ranges[i];
        let (mut n, mut bytes, mut largest) = (1u64, first, first);
        let mut j = i + 1;
        while j < ranges.len() && ranges[j].0 < end {
            end = end.max(ranges[j].1);
            n += 1;
            bytes += ranges[j].2;
            largest = largest.max(ranges[j].2);
            j += 1;
        }
        if n > 1 {
            let span = end - start;
            out[0] += n;
            out[1] += bytes;
            out[2] += span;
            out[3] += bytes.saturating_sub(span.max(largest));
            out[4] += 1;
        }
        i = j;
    }
    out
}

/// The budget's count line (with the memory lines): what of the host
/// copies the title fills could leave the card, and how long unread.
#[cfg(windows)]
pub(crate) fn tex_budget_line() {
    use std::sync::atomic::Ordering::Relaxed;
    if !tex_budget_count() {
        return;
    }
    let a: Vec<u64> = BUDGET_AGES.iter().map(|c| c.load(Relaxed)).collect();
    let cell = |age: usize, holder: usize| {
        let i = (age * 3 + holder) * 2;
        format!("{} {} MB", a[i], a[i + 1] >> 20)
    };
    let mut text = String::new();
    for (age, ms) in BUDGET_AGES_MS.iter().enumerate() {
        text.push_str(&format!(
            "; idle >= {} s: alone {}, slot or keep {}, a list's {}",
            ms / 1000,
            cell(age, 0),
            cell(age, 1),
            cell(age, 2)
        ));
    }
    let t: Vec<u64> = TARGET_COUNTS.iter().map(|c| c.load(Relaxed)).collect();
    let mb = |b: u64| b >> 20;
    tracing::info!(
        "texture budget count, copies the host renders to or writes: {} alive, {} MB; idle >= 4 frames {} MB, >= 1 s {} MB, >= 5 s {} MB, >= 30 s {} MB; over title memory another of them shares: {} copies in {} groups, {} MB of copies over {} MB of memory, sharing it would save {} MB",
        t[0],
        mb(t[1]),
        mb(t[2]),
        mb(t[3]),
        mb(t[4]),
        mb(t[5]),
        t[6],
        t[10],
        mb(t[7]),
        mb(t[8]),
        mb(t[9])
    );
    // The same copies grouped by the physical pages their title memory
    // shows (outside the textures' lock; the kernel side's table).
    if let Some(of) = PHYSICAL_OF.get() {
        let ranges = TARGET_RANGES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let copies: Vec<(Vec<(usize, usize)>, u64)> = ranges
            .iter()
            .map(|&(start, end, bytes)| {
                let mut pages = Vec::new();
                of(start as usize, (end - start) as usize, &mut pages);
                (pages, bytes)
            })
            .collect();
        let unmapped = copies.iter().filter(|(p, _)| p.is_empty()).count();
        let p = shared_pages(&copies, 64 << 10);
        tracing::info!(
            "texture budget count, the same copies by the physical pages their title memory shows: {} copies in {} groups share pages, {} MB of copies over {} MB of pages, sharing them would save {} MB; {} copies over memory with no physical page known",
            p[0],
            p[4],
            mb(p[1]),
            mb(p[2]),
            mb(p[3]),
            unmapped
        );
    }
    let filled = KINDS[1].load(Relaxed);
    let all = HOST_TEXTURES[1].load(Relaxed);
    tracing::info!(
        "texture budget count (VICTORY_TEX_BUDGET=count): host copies the title fills alive {} MB, the rest (rendered to or written, twins) {} MB; filled copies by idle time (the longest bucket each is in) and holder{text}{}",
        filled >> 20,
        all.saturating_sub(filled) >> 20,
        budget_b_text() + &index_readers_text()
    );
}

#[cfg(windows)]
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    let video_memory = crate::host::host().and_then(|h| h.video_memory());
    // With [`sweep_target`]: the idle floor stays at 2.5 s under pressure
    // (no 1 s cliff), and the bytes over the target go oldest first below.
    let target = sweep_target().and_then(|pct| {
        let [budget, used, ..] = video_memory?;
        (budget > 0).then(|| {
            let idle = if u128::from(used) * 100 >= u128::from(budget) * 75 {
                2_500
            } else {
                5_000
            };
            (idle, used.saturating_sub(budget / 100 * pct))
        })
    });
    let idle_ms = match target {
        Some((idle, _)) => idle,
        None => crate::host::vram_idle_ms(video_memory),
    };
    // Copies idle by the pressure floor but not by `idle_ms`: candidates
    // for the age-ordered pass (their last use, the texture).
    let mut older: Vec<(u64, usize)> = Vec::new();
    // `VICTORY_TEX_BUDGET=count`: this sweep's count ([`BUDGET_AGES`]).
    let counting = tex_budget_count();
    let mut ages = [0u64; 30];
    // The copies the host renders to or writes ([`TARGET_COUNTS`]).
    let mut targets = [0u64; 6];
    let mut target_ranges: Vec<(u64, u64, u64)> = Vec::new();
    // Stage B: copies only slots hold, unused for the idle time (the
    // title texture, the host texture, its bytes, its last use).
    let evict = tex_budget_evict();
    let (evict_ms, _) = budget_idle_ms();
    let mut slot_held: Vec<(u64, usize, usize, u64)> = Vec::new();
    // `VICTORY_TEX_BUDGET=why`: slot-held copies used lately (raw, bytes).
    let mut slot_recent: Vec<(usize, u64)> = Vec::new();
    // For the trail (`crate::host::trail`): how many went, their bytes,
    // and the first one.
    let (mut went, mut bytes, mut first) = (0u64, 0u64, None);
    let all = textures();
    for &at in all.iter() {
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        if !fills(&r.desc) || crate::texture::host_wrote(at) {
            if counting {
                let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
                if let Some((host, _)) = made.as_ref() {
                    let used = r.host.used.load(Relaxed);
                    targets[0] += 1;
                    targets[1] += host.bytes;
                    for (k, ms) in [0u64, 1_000, 5_000, 30_000].into_iter().enumerate() {
                        if crate::host::long_ago(used, ms, BUDGET_AGE_FRAMES) {
                            targets[2 + k] += host.bytes;
                        }
                    }
                    if let Some(info) = footprint(&r.desc) {
                        let start = r.data() as u64;
                        target_ranges.push((start, start + info.size, host.bytes));
                    }
                }
            }
            continue;
        }
        let gone = {
            let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            if counting && let Some((host, _)) = made.as_ref() {
                let used = r.host.used.load(Relaxed);
                let age = BUDGET_AGES_MS
                    .iter()
                    .rposition(|&ms| crate::host::long_ago(used, ms, BUDGET_AGE_FRAMES))
                    .unwrap_or(0);
                let holder = if std::sync::Arc::strong_count(host) > 1 {
                    2
                } else if crate::host::references(&host.texture) > 1 {
                    1
                } else {
                    0
                };
                let i = (age * 3 + holder) * 2;
                ages[i] += 1;
                ages[i + 1] += host.bytes;
                if tex_budget_why()
                    && holder == 1
                    && !crate::host::long_ago(used, evict_ms, BUDGET_AGE_FRAMES)
                {
                    slot_recent.push((
                        windows::core::Interface::as_raw(&host.texture) as usize,
                        host.bytes,
                    ));
                }
                if (evict || tex_budget_why())
                    && holder == 1
                    && crate::host::long_ago(used, evict_ms, BUDGET_AGE_FRAMES)
                {
                    slot_held.push((
                        used & 0xffff_ffff,
                        at,
                        windows::core::Interface::as_raw(&host.texture) as usize,
                        host.bytes,
                    ));
                }
            }
            let idle = made.as_ref().is_some_and(|(host, _)| {
                crate::host::long_ago(r.host.used.load(Relaxed), idle_ms, IDLE_FRAMES)
                    && std::sync::Arc::strong_count(host) == 1
                    && crate::host::references(&host.texture) == 1
            });
            if idle {
                // Under the lock: the next use must not find the staging
                // state of the texture let go (it says "uploaded").
                crate::texture::unstage(at as This);
                made.take()
            } else {
                if target.is_some_and(|(_, over)| over > 0)
                    && made.as_ref().is_some_and(|(host, _)| {
                        crate::host::long_ago(r.host.used.load(Relaxed), FLOOR_MS, IDLE_FRAMES)
                            && std::sync::Arc::strong_count(host) == 1
                    })
                {
                    older.push((r.host.used.load(Relaxed), at));
                }
                None
            }
        };
        if let Some((host, _)) = gone {
            r.host.gone.store(true, Relaxed);
            KINDS[2].fetch_add(1, Relaxed);
            KINDS[3].fetch_add(host.bytes, Relaxed);
            went += 1;
            bytes += host.bytes;
            if first.is_none() {
                first = Some(at);
            }
            crate::host::retire(host);
        }
    }
    if counting {
        for (c, n) in BUDGET_AGES.iter().zip(ages) {
            c.store(n, Relaxed);
        }
        let shared = shared_memory(target_ranges.clone());
        *TARGET_RANGES.lock().unwrap_or_else(|e| e.into_inner()) = target_ranges;
        for (c, n) in TARGET_COUNTS.iter().zip(targets.into_iter().chain(shared)) {
            c.store(n, Relaxed);
        }
    }
    // Stage B: over the budget less the headroom, the oldest slot-held
    // copies (by their last use's tenths of a second) to the unhold thread.
    // `VICTORY_TEX_BUDGET=why`: every 10 s, all of them looked at, none
    // let go.
    if tex_budget_why() {
        static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let now = crate::host::coarse_ms();
        if now.saturating_sub(LAST.load(Relaxed)) >= 10_000 {
            LAST.store(now, Relaxed);
            budget_unhold(
                slot_held
                    .iter()
                    .map(|&(_, at, raw, bytes)| (at, raw, bytes))
                    .collect(),
                0,
                std::mem::take(&mut slot_recent),
            );
        }
    }
    if evict
        && let Some([budget, used, ..]) = video_memory
        && budget > 0
    {
        let over = used.saturating_sub(budget.saturating_sub(budget_headroom()));
        if over > 0 {
            slot_held.sort_unstable();
            budget_unhold(
                slot_held
                    .into_iter()
                    .map(|(_, at, raw, bytes)| (at, raw, bytes))
                    .take(4096)
                    .collect(),
                over,
                Vec::new(),
            );
        }
    }
    // [`sweep_target`]: over the target, the oldest idle copies go until
    // the card is projected under it.
    if let Some((_, over)) = target
        && over > bytes
        && !older.is_empty()
    {
        older.sort_unstable();
        let (mut aged, mut aged_bytes) = (0u64, 0u64);
        for &(_, at) in &older {
            if bytes + aged_bytes >= over {
                break;
            }
            // SAFETY: as above, under the table's lock.
            let r = unsafe { &*(at as *const Resource) };
            let gone = {
                let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
                let idle = made.as_ref().is_some_and(|(host, _)| {
                    crate::host::long_ago(r.host.used.load(Relaxed), FLOOR_MS, IDLE_FRAMES)
                        && std::sync::Arc::strong_count(host) == 1
                        && crate::host::references(&host.texture) == 1
                });
                if idle {
                    crate::texture::unstage(at as This);
                    made.take()
                } else {
                    None
                }
            };
            if let Some((host, _)) = gone {
                r.host.gone.store(true, Relaxed);
                KINDS[2].fetch_add(1, Relaxed);
                KINDS[3].fetch_add(host.bytes, Relaxed);
                aged += 1;
                aged_bytes += host.bytes;
                crate::host::retire(host);
            }
        }
        SWEPT_BY_AGE[0].fetch_add(1, Relaxed);
        SWEPT_BY_AGE[1].fetch_add(aged, Relaxed);
        SWEPT_BY_AGE[2].fetch_add(aged_bytes, Relaxed);
        went += aged;
        bytes += aged_bytes;
    }
    if went > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of textures the title fills let go ({} KiB), each held by its title texture alone (no list, no slot); the first: title texture {:#x}",
                bytes >> 10,
                first.unwrap_or(0)
            )
        });
    }
}

/// For the memory line: the host copies the sweep never lets go
/// ([`let_go_idle`] takes only copies of textures the title fills that the
/// host never copied into), by what would say they are dead weight. A
/// count and the bytes (twins included) of: the copies the host renders to
/// or writes; of them, those whose title memory is not mapped now (its
/// first page); those nothing has used for 30 seconds and 60 frames and
/// that no list and no slot holds; those that are both; the copies of
/// textures the title fills that the host copied into; and, of the first,
/// the placed ones. Render-target copies grew from 2,319 MB at the world's
/// first frame to 3,075 MB 150 s later in run 197 and never shrank, while
/// 26,517 copies of filled textures were let go to stay under the card's
/// line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn targets_census() -> [u64; 12] {
    use std::sync::atomic::Ordering::Relaxed;
    let mut c = [0u64; 12];
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, twin)) = made.as_ref() else {
            continue;
        };
        let copied_into = host.filled && crate::texture::host_wrote(at);
        if host.filled && !copied_into {
            continue;
        }
        let bytes = host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
        let mut add = |i: usize| {
            c[i] += 1;
            c[i + 1] += bytes;
        };
        if copied_into {
            add(8);
            continue;
        }
        add(0);
        let placed = r.host.placed.load(Relaxed);
        // Its first page: what is there of a texture starts there.
        let unmapped = placed && !crate::texture::committed(r.data().cast_const(), 1);
        let idle = crate::host::long_ago(r.host.used.load(Relaxed), 30_000, 60)
            && std::sync::Arc::strong_count(host) == 1
            && crate::host::references(&host.texture) == 1;
        if unmapped {
            add(2);
        }
        if idle {
            add(4);
        }
        if unmapped && idle {
            add(6);
        }
        if placed {
            add(10);
        }
    }
    c
}

/// For the memory line: title textures with a host copy the host renders
/// to or writes and those copies' bytes (twins included); title textures
/// without a host copy and the bytes of title memory they are; host copies
/// of textures the title fills and their bytes; of all title textures,
/// the placed ones with a host copy; the bytes of the twins alone (the
/// layer's own: the console has no second texture for a depth texture
/// shaders write); and, of the host copies of placed textures the title
/// fills, the bytes of those whose title memory is not mapped any more and
/// of those a descriptor slot still shows (the card holds a texture the
/// title has given up for as long as a slot shows it). The last two are
/// estimates from every 16th such texture: asking Windows about the memory
/// of all 16,000 takes too long.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn census() -> [u64; 10] {
    const EVERY: u64 = 16;
    let mut count = [0u64; 10];
    let mut placed_filled = 0u64;
    // J2's census: their title memory by pattern.
    let mut with_host: Vec<(usize, usize, u64)> = Vec::new();
    let mut without: Vec<(usize, usize)> = Vec::new();
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        match made.as_ref() {
            Some((host, twin)) => {
                let kind = if host.filled { 4 } else { 0 };
                count[kind] += 1;
                count[kind + 1] += host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                count[7] += twin.as_ref().map_or(0, |t| t.colour.bytes);
                if let Some(f) = footprint(&r.desc) {
                    with_host.push((r.data() as usize, f.size as usize, host.bytes));
                }
                let placed = r.host.placed.load(std::sync::atomic::Ordering::Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY)
                        && !crate::texture::committed(r.data().cast_const(), 1)
                    {
                        count[8] += host.bytes * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += host.bytes * EVERY;
                        }
                    }
                }
            }
            None => {
                count[2] += 1;
                let size = footprint(&r.desc).map_or(0, |f| f.size);
                count[3] += size;
                without.push((r.data() as usize, size as usize));
            }
        }
    }
    crate::hints::gauge_textures(&with_host, &without);
    crate::hints::take_gauges();
    count
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
#[cfg(windows)]
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for a texture described by `desc`.
#[cfg(windows)]
fn host_bytes(desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: a plain query on the device.
    unsafe {
        host.device
            .GetResourceAllocationInfo(0, &[*desc])
            .SizeInBytes
    }
}

#[cfg(windows)]
impl HostTexture {
    fn new(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
    ) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let desc = crate::desc_cache::resource_desc!(&texture);
        // A reserved texture (levels on demand, `crate::tiles`) holds no
        // memory of its own: its tiles' heaps are the pool's, counted there
        // (main 11-28: 686's "host textures alive" counted them whole).
        // SAFETY: a plain query; reserved resources have no heap to say.
        let reserved = unsafe { texture.GetHeapProperties(None, None) }.is_err();
        let bytes = if reserved { 0 } else { host_bytes(&desc) };
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        crate::hang_ring::note(
            true,
            crate::hang_ring::Kind::Texture,
            0,
            windows::core::Interface::as_raw(&texture) as usize,
            bytes,
            0,
        );
        HostTexture {
            desc,
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes,
            filled: false,
            tiled: None,
            made_at: crate::host::started(),
            generation: next_generation(),
            pooled: None,
        }
    }

    /// A texture made without memory of its own (`crate::tiles`): counted
    /// as a host texture of no bytes.
    fn new_tiled(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        tiled: crate::tiles::Tiled,
    ) -> HostTexture {
        HOST_TEXTURES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        HostTexture {
            desc: crate::desc_cache::resource_desc!(&texture),
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes: 0,
            filled: false,
            tiled: Some(tiled),
            made_at: crate::host::started(),
            generation: next_generation(),
            pooled: None,
        }
    }
}

#[cfg(windows)]
impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        crate::texheap::release(&self.texture);
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        // Levels on demand: the tiles go back to the pool with this
        // (`Tiled::drop`), but a host slot may still hold the reserved
        // resource (slots keep the resource, not this), which then maps
        // tiles another texture may be given, or a heap dropped. With
        // `VICTORY_TILES_KEEP` they wait for the resource (`tiles::hold`).
        let keep = crate::tiles::keep_on();
        if self.tiled.is_some() && (keep || crate::hang_ring::on()) {
            // A busy view cache counts as holding it.
            let refs = crate::tiles::references_held(&self.texture).unwrap_or(u32::MAX);
            if refs > 1 && keep {
                if let Some(tiled) = self.tiled.take() {
                    crate::tiles::hold(self.texture.clone(), tiled);
                }
            } else if refs > 1 {
                crate::hang_ring::TILED_OUTLIVED.fetch_add(1, Relaxed);
                crate::hang_ring::note(
                    false,
                    crate::hang_ring::Kind::TiledOutlived,
                    0,
                    windows::core::Interface::as_raw(&self.texture) as usize,
                    self.bytes,
                    u64::from(refs),
                );
            }
        }
        crate::hang_ring::note(
            false,
            crate::hang_ring::Kind::Texture,
            0,
            windows::core::Interface::as_raw(&self.texture) as usize,
            self.bytes,
            0,
        );
        if self.filled {
            KINDS[0].fetch_sub(1, Relaxed);
            KINDS[1].fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .len() as u64
}

/// Moves the host texture to `wanted` (a host texture state); the host
/// resource and the state it leaves, if that is a change.
#[cfg(windows)]
pub(crate) fn host_transition(this: This, wanted: u32) -> Option<(*mut c_void, u32)> {
    use windows::core::Interface;
    hosted_read(this, true, |(host, _)| {
        let before = host
            .state
            .swap(wanted, std::sync::atomic::Ordering::Relaxed);
        (before != wanted).then(|| (host.texture.as_raw(), before))
    })?
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
#[cfg(windows)]
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the resource holds the host copy until the title releases it
    // (lists and slots that name the texture hold it past that), or until
    // `let_go_idle` takes it: only from a texture the title fills, that no
    // list and no slot holds and that nothing asked for in seconds (the
    // asking just made is noted under the same lock).
    hosted_read(this, true, |(host, _)| unsafe {
        &*std::ptr::from_ref(&host.texture)
    })
}

/// [`host_resource`] with the description its record keeps.
/// A title buffer of `bytes`, committed (tests).
#[cfg(all(test, windows))]
pub(crate) fn test_buffer(bytes: u64) -> This {
    let desc = ResourceDesc {
        dimension: 1,
        alignment: 0,
        width: bytes,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    };
    let properties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let null = std::ptr::null();
    let mut out = null;
    let hr = create_committed(
        null,
        &properties,
        0,
        &desc,
        0,
        null.cast(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, 0);
    out
}

/// A title texture of `width` x `height` RGBA8 texels, committed (tests).
#[cfg(all(test, windows))]
pub(crate) fn test_texture(width: u64, height: u32) -> This {
    let desc = ResourceDesc {
        dimension: 3,
        alignment: 0,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        flags: 0,
    };
    let properties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let null = std::ptr::null();
    let mut out = null;
    let hr = create_committed(
        null,
        &properties,
        0,
        &desc,
        0,
        null.cast(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, 0);
    out
}

/// Submissions begun when the host copy of texture `this` was made (made
/// now if it is not yet, as `host_resource` does).
pub(crate) fn host_made_at(this: This) -> Option<u64> {
    if this.is_null() {
        return None;
    }
    hosted_read(this, true, |(host, _)| host.made_at)
}

/// Which resource `this` is among all made (0: none): an address the title
/// released and used again names another serial.
#[cfg(windows)]
pub(crate) fn serial(this: This) -> u64 {
    if this.is_null() {
        return 0;
    }
    resource(this).host.serial
}

pub(crate) fn host_described<'a>(
    this: This,
) -> Option<(
    &'a windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    &'a windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
)> {
    if this.is_null() {
        return None;
    }
    // SAFETY: as in `host_resource`: the record outlives the use.
    hosted_read(this, true, |(host, _)| {
        let host = unsafe { &*std::sync::Arc::as_ptr(host) };
        (&host.texture, &host.desc)
    })
}

/// A title texture's host copy if it is made (none made here): its
/// texture's address and the first level a view shows from, read under its
/// lock with no reference taken (`descriptor::host::fill_index`'s fill).
#[cfg(windows)]
pub(crate) fn host_copy_shown(this: This) -> Option<(usize, Option<u32>, u64)> {
    if this.is_null() {
        return None;
    }
    hosted_read(this, false, |(host, _)| {
        (
            windows::core::Interface::as_raw(&host.texture) as usize,
            host.tiled
                .as_ref()
                .and_then(crate::tiles::Tiled::first_shown),
            host.generation,
        )
    })
}

/// A title texture's host copy if it is made (none made here), shared
/// (`descriptor::host::fill_index`).
#[cfg(windows)]
pub(crate) fn host_copy_made(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}

/// A title texture's host copy, shared, for a list to hold.
#[cfg(windows)]
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).map(|made| made.0)
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags.
#[cfg(windows)]
fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    host_texture_as(desc, state, clear, false)
}

/// [`host_texture`]; `reserved`: without memory of its own, to be given
/// tiles level by level (`crate::tiles`).
#[cfg(windows)]
fn host_texture_as(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    reserved: bool,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::Interface as _;
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        if d.flags & UNORDERED != 0 {
            DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // A texture the title fills (no target, depth or unordered access), with
    // no clear value: in a shared heap if it fits one (`crate::texheap`).
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    let placed = (!reserved && clear_value.is_none() && d.flags & TARGET_DEPTH_UNORDERED == 0)
        .then(|| {
            crate::texheap::place(
                &host.device,
                // SAFETY: `d` is a resource description in the host's layout.
                unsafe { &*(&raw const d).cast::<D3D12_RESOURCE_DESC>() },
                D3D12_RESOURCE_STATES(crate::host::legal_for(
                    d.flags,
                    crate::host::texture_state(state),
                ) as i32),
            )
        })
        .flatten();
    // `VICTORY_ALIAS_CAST`: an R32_UINT copy (not in a shared heap) with
    // R9G9B9E5_SHAREDEXP castable, made in the layout of its legacy start
    // state, and marked.
    let initial = crate::host::legal_for(d.flags, crate::host::texture_state(state));
    let cast = (placed.is_none() && cast_on() && d.format == R32_UINT)
        .then(|| layout_for(initial))
        .flatten()
        .zip(host.device.cast::<ID3D12Device10>().ok());
    let castable = [windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(
        RGB9E5 as i32,
    )];
    let made = if let Some(placed) = placed {
        texture = Some(placed);
        Ok(())
    } else if let Some((layout, device10)) = &cast {
        if reserved {
            d.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE.0 as u32;
        }
        // SAFETY: as below; the description has the host layout.
        let d0 = unsafe { *(&raw const d).cast::<D3D12_RESOURCE_DESC>() };
        let d1 = D3D12_RESOURCE_DESC1 {
            Dimension: d0.Dimension,
            Alignment: d0.Alignment,
            Width: d0.Width,
            Height: d0.Height,
            DepthOrArraySize: d0.DepthOrArraySize,
            MipLevels: d0.MipLevels,
            Format: d0.Format,
            SampleDesc: d0.SampleDesc,
            Layout: d0.Layout,
            Flags: d0.Flags,
            ..Default::default()
        };
        let clear_ptr = clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast());
        // SAFETY: descriptions of our own; the out pointer is ours.
        let r = unsafe {
            if reserved {
                device10.CreateReservedResource2(
                    &d0,
                    *layout,
                    None,
                    None::<&ID3D12ProtectedResourceSession>,
                    Some(&castable),
                    &mut texture,
                )
            } else {
                device10.CreateCommittedResource3(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &d1,
                    *layout,
                    clear_ptr,
                    None::<&ID3D12ProtectedResourceSession>,
                    Some(&castable),
                    &mut texture,
                )
            }
        };
        if let (Ok(()), Some(t)) = (&r, &texture) {
            let mark = 1u8;
            // SAFETY: a live texture; one byte of ours.
            let _ = unsafe { t.SetPrivateData(&CASTABLE, 1, Some((&raw const mark).cast())) };
            CASTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        r
    } else if reserved {
        // The card's own layout of 64 KiB tiles, which a reserved texture
        // must have.
        d.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE.0 as u32;
        // SAFETY: as below; a texture the title fills has no clear value,
        // a target on the pool of physical pages may (`crate::alias_targets`).
        unsafe {
            host.device.CreateReservedResource(
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(crate::host::legal_for(
                    d.flags,
                    crate::host::texture_state(state),
                ) as i32),
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                &mut texture,
            )
        }
    } else {
        // SAFETY: the description has the host layout (checked size, same
        // fields); the out pointer is ours.
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(crate::host::legal_for(
                    d.flags,
                    crate::host::texture_state(state),
                ) as i32),
                // The same layout: format, then color or depth and stencil.
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                &mut texture,
            )
        }
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, reserved, "no host texture");
    }
    if let Some(t) = &texture {
        crate::host::name(t, || {
            format!(
                "texture {}x{} f{} flags {:#x}",
                d.width, d.height, d.format, d.flags
            )
        });
    }
    texture
}

/// The host copy of title texture `this` if it is made and was made
/// without memory of its own (`crate::tiles`); it is not made here.
#[cfg(windows)]
pub(crate) fn host_tiled(this: This) -> Option<OnDemand> {
    if this.is_null() || !crate::tiles::wanted() {
        return None;
    }
    hosted(this, false)
        .map(|(host, _)| host)
        .filter(|host| host.tiled.is_some())
        .map(OnDemand)
}

/// The first level a view of title texture `this` may show, if its host
/// copy is made level by level and some level is held and has memory
/// (`crate::tiles::Tiled::first_shown`).
#[cfg(windows)]
pub(crate) fn first_shown(this: This) -> Option<u32> {
    host_tiled(this)?.tiled()?.first_shown()
}

/// A host copy made without memory of its own (`crate::tiles`), as a
/// submission-time step of a list holds it.
#[cfg(windows)]
pub(crate) struct OnDemand(std::sync::Arc<HostTexture>);

// SAFETY: the host texture is named only in queue calls, which any thread
// may make; what it has been given is behind a lock of its own.
#[cfg(windows)]
unsafe impl Send for OnDemand {}
// SAFETY: as above.
#[cfg(windows)]
unsafe impl Sync for OnDemand {}

#[cfg(windows)]
impl OnDemand {
    pub(crate) fn tiled(&self) -> Option<&crate::tiles::Tiled> {
        self.0.tiled.as_ref()
    }

    /// [`crate::tiles::Tiled::uploaded`]; `memory`: where the texture's
    /// title memory starts (its slots are made again if the first level
    /// they may show changed).
    /// Held levels get tiles only while the card has room ([`room`]).
    /// Returns whether a level is still without its tiles: the caller
    /// records the upload again later.
    pub(crate) fn uploaded(&self, held: u32, memory: u64) -> bool {
        let Some(tiled) = &self.0.tiled else {
            return false;
        };
        let (changed, waiting) = tiled.uploaded(&self.0.texture, held, room());
        if changed {
            crate::descriptor::host::levels_changed(memory);
        }
        if waiting {
            crate::tiles::STATS[9].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        waiting
    }

    /// [`crate::tiles::Tiled::card_wrote`]; `memory` as above.
    pub(crate) fn card_wrote(&self, levels: u32, memory: u64) {
        if let Some(tiled) = &self.0.tiled
            && tiled.card_wrote(&self.0.texture, levels)
        {
            crate::descriptor::host::levels_changed(memory);
        }
    }
}

/// A texture's console memory and description; `None` for buffers.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// A texture's console memory and its layout's bytes; `None` for buffers
/// or a layout the host cannot work out.
#[cfg(windows)]
pub(crate) fn texture_span(this: This) -> Option<(usize, u64)> {
    let (data, desc) = texture_memory(this)?;
    Some((data as usize, footprint(&desc)?.size))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(not(windows))]
    let _ = (state, clear);
    // Under vk the vk texture is made lazily at its first use (see
    // `vk_tex`), not here; this `Create*` entry point retires what died
    // and advances residency (keeping `presence_backlog` drained during
    // heavy streaming; run 1600 showed skipping `residency_step` here let
    // VRAM rise +330 MB and triggered lap-1 re-streaming).
    // F2 (T3.3 §6; `VICTORY_VK_PLACED_LIGHT`, toggled!, on; `=0` off): a
    // resource we make for a placed view (`texture_at`, inside the title's
    // `CreateShaderResourceView` and under `PLACED_TEXTURES`) runs the light
    // steps only, not the residency step and its submitter lock (WPR 1684:
    // the render coordinator blocked 1 ms a frame there, holding
    // `PLACED_TEXTURES` against the render workers' views, and ran swaps).
    // The title's own `Create*` calls and every Execute still run it all.
    #[cfg(all(windows, feature = "vk"))]
    if INTERNAL_MAKE.get() && crate::toggled!("VICTORY_VK_PLACED_LIGHT", on) {
        crate::vk_tex::title_entry_light();
    } else {
        crate::vk_tex::title_entry();
    }
    let resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        #[cfg(windows)]
        host: Hosted {
            made: std::sync::Mutex::new(None),
            state,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            used: std::sync::atomic::AtomicU64::new(0),
            refused: std::sync::atomic::AtomicBool::new(false),
            gone: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            no_target_seen: std::sync::atomic::AtomicU64::new(0),
            serial: {
                static SERIALS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
                SERIALS.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            },
        },
    });
    // The host copy waits for the texture's first use ([`Hosted`]).
    #[cfg(windows)]
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        crate::texback::replaced(resource.data() as usize);
        if !fills(&desc) {
            let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
            // Every target made in the memory, the latest last
            // ([`all_targets`]).
            targets.entry(resource.data() as u64).or_default().push(at);
            targets_at_changes(resource.data() as u64)
                .fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        if !lazy() {
            let _ = hosted(at as This, true);
        }
    }
    #[cfg(windows)]
    if desc.dimension == BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::shadow::register(at, resource.data() as u64, desc.width);
        crate::title_buffers::register(at, resource.data() as u64, desc.width);
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

#[cfg(windows)]
impl Resource {
    /// Takes a texture out of the tables the sweeps and the draws look in
    /// (`textures()`, `TARGETS_AT`), as its release starts.
    fn forget_lookups(&self) {
        if self.desc.dimension != BUFFER {
            let address = std::ptr::from_ref::<Resource>(self) as usize;
            crate::texback::released(address);
            textures().remove(&address);
            if !fills(&self.desc) {
                let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
                let at = self.data() as u64;
                if let Some(v) = targets.get_mut(&at)
                    && let Some(i) = v.iter().position(|&o| o == address)
                {
                    v.remove(i);
                    if v.is_empty() {
                        targets.remove(&at);
                    }
                    targets_at_changes(at).fetch_add(1, std::sync::atomic::Ordering::Release);
                }
            }
        }
    }
}

#[cfg(windows)]
impl Drop for Resource {
    fn drop(&mut self) {
        // Under vk (R09, D4): the vk texture's release in D4's order, the
        // lookups first, the descriptor records after `submitted()`; the
        // title memory frees when the fields drop after this returns.
        #[cfg(feature = "vk")]
        if self.desc.dimension != BUFFER && crate::vk_tex::active() {
            let at = std::ptr::from_ref::<Resource>(self) as usize;
            // No D3D12 host copy is made under vk, so none is on the pool.
            debug_assert!(
                !self
                    .host
                    .made
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .is_some_and(|(h, _)| h.is_pooled())
            );
            crate::vk_tex::register();
            crate::vk_tex::global().release(
                &crate::vk_tex::TexKey::Resource(at),
                || self.forget_lookups(),
                || {
                    crate::texture::forget(at);
                    crate::descriptor::forget(at);
                    crate::vkdesc::forget_key(crate::vk_tex::TexKey::Resource(at));
                },
                || {},
            );
            // An object at a loaded handle of the engine hooks names it no
            // more (`vk_tex::mips::object_gone`; its texture is the
            // handle's).
            let data = self.data() as u64;
            if crate::vk_tex::mips::is_handle(data) {
                crate::vk_tex::mips::object_gone(data);
            }
            return;
        }
        // Out of the table of textures first: the sweep looks at the ones
        // in it, under its lock.
        self.forget_lookups();
        let made = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault).
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset names its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some((host, twin)) = made {
            crate::host::retire(host);
            if let Some(twin) = twin {
                crate::host::retire(twin);
            }
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
            crate::title_buffers::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
    }
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind, desc.dimension == BUFFER) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        state,
        clear,
        iid,
        out,
    )
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
static PAGE_POOLS: std::sync::Mutex<Vec<Option<(u64, u32)>>> = std::sync::Mutex::new(Vec::new());

fn page_pools() -> std::sync::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "system" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    pools.push(Some((address, pages)));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "system" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    match page_pools().get_mut(handle.wrapping_sub(1)) {
        Some(pool @ Some(_)) => {
            *pool = None;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    // The engine hooks' handles (`vk_tex::mips`): at a mip handle, success
    // with no object (its views are the handle's); at a loaded handle, an
    // object that names the handle until its last Release.
    #[cfg(all(windows, feature = "vk"))]
    if crate::vk_tex::mips::is_handle(address) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe {
            std::ptr::from_ref(&desc)
                .cast::<[u32; 14]>()
                .read_unaligned()
        };
        if let crate::vk_tex::mips::AtHandle::Mip =
            crate::vk_tex::mips::object_asked(address, &words)
        {
            if !out.is_null() {
                // SAFETY: the title's out pointer.
                unsafe { out.write(std::ptr::null()) };
            }
            return S_OK;
        }
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    )
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address);
/// its host texture is let go when nothing names it any more
/// ([`let_go_idle`]) and made again on the next use.
#[cfg(windows)]
static PLACED_TEXTURES: std::sync::Mutex<std::collections::BTreeMap<(u64, [u32; 14]), usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`]. Diagnostics only: it
/// keeps every raw key ever asked for the run (the run of 12-01 that
/// Aspect's 2d2b60484 measured asked 11.5k new textures a minute), and a
/// release build took its lock and a set insert at each ask of the table.
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]).
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`].
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Width, height and format of texture `this` (`None` for a buffer), for
/// `crate::texback`'s kinds.
#[cfg(windows)]
pub(crate) fn texture_kind(this: This) -> Option<(u64, u32, u32)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    const TEXTURE_2D: u32 = 3;
    (r.desc.dimension == TEXTURE_2D && r.desc.sample_count <= 1).then_some((
        r.desc.width,
        r.desc.height,
        r.desc.format,
    ))
}

/// Texture `this`'s console layout (one plane), where it lies in title
/// memory and the bytes that layout takes, for `crate::texback`; `None` for
/// a buffer or a texture with planes.
#[cfg(windows)]
pub(crate) fn title_texture(
    this: This,
) -> Option<(victory_formats::texture::Layout, usize, usize)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&r.desc)?;
    let [plane] = &t.planes[..] else {
        return None;
    };
    Some((plane.layout.clone(), r.data() as usize, t.size as usize))
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
#[cfg(windows)]
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// The resource [`texture_at`] made for a texture placed at `address` with
/// the description `desc`, if it has made one: never made here (for the
/// frame listing, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_at_made(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let found = map
        .get(&(address, key))
        .or_else(|| map.get(&(address, *desc)))?;
    Some(*found as This)
}

#[cfg(windows)]
thread_local! {
    /// This thread makes a resource of ours for a placed view
    /// ([`texture_at_asked`]), not the title's `Create*` call (F2).
    static INTERNAL_MAKE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
#[cfg(windows)]
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    // With `VICTORY_READABLE_QUICK`: the answer this thread had already
    // (the table's entries are made once and kept for the run).
    type Seen = std::collections::HashMap<(u64, [u32; 14]), usize, crate::readable_once::Hashing>;
    thread_local! {
        static SEEN: std::cell::RefCell<Seen> = std::cell::RefCell::new(Seen::default());
    }
    const SEEN_MOST: usize = 1 << 16;
    // A handle of the engine hooks (`vk_tex::mips`) is no memory to place a
    // resource at: its views name the handle's texture (vkdesc), and a
    // resource kept here for the run would hold a loaded handle for good.
    #[cfg(feature = "vk")]
    if crate::vk_tex::mips::is_handle(address) {
        return None;
    }
    if !crate::readable_once::quick() {
        return texture_at_asked(address, desc);
    }
    if let Some(r) = SEEN.with(|seen| seen.borrow().get(&(address, *desc)).copied()) {
        return Some(r as This);
    }
    let found = texture_at_asked(address, desc)?;
    SEEN.with(|seen| {
        let mut seen = seen.borrow_mut();
        if seen.len() >= SEEN_MOST {
            seen.clear();
        }
        seen.insert((address, *desc), found as usize);
    });
    Some(found)
}

/// [`texture_at`], asked of the table.
#[cfg(windows)]
fn texture_at_asked(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Words 1 and 13 of the description are the filler of its layout
    // (after the dimension, and at the end): the title leaves there what
    // its stack held, and two views of one texture that differed only in
    // them each got a resource and a host copy of their own, on a card
    // that fills at world entry. They are not part of what a texture is.
    // `VICTORY_PLACED_FILLER=1`: kept in the key, as before.
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(feature = "diagnostics")]
    let raw = *desc;
    let mut key = *desc;
    if !*KEPT.get_or_init(|| std::env::var_os("VICTORY_PLACED_FILLER").is_some_and(|v| v == "1")) {
        key[1] = 0;
        key[13] = 0;
    }
    let desc = &key;
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`; diagnostics builds).
    #[cfg(feature = "diagnostics")]
    if raw != key {
        let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert((address, raw)) {
            let others = seen
                .range((address, [0; 14])..=(address, [u32::MAX; 14]))
                .filter(|(_, r)| {
                    let mut blank = *r;
                    blank[1] = 0;
                    blank[13] = 0;
                    blank == key
                });
            if others.count() > 1 {
                PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    if let Some(&r) = map.get(&(address, *desc)) {
        return Some(r as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let was = INTERNAL_MAKE.replace(true);
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    INTERNAL_MAKE.set(was);
    // (Success with no object: an address that takes none.)
    if made != S_OK || out.is_null() {
        return None;
    }
    map.insert((address, *desc), out as usize);
    crate::texture::placed_in_host_written(address, desc);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Relaxed);
    Some(out)
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
pub(crate) extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, _read: *const c_void, out: *mut *mut u8) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(resource(this).data()) };
    }
    S_OK
}
extern "system" fn unmap(_: This, _sub: u32, _written: *const c_void) {}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

pub(crate) extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
pub(crate) static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
pub(crate) static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    /// Targets over overlapping title memory are grouped; alone they are
    /// not counted. A group saves its copies' bytes less the memory it
    /// spans, never less than its largest copy.
    #[test]
    fn targets_sharing_title_memory_are_grouped_and_their_saving_sized() {
        const M: u64 = 1 << 20;
        let ranges = vec![
            // A group of three over 0..10 MB (8 + 6 + 4 MB of copies).
            (0, 8 * M, 8 * M),
            (2 * M, 8 * M, 6 * M),
            (6 * M, 10 * M, 4 * M),
            // Alone.
            (20 * M, 24 * M, 4 * M),
            // Two over the same 2 MB, each copy larger than the memory.
            (30 * M, 32 * M, 3 * M),
            (30 * M, 32 * M, 3 * M),
        ];
        let [copies, bytes, span, saving, groups] = shared_memory(ranges);
        assert_eq!((copies, groups), (5, 2));
        assert_eq!(bytes, 24 * M);
        assert_eq!(span, 12 * M);
        // 18 - 10 for the first group; 6 - max(2, 3) for the second.
        assert_eq!(saving, 8 * M + 3 * M);
        assert_eq!(shared_memory(Vec::new()), [0; 5]);
    }

    /// Copies are grouped through any shared physical page, transitively
    /// (A shares with B, B with C), wherever their addresses are; a copy
    /// sharing nothing is not counted.
    #[test]
    fn targets_sharing_physical_pages_are_grouped_transitively() {
        const P: u64 = 1 << 16;
        let s = 0x1000usize; // one section
        let copies = vec![
            (vec![(s, 0), (s, 1)], 3 * P),
            (vec![(s, 1), (s, 2)], 2 * P),
            (vec![(s, 2), (s, 3)], 2 * P),
            (vec![(s, 9)], P),
            // Another section, page 0: not the first's page 0.
            (vec![(s + 1, 0)], P),
            (Vec::new(), 5 * P),
        ];
        let [copies, bytes, span, saving, groups] = shared_pages(&copies, P);
        assert_eq!((copies, groups), (3, 1));
        assert_eq!(bytes, 7 * P);
        assert_eq!(span, 4 * P);
        assert_eq!(saving, 3 * P);
    }

    type Release = extern "system" fn(This) -> u32;
    type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
    type Address = extern "system" fn(This) -> u64;

    const PROPERTIES: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };

    fn buffer(width: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    }

    /// The terrain's page table (unordered access alone, 175 KiB with its
    /// levels) is made with its view; a target, a depth texture, a texture
    /// the title fills, a buffer and a big unordered-access texture wait
    /// for their first use, and a limit of 0 leaves all to wait.
    #[test]
    fn small_unordered_textures_are_made_with_their_views() {
        const MIB: u64 = 1 << 20;
        let with = |d: ResourceDesc, flags: u32| ResourceDesc { flags, ..d };
        let page_table = with(texture(256, 256, 57, 6), 0x4);
        assert!(made_with_view(&page_table, MIB));
        assert!(!made_with_view(&page_table, 0));
        // 256 x 256 x 2 bytes and a third: over 170 KiB, under 175.
        assert!(!made_with_view(&page_table, 170 << 10));
        assert!(made_with_view(&page_table, 175 << 10));
        // Named by the lists that bind them: target, depth, target with unordered access.
        for flags in [0x1, 0x2, 0x5] {
            assert!(
                !made_with_view(&with(texture(256, 256, 57, 6), flags), MIB),
                "flags {flags:#x}"
            );
        }
        // Filled by the title: the texture pass makes it.
        assert!(!made_with_view(&texture(256, 256, 57, 6), MIB));
        assert!(!made_with_view(&with(buffer(4096), 0x4), MIB));
        // A full-screen half-float texture (28.8 MiB at 2560x1440) waits.
        assert!(!made_with_view(&with(texture(2560, 1440, 10, 1), 0x4), MIB));
        // Block-compressed: by blocks (1024x1024 BC1 is 512 KiB).
        assert!(made_with_view(
            &with(texture(1024, 1024, 71, 1), 0x4),
            512 << 10
        ));
        assert!(!made_with_view(
            &with(texture(1024, 1024, 71, 1), 0x4),
            (512 << 10) - 1
        ));
    }

    fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            width,
            height,
            format,
            mip_levels: mips,
            layout: 0,
            ..buffer(0)
        }
    }

    fn heap(size: u64) -> This {
        let desc = HeapDesc {
            size,
            properties: PROPERTIES,
            alignment: 0,
            flags: 0,
        };
        let mut heap = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
            S_OK
        );
        heap
    }

    #[test]
    fn heaps_are_zeroed_aligned_memory() {
        let heap = heap(1 << 20);
        // SAFETY: a heap we just made.
        let memory = unsafe { &(*heap.cast::<Heap>()).memory };
        assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
        let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
        slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
        // SAFETY: written above.
        assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

        let bad = HeapDesc {
            size: 1 << 20,
            properties: PROPERTIES,
            alignment: 3,
            flags: 0,
        };
        let mut out = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
            E_INVALIDARG
        );
    }

    #[test]
    fn device_setup_heap_properties_and_resources_at_addresses() {
        let device = crate::device::device();
        // GetCustomHeapProperties (0xd0): the struct comes back through the
        // hidden first argument, which is also returned.
        type Custom =
            extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        let mut p = PROPERTIES;
        let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
        assert_eq!(back, &raw mut p);
        assert_eq!(
            (
                p.kind,
                p.cpu_pages,
                p.pool,
                p.creation_nodes,
                p.visible_nodes
            ),
            (4, 3, 1, 1, 1),
            "upload: custom, write-back, L0"
        );
        slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
        assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

        // 0x428: a buffer over memory the title owns, as the title asks.
        type At = extern "system" fn(
            This,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let memory = vec![0u8; 0x1_0000];
        let address = memory.as_ptr() as u64;
        let mut r = std::ptr::null();
        let create = slot::<At>(device, 0x428);
        let desc = buffer(0x1_0000);
        let null = std::ptr::null();
        assert_eq!(
            create(
                device,
                address,
                &desc,
                u32::MAX,
                null,
                &RESOURCE_IIDS[0],
                &mut r
            ),
            0
        );
        assert_eq!(slot::<Address>(r, 0x58)(r), address);
        assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        // The title's memory is still there after the release.
        assert_eq!(memory[0xffff], 0);
        assert_ne!(
            create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
            0
        );
    }

    #[test]
    fn sizes_cover_every_mip() {
        let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
        assert_eq!(size(&buffer(256)), Some(KIB_64));
        // Textures take their console layout and its alignment (4 KiB
        // standard swizzle when the description leaves it to the library):
        // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
        // the console.
        let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
        let rgba = texture(256, 256, 28, 0);
        assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
        let bc7 = footprint(&texture(512, 512, 98, 10));
        let console = AllocationInfo {
            size: 0x56000,
            alignment: 0x1000,
        };
        assert_eq!(bc7, Some(console));
        assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
        // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
        assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
        assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
        // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
        let linear = ResourceDesc {
            layout: 1,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&linear).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            0
        );
        let display = ResourceDesc {
            layout: 0x10a,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&display).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            10
        );

        let mut info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let descs = [buffer(100), texture(256, 256, 28, 0)];
        allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
        assert_eq!(
            info,
            AllocationInfo {
                size: KIB_64 + size(&descs[1]).unwrap(),
                alignment: KIB_64
            }
        );
        allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
        assert_eq!(info.size, u64::MAX);
    }

    #[test]
    fn upload_footprints_follow_the_pc_rules() {
        let null = std::ptr::null();
        let mut layouts = [NO_FOOTPRINT; 2];
        let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
        let mut footprints = |desc: &ResourceDesc, first, count| {
            let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
            copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
            (layouts, rows, sizes, total)
        };
        // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
        let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
        assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
        // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
        // packed row, rounded up to 512.
        assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
        assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
        assert_eq!(t, l[1].offset + 256 * 29 + 200);
        // BC1: rows of 4x4 blocks, 8 bytes each.
        let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
        assert_eq!((r[0], s[0]), (16, 128));
        let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
        assert_eq!(t, u64::MAX, "no second subresource");
    }

    /// A 4x4 texture filled from a title buffer through our list and queue,
    /// then read back from the host GPU.
    #[cfg(windows)]
    #[test]
    fn gpu_buffer_data_reaches_the_host_texture() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let iid = &RESOURCE_IIDS[0];
        const COPY_DEST: u32 = 0x400;
        let (mut image, mut source) = (null, null);
        let rgba = texture(4, 4, 28, 1);
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &rgba,
                COPY_DEST,
                null.cast(),
                iid,
                &mut image
            ),
            S_OK
        );
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &buffer(1024),
                0,
                null.cast(),
                iid,
                &mut source
            ),
            S_OK
        );
        let (data, _) = buffer_bytes(source).unwrap();
        // SAFETY: the buffer holds 1024 bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }

        let queue_iid = guid(
            0x0ec870a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        );
        let allocator_iid = guid(
            0x6102dee4,
            0xaf59,
            0x4b09,
            [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
        );
        let list_iid = guid(
            0x5b160d0f,
            0xac1b,
            0x4185,
            [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
        );
        let (mut queue, mut allocator, mut list) = (null, null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(
            crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
            S_OK
        );
        assert_eq!(
            crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator),
            S_OK
        );
        assert_eq!(
            crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list),
            S_OK
        );

        #[repr(C)]
        struct Location {
            resource: This,
            kind: u32,
            footprint: PlacedFootprint,
        }
        let rows = PlacedFootprint {
            offset: 0,
            format: 28,
            width: 4,
            height: 4,
            depth: 1,
            row_pitch: 256,
        };
        let to = Location {
            resource: image,
            kind: 0,
            footprint: PlacedFootprint { offset: 0, ..rows },
        };
        let from = Location {
            resource: source,
            kind: 1,
            footprint: rows,
        };
        type Copy =
            extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
        slot::<Copy>(list, 0x80)(list, &to, 0, 0, 0, &from, null.cast());
        slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);
        // The copy is waited for as a title waits for it: a fence signalled
        // behind the submission. With the relay (`VICTORY_RELAY=2`) the
        // submission returns at once and our thread sends it later.
        let mut fence = null;
        assert_eq!(
            crate::fence::create(null, 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence),
            S_OK
        );
        // (By the queue's own function: newer layouts have it two slots
        // later, and another test may have switched the layout.)
        assert_eq!(crate::queue::signal_for_test(queue, fence, 1), S_OK);
        let began = std::time::Instant::now();
        while crate::fence::completed(fence) < 1 {
            assert!(
                began.elapsed() < std::time::Duration::from_secs(10),
                "the submission's fence was never reached"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        // Read the host texture back into a readback buffer.
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        let host_image = host_resource(image).unwrap();
        let back = host.new_list().unwrap();
        let (_, before) = host_transition(image, 0x800).unwrap();
        use windows::core::Interface;
        let out_to = Location {
            resource: readback.as_raw().cast_const().cast(),
            kind: 1,
            footprint: rows,
        };
        let out_from = Location {
            resource: host_image.as_raw().cast_const().cast(),
            kind: 0,
            footprint: to.footprint,
        };
        // SAFETY: an open list, live resources, locations in the host layout.
        unsafe {
            back.list.ResourceBarrier(&[crate::host::transition(
                host_image,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            back.list.CopyTextureRegion(
                (&raw const out_to).cast(),
                0,
                0,
                0,
                (&raw const out_from).cast(),
                None,
            );
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the read-back finished (`Host::execute` waits for its own
        // list); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 16], bytes[at..at + 16], "row {row}");
        }
    }

    /// With the known "none" (`VICTORY_ALIAS_QUICK`): a view placed where no
    /// texture the host writes lies finds none, and keeps that, until one
    /// is made in its memory; then that one; then none again once it goes.
    #[cfg(windows)]
    #[test]
    fn a_placed_view_finds_a_target_made_in_its_memory_later() {
        use std::sync::atomic::Ordering::Relaxed;
        let null = std::ptr::null();
        let h = heap(1 << 20);
        let place = |desc: &ResourceDesc| {
            let mut out = null;
            assert_eq!(
                create_placed(
                    null,
                    h,
                    0,
                    desc,
                    0,
                    null.cast(),
                    &RESOURCE_IIDS[0],
                    &mut out
                ),
                S_OK
            );
            out
        };
        // R9G9B9E5 read through a view placed in an R32_UINT target's memory.
        let view = place(&texture(4, 4, 67, 1));
        resource(view).host.placed.store(true, Relaxed);
        assert_eq!(
            alias_find(view, true).map(|h| h.get()),
            None,
            "alone in its memory"
        );
        assert_ne!(resource(view).host.no_target_seen.load(Relaxed), 0, "kept");
        assert_eq!(alias_find(view, true).map(|h| h.get()), None, "still alone");
        let target = place(&ResourceDesc {
            flags: 4,
            ..texture(4, 4, 42, 1)
        });
        assert_eq!(
            alias_find(view, true).map(|h| h.get()),
            Some(target),
            "the target made since"
        );
        assert_eq!(
            alias_find(view, false).map(|h| h.get()),
            Some(target),
            "as without"
        );
        assert_eq!(slot::<Release>(target, 0x10)(target), 0);
        assert_eq!(
            alias_find(view, true).map(|h| h.get()),
            None,
            "the target released"
        );
        assert_eq!(slot::<Release>(view, 0x10)(view), 0);
        assert_eq!(slot::<Release>(h, 0x10)(h), 0);
    }

    /// `VICTORY_ALIAS_ALL_TARGETS` (vk-submit-opt 12-07, runs 1605/1624): a
    /// target of another shape made later in the same memory (the title's
    /// transient heaps) does not hide the R32_UINT target a placed
    /// R9G9B9E5 view reads; releasing the later one leaves the first found,
    /// and releasing the first leaves none.
    #[cfg(windows)]
    #[test]
    fn a_placed_view_finds_its_target_under_a_later_one_of_another_shape() {
        use std::sync::atomic::Ordering::Relaxed;
        let null = std::ptr::null();
        let h = heap(1 << 20);
        let place = |desc: &ResourceDesc| {
            let mut out = null;
            assert_eq!(
                create_placed(
                    null,
                    h,
                    0,
                    desc,
                    0,
                    null.cast(),
                    &RESOURCE_IIDS[0],
                    &mut out
                ),
                S_OK
            );
            out
        };
        let view = place(&texture(4, 4, 67, 1));
        resource(view).host.placed.store(true, Relaxed);
        let target = place(&ResourceDesc {
            flags: 4,
            ..texture(4, 4, 42, 1)
        });
        // RGBA16F (8-byte texels) in the same memory, made after.
        let other = place(&ResourceDesc {
            flags: 1,
            ..texture(8, 8, 10, 1)
        });
        assert_eq!(
            alias_find(view, true).map(|h| h.get()),
            Some(target),
            "the older target of the view's shape"
        );
        assert_eq!(slot::<Release>(other, 0x10)(other), 0);
        assert_eq!(
            alias_find(view, true).map(|h| h.get()),
            Some(target),
            "the later one released"
        );
        assert_eq!(slot::<Release>(target, 0x10)(target), 0);
        assert_eq!(alias_find(view, true).map(|h| h.get()), None, "none left");
        assert_eq!(slot::<Release>(view, 0x10)(view), 0);
        assert_eq!(slot::<Release>(h, 0x10)(h), 0);
    }

    /// The texture a placed view aliases comes held: the title releasing it
    /// meanwhile does not free it, and the last reference, the hold, does
    /// (fxceless a463dcb1, #1336).
    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn gpu_an_alias_source_is_held_after_the_title_releases_it() {
        use std::sync::atomic::Ordering::Relaxed;
        if crate::host::host().is_none() {
            return;
        }
        let null = std::ptr::null();
        let (mut source, mut view) = (null, null);
        let source_desc = ResourceDesc {
            flags: 4,
            ..texture(4, 4, 42, 1)
        };
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &source_desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut source
            ),
            S_OK
        );
        assert_eq!(
            create_at_address(
                null,
                resource(source).data() as u64,
                &texture(4, 4, 67, 1),
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut view,
            ),
            S_OK
        );
        resource(view).host.placed.store(true, Relaxed);
        let held = alias_of(view).expect("an alias source");
        assert_eq!(held.get(), source);
        resource_release(source);
        assert!(
            textures().contains(&(source as usize)),
            "the held source is not freed"
        );
        drop(held);
        assert!(
            !textures().contains(&(source as usize)),
            "the last reference frees it"
        );
        resource_release(view);
    }

    /// An earlier title-memory upload must not suppress a later alias copy
    /// from a GPU-written probe atlas into the same sampled texture.
    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn gpu_alias_after_title_upload_copies_the_gpu_atlas() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;

        let Some(host) = crate::host::host() else {
            return;
        };
        let null = std::ptr::null();
        let mut source = null;
        let mut view = null;
        let source_desc = ResourceDesc {
            flags: 4,
            ..texture(4, 4, 42, 1)
        };
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &source_desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut source,
            ),
            S_OK
        );
        assert_eq!(
            create_at_address(
                null,
                resource(source).data() as u64,
                &texture(4, 4, 67, 1),
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut view,
            ),
            S_OK
        );
        resource(view).host.placed.store(true, Relaxed);
        assert_eq!(alias_of(view).map(|h| h.get()), Some(source));
        let written = host_resource(source).unwrap();
        let sampled = host_resource(view).unwrap();
        let (upload, data) = host.upload_buffer(1024).unwrap();
        let seed = host.new_list().unwrap();
        let packed_light = 0x8c02_0100_u32;
        // SAFETY: four rows of four texels in the upload's 1024 mapped bytes.
        unsafe {
            for row in 0..4 {
                for x in 0..4 {
                    data.add(row * 256 + x * 4)
                        .cast::<u32>()
                        .write_unaligned(packed_light);
                }
            }
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(written),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&upload),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: written.GetDesc().Format,
                            Width: 4,
                            Height: 4,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            crate::list::ensure_state(&seed, source, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32);
            seed.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        }
        seed.close();
        host.execute(&[&seed]);

        let list = host.new_list().unwrap();
        crate::texture::upload(&list, view, sampled);
        assert!(crate::texture::alias(&list, view, source));
        crate::list::ensure_state(&list, view, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
        let (readback, rows) =
            crate::capture::read_back(&host.device, &list.list, sampled).unwrap();
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the completed copy contains at least one 32-bit texel.
        let actual = unsafe {
            readback.Map(0, None, Some(&mut mapped)).unwrap();
            let texel = mapped
                .cast::<u8>()
                .add(rows.Offset as usize)
                .cast::<u32>()
                .read_unaligned();
            readback.Unmap(0, None);
            texel
        };
        resource_release(view);
        resource_release(source);
        assert_eq!(
            actual, packed_light,
            "the sampled texture kept the CPU upload instead of the GPU atlas"
        );
    }

    /// A 16-bit depth texture the title also asks unordered access for gets
    /// a colour twin, and the host copies one into the other, both ways: a
    /// pattern put into the twin is copied to the depth texture, the twin
    /// is overwritten with zeros, and the pattern comes back from the depth
    /// texture. A copy the host does not allow ends the test (with the
    /// debug layer's message under `VICTORY_D3D12_DEBUG=1` in a diagnostics
    /// build).
    #[cfg(windows)]
    #[test]
    fn gpu_a_depth_texture_and_its_twin_copy_into_each_other() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 55, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // Both R16 typeless: one a depth texture, one with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (53, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four 16-bit texels, 256 bytes apart as copies place
        // them: the pattern, then as many zeros.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..8 {
                pattern[row * 256 + b] = (1 + row * 8 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(2048).unwrap();
        // SAFETY: the buffer's mapping, 2048 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024);
            std::ptr::write_bytes(data.add(1024), 0, 1024);
        }
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();

        // A texture's one subresource; the four rows of a buffer at `offset`.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, offset: u64| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT(53),
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let (written, tested, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;
        let list = host.new_list().unwrap();
        // SAFETY: an open list and live resources; the two textures are one
        // size in one format family.
        unsafe {
            let l = &list.list;
            // The pattern into the twin, the twin into the depth texture.
            l.ResourceBarrier(&[moved(twin, written, dest), moved(host_depth, tested, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 0), None);
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyResource(host_depth, twin);
            // Zeros over the twin, then the depth texture back into it.
            l.ResourceBarrier(&[moved(twin, source, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 1024), None);
            l.ResourceBarrier(&[moved(host_depth, dest, source)]);
            l.CopyResource(twin, host_depth);
            // The twin read back; both textures to the states they had.
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyTextureRegion(&rows(&readback, 0), 0, 0, 0, &whole(twin), None);
            l.ResourceBarrier(&[
                moved(twin, source, written),
                moved(host_depth, source, tested),
            ]);
        }
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 8], pattern[at..at + 8], "row {row}");
        }
    }

    /// A depth texture with a stencil plane that the title also asks
    /// unordered access for gets a twin of the stencil plane, and what
    /// shaders write there is in the stencil plane once the list is closed:
    /// a pattern put into the twin is read back from the plane.
    #[cfg(windows)]
    #[test]
    fn gpu_a_stencil_planes_twin_reaches_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 45, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // R24G8 typeless with depth, R8 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (60, 4));

        // Four rows of four texels, 256 bytes apart as copies place them.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..4 {
                pattern[row * 256 + b] = (1 + row * 4 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            // Room for the rows as the host places them (512 bytes apart
            // for the stencil plane on NVIDIA, not 256).
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        // How the host lays the stencil plane (subresource 1) out in a buffer.
        let mut plane = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: a plain query writing one footprint.
        unsafe {
            host.device
                .GetCopyableFootprints(&d, 1, 1, 0, Some(&mut plane), None, None, None);
        }
        let pattern_rows = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(60),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };

        // A subresource of a texture; rows of a buffer.
        let whole = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;

        // The pattern into the twin, where a shader would write it.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(twin, written, dest)]);
            l.CopyTextureRegion(&whole(twin, 0), 0, 0, 0, &rows(&upload, pattern_rows), None);
            l.ResourceBarrier(&[moved(twin, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twin: closing it copies the
        // twin into the stencil plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The stencil plane read back from the state the list left it in.
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources; a whole subresource.
        unsafe {
            let l = &back.list;
            l.ResourceBarrier(&[moved(host_depth, state, source)]);
            let (to, from) = (rows(&readback, plane), whole(host_depth, 1));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            l.ResourceBarrier(&[moved(host_depth, source, state)]);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 4096 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 4096,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 4096)
        };
        let pitch = plane.Footprint.RowPitch as usize;
        for row in 0..4 {
            let (at, from) = (row * pitch, row * 256);
            assert_eq!(read[at..at + 4], pattern[from..from + 4], "row {row}");
        }
    }

    /// The depth plane of a depth-stencil texture is drawn from the plane's
    /// twin when the list that wrote the twin closes: class numbers are put
    /// into the twin of a texture in the console's 16-bit depth-stencil
    /// format, and draws with the depth test "equal" at the depth the
    /// title's lighting computes for a class (the number times the float
    /// nearest 1/65535) then cover the texels of that class and no other.
    #[cfg(windows)]
    #[test]
    fn gpu_a_depth_planes_twin_is_drawn_into_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        use windows::core::s;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 118, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(plane) = twin_plane_resource(depth) else {
            return; // these twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), plane.GetDesc()) };
        // R24G8 typeless with depth, R16 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four class numbers (16 bits each), 256 bytes apart
        // as copies place them. 128 and 129 are the classes whose 24-bit
        // depth lies nearest a half step.
        const CLASSES: [u16; 16] = [
            8, 65, 128, 129, 65, 8, 129, 128, 0, 255, 65, 64, 129, 130, 8, 65,
        ];
        let mut pattern = vec![0u8; 1024];
        for (i, class) in CLASSES.into_iter().enumerate() {
            let at = i / 4 * 256 + i % 4 * 2;
            pattern[at..at + 2].copy_from_slice(&class.to_le_bytes());
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a buffer.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let readback = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        // The colour target the draws cover: 4x4, 8 bits a texel.
        let target = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(61),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a texture.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let rows_of = |format: i32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(format),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };
        // A texture's one subresource; rows of a buffer.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest, tested, drawn) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let moved = crate::host::transition;

        // The class numbers into the twin, where a shader would write them.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(plane, written, dest)]);
            l.CopyTextureRegion(&whole(plane), 0, 0, 0, &rows(&upload, rows_of(53)), None);
            l.ResourceBarrier(&[moved(plane, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twins: closing it draws the
        // depth plane's twin into the plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The draws: a triangle over the target at the depth of a class,
        // as the title's lighting places its rectangles.
        const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants = 1, b0)"
cbuffer Drawn : register(b0) { uint number; };
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    float z = float(number) * asfloat(0x37800080);
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, z, 1.0);
}
float4 lit() : SV_Target { return 1.0; }
"#;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
        let ps = crate::host::compile(SOURCE, s!("lit"), s!("ps_5_1")).unwrap();
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT(61);
        // SAFETY: plain creation; the description points at live data.
        let (signature, pipeline) = unsafe {
            let signature: ID3D12RootSignature =
                host.device.CreateRootSignature(0, &vs[..]).unwrap();
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&signature),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // As the title's lighting: test "equal", nothing written.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                DSVFormat: DXGI_FORMAT(45),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState =
                host.device.CreateGraphicsPipelineState(&desc).unwrap();
            (signature, pipeline)
        };
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let colour = host.rtv(Some(&target), None);
        let depth_view = host.dsv(
            host_depth,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT(45),
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            }),
        );
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources and views.
        unsafe {
            let l = &back.list;
            if state != tested {
                l.ResourceBarrier(&[moved(host_depth, state, tested)]);
            }
            l.ClearRenderTargetView(colour, &[0.0; 4], None);
            l.SetGraphicsRootSignature(&signature);
            l.SetPipelineState(&pipeline);
            l.OMSetRenderTargets(1, Some(&colour), false, Some(&depth_view));
            l.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            l.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            // Classes 65 and 129 are drawn; the others are not.
            for class in [65u32, 129] {
                l.SetGraphicsRoot32BitConstant(0, class, 0);
                l.DrawInstanced(3, 1, 0, 0);
            }
            l.ResourceBarrier(&[moved(&target, drawn, source)]);
            let (to, from) = (rows(&readback, rows_of(61)), whole(&target));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for (i, class) in CLASSES.into_iter().enumerate() {
            let covered = read[i / 4 * 256 + i % 4] != 0;
            let drawn = matches!(class, 65 | 129);
            assert_eq!(covered, drawn, "texel {i}, class {class}");
        }
    }

    #[test]
    fn committed_and_placed_resources_map_at_their_gpu_address() {
        let null = std::ptr::null();
        let mut committed = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(256),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut committed,
        );
        assert_eq!(hr, S_OK);
        let mut data = std::ptr::null_mut();
        assert_eq!(
            slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
            S_OK
        );
        assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
        // SAFETY: the buffer is at least 256 zeroed bytes.
        assert_eq!(unsafe { *data.add(255) }, 0);
        assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

        let heap = heap(4 * KIB_64);
        let place = |offset, desc: &ResourceDesc, out: &mut This| {
            create_placed(
                null,
                heap,
                offset,
                desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                out,
            )
        };
        let mut placed = null;
        assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
        // SAFETY: a heap we made.
        let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
        assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
        let mut other = null;
        assert_eq!(
            place(4 * KIB_64, &buffer(1), &mut other),
            E_INVALIDARG,
            "past the end"
        );
        assert_eq!(
            place(100, &buffer(1), &mut other),
            E_INVALIDARG,
            "misaligned"
        );
        // The resource keeps the heap alive.
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
    }
}
