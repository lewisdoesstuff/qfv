//! A layout object of the layer's for a plain image, laid out in memory as
//! the title's own objects are.

use super::*;

/// The plain image of a texture's level, as the title lays one out
/// (`tex_cpu_detile_copy_q`): rows of `row` bytes (of blocks for a block
/// format) at a pitch of `row`, `rows` of them, `depth` slices at a pitch of
/// `slice`.
#[derive(Clone, Copy)]
pub(super) struct Measures {
    pub(super) row: u32,
    pub(super) slice: u32,
    pub(super) rows: u32,
    pub(super) depth: u32,
}

/// Copies `image` into `len` bytes at `to` laid out by `m`; `what` names the
/// reader. Measures that differ from the image's are said; what lies in
/// both is copied.
///
/// # Safety
/// `to` is writable for `len` bytes.
pub(super) unsafe fn lay_out(
    image: &layer::CpuImage,
    m: Measures,
    to: *mut u8,
    len: usize,
    what: &str,
) {
    let slice = image.row_bytes as usize * image.rows as usize;
    let slices = image.bytes.len().checked_div(slice).unwrap_or(0);
    if image.row_bytes != m.row || image.rows != m.rows || slices < m.depth as usize {
        warn(Warn::LoadedImage, || {
            format!(
                "{what}: the level's image has rows of {} bytes, {} a slice, {slices} slices; its layout {} bytes, {} \
                 rows, {} slices",
                image.row_bytes, image.rows, m.row, m.rows, m.depth
            )
        });
    }
    let copy = image.row_bytes.min(m.row) as usize;
    for z in 0..(m.depth as usize).min(slices) {
        for y in 0..m.rows.min(image.rows) as usize {
            let from = z * slice + y * image.row_bytes as usize;
            let at = z * m.slice as usize + y * m.row as usize;
            if at + copy <= len
                && let Some(bytes) = image.bytes.get(from..from + copy)
            {
                // SAFETY: inside the caller's `len` bytes.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to.add(at), copy) };
            }
        }
    }
}

/// A layout object of this module's: 72 bytes in the shape of the title's
/// XG layout object (`tex_xg_layout_create_q`, `tex_xg_layout_init_q`;
/// vtable `off_1461ECEF0`), its fields what the title's would hold for a
/// plain image of the level, and a vtable whose eight entries answer for
/// that plain image. No XG texture computer (+8 is 0): the title's readers
/// call the vtable's entries, or devirtualise the texel offset only when the
/// slot is the title's own function, which this vtable's is not.
// The fields the layer does not read are the title's to read.
#[allow(dead_code)]
#[repr(C)]
pub struct PlainLayout {
    vtable: &'static LayoutVtable,
    /// +8: the title's XG texture computer; none.
    computer: u64,
    /// +16: the row pitch of the level's tiled image; here the plain one.
    tiled_row: u32,
    /// +20 the level, +24 the subresource (level + slice * levels), +28 the
    /// slice the texel offset takes in place of the caller's z (0: none).
    pub(super) level: u32,
    subresource: u32,
    slice_index: u32,
    /// +32 the row pitch, +36 the slice pitch, +40 the rows (of blocks),
    /// +44 the slices, as [`Measures`].
    pub(super) row: u32,
    pub(super) slice: u32,
    pub(super) rows: u32,
    pub(super) depth: u32,
    /// +48: the format's bits per element / 8, as the title's.
    bytes_per_element: u32,
    pad: u32,
    /// +56 the tiled image's bytes, +64 a tiled slice's: here the plain
    /// image's.
    pub(super) size: u64,
    slice_size: u64,
    /// The layer's, past the title's 72 bytes: the bytes of an element, of
    /// a block for a block format (the readers of a block format pass block
    /// coordinates).
    element: u32,
}

const _: () = assert!(std::mem::offset_of!(PlainLayout, row) == 32);
const _: () = assert!(std::mem::offset_of!(PlainLayout, bytes_per_element) == 48);
const _: () = assert!(std::mem::offset_of!(PlainLayout, slice_size) == 64);
const _: () = assert!(std::mem::offset_of!(PlainLayout, element) == 72);

impl PlainLayout {
    pub(super) fn measures(&self) -> Measures {
        Measures {
            row: self.row,
            slice: self.slice,
            rows: self.rows,
            depth: self.depth,
        }
    }
}

/// The title's eight layout entries, in its order.
// Called by title code only.
#[allow(dead_code)]
#[repr(C)]
struct LayoutVtable {
    /// +0 (object, delete) -> object.
    destroy: extern "system" fn(*mut PlainLayout, u32) -> *mut PlainLayout,
    /// +8 -> +48.
    bytes_per_element: extern "system" fn(*const PlainLayout) -> u32,
    /// +16 (object, x, y, z, sample) -> the element's offset.
    texel_offset: extern "system" fn(*const PlainLayout, u32, u32, u32, u32) -> u64,
    /// +24 (object, x, y, z) -> +48 * x + +32 * y + +36 * z.
    pub(super) linear_offset: extern "system" fn(*const PlainLayout, u32, u32, u32) -> u32,
    /// +32 (object, to the image, from a plain image) -> bool: rows in.
    tile_copy: extern "system" fn(*const PlainLayout, *mut u8, *const u8) -> u8,
    /// +40 (object, to a plain image, from the image) -> bool: rows out.
    detile_copy: extern "system" fn(*const PlainLayout, *mut u8, *const u8) -> u8,
    /// +48 -> +64.
    slice_size: extern "system" fn(*const PlainLayout) -> u64,
    /// +56 -> +36 * +44: the plain image's bytes.
    pub(super) plain_size: extern "system" fn(*const PlainLayout) -> u32,
}

static LAYOUT_VTABLE: LayoutVtable = LayoutVtable {
    destroy: layout_destroy,
    bytes_per_element: layout_bytes_per_element,
    texel_offset: layout_texel_offset,
    linear_offset: layout_linear_offset,
    tile_copy: layout_copy,
    detile_copy: layout_copy,
    slice_size: layout_slice_size,
    plain_size: layout_plain_size,
};

/// The layer's layout objects live for the process: one asked to be
/// destroyed is left as it is.
extern "system" fn layout_destroy(layout: *mut PlainLayout, _delete: u32) -> *mut PlainLayout {
    layout
}

extern "system" fn layout_bytes_per_element(layout: *const PlainLayout) -> u32 {
    // SAFETY: an object of this module's.
    unsafe { (*layout).bytes_per_element }
}

/// The offset of element (x, y, z) in the plain image: blocks for a block
/// format, as the views' readers pass them (`tex_cpu_view_bc1_fetch_vfn_q`,
/// `tex_cpu_view_bc7_fetch_vfn_q`: x >> 2, y >> 2). z is +28 when that is
/// set, as the title's `tex_xg_layout_texel_offset_vfn_q` takes it.
extern "system" fn layout_texel_offset(
    layout: *const PlainLayout,
    x: u32,
    y: u32,
    z: u32,
    _sample: u32,
) -> u64 {
    // SAFETY: as above.
    let l = unsafe { &*layout };
    let z = if l.slice_index != 0 { l.slice_index } else { z };
    u64::from(x) * u64::from(l.element)
        + u64::from(y) * u64::from(l.row)
        + u64::from(z) * u64::from(l.slice)
}

extern "system" fn layout_linear_offset(layout: *const PlainLayout, x: u32, y: u32, z: u32) -> u32 {
    // SAFETY: as above.
    let l = unsafe { &*layout };
    l.bytes_per_element
        .wrapping_mul(x)
        .wrapping_add(l.row.wrapping_mul(y))
        .wrapping_add(l.slice.wrapping_mul(z))
}

/// Rows in or out: the image and the plain image are laid out alike.
extern "system" fn layout_copy(layout: *const PlainLayout, to: *mut u8, from: *const u8) -> u8 {
    // SAFETY: as above; the title's caller passes images of the plain size.
    unsafe {
        let bytes = (*layout).slice as usize * (*layout).depth as usize;
        if !std::ptr::eq(to as *const u8, from) && bytes != 0 {
            std::ptr::copy_nonoverlapping(from, to, bytes);
        }
    }
    1
}

extern "system" fn layout_slice_size(layout: *const PlainLayout) -> u64 {
    // SAFETY: as above.
    unsafe { (*layout).slice_size }
}

extern "system" fn layout_plain_size(layout: *const PlainLayout) -> u32 {
    // SAFETY: as above.
    unsafe { (*layout).slice.wrapping_mul((*layout).depth) }
}

/// A layout object of the layer's for a plain image, from a description
/// block of the kind the title's `tex_xg_layout_create_q` takes: +0 the
/// texture's `rage_tex_desc` (+0 width, +2 height, +4 depth or array, +6
/// dimension, +7 format, +0xA levels), +16 the level, +20 the slice (+24 the
/// bind and +28 the kind, which a plain image does not need). Its measures
/// are the title's for the level's plain image (`tex_xg_layout_init_q`: the
/// title's own row, slice, extent and depth functions), so an image laid
/// out by them is what the title's detile would have written. The object
/// lives for the process; its address is never 0. For a reader that, like
/// `tex_colour_ramp_sample_cpu_q`, makes its own layout object and reads a
/// plain image of a loaded texture's level (`level_image`) through it.
///
/// # Safety
/// `block` is readable for 24 bytes, the description the title's.
pub unsafe fn plain_layout(block: usize) -> usize {
    let t = at();
    let c = &t.m.calls;
    // SAFETY: by the caller; the title's functions of these arguments.
    let layout = unsafe {
        let format = get::<u8>(block + 7);
        let level = get::<u32>(block + 16);
        let slice_index = get::<u32>(block + 20);
        let shift = if block_format(format) { 2 } else { 0 };
        let bits = t.call1(t.m.calls.bits_per_element, u64::from(format)) as u32;
        let (format, level64) = (u64::from(format), u64::from(level));
        // 0x140979D0C, 0x140979D22, 0x140979D34, 0x140979D4B
        let row =
            (t.call3(c.row_pitch, u64::from(get::<u16>(block)), format, level64) as u32) << shift;
        let slice = t.call2(c.slice_pitch, block as u64, level64) as u32;
        let rows = (t.call3(
            c.level_extent,
            u64::from(get::<u16>(block + 2)),
            format,
            level64,
        ) as u32)
            >> shift;
        let depth = t.call3(
            c.level_depth,
            u64::from(get::<u16>(block + 4)),
            u64::from(get::<u8>(block + 6)),
            level64,
        ) as u32;
        PlainLayout {
            vtable: &LAYOUT_VTABLE,
            computer: 0,
            tiled_row: row,
            level,
            subresource: level
                .wrapping_add(slice_index.wrapping_mul(u32::from(get::<u8>(block + 0xA)))),
            slice_index: 0,
            row,
            slice,
            rows,
            depth,
            bytes_per_element: bits >> 3,
            pad: 0,
            size: u64::from(slice) * u64::from(depth),
            slice_size: u64::from(slice),
            element: if shift != 0 {
                (2 * bits) & 0x1FFF_FFFE
            } else {
                bits >> 3
            },
        }
    };
    Box::leak(Box::new(layout)) as *mut PlainLayout as usize
}
