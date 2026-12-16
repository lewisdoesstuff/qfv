//! The methods whose arguments need more than the plain kinds: arrays with
//! their counts, structures that name objects, pipeline descriptions with
//! shader code, creations (a new object's id, and what the replay must make
//! the same: an allocation's address), releases, fences (the replay shifts
//! their values each loop) and the present (frame ends).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BUFFER_BARRIER, D3D12_GLOBAL_BARRIER, D3D12_TEXTURE_BARRIER, D3D12_VIEWPORT,
};

use super::super::args::{
    Arg, IidArg, Obj, Out, P, PN, Rx, Skip, U32, U64, arr_ptr, dec_arr, dec_objs, enc_arr, enc_objs,
};
use super::super::capture;
use super::super::format::{Dec, Enc, Short};
use super::super::replay::Ctx;
use super::*;
use crate::list::state as ls;
use crate::object::{HRESULT, Iid, This};

// ---- list methods with arrays ---------------------------------------------------

extern "system" fn viewports(this: This, count: u32, v: *const D3D12_VIEWPORT) {
    let Some(mut c) = capture::enter(this, L_VIEWPORTS) else {
        return ls::viewports(this, count, v);
    };
    c.e.u32(count);
    enc_arr(&mut c.e, v, count as usize);
    ls::viewports(this, count, v);
    capture::leave(c);
}

extern "system" fn scissors(this: This, count: u32, r: *const RECT) {
    let Some(mut c) = capture::enter(this, L_SCISSORS) else {
        return ls::scissors(this, count, r);
    };
    c.e.u32(count);
    enc_arr(&mut c.e, r, count as usize);
    ls::scissors(this, count, r);
    capture::leave(c);
}

extern "system" fn compute_constants(this: This, slot: u32, count: u32, v: *const u32, off: u32) {
    let Some(mut c) = capture::enter(this, L_COMPUTE_CONSTANTS) else {
        return ls::compute_constants(this, slot, count, v, off);
    };
    c.e.u32(slot).u32(count).u32(off);
    enc_arr(&mut c.e, v, count as usize);
    ls::compute_constants(this, slot, count, v, off);
    capture::leave(c);
}

extern "system" fn graphics_constants(this: This, slot: u32, count: u32, v: *const u32, off: u32) {
    let Some(mut c) = capture::enter(this, L_GRAPHICS_CONSTANTS) else {
        return ls::graphics_constants(this, slot, count, v, off);
    };
    c.e.u32(slot).u32(count).u32(off);
    enc_arr(&mut c.e, v, count as usize);
    ls::graphics_constants(this, slot, count, v, off);
    capture::leave(c);
}

extern "system" fn vertex_buffers(
    this: This,
    start: u32,
    count: u32,
    v: *const crate::draw::VertexView,
) {
    let Some(mut c) = capture::enter(this, L_VERTEX_BUFFERS) else {
        return ls::vertex_buffers(this, start, count, v);
    };
    c.e.u32(start).u32(count);
    enc_arr(&mut c.e, v, count as usize);
    ls::vertex_buffers(this, start, count, v);
    capture::leave(c);
}

extern "system" fn heaps(this: This, count: u32, h: *const This) {
    let Some(mut c) = capture::enter(this, L_HEAPS) else {
        return ls::heaps(this, count, h);
    };
    c.e.u32(count);
    enc_objs(&mut c.e, h, count as usize);
    ls::heaps(this, count, h);
    capture::leave(c);
}

extern "system" fn targets(this: This, count: u32, h: *const u64, one: i32, depth: *const u64) {
    let Some(mut c) = capture::enter(this, L_TARGETS) else {
        return ls::targets(this, count, h, one, depth);
    };
    let n = if one != 0 { 1 } else { count as usize };
    c.e.u32(count).i32(one);
    enc_arr(&mut c.e, h, n);
    P::<u64>::enc(&mut c.e, depth);
    ls::targets(this, count, h, one, depth);
    capture::leave(c);
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const crate::list::Rect,
) {
    let Some(mut c) = capture::enter(this, L_CLEAR_RTV) else {
        return crate::list::clear_rtv(this, handle, color, count, rects);
    };
    c.e.u64(handle);
    P::<[f32; 4]>::enc(&mut c.e, color);
    c.e.u32(count);
    enc_arr(&mut c.e, rects, count as usize);
    crate::list::clear_rtv(this, handle, color, count, rects);
    capture::leave(c);
}

extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const crate::list::Rect,
) {
    let Some(mut c) = capture::enter(this, L_CLEAR_DSV) else {
        return crate::list::clear_dsv(this, handle, flags, depth, stencil, count, rects);
    };
    c.e.u64(handle).u32(flags).f32(depth).u8(stencil).u32(count);
    enc_arr(&mut c.e, rects, count as usize);
    crate::list::clear_dsv(this, handle, flags, depth, stencil, count, rects);
    capture::leave(c);
}

/// A barrier: `(kind, flags, first, second, last)`; `first` is a resource,
/// and `second` too for an aliasing barrier (kind 1).
const BARRIER_BYTES: usize = 32;
const _: () = assert!(size_of::<crate::list::Barrier>() == BARRIER_BYTES);

extern "system" fn barrier(this: This, count: u32, b: *const crate::list::Barrier) -> u32 {
    let Some(mut c) = capture::enter(this, L_BARRIER) else {
        return crate::list::barrier(this, count, b);
    };
    c.e.u32(count);
    if b.is_null() {
        c.e.u8(0);
    } else {
        c.e.u8(1);
        for i in 0..count as usize {
            // SAFETY: the title passes `count` barriers.
            let raw: [u64; 4] = unsafe { b.add(i).cast::<[u64; 4]>().read_unaligned() };
            let kind = raw[0] as u32;
            c.e.u64(raw[0]).u32(capture::id_of(raw[1] as This));
            if kind == 1 {
                c.e.u32(capture::id_of(raw[2] as This));
            } else {
                c.e.u64(raw[2]);
            }
            c.e.u64(raw[3]);
        }
    }
    let r = crate::list::barrier(this, count, b);
    capture::leave(c);
    r
}

fn replay_barrier(this: This, d: &mut Dec<'_>, cx: &Ctx) -> Result<(), Short> {
    let count = d.u32()?;
    if d.u8()? == 0 {
        crate::list::barrier(this, count, std::ptr::null());
        return Ok(());
    }
    let mut v: Vec<[u64; 4]> = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let head = d.u64()?;
        let first = cx.obj(d.u32()?) as u64;
        let second = if head as u32 == 1 {
            cx.obj(d.u32()?) as u64
        } else {
            d.u64()?
        };
        v.push([head, first, second, d.u64()?]);
    }
    crate::list::barrier(this, count, v.as_ptr().cast());
    Ok(())
}

/// A copy location: the resource, then the rest as bytes.
const LOCATION_BYTES: usize = size_of::<crate::list::CopyLocation>();

fn enc_location(e: &mut Enc, l: *const crate::list::CopyLocation) {
    if l.is_null() {
        e.u8(0);
        return;
    }
    // SAFETY: the title passes a location; the resource leads it.
    let bytes = unsafe { std::slice::from_raw_parts(l.cast::<u8>(), LOCATION_BYTES) };
    let resource = u64::from_le_bytes(bytes[..8].try_into().expect("8"));
    e.u8(1)
        .u32(capture::id_of(resource as This))
        .raw(&bytes[8..]);
}

fn dec_location(d: &mut Dec<'_>, cx: &Ctx) -> Result<Option<Box<[u64; 8]>>, Short> {
    if d.u8()? == 0 {
        return Ok(None);
    }
    let resource = cx.obj(d.u32()?) as u64;
    let rest = d.take(LOCATION_BYTES - 8)?;
    let mut room = Box::new([0u64; 8]);
    room[0] = resource;
    // SAFETY: 64 bytes of room, the location's at most.
    unsafe {
        std::ptr::copy_nonoverlapping(
            rest.as_ptr(),
            room.as_mut_ptr().cast::<u8>().add(8),
            rest.len(),
        )
    };
    Ok(Some(room))
}

const _: () = assert!(LOCATION_BYTES <= 64);

fn loc_ptr(l: &Option<Box<[u64; 8]>>) -> *const crate::list::CopyLocation {
    l.as_deref().map_or(std::ptr::null(), |r| r.as_ptr().cast())
}

extern "system" fn copy_texture_region(
    this: This,
    dst: *const crate::list::CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const crate::list::CopyLocation,
    bx: *const [u32; 6],
) {
    let Some(mut c) = capture::enter(this, L_COPY_TEXTURE) else {
        return crate::list::copy_texture_region(this, dst, x, y, z, src, bx);
    };
    enc_location(&mut c.e, dst);
    c.e.u32(x).u32(y).u32(z);
    enc_location(&mut c.e, src);
    P::<[u32; 6]>::enc(&mut c.e, bx);
    crate::list::copy_texture_region(this, dst, x, y, z, src, bx);
    capture::leave(c);
}

#[allow(clippy::too_many_arguments)] // the method's own
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const crate::list::CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const crate::list::CopyLocation,
    bx: *const [u32; 6],
    flags: u32,
) {
    let Some(mut c) = capture::enter(this, L_COPY_TEXTURE_X) else {
        return crate::list::copy_texture_region_x(this, dst, x, y, z, src, bx, flags);
    };
    enc_location(&mut c.e, dst);
    c.e.u32(x).u32(y).u32(z);
    enc_location(&mut c.e, src);
    P::<[u32; 6]>::enc(&mut c.e, bx);
    c.e.u32(flags);
    crate::list::copy_texture_region_x(this, dst, x, y, z, src, bx, flags);
    capture::leave(c);
}

/// Enhanced barriers: groups `(type u32, count u32, barriers)`; the
/// resource in a texture barrier is at +24, in a buffer barrier at +16.
fn barrier_stride(kind: i32) -> Option<(usize, Option<usize>)> {
    match kind {
        0 => Some((size_of::<D3D12_GLOBAL_BARRIER>(), None)),
        1 => Some((size_of::<D3D12_TEXTURE_BARRIER>(), Some(24))),
        2 => Some((size_of::<D3D12_BUFFER_BARRIER>(), Some(16))),
        _ => None,
    }
}

extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    let Some(mut c) = capture::enter(this, L_BARRIER_GROUPS) else {
        return crate::list::barrier_groups(this, count, groups);
    };
    c.e.u32(count);
    if groups.is_null() {
        c.e.u8(0);
    } else {
        c.e.u8(1);
        for g in 0..count as usize {
            // SAFETY: the title passes `count` 16-byte groups.
            let (kind, num, ptr) = unsafe {
                let at = groups.add(g * 16);
                (
                    at.cast::<i32>().read_unaligned(),
                    at.add(4).cast::<u32>().read_unaligned(),
                    at.add(8).cast::<*const u8>().read_unaligned(),
                )
            };
            c.e.i32(kind).u32(num);
            match barrier_stride(kind) {
                Some((stride, res)) if !ptr.is_null() => {
                    // SAFETY: the group names `num` barriers of `stride` bytes.
                    let mut bytes =
                        unsafe { std::slice::from_raw_parts(ptr, stride * num as usize) }.to_vec();
                    if let Some(at) = res {
                        for i in 0..num as usize {
                            let o = i * stride + at;
                            let p = u64::from_le_bytes(bytes[o..o + 8].try_into().expect("8"));
                            let id = u64::from(capture::id_of(p as This));
                            bytes[o..o + 8].copy_from_slice(&id.to_le_bytes());
                        }
                    }
                    c.e.u8(1).bytes(&bytes);
                }
                _ => {
                    c.e.u8(0);
                }
            }
        }
    }
    crate::list::barrier_groups(this, count, groups);
    capture::leave(c);
}

fn replay_barrier_groups(this: This, d: &mut Dec<'_>, cx: &Ctx) -> Result<(), Short> {
    let count = d.u32()?;
    if d.u8()? == 0 {
        crate::list::barrier_groups(this, count, std::ptr::null());
        return Ok(());
    }
    let mut bufs: Vec<Vec<u64>> = Vec::with_capacity(count as usize);
    let mut groups: Vec<[u64; 2]> = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let kind = d.i32()?;
        let num = d.u32()?;
        let head = u64::from(kind as u32) | u64::from(num) << 32;
        if d.u8()? == 0 {
            groups.push([head, 0]);
            continue;
        }
        let bytes = d.bytes()?;
        let mut buf = vec![0u64; bytes.len().div_ceil(8)];
        // SAFETY: the room holds the bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.as_mut_ptr().cast(), bytes.len())
        };
        if let Some((stride, Some(at))) = barrier_stride(kind) {
            let b: &mut [u8] =
                // SAFETY: the buffer's bytes.
                unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast(), bytes.len()) };
            for i in 0..num as usize {
                let o = i * stride + at;
                if o + 8 > b.len() {
                    break;
                }
                let id = u64::from_le_bytes(b[o..o + 8].try_into().expect("8")) as u32;
                b[o..o + 8].copy_from_slice(&(cx.obj(id) as u64).to_le_bytes());
            }
        }
        groups.push([head, buf.as_ptr() as u64]);
        bufs.push(buf);
    }
    crate::list::barrier_groups(this, count, groups.as_ptr().cast());
    drop(bufs);
    Ok(())
}

extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let Some(mut c) = capture::enter(this, L_ALLOCATE_UPLOAD) else {
        return crate::list::allocate_upload(this, size, alignment);
    };
    c.e.u64(size).u64(alignment);
    let at = crate::list::allocate_upload(this, size, alignment);
    c.e.u64(at as u64);
    capture::leave(c);
    at
}

fn replay_allocate_upload(this: This, d: &mut Dec<'_>, cx: &Ctx) -> Result<(), Short> {
    let (size, alignment, at) = (d.u64()?, d.u64()?, d.u64()?);
    cx.force_alloc(at);
    let got = crate::list::allocate_upload(this, size, alignment) as u64;
    cx.forced_result(at, got, "allocate_upload");
    Ok(())
}

// ---- ray tracing -------------------------------------------------------------------

/// A list's ray-tracing operation (`vkrt::record_op`), recorded as a list
/// call.
pub(crate) fn rt_op(list: This, op: &crate::vkrt::VkRtOp) {
    let Some(mut c) = capture::enter(list, L_RT_OP) else {
        return;
    };
    enc_rt_op(&mut c.e, op);
    capture::leave(c);
}

fn enc_rt_op(e: &mut Enc, op: &crate::vkrt::VkRtOp) {
    use crate::vkrt::{OwnedGeometry, VkRtOp};
    match op {
        VkRtOp::Copy { dest, src, mode } => {
            e.u8(0).u64(*dest).u64(*src).u32(*mode);
        }
        VkRtOp::Build(builds) => {
            e.u8(1).var(builds.len() as u64);
            for b in builds {
                e.u64(b.dest_va)
                    .u64(b.source_va)
                    .u8(u8::from(b.is_tlas) | u8::from(b.is_rehydrate) << 1)
                    .u32(b.flags)
                    .u32(b.num_descs)
                    .u64(b.instance_descs_va);
                e.var(b.geometries.len() as u64);
                for g in &b.geometries {
                    match *g {
                        OwnedGeometry::Triangles {
                            flags,
                            transform3x4,
                            index_format,
                            vertex_format,
                            index_count,
                            vertex_count,
                            index_buffer,
                            vertex_buffer,
                            vertex_stride,
                        } => {
                            e.u8(0)
                                .u32(flags)
                                .u64(transform3x4)
                                .u32(index_format)
                                .u32(vertex_format)
                                .u32(index_count)
                                .u32(vertex_count)
                                .u64(index_buffer)
                                .u64(vertex_buffer)
                                .u64(vertex_stride);
                        }
                        OwnedGeometry::Aabbs {
                            flags,
                            count,
                            start_address,
                            stride,
                        } => {
                            e.u8(1).u32(flags).u64(count).u64(start_address).u64(stride);
                        }
                    }
                }
                e.var(b.postbuild.len() as u64);
                for &(dest, kind) in &b.postbuild {
                    e.u64(dest).u32(kind);
                }
            }
        }
    }
}

fn dec_rt_op(d: &mut Dec<'_>, cx: &dyn Rx) -> Result<crate::vkrt::VkRtOp, Short> {
    use crate::vkrt::{OwnedBuild, OwnedGeometry, VkRtOp};
    if d.u8()? == 0 {
        return Ok(VkRtOp::Copy {
            dest: cx.addr(d.u64()?),
            src: cx.addr(d.u64()?),
            mode: d.u32()?,
        });
    }
    let n = d.var()? as usize;
    let mut builds = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        let dest_va = cx.addr(d.u64()?);
        let source_va = cx.addr(d.u64()?);
        let bits = d.u8()?;
        let flags = d.u32()?;
        let num_descs = d.u32()?;
        let instance_descs_va = cx.addr(d.u64()?);
        let ng = d.var()? as usize;
        let mut geometries = Vec::with_capacity(ng.min(1 << 16));
        for _ in 0..ng {
            geometries.push(if d.u8()? == 0 {
                OwnedGeometry::Triangles {
                    flags: d.u32()?,
                    transform3x4: d.u64()?,
                    index_format: d.u32()?,
                    vertex_format: d.u32()?,
                    index_count: d.u32()?,
                    vertex_count: d.u32()?,
                    index_buffer: d.u64()?,
                    vertex_buffer: d.u64()?,
                    vertex_stride: d.u64()?,
                }
            } else {
                OwnedGeometry::Aabbs {
                    flags: d.u32()?,
                    count: d.u64()?,
                    start_address: d.u64()?,
                    stride: d.u64()?,
                }
            });
        }
        let np = d.var()? as usize;
        let mut postbuild = Vec::with_capacity(np.min(1024));
        for _ in 0..np {
            postbuild.push((cx.addr(d.u64()?), d.u32()?));
        }
        builds.push(OwnedBuild {
            dest_va,
            source_va,
            is_tlas: bits & 1 != 0,
            is_rehydrate: bits & 2 != 0,
            flags,
            num_descs,
            instance_descs_va,
            geometries,
            postbuild,
            // Read at the title's build call (`bvh_mem::span_at`); a replay
            // has no title arena.
            span: 0,
        });
    }
    Ok(VkRtOp::Build(builds))
}

// ---- queues and fences -------------------------------------------------------------

extern "system" fn execute(this: This, count: u32, lists: *const This) {
    let Some(mut c) = capture::enter(this, Q_EXECUTE) else {
        return crate::queue::execute(this, count, lists);
    };
    c.e.u32(count);
    enc_objs(&mut c.e, lists, count as usize);
    crate::queue::execute(this, count, lists);
    capture::leave(c);
}

extern "system" fn execute_x(this: This, count: u32, lists: *const This, token: u64, flags: u32) {
    let Some(mut c) = capture::enter(this, Q_EXECUTE_X) else {
        return crate::queue::execute_x(this, count, lists, token, flags);
    };
    c.e.u32(count);
    enc_objs(&mut c.e, lists, count as usize);
    c.e.u64(token).u32(flags);
    crate::queue::execute_x(this, count, lists, token, flags);
    capture::leave(c);
}

extern "system" fn queue_signal(this: This, fence: This, value: u64) -> HRESULT {
    let Some(mut c) = capture::enter(this, Q_SIGNAL) else {
        return crate::queue::signal(this, fence, value);
    };
    Obj::enc(&mut c.e, fence);
    c.e.u64(value);
    let hr = crate::queue::signal(this, fence, value);
    capture::leave(c);
    hr
}

extern "system" fn queue_signal2(
    this: This,
    fence: This,
    value: u64,
    bottom: *const u8,
    top: *const u8,
) -> HRESULT {
    let Some(mut c) = capture::enter(this, Q_SIGNAL2) else {
        return crate::queue::signal2_x(this, fence, value, bottom, top);
    };
    Obj::enc(&mut c.e, fence);
    c.e.u64(value);
    let hr = crate::queue::signal2_x(this, fence, value, bottom, top);
    capture::leave(c);
    hr
}

extern "system" fn queue_wait(this: This, fence: This, value: u64) -> HRESULT {
    let Some(mut c) = capture::enter(this, Q_WAIT) else {
        return crate::queue::wait(this, fence, value);
    };
    Obj::enc(&mut c.e, fence);
    c.e.u64(value);
    let hr = crate::queue::wait(this, fence, value);
    capture::leave(c);
    hr
}

extern "system" fn fence_signal(this: This, value: u64) -> HRESULT {
    let Some(mut c) = capture::enter(this, F_SIGNAL) else {
        return crate::fence::signal(this, value);
    };
    c.e.u64(value);
    let hr = crate::fence::signal(this, value);
    capture::leave(c);
    hr
}

extern "system" fn fence_set_event(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let Some(mut c) = capture::enter(this, F_SET_EVENT) else {
        return crate::fence::set_event_on_completion(this, value, event);
    };
    c.e.u64(value).u8(u8::from(event.is_null()));
    let hr = crate::fence::set_event_on_completion(this, value, event);
    capture::leave(c);
    hr
}

/// A present plane: `(token, count, resources)`.
extern "system" fn present(
    this: This,
    planes: u32,
    p: *const crate::queue::Plane,
    x: *const u8,
) -> HRESULT {
    let Some(mut c) = capture::enter(this, Q_PRESENT) else {
        return crate::queue::present(this, planes, p, x);
    };
    c.e.u32(planes);
    let stride = size_of::<crate::queue::Plane>();
    for i in 0..if p.is_null() { 0 } else { planes as usize } {
        // SAFETY: the title passes `planes` `D3D12XBOX_PRESENT_PLANE_PARAMETERS` (0x48 bytes each).
        let (token, count, res) = unsafe {
            let at = p.cast::<u8>().add(i * stride);
            (
                at.cast::<u64>().read_unaligned(),
                at.add(8).cast::<u32>().read_unaligned(),
                at.add(16).cast::<*const This>().read_unaligned(),
            )
        };
        c.e.u64(token).u32(count);
        enc_objs(&mut c.e, res, count as usize);
    }
    capture::present(c.seq);
    let hr = crate::queue::present(this, planes, p, x);
    capture::after_present(c);
    hr
}

fn replay_present(this: This, d: &mut Dec<'_>, cx: &Ctx) -> Result<(), Short> {
    let planes = d.u32()?;
    let mut res: Vec<Option<Vec<This>>> = Vec::with_capacity(planes as usize);
    let mut heads: Vec<(u64, u32)> = Vec::with_capacity(planes as usize);
    for _ in 0..planes {
        let token = d.u64()?;
        let count = d.u32()?;
        heads.push((token, count));
        res.push(dec_objs(d, cx)?);
    }
    let mut raw: Vec<[u64; 9]> = Vec::with_capacity(planes as usize);
    debug_assert_eq!(size_of::<[u64; 9]>(), size_of::<crate::queue::Plane>());
    for (i, &(token, count)) in heads.iter().enumerate() {
        let mut slot = [0u64; 9];
        slot[0] = token;
        slot[1] = u64::from(count);
        slot[2] = arr_ptr(&res[i]) as u64;
        raw.push(slot);
    }
    crate::queue::present(
        this,
        planes,
        if planes == 0 {
            std::ptr::null()
        } else {
            raw.as_ptr().cast()
        },
        std::ptr::null(),
    );
    Ok(())
}

/// Page batches: `(destination, count, ranges)`, ranges 12 bytes each.
extern "system" fn copy_pages(
    this: This,
    count: u32,
    batches: *const crate::queue::PageBatch,
    pool: u64,
    pool_pages: u32,
    flags: u32,
) -> HRESULT {
    let Some(mut c) = capture::enter(this, Q_COPY_PAGES) else {
        return crate::queue::copy_page_mappings(this, count, batches, pool, pool_pages, flags);
    };
    c.e.u32(count).u64(pool).u32(pool_pages).u32(flags);
    for i in 0..if batches.is_null() { 0 } else { count as usize } {
        // SAFETY: the title passes `count` batches of 24 bytes.
        let (dest, n, ranges) = unsafe {
            let at = batches.cast::<u8>().add(i * 24);
            (
                at.cast::<u64>().read_unaligned(),
                at.add(8).cast::<u32>().read_unaligned(),
                at.add(16).cast::<*const [u32; 3]>().read_unaligned(),
            )
        };
        c.e.u64(dest).u32(n);
        enc_arr(&mut c.e, ranges, n as usize);
    }
    let hr = crate::queue::copy_page_mappings(this, count, batches, pool, pool_pages, flags);
    capture::leave(c);
    hr
}

fn replay_copy_pages(this: This, d: &mut Dec<'_>, cx: &Ctx) -> Result<(), Short> {
    let (count, pool, pool_pages, flags) = (d.u32()?, cx.addr(d.u64()?), d.u32()?, d.u32()?);
    let mut ranges: Vec<Option<Vec<[u32; 3]>>> = Vec::with_capacity(count as usize);
    let mut heads = Vec::with_capacity(count as usize);
    for _ in 0..count {
        heads.push((cx.addr(d.u64()?), d.u32()?));
        ranges.push(dec_arr::<[u32; 3]>(d)?);
    }
    let raw: Vec<[u64; 3]> = heads
        .iter()
        .zip(&ranges)
        .map(|(&(dest, n), r)| [dest, u64::from(n), arr_ptr(r) as u64])
        .collect();
    crate::queue::copy_page_mappings(this, count, raw.as_ptr().cast(), pool, pool_pages, flags);
    Ok(())
}

// ---- pipelines -------------------------------------------------------------------

/// Shader containers already in the trace or in the cache's containers
/// directory (each written once).
static BLOBS: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
static BLOB_COUNTS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The 16-digit hash the cache names a container by.
pub(crate) fn container_hash(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex()[..16].to_owned()
}

/// Where the cache keeps containers by hash (`victory warm`'s).
pub(crate) fn containers_dir() -> Option<std::path::PathBuf> {
    crate::pipeline::cache_dir::dir().map(|d| d.join("containers"))
}

/// A stage's code: its hash, and the container in the trace if the cache
/// doesn't hold it.
fn enc_code(e: &mut Enc, code: *const u8, size: usize) {
    if code.is_null() || size == 0 {
        e.u8(0);
        return;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    let bytes = unsafe { std::slice::from_raw_parts(code, size) };
    let hash = container_hash(bytes);
    e.u8(1).str(&hash);
    let mut seen = BLOBS.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(Default::default);
    if seen.insert(hash.clone()) {
        let cached = containers_dir().is_some_and(|d| d.join(format!("{hash}.cdxil")).exists());
        if cached {
            BLOB_COUNTS[0].fetch_add(1, Relaxed);
        } else {
            BLOB_COUNTS[1].fetch_add(1, Relaxed);
            let mut b = Enc::new();
            b.str(&hash).bytes(bytes);
            capture::send_or_keep_blob(b.0);
        }
    }
}

/// A stage's code back: the container (kept alive by `keep`).
fn dec_code(
    d: &mut Dec<'_>,
    cx: &Ctx,
    keep: &mut Vec<Arc<Vec<u8>>>,
) -> Result<crate::pipeline::Bytecode, Short> {
    if d.u8()? == 0 {
        return Ok(crate::pipeline::Bytecode {
            code: std::ptr::null(),
            size: 0,
        });
    }
    let hash = d.str()?;
    match cx.container(hash) {
        Some(c) => {
            let b = crate::pipeline::Bytecode {
                code: c.as_ptr(),
                size: c.len(),
            };
            keep.push(c);
            Ok(b)
        }
        None => {
            cx.missing_container(hash);
            Ok(crate::pipeline::Bytecode {
                code: std::ptr::null(),
                size: 0,
            })
        }
    }
}

extern "system" fn create_graphics(
    this: This,
    desc: *const crate::pipeline::GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let Some(mut c) = capture::enter(this, D_CREATE_GRAPHICS) else {
        return crate::pipeline::create_graphics(this, desc, iid, out);
    };
    // SAFETY: the title passes a description or null.
    match unsafe { desc.as_ref() } {
        None => {
            c.e.u8(0);
        }
        Some(h) => {
            c.e.u8(1).u32(capture::id_of(h.root));
            for s in &h.stages {
                enc_code(&mut c.e, s.code, s.size);
            }
        }
    }
    IidArg::enc(&mut c.e, iid);
    let hr = crate::pipeline::create_graphics(this, desc, iid, out);
    finish_create(c, hr, out);
    hr
}

extern "system" fn create_compute(
    this: This,
    desc: *const crate::pipeline::ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let Some(mut c) = capture::enter(this, D_CREATE_COMPUTE) else {
        return crate::pipeline::create_compute(this, desc, iid, out);
    };
    enc_compute(&mut c.e, desc);
    IidArg::enc(&mut c.e, iid);
    let hr = crate::pipeline::create_compute(this, desc, iid, out);
    finish_create(c, hr, out);
    hr
}

extern "system" fn create_compute_x(
    this: This,
    desc: *const crate::pipeline::ComputeHead,
    ext: u32,
    extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let Some(mut c) = capture::enter(this, D_CREATE_COMPUTE_X) else {
        return crate::pipeline::create_compute_x(this, desc, ext, extended, iid, out);
    };
    enc_compute(&mut c.e, desc);
    IidArg::enc(&mut c.e, iid);
    let hr = crate::pipeline::create_compute_x(this, desc, ext, extended, iid, out);
    finish_create(c, hr, out);
    hr
}

fn enc_compute(e: &mut Enc, desc: *const crate::pipeline::ComputeHead) {
    // SAFETY: the title passes a description or null.
    match unsafe { desc.as_ref() } {
        None => {
            e.u8(0);
        }
        Some(h) => {
            e.u8(1).u32(capture::id_of(h.root));
            enc_code(e, h.stage.code, h.stage.size);
        }
    }
}

/// Stream fix-ups: what the replay writes over the stream's bytes.
const F_END: u8 = 0;
const F_ROOT: u8 = 1;
const F_SHADER: u8 = 2;
const F_INPUTS: u8 = 3;
const F_ZERO: u8 = 4;

extern "system" fn create_stream(
    this: This,
    desc: *const crate::pipeline::StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let Some(mut c) = capture::enter(this, D_CREATE_STREAM) else {
        return crate::pipeline::create_stream(this, desc, iid, out);
    };
    // SAFETY: the title passes a description or null.
    match unsafe { desc.as_ref() } {
        Some(s) if !s.stream.is_null() => {
            // SAFETY: `size` bytes of subobjects.
            let bytes = unsafe { std::slice::from_raw_parts(s.stream, s.size) };
            c.e.u8(1).bytes(bytes);
            let mut at = 0;
            while at + 8 <= s.size {
                let kind = u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4"));
                let Some((len, stage)) = crate::pipeline::subobject(kind) else {
                    break;
                };
                if at + len > s.size {
                    break;
                }
                let ptr_at =
                    |o: usize| u64::from_le_bytes(bytes[at + o..at + o + 8].try_into().expect("8"));
                if stage.is_some() {
                    c.e.u8(F_SHADER).var(at as u64);
                    let size = ptr_at(16) as usize;
                    enc_code(&mut c.e, ptr_at(8) as *const u8, size);
                } else {
                    match kind {
                        0 => {
                            c.e.u8(F_ROOT)
                                .var(at as u64)
                                .u32(capture::id_of(ptr_at(8) as This));
                        }
                        12 => {
                            let (descs, n) = (ptr_at(8) as *const u8, ptr_at(16) as u32 as usize);
                            c.e.u8(F_INPUTS).var(at as u64);
                            if descs.is_null() {
                                c.e.var(0);
                            } else {
                                c.e.var(n as u64);
                                for i in 0..n {
                                    // SAFETY: the layout names `n` elements of 32
                                    // bytes; each name is a C string.
                                    unsafe {
                                        let el = descs.add(i * 32);
                                        let name =
                                            el.cast::<*const std::ffi::c_char>().read_unaligned();
                                        let name = if name.is_null() {
                                            &[][..]
                                        } else {
                                            std::ffi::CStr::from_ptr(name).to_bytes()
                                        };
                                        c.e.bytes(name)
                                            .raw(std::slice::from_raw_parts(el.add(8), 24));
                                    }
                                }
                            }
                        }
                        7 | 19 | 22 => {
                            c.e.u8(F_ZERO).var(at as u64).var(len as u64);
                        }
                        _ => {}
                    }
                }
                at += len;
            }
            c.e.u8(F_END);
        }
        _ => {
            c.e.u8(0);
        }
    }
    IidArg::enc(&mut c.e, iid);
    let hr = crate::pipeline::create_stream(this, desc, iid, out);
    finish_create(c, hr, out);
    hr
}

fn replay_stream(this: This, d: &mut Dec<'_>, cx: &Ctx) -> Result<(HRESULT, This), Short> {
    let mut keep: Vec<Arc<Vec<u8>>> = Vec::new();
    let mut names: Vec<Vec<u8>> = Vec::new();
    let mut elements: Vec<Vec<[u64; 4]>> = Vec::new();
    let mut stream: Vec<u64> = Vec::new();
    let mut size = 0usize;
    let has = d.u8()? != 0;
    if has {
        let bytes = d.bytes()?;
        size = bytes.len();
        stream = vec![0u64; size.div_ceil(8)];
        // SAFETY: the room holds the bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), stream.as_mut_ptr().cast(), size) };
        let base = stream.as_mut_ptr().cast::<u8>();
        loop {
            let f = d.u8()?;
            if f == F_END {
                break;
            }
            let at = d.var()? as usize;
            // SAFETY: fix-ups lie inside the stream (the capture walked it).
            unsafe {
                match f {
                    F_ROOT => base
                        .add(at + 8)
                        .cast::<u64>()
                        .write_unaligned(cx.obj(d.u32()?) as u64),
                    F_SHADER => {
                        let b = dec_code(d, cx, &mut keep)?;
                        base.add(at + 8)
                            .cast::<u64>()
                            .write_unaligned(b.code as u64);
                        base.add(at + 16)
                            .cast::<u64>()
                            .write_unaligned(b.size as u64);
                    }
                    F_INPUTS => {
                        let n = d.var()? as usize;
                        let mut els: Vec<[u64; 4]> = Vec::with_capacity(n);
                        for _ in 0..n {
                            let mut name = d.bytes()?.to_vec();
                            name.push(0);
                            let rest = d.take(24)?;
                            let mut el = [0u64; 4];
                            std::ptr::copy_nonoverlapping(
                                rest.as_ptr(),
                                el.as_mut_ptr().cast::<u8>().add(8),
                                24,
                            );
                            el[0] = name.as_ptr() as u64;
                            names.push(name);
                            els.push(el);
                        }
                        base.add(at + 8).cast::<u64>().write_unaligned(if n == 0 {
                            0
                        } else {
                            els.as_ptr() as u64
                        });
                        base.add(at + 16).cast::<u32>().write_unaligned(n as u32);
                        elements.push(els);
                    }
                    F_ZERO => {
                        let len = d.var()? as usize;
                        std::ptr::write_bytes(base.add(at + 8), 0, len.saturating_sub(8));
                    }
                    _ => return Err(Short),
                }
            }
        }
    }
    let mut iid = IidArg::dec(d, cx)?;
    let desc = crate::pipeline::StreamDesc {
        size,
        stream: stream.as_ptr().cast(),
    };
    let mut made: This = std::ptr::null();
    let hr = crate::pipeline::create_stream(
        this,
        if has { &desc } else { std::ptr::null() },
        IidArg::get(&mut iid),
        &mut made,
    );
    drop((keep, names, elements));
    Ok((hr, made))
}

// ---- other creations -----------------------------------------------------------

/// A creation call's end: the new object's id and what the replay needs of
/// it (see [`extra`]).
fn finish_create(c: capture::Call, hr: HRESULT, out: *mut This) {
    let method = c.method;
    // SAFETY: `out` is the title's room for the object (null: none asked).
    let made = if out.is_null() {
        std::ptr::null()
    } else {
        unsafe { *out }
    };
    capture::created(c, hr >= 0, made, |e, o| extra(method, e, o));
}

/// What a creation's record keeps after the new id: the address the
/// replay must give the object's memory, or the address of ours the title
/// may name (mapped by the replay).
fn extra(method: u16, e: &mut Enc, o: This) {
    match method {
        D_CREATE_COMMITTED | D_CREATE_COMMITTED3 => {
            e.u64(crate::resource::gpu_address(o));
        }
        D_CREATE_HEAP => {
            e.u64(crate::resource::heap_address(o));
        }
        D_CREATE_DESC_HEAP => {
            let (start, len) = crate::descriptor::heap_range(o);
            e.u64(start).u64(len);
        }
        D_CREATE_FENCE => {
            let at = crate::fence::gpu_address(o);
            e.u64(at);
            capture::note_counter(at, true);
        }
        _ => {}
    }
}

macro_rules! create {
    ($( $id:ident $name:ident = $($path:ident)::+ ( $( $arg:ident : $kind:ty ),* ; $iid:ident, $out:ident ) ; )*) => {
        $(
            extern "system" fn $name(this: This $(, $arg: <$kind as Arg>::T)*, $iid: *const Iid, $out: *mut This) -> HRESULT {
                let Some(mut c) = capture::enter(this, $id) else {
                    return $($path)::+(this $(, $arg)*, $iid, $out);
                };
                $( <$kind as Arg>::enc(&mut c.e, $arg); )*
                IidArg::enc(&mut c.e, $iid);
                let hr = $($path)::+(this $(, $arg)*, $iid, $out);
                finish_create(c, hr, $out);
                hr
            }
        )*

        const CREATE: &[(u16, *const (), *const ())] = &[
            $( ($id, $($path)::+ as *const (), $name as *const ()), )*
        ];

        fn replay_create(id: u16, this: This, d: &mut Dec<'_>, cx: &Ctx) -> Option<Result<(HRESULT, This), Short>> {
            match id {
                $(
                    $id => Some((|| -> Result<(HRESULT, This), Short> {
                        $( #[allow(unused_mut)] let mut $arg = <$kind as Arg>::dec(d, cx)?; )*
                        let mut $iid = IidArg::dec(d, cx)?;
                        let mut $out = Out::dec(d, cx)?;
                        // The forced address (memory the replay must give
                        // back as the capture had it) lies after the id.
                        let peek = d.clone();
                        before_create($id, peek, cx);
                        let hr = $($path)::+(this $(, <$kind as Arg>::get(&mut $arg))*, IidArg::get(&mut $iid), Out::get(&mut $out));
                        Ok((hr, *$out))
                    })()),
                )*
                _ => None,
            }
        }
    };
}

create! {
    D_CREATE_QUEUE create_queue = crate::queue::create(desc: P<crate::queue::QueueDesc>; iid, out);
    D_CREATE_QUEUE_X create_queue_x = crate::queue::create_x(desc: P<crate::queue::QueueDescX>; iid, out);
    D_CREATE_ALLOCATOR create_allocator = crate::list::create_allocator(kind: U32; iid, out);
    D_CREATE_LIST create_list = crate::list::create_list(nodes: U32, kind: U32, allocator: Obj, pipeline: Obj; iid, out);
    D_CREATE_LIST_X create_list_x = crate::list::create_list_x(desc: P<crate::list::ListDesc>, allocator: Obj, pipeline: Obj; iid, out);
    D_CREATE_DESC_HEAP create_desc_heap = crate::descriptor::create_heap(desc: PN<crate::descriptor::HeapDesc, 32>; iid, out);
    D_CREATE_COMMITTED create_committed = crate::resource::create_committed(heap: P<crate::resource::HeapProperties>, heap_flags: U32, desc: P<crate::resource::ResourceDesc>, state: U32, clear: PN<c_void, 20>; iid, out);
    D_CREATE_COMMITTED3 create_committed3 = crate::resource::create_committed3(heap: P<crate::resource::HeapProperties>, heap_flags: U32, desc: P<crate::resource::ResourceDesc>, layout: U32, clear: PN<c_void, 20>, protected: Skip<This>, castable_count: Skip<u32>, castable: Skip<*const u32>; iid, out);
    D_CREATE_HEAP create_heap = crate::resource::create_heap(desc: P<crate::resource::HeapDesc>; iid, out);
    D_CREATE_PLACED create_placed = crate::resource::create_placed(heap: Obj, offset: U64, desc: P<crate::resource::ResourceDesc>, state: U32, clear: PN<c_void, 20>; iid, out);
    D_CREATE_AT_ADDRESS create_at_address = crate::resource::create_at_address(address: U64, desc: P<crate::resource::ResourceDesc>, layout: U32, clear: PN<c_void, 20>; iid, out);
    D_CREATE_FENCE create_fence = crate::fence::create(initial: U64, flags: U32; iid, out);
    D_CREATE_QUERY_HEAP create_query_heap = crate::query::create(desc: P<crate::query::Desc>; iid, out);
}

/// Before a creation the replay runs again: the address its memory must
/// have (the title's allocator's, or the vk heap's), forced.
fn before_create(id: u16, mut peek: Dec<'_>, cx: &Ctx) {
    if matches!(id, D_CREATE_COMMITTED | D_CREATE_COMMITTED3 | D_CREATE_HEAP) {
        let _new = peek.u32();
        if let Ok(at) = peek.u64() {
            cx.force_alloc(at);
        }
    }
}

/// After a creation the replay ran: the new id, and the addresses of ours
/// the title may name mapped to the replay's.
fn after_create(id: u16, made: This, d: &mut Dec<'_>, cx: &Ctx) -> Result<(), Short> {
    let new = d.u32()?;
    match id {
        D_CREATE_COMMITTED | D_CREATE_COMMITTED3 if !made.is_null() => {
            let at = d.u64()?;
            cx.forced_result(at, crate::resource::gpu_address(made), "committed resource");
        }
        D_CREATE_HEAP if !made.is_null() => {
            let at = d.u64()?;
            cx.forced_result(at, crate::resource::heap_address(made), "heap");
        }
        D_CREATE_DESC_HEAP if !made.is_null() => {
            let (start, len) = (d.u64()?, d.u64()?);
            let (now, _) = crate::descriptor::heap_range(made);
            cx.map_range(start, len, now);
        }
        D_CREATE_FENCE if !made.is_null() => {
            let at = d.u64()?;
            cx.map_range(at, 8, crate::fence::gpu_address(made));
            cx.note_fence(at, new);
        }
        _ => {}
    }
    if made.is_null() {
        cx.not_made(id, new);
    } else {
        cx.bind(new, made);
        super::super::replay::note_created(new);
    }
    Ok(())
}

extern "system" fn create_root(
    this: This,
    nodes: u32,
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let Some(mut c) = capture::enter(this, D_CREATE_ROOT) else {
        return crate::root::create(this, nodes, blob, size, iid, out);
    };
    c.e.u32(nodes);
    enc_arr(&mut c.e, blob, size);
    IidArg::enc(&mut c.e, iid);
    let hr = crate::root::create(this, nodes, blob, size, iid, out);
    finish_create(c, hr, out);
    hr
}

extern "system" fn create_signature(
    this: This,
    desc: *const crate::signature::Desc,
    root: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let Some(mut c) = capture::enter(this, D_CREATE_SIGNATURE) else {
        return crate::signature::create(this, desc, root, iid, out);
    };
    if desc.is_null() {
        c.e.u8(0);
    } else {
        // SAFETY: `(stride, count, arguments, nodes)`, 24 bytes.
        let (stride, count, args, nodes) = unsafe {
            let at = desc.cast::<u8>();
            (
                at.cast::<u32>().read_unaligned(),
                at.add(4).cast::<u32>().read_unaligned(),
                at.add(8).cast::<*const [u32; 4]>().read_unaligned(),
                at.add(16).cast::<u32>().read_unaligned(),
            )
        };
        c.e.u8(1).u32(stride).u32(count).u32(nodes);
        enc_arr(&mut c.e, args, count as usize);
    }
    Obj::enc(&mut c.e, root);
    IidArg::enc(&mut c.e, iid);
    let hr = crate::signature::create(this, desc, root, iid, out);
    finish_create(c, hr, out);
    hr
}

#[allow(clippy::too_many_arguments)] // the method's own
extern "system" fn copy_descriptors(
    this: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(mut c) = capture::enter(this, D_COPY_DESCRIPTORS) else {
        return crate::descriptor::copy(
            this, dst_ranges, dst_starts, dst_sizes, src_ranges, src_starts, src_sizes, kind,
        );
    };
    c.e.u32(dst_ranges);
    enc_arr(&mut c.e, dst_starts, dst_ranges as usize);
    enc_arr(&mut c.e, dst_sizes, dst_ranges as usize);
    c.e.u32(src_ranges);
    enc_arr(&mut c.e, src_starts, src_ranges as usize);
    enc_arr(&mut c.e, src_sizes, src_ranges as usize);
    c.e.u32(kind);
    crate::descriptor::copy(
        this, dst_ranges, dst_starts, dst_sizes, src_ranges, src_starts, src_sizes, kind,
    );
    capture::leave(c);
}

fn replay_copy_descriptors(this: This, d: &mut Dec<'_>, cx: &Ctx) -> Result<(), Short> {
    let dst_ranges = d.u32()?;
    let dst_starts = dec_arr::<u64>(d)?.map(|v| v.into_iter().map(|a| cx.addr(a)).collect());
    let dst_sizes = dec_arr::<u32>(d)?;
    let src_ranges = d.u32()?;
    let src_starts = dec_arr::<u64>(d)?.map(|v| v.into_iter().map(|a| cx.addr(a)).collect());
    let src_sizes = dec_arr::<u32>(d)?;
    let kind = d.u32()?;
    crate::descriptor::copy(
        this,
        dst_ranges,
        arr_ptr(&dst_starts),
        arr_ptr(&dst_sizes),
        src_ranges,
        arr_ptr(&src_starts),
        arr_ptr(&src_sizes),
        kind,
    );
    Ok(())
}

// ---- releases --------------------------------------------------------------------

macro_rules! release {
    ($( $id:ident $name:ident = $($path:ident)::+ ; )*) => {
        $(
            extern "system" fn $name(this: This) -> u32 {
                let Some(c) = capture::enter(this, $id) else {
                    return $($path)::+(this);
                };
                let n = $($path)::+(this);
                capture::released(c, n);
                n
            }
        )*
        const RELEASE: &[(u16, *const (), *const ())] = &[
            $( ($id, $($path)::+ as *const (), $name as *const ()), )*
        ];
        fn release_fn(id: u16) -> Option<extern "system" fn(This) -> u32> {
            match id {
                $( $id => Some($($path)::+), )*
                _ => None,
            }
        }
    };
}

release! {
    L_RELEASE list_release = crate::list::list_release;
    A_RELEASE allocator_release = crate::list::allocator_release;
    Q_RELEASE queue_release = crate::queue::release;
    F_RELEASE fence_release = crate::fence::release;
    R_RELEASE resource_release = crate::resource::resource_release;
    H_RELEASE heap_release = crate::resource::heap_release;
    DH_RELEASE desc_heap_release = crate::descriptor::release;
    P_RELEASE pipeline_release = crate::pipeline::release;
    RS_RELEASE root_release = crate::root::release;
    CS_RELEASE signature_release = crate::signature::release;
    QH_RELEASE query_heap_release = crate::query::release;
}

// ---- tables and the replay ------------------------------------------------------------

/// The custom methods: (the method, its shim).
pub(crate) const SHIMS: &[(*const (), *const ())] = &[
    (ls::viewports as *const (), viewports as *const ()),
    (ls::scissors as *const (), scissors as *const ()),
    (
        ls::compute_constants as *const (),
        compute_constants as *const (),
    ),
    (
        ls::graphics_constants as *const (),
        graphics_constants as *const (),
    ),
    (ls::vertex_buffers as *const (), vertex_buffers as *const ()),
    (ls::heaps as *const (), heaps as *const ()),
    (ls::targets as *const (), targets as *const ()),
    (crate::list::clear_rtv as *const (), clear_rtv as *const ()),
    (crate::list::clear_dsv as *const (), clear_dsv as *const ()),
    (crate::list::barrier as *const (), barrier as *const ()),
    (
        crate::list::copy_texture_region as *const (),
        copy_texture_region as *const (),
    ),
    (
        crate::list::copy_texture_region_x as *const (),
        copy_texture_region_x as *const (),
    ),
    (
        crate::list::barrier_groups as *const (),
        barrier_groups as *const (),
    ),
    (
        crate::list::allocate_upload as *const (),
        allocate_upload as *const (),
    ),
    (crate::queue::execute as *const (), execute as *const ()),
    (crate::queue::execute_x as *const (), execute_x as *const ()),
    (crate::queue::signal as *const (), queue_signal as *const ()),
    (
        crate::queue::signal2_x as *const (),
        queue_signal2 as *const (),
    ),
    (crate::queue::wait as *const (), queue_wait as *const ()),
    (crate::queue::present as *const (), present as *const ()),
    (
        crate::queue::copy_page_mappings as *const (),
        copy_pages as *const (),
    ),
    (crate::fence::signal as *const (), fence_signal as *const ()),
    (
        crate::fence::set_event_on_completion as *const (),
        fence_set_event as *const (),
    ),
    (
        crate::pipeline::create_graphics as *const (),
        create_graphics as *const (),
    ),
    (
        crate::pipeline::create_compute as *const (),
        create_compute as *const (),
    ),
    (
        crate::pipeline::create_compute_x as *const (),
        create_compute_x as *const (),
    ),
    (
        crate::pipeline::create_stream as *const (),
        create_stream as *const (),
    ),
    (crate::root::create as *const (), create_root as *const ()),
    (
        crate::signature::create as *const (),
        create_signature as *const (),
    ),
    (
        crate::descriptor::copy as *const (),
        copy_descriptors as *const (),
    ),
];

/// Every custom shim, the creations' and releases' with them.
pub(crate) fn all_shims() -> impl Iterator<Item = (*const (), *const ())> {
    SHIMS
        .iter()
        .copied()
        .chain(CREATE.iter().map(|&(_, f, s)| (f, s)))
        .chain(RELEASE.iter().map(|&(_, f, s)| (f, s)))
}

static WARNED: AtomicBool = AtomicBool::new(false);

/// The replay of a custom method (after the plain ones).
pub(super) fn replay(
    method: u16,
    this_id: u32,
    this: This,
    d: &mut Dec<'_>,
    cx: &Ctx,
) -> Result<(), Short> {
    if let Some(r) = replay_create(method, this, d, cx) {
        let (_, made) = r?;
        return after_create(method, made, d, cx);
    }
    if let Some(f) = release_fn(method) {
        let left = d.u32()?;
        if left == 0 && cx.release_final(this_id) {
            f(this);
        }
        return Ok(());
    }
    match method {
        L_VIEWPORTS => {
            let count = d.u32()?;
            let v = dec_arr::<D3D12_VIEWPORT>(d)?;
            ls::viewports(this, count, arr_ptr(&v));
        }
        L_SCISSORS => {
            let count = d.u32()?;
            let v = dec_arr::<RECT>(d)?;
            ls::scissors(this, count, arr_ptr(&v));
        }
        L_COMPUTE_CONSTANTS | L_GRAPHICS_CONSTANTS => {
            let (slot, count, off) = (d.u32()?, d.u32()?, d.u32()?);
            let v = dec_arr::<u32>(d)?;
            if method == L_COMPUTE_CONSTANTS {
                ls::compute_constants(this, slot, count, arr_ptr(&v), off);
            } else {
                ls::graphics_constants(this, slot, count, arr_ptr(&v), off);
            }
        }
        L_VERTEX_BUFFERS => {
            let (start, count) = (d.u32()?, d.u32()?);
            let v = dec_arr::<crate::draw::VertexView>(d)?;
            ls::vertex_buffers(this, start, count, arr_ptr(&v));
        }
        L_HEAPS => {
            let count = d.u32()?;
            let v = dec_objs(d, cx)?;
            ls::heaps(this, count, arr_ptr(&v));
        }
        L_TARGETS => {
            let (count, one) = (d.u32()?, d.i32()?);
            let h =
                dec_arr::<u64>(d)?.map(|v| v.into_iter().map(|a| cx.addr(a)).collect::<Vec<_>>());
            let mut depth = P::<u64>::dec(d, cx)?;
            if let Some(dp) = depth.as_deref_mut() {
                *dp = cx.addr(*dp);
            }
            ls::targets(this, count, arr_ptr(&h), one, P::<u64>::get(&mut depth));
        }
        L_CLEAR_RTV => {
            let handle = cx.addr(d.u64()?);
            let mut color = P::<[f32; 4]>::dec(d, cx)?;
            let count = d.u32()?;
            let rects = dec_arr::<crate::list::Rect>(d)?;
            crate::list::clear_rtv(
                this,
                handle,
                P::<[f32; 4]>::get(&mut color),
                count,
                arr_ptr(&rects),
            );
        }
        L_CLEAR_DSV => {
            let handle = cx.addr(d.u64()?);
            let (flags, depth, stencil, count) = (d.u32()?, d.f32()?, d.u8()?, d.u32()?);
            let rects = dec_arr::<crate::list::Rect>(d)?;
            crate::list::clear_dsv(this, handle, flags, depth, stencil, count, arr_ptr(&rects));
        }
        L_BARRIER => replay_barrier(this, d, cx)?,
        L_COPY_TEXTURE | L_COPY_TEXTURE_X => {
            let dst = dec_location(d, cx)?;
            let (x, y, z) = (d.u32()?, d.u32()?, d.u32()?);
            let src = dec_location(d, cx)?;
            let mut bx = P::<[u32; 6]>::dec(d, cx)?;
            if method == L_COPY_TEXTURE {
                crate::list::copy_texture_region(
                    this,
                    loc_ptr(&dst),
                    x,
                    y,
                    z,
                    loc_ptr(&src),
                    P::<[u32; 6]>::get(&mut bx),
                );
            } else {
                let flags = d.u32()?;
                crate::list::copy_texture_region_x(
                    this,
                    loc_ptr(&dst),
                    x,
                    y,
                    z,
                    loc_ptr(&src),
                    P::<[u32; 6]>::get(&mut bx),
                    flags,
                );
            }
        }
        L_BARRIER_GROUPS => replay_barrier_groups(this, d, cx)?,
        L_ALLOCATE_UPLOAD => replay_allocate_upload(this, d, cx)?,
        L_RT_OP => {
            let op = dec_rt_op(d, cx)?;
            crate::vkrt::record_op(this, op);
        }
        Q_EXECUTE | Q_EXECUTE_X => {
            let count = d.u32()?;
            let lists = dec_objs(d, cx)?;
            if method == Q_EXECUTE {
                crate::queue::execute(this, count, arr_ptr(&lists));
            } else {
                let (token, flags) = (d.u64()?, d.u32()?);
                crate::queue::execute_x(this, count, arr_ptr(&lists), token, flags);
            }
        }
        Q_SIGNAL | Q_SIGNAL2 | Q_WAIT => {
            let fid = d.u32()?;
            let fence = cx.obj(fid);
            let value = cx.fence_value(fid, d.u64()?);
            match method {
                Q_WAIT => {
                    crate::queue::wait(this, fence, value);
                }
                _ => {
                    crate::queue::signal(this, fence, value);
                    cx.queue_signaled(fence, value);
                }
            }
        }
        F_SIGNAL => {
            let value = cx.fence_value(this_id, d.u64()?);
            crate::fence::signal(this, value);
        }
        F_SET_EVENT => {
            let value = cx.fence_value(this_id, d.u64()?);
            cx.wait_fence(this, value);
        }
        Q_PRESENT => replay_present(this, d, cx)?,
        Q_COPY_PAGES => replay_copy_pages(this, d, cx)?,
        D_CREATE_GRAPHICS | D_CREATE_COMPUTE | D_CREATE_COMPUTE_X => {
            let mut keep = Vec::new();
            let (root, stages) = if d.u8()? == 0 {
                (None, Vec::new())
            } else {
                let root = cx.obj(d.u32()?);
                let n = if method == D_CREATE_GRAPHICS { 5 } else { 1 };
                let mut s = Vec::with_capacity(n);
                for _ in 0..n {
                    s.push(dec_code(d, cx, &mut keep)?);
                }
                (Some(root), s)
            };
            let mut iid = IidArg::dec(d, cx)?;
            let mut made: This = std::ptr::null();
            let iid = IidArg::get(&mut iid);
            let null = crate::pipeline::Bytecode {
                code: std::ptr::null(),
                size: 0,
            };
            if method == D_CREATE_GRAPHICS {
                let head = root.map(|root| {
                    let mut st = stages.into_iter();
                    crate::pipeline::GraphicsHead {
                        root,
                        stages: std::array::from_fn(|_| {
                            st.next().unwrap_or(crate::pipeline::Bytecode {
                                code: std::ptr::null(),
                                size: 0,
                            })
                        }),
                    }
                });
                crate::pipeline::create_graphics(
                    this,
                    head.as_ref().map_or(std::ptr::null(), |h| h as *const _),
                    iid,
                    &mut made,
                );
            } else {
                let head = root.map(|root| crate::pipeline::ComputeHead {
                    root,
                    stage: stages.into_iter().next().unwrap_or(null),
                });
                crate::pipeline::create_compute(
                    this,
                    head.as_ref().map_or(std::ptr::null(), |h| h as *const _),
                    iid,
                    &mut made,
                );
            }
            drop(keep);
            return after_create(method, made, d, cx);
        }
        D_CREATE_STREAM => {
            let (_, made) = replay_stream(this, d, cx)?;
            return after_create(method, made, d, cx);
        }
        D_CREATE_ROOT => {
            let nodes = d.u32()?;
            let blob = dec_arr::<u8>(d)?;
            let mut iid = IidArg::dec(d, cx)?;
            let mut made: This = std::ptr::null();
            let len = blob.as_ref().map_or(0, Vec::len);
            crate::root::create(
                this,
                nodes,
                arr_ptr(&blob),
                len,
                IidArg::get(&mut iid),
                &mut made,
            );
            return after_create(method, made, d, cx);
        }
        D_CREATE_SIGNATURE => {
            let head = if d.u8()? == 0 {
                None
            } else {
                Some((d.u32()?, d.u32()?, d.u32()?))
            };
            let args = if head.is_some() {
                dec_arr::<[u32; 4]>(d)?
            } else {
                None
            };
            let root = cx.obj(d.u32()?);
            let mut iid = IidArg::dec(d, cx)?;
            let raw: Option<[u64; 3]> = head.map(|(stride, count, nodes)| {
                [
                    u64::from(stride) | u64::from(count) << 32,
                    arr_ptr(&args) as u64,
                    u64::from(nodes),
                ]
            });
            let mut made: This = std::ptr::null();
            crate::signature::create(
                this,
                raw.as_ref().map_or(std::ptr::null(), |r| r.as_ptr().cast()),
                root,
                IidArg::get(&mut iid),
                &mut made,
            );
            return after_create(method, made, d, cx);
        }
        D_COPY_DESCRIPTORS => replay_copy_descriptors(this, d, cx)?,
        XMEM_EVENT => cx.xmem_event(d.rest()),
        COUNTER_WRITE => {
            let (at, value, wide) = (d.u64()?, d.u64()?, d.u8()? != 0);
            cx.counter_write(at, value, wide);
        }
        HEAP_EVENT => {
            let (kind, purpose, at, len, watch) =
                (d.u8()?, d.u8()?, d.u64()?, d.u64()?, d.u8()? != 0);
            cx.heap_event(kind, purpose, at, len, watch);
        }
        _ => {
            if !WARNED.swap(true, Relaxed) {
                tracing::warn!(
                    method,
                    "replay: a method with no replay (skipped; said once)"
                );
            }
        }
    }
    Ok(())
}

/// The fences' values at the window's start: each live fence's value now,
/// or the last a signal asked for, whichever is later.
pub(crate) fn fence_values(signals: &std::collections::HashMap<u32, u64>) -> Vec<(u32, u64)> {
    capture::live_fences()
        .into_iter()
        .map(|(id, f)| {
            let now = crate::fence::completed(f);
            (id, now.max(signals.get(&id).copied().unwrap_or(0)))
        })
        .collect()
}

/// Shader containers counted at capture: (in the cache, put in the trace).
pub(crate) fn blob_counts() -> (u64, u64) {
    (BLOB_COUNTS[0].load(Relaxed), BLOB_COUNTS[1].load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vkrt::{OwnedBuild, OwnedGeometry, VkRtOp};

    struct Ids;
    impl Rx for Ids {
        fn obj(&self, id: u32) -> This {
            id as usize as This
        }
        fn addr(&self, at: u64) -> u64 {
            at
        }
    }

    /// A ray-tracing build's record reads back as the same build.
    #[test]
    fn a_ray_tracing_build_round_trips() {
        let build = OwnedBuild {
            dest_va: 0x1000,
            source_va: 0,
            is_tlas: false,
            is_rehydrate: true,
            flags: 4,
            num_descs: 2,
            instance_descs_va: 0,
            geometries: vec![
                OwnedGeometry::Triangles {
                    flags: 1,
                    transform3x4: 0x2000,
                    index_format: 42,
                    vertex_format: 6,
                    index_count: 300,
                    vertex_count: 100,
                    index_buffer: 0x3000,
                    vertex_buffer: 0x4000,
                    vertex_stride: 12,
                },
                OwnedGeometry::Aabbs {
                    flags: 0,
                    count: 7,
                    start_address: 0x5000,
                    stride: 24,
                },
            ],
            postbuild: vec![(0x6000, 1)],
            span: 0,
        };
        let mut e = Enc::new();
        enc_rt_op(&mut e, &VkRtOp::Build(vec![build.clone()]));
        enc_rt_op(
            &mut e,
            &VkRtOp::Copy {
                dest: 1,
                src: 2,
                mode: 3,
            },
        );
        let mut d = Dec::new(&e.0);
        let VkRtOp::Build(got) = dec_rt_op(&mut d, &Ids).unwrap() else {
            panic!("a build");
        };
        assert_eq!(got.len(), 1);
        let g = &got[0];
        assert_eq!(
            (g.dest_va, g.is_rehydrate, g.flags, g.num_descs),
            (0x1000, true, 4, 2)
        );
        assert_eq!(g.geometries, build.geometries);
        assert_eq!(g.postbuild, build.postbuild);
        let VkRtOp::Copy { dest, src, mode } = dec_rt_op(&mut d, &Ids).unwrap() else {
            panic!("a copy");
        };
        assert_eq!((dest, src, mode), (1, 2, 3));
        assert_eq!(d.left(), 0);
    }

    /// Only the list methods are lists' history, and the creations and
    /// releases are told apart (the replay's scheduling rests on it).
    #[test]
    fn method_classes_are_disjoint() {
        for id in 0..=255u16 {
            assert!(!(creates(id) && releases(id)), "{id}");
            if is_list_method(id) {
                assert!(!creates(id), "{id}");
            }
        }
        assert!(creates(D_CREATE_STREAM) && creates(D_CREATE_FENCE));
        assert!(!creates(D_CREATE_SRV) && !creates(D_COPY_DESCRIPTORS));
        assert!(releases(R_RELEASE) && !is_list_method(L_RELEASE));
    }
}
