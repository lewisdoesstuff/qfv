//! The title's structure calls (`XboxBvhBuilder` in `tier2_xs.dll`), each
//! recorded at its place in the title's list, and what the descriptor side
//! and the title's frees say of structures.

use super::*;

// ---------------------------------------------------------------------------
// The title's entry points (`victory-hle`'s `xboxbvh`)
// ---------------------------------------------------------------------------

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`.
pub fn prebuild_info(
    inputs: *const XboxBuildInputs,
    _stream_desc: *const u8,
    out: *mut XboxPrebuildInfo,
) {
    if out.is_null() {
        return;
    }
    // SAFETY: checked non-null out pointer.
    let out = unsafe { &mut *out };
    *out = XboxPrebuildInfo {
        result_data_max_size: 256,
        scratch_data_size: 256,
        update_scratch_data_size: 256,
    };
    if inputs.is_null() {
        return;
    }
    // SAFETY: checked non-null inputs.
    let inp = unsafe { inputs.read_unaligned() };
    // SAFETY: the title passed valid geometry descriptors for `num_descs`.
    let geometries = if inp.kind == 1 {
        unsafe { read_geometries(&inp) }
    } else {
        Vec::new()
    };
    #[cfg(windows)]
    host::prebuild(&inp, &geometries, out);
    #[cfg(not(windows))]
    let _ = (geometries, out);
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X`.
pub fn build_batched2(list: This, num_descs: u32, descs: *const XboxBatchedBuildDesc2) {
    if list.is_null() || descs.is_null() || num_descs == 0 {
        return;
    }
    let mut builds = Vec::with_capacity(num_descs as usize);
    for i in 0..num_descs as usize {
        // SAFETY: the title passed `num_descs` descriptors.
        let d = unsafe { descs.add(i).read_unaligned() };
        let is_tlas = d.desc.inputs.kind == 0;
        // SAFETY: a valid geometry array when it is a BLAS.
        let geometries = unsafe { read_geometries(&d.desc.inputs) };
        let mut postbuild = Vec::new();
        if d.num_postbuild_info_descs > 0 && !d.postbuild_info_descs.is_null() {
            for j in 0..d.num_postbuild_info_descs as usize {
                // SAFETY: the title passed `num_postbuild_info_descs` descriptors.
                let p = unsafe { d.postbuild_info_descs.add(j).read_unaligned() };
                postbuild.push((p.dest_buffer, p.info_type));
            }
        }
        builds.push(OwnedBuild {
            dest_va: d.desc.dest_va,
            source_va: d.desc.source_va,
            is_tlas,
            is_rehydrate: false,
            flags: d.desc.inputs.flags,
            num_descs: d.desc.inputs.num_descs,
            instance_descs_va: if is_tlas { d.desc.inputs.descs } else { 0 },
            geometries,
            postbuild,
            span: if is_tlas {
                0
            } else {
                title_span(d.desc.dest_va)
            },
        });
    }
    record_op(list, VkRtOp::Build(builds));
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructure`.
pub fn build_single(
    list: This,
    desc: *const XboxBuildDesc,
    num_postbuild: u32,
    postbuild: *const XboxPostbuildDesc,
) {
    if list.is_null() || desc.is_null() {
        return;
    }
    // SAFETY: checked non-null.
    let d = unsafe { desc.read_unaligned() };
    let batched = XboxBatchedBuildDesc2 {
        desc: d,
        num_postbuild_info_descs: num_postbuild,
        _pad: 0,
        postbuild_info_descs: postbuild,
        stream_desc: [0, 0],
    };
    build_batched2(list, 1, &batched);
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X` (and
/// `BatchedX`): the descriptors hold the full geometry descriptors, so a
/// rehydrated BLAS is built like any other.
pub fn rehydrate_batched2(
    list: This,
    num_descs: u32,
    descs: *const XboxBuildDesc,
    _src_vas: *const u64,
) -> HRESULT {
    if list.is_null() || (num_descs > 0 && descs.is_null()) {
        return E_INVALIDARG;
    }
    if num_descs == 0 {
        return S_OK;
    }
    let mut builds = Vec::with_capacity(num_descs as usize);
    for i in 0..num_descs as usize {
        // SAFETY: the title passed `num_descs` descriptors.
        let d = unsafe { descs.add(i).read_unaligned() };
        // SAFETY: rehydration descriptors hold full geometry descriptors.
        let geometries = unsafe { read_geometries(&d.inputs) };
        builds.push(OwnedBuild {
            dest_va: d.dest_va,
            source_va: 0,
            is_tlas: false,
            is_rehydrate: true,
            flags: 0x4, // PREFER_FAST_TRACE
            num_descs: d.inputs.num_descs,
            instance_descs_va: 0,
            geometries,
            postbuild: Vec::new(),
            // A rehydrate's address is streamed memory, not an arena range:
            // never range-evicted, and it evicts nothing.
            span: 0,
        });
    }
    record_op(list, VkRtOp::Build(builds));
    S_OK
}

/// `XboxBvhBuilder::CopyRaytracingAccelerationStructure`.
pub fn copy_as(list: This, dest_va: u64, src_va: u64, mode: u32) {
    if list.is_null() || dest_va == 0 || src_va == 0 {
        return;
    }
    record_op(
        list,
        VkRtOp::Copy {
            dest: dest_va,
            src: src_va,
            mode,
        },
    );
}

/// Puts `op` into title list `list` at its place ([`record_rt_op`]).
pub(crate) fn record_op(list: This, op: VkRtOp) {
    // `VICTORY_TRACE_OUT`: a list call of its own, and the memory it reads.
    #[cfg(windows)]
    if crate::trace::on() {
        crate::trace::methods::rt_op(list, &op);
        crate::trace::content::note_rt(&op);
    }
    #[cfg(windows)]
    if let Some(mut side) = crate::list::vk_side(list) {
        side.record_rt_op(op);
        return;
    }
    let _ = (list, op);
}

/// The host TLAS address of console structure `console_va` for a heap slot
/// (`vkdesc`'s `Plan::Accel`): the structure's if built, else the empty one
/// (every ray misses); 0 when hardware RT is not active. The slot is
/// remembered and written again when the structure is (re)built.
pub fn tlas_for_slot(console_va: u64, heap_slot: u32) -> u64 {
    #[cfg(windows)]
    if let Some(m) = host::manager() {
        return m.tlas_for_slot(console_va, heap_slot);
    }
    let _ = (console_va, heap_slot);
    0
}

/// Removes `heap_slot` from the TLAS slot-refresh table when `vkdesc`
/// overwrites that slot with a non-acceleration-structure descriptor.
pub fn forget_slot(heap_slot: u32) {
    #[cfg(windows)]
    if let Some(m) = host::manager_if_made() {
        m.forget_slot(heap_slot);
    }
    let _ = heap_slot;
}

/// The tag of console structure `console_va` in the heap's slot tags
/// (`victory_vk::desc::Heap::record_refresh_accel`): its address over 256
/// (structures are 256-byte aligned; title addresses are 40-bit, so the tag
/// is unique), never 0.
pub fn accel_tag(console_va: u64) -> u32 {
    ((console_va >> 8) as u32).max(1)
}

/// Image provenance: the console TLAS `heap_slot` is refreshed with, if any.
pub fn refresh_va_of(heap_slot: u32) -> Option<u64> {
    #[cfg(windows)]
    if let Some(m) = host::manager_if_made() {
        return m.refresh_va_of(heap_slot);
    }
    let _ = heap_slot;
    None
}

/// Mirrors a descriptor range copy `[from, from + count) -> [to, to + count)`
/// in the TLAS slot-refresh table so future GPU-timeline `refresh_slots`
/// updates reach copied slots too.
pub fn copy_slots(to: u32, from: u32, count: u32) {
    #[cfg(windows)]
    if let Some(m) = host::manager_if_made() {
        m.copy_slots(to, from, count);
    }
    let _ = (to, from, count);
}

/// The host TLAS address of console structure `console_va`: the structure's
/// if built, else the empty one (every ray misses); 0 when hardware RT is
/// not active.
pub fn tlas_address(console_va: u64) -> u64 {
    #[cfg(windows)]
    if let Some(m) = host::manager() {
        return m.tlas_address(console_va);
    }
    let _ = console_va;
    0
}

/// The title freed or unmapped `[start, start + len)`: structures keyed
/// inside it are evicted (retired once the card is past them).
pub fn title_memory_freed(start: u64, len: u64) {
    if len == 0 || !requested() {
        return;
    }
    #[cfg(windows)]
    if let Some(m) = host::manager_if_made() {
        m.title_memory_freed(start, len);
    }
    let _ = start;
}

/// The title freed structure memory `[start, start + len)`
/// (`xmem_free_bvh`, `bvh_mem`; Wave H16b `VICTORY_VK_RT_FREE_HOOK`): the
/// structures keyed inside it are evicted (retired once the card is past
/// them), counted apart from [`title_memory_freed`]'s.
pub fn title_bvh_freed(start: u64, len: u64) {
    if len == 0 || !requested() {
        return;
    }
    #[cfg(windows)]
    if let Some(m) = host::manager_if_made() {
        m.title_bvh_freed(start, len);
    }
    let _ = start;
}
