//! The title's barriers as the recorder's, and what each hands over.

use super::*;

/// A title barrier as the recorder's, `None` for one that records nothing:
/// the first half of a split barrier (its second half transitions, as on
/// D3D12) and a type this build does not know. Images rest in `GENERAL` and
/// buffers are title memory, so none names an object: every barrier is a
/// memory dependency, narrowed by its states.
pub(crate) fn console_barrier(d: Decoded) -> Option<ConsoleBarrier> {
    match d {
        Decoded::Transition {
            subresource,
            before,
            after,
            begin_only,
            ..
        } => (!begin_only).then_some(ConsoleBarrier::Transition {
            image: None,
            buffer: None,
            subresource,
            before,
            after,
        }),
        Decoded::Aliasing { .. } => Some(ConsoleBarrier::Aliasing {
            before: None,
            after: None,
        }),
        Decoded::Unordered { .. } => Some(UAV),
        Decoded::Unknown(_) => None,
    }
}

/// Earlier shader writes finish before later shader reads and writes.
pub(super) const UAV: ConsoleBarrier = ConsoleBarrier::Uav {
    image: None,
    buffer: None,
};

/// An enhanced barrier group, whose barriers are not decoded: everything
/// before finishes before everything after, with every access.
pub(crate) const COARSE: ConsoleBarrier = ConsoleBarrier::Global {
    sync_before: barrier_sync::ALL,
    sync_after: barrier_sync::ALL,
    access_before: barrier_access::COMMON,
    access_after: barrier_access::COMMON,
};

/// The most groups of one `BarrierGroups` call recorded one by one (they
/// are all the same barrier; the rest are only counted).
const GROUPS_RECORDED: u32 = 16;
impl Side {
    /// `ResourceBarrier` (L06).
    pub(crate) fn resource_barriers(&mut self, barriers: impl Iterator<Item = TitleBarrier>) {
        if let Some(mut o) = self.open_raw() {
            o.barriers(barriers);
            log_now();
        }
    }

    /// The enhanced barrier groups (L07): decode `D3D12_BARRIER_GROUP` entries
    /// (global, texture, buffer) into narrowed `ConsoleBarrier::Global`
    /// dependencies. Falls back to `COARSE` only when `groups_ptr` is null or
    /// a group has an unknown type.
    /// `SyncBottomOfPipeX` / `SyncTopOfPipeX`: see
    /// `victory_vk::list::Recorder::console_sync`.
    pub(crate) fn console_sync(&mut self, flags: u32) {
        if let Some(o) = self.open_raw() {
            o.rec.console_sync(flags);
        }
    }

    pub(crate) fn barrier_groups(&mut self, groups: u32, groups_ptr: *const u8) {
        if groups == 0 {
            return;
        }
        // Wave 17A: whole-texture discards (resource, first mip, mips,
        // first slice, slices), told to the twins after the barrier.
        if self.holds_clear() {
            let names = super::super::held_clear::group_acquires(groups, groups_ptr);
            self.held_clear_before_barriers(names.into_iter());
        }
        let mut twin_discards: Vec<(usize, [u32; 4])> = Vec::new();
        self.barrier_groups_in(groups, groups_ptr, &mut twin_discards);
        for (res, range) in twin_discards {
            self.twin_discarded(res, range);
        }
    }

    fn barrier_groups_in(
        &mut self,
        groups: u32,
        groups_ptr: *const u8,
        twin_discards: &mut Vec<(usize, [u32; 4])>,
    ) {
        let Some(o) = self.open_raw() else {
            return;
        };
        let w17a = o.w17a;
        if groups_ptr.is_null() {
            let n = groups.min(GROUPS_RECORDED) as usize;
            let each = [COARSE; GROUPS_RECORDED as usize];
            o.rec.barrier(&each[..n]);
            count(K::Coarse, u64::from(groups));
            count(K::Barriers, n as u64);
            return;
        }
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BARRIER_GROUP, D3D12_BARRIER_TYPE_BUFFER, D3D12_BARRIER_TYPE_GLOBAL,
            D3D12_BARRIER_TYPE_TEXTURE,
        };
        // First 4 u32 fields of GLOBAL, TEXTURE, and BUFFER barriers are identical:
        // SyncBefore, SyncAfter, AccessBefore, AccessAfter.
        #[repr(C)]
        struct BarrierHeader {
            sync_before: u32,
            sync_after: u32,
            access_before: u32,
            access_after: u32,
        }
        static SAMPLE_LOG: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let mut stack_buf = [COARSE; 32];
        let mut stack_len = 0usize;
        let mut overflow: Vec<ConsoleBarrier> = Vec::new();
        let mut push_b = |b: ConsoleBarrier| {
            if !overflow.is_empty() {
                overflow.push(b);
            } else if stack_len < stack_buf.len() {
                stack_buf[stack_len] = b;
                stack_len += 1;
            } else {
                overflow.reserve(64);
                overflow.extend_from_slice(&stack_buf);
                overflow.push(b);
            }
        };
        // SAFETY: title passed `groups` valid `D3D12_BARRIER_GROUP` structs.
        let slice = unsafe {
            std::slice::from_raw_parts(groups_ptr as *const D3D12_BARRIER_GROUP, groups as usize)
        };
        let mut coarse_n = 0u64;
        // T2.6c: only `TEXTURE` groups (images): queued value writes, which
        // land in buffer memory, need not be flushed before it.
        let mut textures_only = true;
        let mut alias_discards: Vec<(ash::vk::Image, ash::vk::ImageAspectFlags)> = Vec::new();
        // Wave 10B: the pooled images those are (`super::alias_title_discard`).
        let mut alias_discarded: Vec<std::sync::Arc<crate::vk_tex::TexImage>> = Vec::new();
        // Main 12-07: textures this barrier hands to a write (`alias_barrier_note`).
        let mut alias_writes: Vec<usize> = Vec::new();
        // Magenta fix: textures found in a read layout (`alias_read_note`).
        let mut alias_reads: Vec<usize> = Vec::new();
        let readers = crate::vk_alias_own::readers_on();
        let common = crate::vk_alias_own::readers_common();
        for g in slice {
            let num = g.NumBarriers as usize;
            if num == 0 {
                continue;
            }
            if g.Type != D3D12_BARRIER_TYPE_TEXTURE {
                textures_only = false;
            }
            let (base_ptr, stride): (*const u8, usize) = match g.Type {
                D3D12_BARRIER_TYPE_GLOBAL => (
                    // SAFETY: union variant matches `g.Type`.
                    unsafe { g.Anonymous.pGlobalBarriers } as *const u8,
                    std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_GLOBAL_BARRIER>(
                    ),
                ),
                D3D12_BARRIER_TYPE_TEXTURE => (
                    // SAFETY: union variant matches `g.Type`.
                    unsafe { g.Anonymous.pTextureBarriers } as *const u8,
                    std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_BARRIER>(
                    ),
                ),
                D3D12_BARRIER_TYPE_BUFFER => (
                    // SAFETY: union variant matches `g.Type`.
                    unsafe { g.Anonymous.pBufferBarriers } as *const u8,
                    std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_BUFFER_BARRIER>(
                    ),
                ),
                _ => (std::ptr::null(), 0),
            };
            if base_ptr.is_null() || stride == 0 {
                push_b(COARSE);
                coarse_n += 1;
                textures_only = false;
                continue;
            }
            let sample = SAMPLE_LOG.load(std::sync::atomic::Ordering::Relaxed) < 8;
            for i in 0..num {
                // SAFETY: `i < num`, `base_ptr` points to `num` elements of size `stride`.
                let elem = unsafe { base_ptr.add(i * stride) };
                let hdr = unsafe { &*(elem as *const BarrierHeader) };
                if g.Type == D3D12_BARRIER_TYPE_TEXTURE {
                    // D3D12_TEXTURE_BARRIER layout (after 16B header):
                    // +16: LayoutBefore (i32, -1 = UNDEFINED), +20: LayoutAfter (i32),
                    // +24: pResource (*const c_void), +32: Subresources (24B), +56: Flags (u32, bit 0 = DISCARD).
                    let (layout_before, layout_after, res_ptr, flags) = unsafe {
                        let lb = *(elem.add(16) as *const i32);
                        let la = *(elem.add(20) as *const i32);
                        let rp = *(elem.add(24) as *const usize);
                        let fl = *(elem.add(56) as *const u32);
                        (lb, la, rp, fl)
                    };
                    if readers && res_ptr != 0 && enhanced_reads_before(layout_before, common) {
                        alias_reads.push(res_ptr);
                    }
                    if res_ptr != 0 && enhanced_writes(layout_after, hdr.access_after) {
                        alias_writes.push(res_ptr);
                    }
                    if res_ptr != 0 && (layout_before == -1 || (flags & 1) != 0) {
                        if w17a {
                            // D3D12_BARRIER_SUBRESOURCE_RANGE at +32: first
                            // mip (or index), mips, first slice, slices.
                            // SAFETY: inside the 64-byte texture barrier.
                            let range = unsafe {
                                [
                                    *(elem.add(32) as *const u32),
                                    *(elem.add(36) as *const u32),
                                    *(elem.add(40) as *const u32),
                                    *(elem.add(44) as *const u32),
                                ]
                            };
                            twin_discards.push((res_ptr, range));
                        }
                        if let Some((vk, img, aspect)) =
                            crate::vk_tex::global().aliased_target(res_ptr)
                        {
                            let held = super::super::Held::new(&vk);
                            alias_discarded.push(held.snap.clone());
                            o.holds.push(held);
                            alias_discards.push((img, aspect));
                        }
                    }
                }
                if sample
                    && i == 0
                    && SAMPLE_LOG.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8
                {
                    tracing::info!(
                        gtype = g.Type.0,
                        num,
                        stride,
                        sync_before = format_args!("{:#x}", hdr.sync_before),
                        sync_after = format_args!("{:#x}", hdr.sync_after),
                        access_before = format_args!("{:#x}", hdr.access_before),
                        access_after = format_args!("{:#x}", hdr.access_after),
                        "vk enhanced barrier sample"
                    );
                }
                push_b(ConsoleBarrier::Global {
                    sync_before: hdr.sync_before,
                    sync_after: hdr.sync_after,
                    access_before: hdr.access_before,
                    access_after: hdr.access_after,
                });
            }
        }
        let discarded = !alias_discards.is_empty();
        if discarded {
            o.rec.alias_discard_images(&alias_discards);
        }
        // Reads first: a barrier out of a read state into a write is both.
        for r in alias_reads {
            super::super::alias_read_note(o.alias, o.holds, r);
        }
        // Wave 10B: the title's discards just recorded are those images'
        // uses with their discard done (before the writes below, which then
        // find them their own and discard nothing more).
        for (snap, &(img, _)) in alias_discarded.iter().zip(&alias_discards) {
            super::super::alias_title_discard(o.alias, snap, img);
        }
        // These record nothing but more alias discards (full barriers).
        for r in alias_writes {
            super::super::alias_barrier_note(o.alias, o.holds, o.rec, r, true);
        }
        let slice_out: &[ConsoleBarrier] = if !overflow.is_empty() {
            &overflow
        } else {
            &stack_buf[..stack_len]
        };
        if !slice_out.is_empty() {
            if discarded {
                o.rec.barrier_after_discard_scoped(slice_out, textures_only);
            } else {
                o.rec.barrier_scoped(slice_out, textures_only);
            }
            count(K::Barriers, slice_out.len() as u64);
        }
        if coarse_n > 0 {
            count(K::Coarse, coarse_n);
        }
    }
}

/// The title's resource states that write the resource: render target,
/// unordered access, depth write, copy and resolve destination.
const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x400 | 0x1000;

/// Whether an enhanced texture barrier hands its texture to a write: a
/// write layout after it, or a write access after it.
fn enhanced_writes(layout_after: i32, access_after: u32) -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    let layouts = [
        D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
        D3D12_BARRIER_LAYOUT_COPY_DEST,
        D3D12_BARRIER_LAYOUT_RESOLVE_DEST,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST,
    ];
    let writes = D3D12_BARRIER_ACCESS_RENDER_TARGET.0
        | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
        | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
        | D3D12_BARRIER_ACCESS_COPY_DEST.0
        | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0;
    let no_access = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
    layouts.iter().any(|l| l.0 == layout_after)
        || (access_after & no_access == 0 && access_after & writes as u32 != 0)
}

/// Magenta fix (12-08): whether a legacy transition's state before it is
/// one to read (no write state; `COMMON` only with `common`):
/// `vk_alias_own::readers_on`.
fn legacy_reads_before(before: u32, common: bool) -> bool {
    before & WRITE_STATES == 0 && (before != 0 || common)
}

/// [`legacy_reads_before`] for an enhanced texture barrier's layout before
/// it (`UNDEFINED` is not one: nothing is read).
fn enhanced_reads_before(layout_before: i32, common: bool) -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    let reads = [
        D3D12_BARRIER_LAYOUT_GENERIC_READ,
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_COPY_SOURCE,
        D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE,
        D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE,
    ];
    let commons = [
        D3D12_BARRIER_LAYOUT_COMMON,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON,
    ];
    reads.iter().any(|l| l.0 == layout_before)
        || (common && commons.iter().any(|l| l.0 == layout_before))
}
impl Open<'_> {
    pub(super) fn barriers(&mut self, barriers: impl Iterator<Item = TitleBarrier>) {
        let mut list = Vec::new();
        let mut buffers = false;
        let mut alias_discards: Vec<(ash::vk::Image, ash::vk::ImageAspectFlags)> = Vec::new();
        // Wave 10B: the pooled images those are (`super::alias_title_discard`).
        let mut alias_discarded: Vec<std::sync::Arc<crate::vk_tex::TexImage>> = Vec::new();
        // Main 12-07: textures handed to a write (`true`) or whose shader
        // writes a UAV barrier orders (`false`): `alias_barrier_note`.
        let mut alias_writes: Vec<(usize, bool)> = Vec::new();
        // Magenta fix: textures found in a read state (`alias_read_note`).
        let mut alias_reads: Vec<usize> = Vec::new();
        let readers = crate::vk_alias_own::readers_on();
        let common = crate::vk_alias_own::readers_common();
        // T2.6c: every barrier a transition or UAV barrier of a texture.
        let mut textures_only = true;
        for t in barriers {
            if t.orders_writes_to().is_some()
                && crate::resource::buffer_bytes(t.first as usize as This).is_some()
            {
                buffers = true;
            }
            let d = t.decode();
            textures_only &= match d {
                Decoded::Transition { resource, .. } | Decoded::Unordered { resource } => {
                    resource != 0
                        && crate::resource::buffer_bytes(resource as usize as This).is_none()
                }
                _ => false,
            };
            if readers
                && let Decoded::Transition {
                    resource,
                    before,
                    begin_only: false,
                    ..
                } = d
                && resource != 0
                && legacy_reads_before(before, common)
            {
                alias_reads.push(resource as usize);
            }
            match d {
                Decoded::Transition {
                    resource,
                    after,
                    begin_only: false,
                    ..
                } if resource != 0 && after & WRITE_STATES != 0 => {
                    alias_writes.push((resource as usize, true));
                }
                Decoded::Unordered { resource } if resource != 0 => {
                    alias_writes.push((resource as usize, false));
                }
                _ => {}
            }
            if let Decoded::Aliasing { after, .. } = d {
                if after != 0 {
                    if let Some((vk, img, aspect)) =
                        crate::vk_tex::global().aliased_target(after as usize)
                    {
                        let held = super::super::Held::new(&vk);
                        alias_discarded.push(held.snap.clone());
                        self.holds.push(held);
                        alias_discards.push((img, aspect));
                    }
                }
            }
            match console_barrier(d) {
                Some(c) => list.push(c),
                None => {
                    if matches!(d, Decoded::Unknown(_)) {
                        count(K::UnknownBarriers, 1);
                    }
                }
            }
        }
        // Buffers are title memory, not objects a barrier can name: a barrier
        // on one waits for every shader write before it (as on D3D12).
        if buffers {
            list.push(UAV);
            count(K::BufferBarriers, 1);
        }
        let discarded = !alias_discards.is_empty();
        if discarded {
            self.rec.alias_discard_images(&alias_discards);
        }
        // Reads first: a barrier out of a read state into a write is both.
        for r in alias_reads {
            super::super::alias_read_note(self.alias, self.holds, r);
        }
        // Wave 10B: the title's discards just recorded (as above).
        for (snap, &(img, _)) in alias_discarded.iter().zip(&alias_discards) {
            super::super::alias_title_discard(self.alias, snap, img);
        }
        // These record nothing but more alias discards (full barriers).
        for (r, ahead) in alias_writes {
            super::super::alias_barrier_note(self.alias, self.holds, self.rec, r, ahead);
        }
        if list.is_empty() {
            return;
        }
        let textures_only = textures_only && !buffers;
        if discarded {
            self.rec.barrier_after_discard_scoped(&list, textures_only);
        } else {
            self.rec.barrier_scoped(&list, textures_only);
        }
        count(K::Barriers, list.len() as u64);
    }
}
