//! What one barrier call of the title asks for, worked out before anything is
//! recorded: the barriers the recorder is given, and which textures the call
//! discards, reads before it or hands to a write.
//!
//! Nothing here touches the recording, so each rule is tested without a card.

use windows::Win32::Graphics::Direct3D12::*;

use super::*;
use crate::few::Few;

/// D3D12_BARRIER_LAYOUT_UNDEFINED.
const UNDEFINED: i32 = -1;

/// A barrier call, decoded.
pub(super) struct BarrierPlan {
    /// The recorder's barriers, in the call's order.
    pub(super) list: Few<ConsoleBarrier, 32>,
    /// Textures whose contents the call gives up (an aliasing barrier's, an
    /// enhanced one's from an undefined layout or with the discard flag).
    pub(super) discards: Few<usize, 4>,
    /// The enhanced discards with the subresources they name (Wave 17A).
    pub(super) discard_ranges: Vec<(usize, [u32; 4])>,
    /// Magenta fix: textures found in a read state (`alias_read_note`).
    pub(super) reads: Few<usize, 16>,
    /// Main 12-07: textures handed to a write (`true`) or whose shader writes
    /// a UAV barrier orders (`false`): `alias_barrier_note`.
    pub(super) writes: Few<(usize, bool), 16>,
    /// T2.6c: every barrier is one of a texture: queued value writes, which
    /// land in buffer memory, need not be flushed before the call.
    pub(super) textures_only: bool,
    /// A buffer is named, so one unordered access barrier was added.
    pub(super) buffers: bool,
    /// Groups recorded as [`COARSE`].
    pub(super) coarse: u64,
    /// Barriers of a type this build does not know, recorded as nothing.
    pub(super) unknown: u64,
}

/// Which reads before a barrier are noted (`vk_alias_own::readers_on`,
/// `readers_common`).
#[derive(Clone, Copy)]
pub(super) struct Readers {
    pub(super) on: bool,
    pub(super) common: bool,
}

impl Readers {
    pub(super) fn now() -> Readers {
        Readers {
            on: crate::vk_alias_own::readers_on(),
            common: crate::vk_alias_own::readers_common(),
        }
    }
}

impl BarrierPlan {
    fn new() -> BarrierPlan {
        BarrierPlan {
            list: Few::new(UAV),
            discards: Few::new(0),
            discard_ranges: Vec::new(),
            reads: Few::new(0),
            writes: Few::new((0, false)),
            textures_only: true,
            buffers: false,
            coarse: 0,
            unknown: 0,
        }
    }

    /// `ResourceBarrier`. `is_buffer` says whether the resource at an address
    /// is a buffer; it is asked once for each barrier that names one.
    pub(super) fn legacy(
        barriers: impl Iterator<Item = TitleBarrier>,
        readers: Readers,
        is_buffer: impl Fn(u64) -> bool,
    ) -> BarrierPlan {
        let mut p = BarrierPlan::new();
        for t in barriers {
            // The resource a transition or a UAV barrier names is this one.
            let buffer = t.orders_writes_to().is_some_and(&is_buffer);
            p.buffers |= buffer;
            let d = t.decode();
            match d {
                Decoded::Transition {
                    resource,
                    before,
                    after,
                    begin_only,
                    ..
                } => {
                    p.textures_only &= resource != 0 && !buffer;
                    if resource != 0 && !begin_only {
                        if readers.on && legacy_reads_before(before, readers.common) {
                            p.reads.push(resource as usize);
                        }
                        if after & WRITE_STATES != 0 {
                            p.writes.push((resource as usize, true));
                        }
                    }
                }
                Decoded::Unordered { resource } => {
                    p.textures_only &= resource != 0 && !buffer;
                    if resource != 0 {
                        p.writes.push((resource as usize, false));
                    }
                }
                Decoded::Aliasing { after, .. } => {
                    p.textures_only = false;
                    if after != 0 {
                        p.discards.push(after as usize);
                    }
                }
                Decoded::Unknown(_) => {
                    p.textures_only = false;
                    p.unknown += 1;
                }
            }
            if let Some(c) = console_barrier(d) {
                p.list.push(c);
            }
        }
        // Buffers are title memory, not objects a barrier can name: a barrier
        // on one waits for every shader write before it (as on D3D12).
        if p.buffers {
            p.list.push(UAV);
        }
        p
    }

    /// The enhanced barrier groups (0x490). `ranges`: keep the subresources
    /// each discard names ([`BarrierPlan::discard_ranges`]).
    pub(super) fn groups(
        groups: &[D3D12_BARRIER_GROUP],
        readers: Readers,
        ranges: bool,
    ) -> BarrierPlan {
        let mut p = BarrierPlan::new();
        for g in groups {
            let num = g.NumBarriers as usize;
            if num == 0 {
                continue;
            }
            p.textures_only &= g.Type == D3D12_BARRIER_TYPE_TEXTURE;
            let (base, stride): (*const u8, usize) = match g.Type {
                D3D12_BARRIER_TYPE_GLOBAL => (
                    // SAFETY: union variant matches `g.Type`.
                    unsafe { g.Anonymous.pGlobalBarriers }.cast(),
                    size_of::<D3D12_GLOBAL_BARRIER>(),
                ),
                D3D12_BARRIER_TYPE_TEXTURE => (
                    // SAFETY: union variant matches `g.Type`.
                    unsafe { g.Anonymous.pTextureBarriers }.cast(),
                    size_of::<D3D12_TEXTURE_BARRIER>(),
                ),
                D3D12_BARRIER_TYPE_BUFFER => (
                    // SAFETY: union variant matches `g.Type`.
                    unsafe { g.Anonymous.pBufferBarriers }.cast(),
                    size_of::<D3D12_BUFFER_BARRIER>(),
                ),
                _ => (std::ptr::null(), 0),
            };
            if base.is_null() {
                p.list.push(COARSE);
                p.coarse += 1;
                p.textures_only = false;
                continue;
            }
            for i in 0..num {
                // SAFETY: the title passes `num` barriers of `stride` bytes.
                let at = unsafe { base.add(i * stride) };
                // SAFETY: every kind of barrier starts with this header.
                let head = unsafe { at.cast::<BarrierHead>().read_unaligned() };
                if g.Type == D3D12_BARRIER_TYPE_TEXTURE {
                    // SAFETY: a texture barrier, by the group's type.
                    let t = unsafe { at.cast::<TextureBarrier>().read_unaligned() };
                    p.texture(&t, readers, ranges);
                }
                if i == 0 {
                    say_sample(g, stride, &head);
                }
                p.list.push(ConsoleBarrier::Global {
                    sync_before: head.sync_before,
                    sync_after: head.sync_after,
                    access_before: head.access_before,
                    access_after: head.access_after,
                });
            }
        }
        p
    }

    /// What an enhanced texture barrier says of its texture.
    fn texture(&mut self, t: &TextureBarrier, readers: Readers, ranges: bool) {
        if t.resource == 0 {
            return;
        }
        if readers.on && enhanced_reads_before(t.layout_before, readers.common) {
            self.reads.push(t.resource);
        }
        if enhanced_writes(t.layout_after, t.head.access_after) {
            self.writes.push((t.resource, true));
        }
        if t.discards() {
            if ranges {
                self.discard_ranges.push((t.resource, t.range));
            }
            self.discards.push(t.resource);
        }
    }
}

/// The start of every enhanced barrier (global, texture and buffer).
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct BarrierHead {
    pub(super) sync_before: u32,
    pub(super) sync_after: u32,
    pub(super) access_before: u32,
    pub(super) access_after: u32,
}

/// `D3D12_TEXTURE_BARRIER`, its resource as an address.
#[repr(C)]
#[derive(Clone, Copy)]
pub(in crate::vklist) struct TextureBarrier {
    pub(super) head: BarrierHead,
    pub(super) layout_before: i32,
    pub(super) layout_after: i32,
    pub(in crate::vklist) resource: usize,
    /// `D3D12_BARRIER_SUBRESOURCE_RANGE`: first mip (or index), mips, first
    /// slice, slices (then the planes).
    pub(super) range: [u32; 4],
    planes: [u32; 2],
    pub(super) flags: u32,
    _pad: u32,
}

impl TextureBarrier {
    /// The texture's contents before the barrier are given up: its layout
    /// before is undefined, or the discard flag is set.
    pub(in crate::vklist) fn discards(&self) -> bool {
        self.layout_before == UNDEFINED || self.flags & 1 != 0
    }
}

// The title's layout is the header's (the GDK's structures are desktop D3D12's).
const _: () = {
    use std::mem::offset_of;
    assert!(size_of::<TextureBarrier>() == size_of::<D3D12_TEXTURE_BARRIER>());
    assert!(
        offset_of!(TextureBarrier, layout_before)
            == offset_of!(D3D12_TEXTURE_BARRIER, LayoutBefore)
    );
    assert!(
        offset_of!(TextureBarrier, layout_after) == offset_of!(D3D12_TEXTURE_BARRIER, LayoutAfter)
    );
    assert!(offset_of!(TextureBarrier, resource) == offset_of!(D3D12_TEXTURE_BARRIER, pResource));
    assert!(offset_of!(TextureBarrier, range) == offset_of!(D3D12_TEXTURE_BARRIER, Subresources));
    assert!(offset_of!(TextureBarrier, flags) == offset_of!(D3D12_TEXTURE_BARRIER, Flags));
};

/// The first barrier of each of the first 8 groups, for the log.
fn say_sample(g: &D3D12_BARRIER_GROUP, stride: usize, head: &BarrierHead) {
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.load(Relaxed) >= 8 || SAID.fetch_add(1, Relaxed) >= 8 {
        return;
    }
    tracing::info!(
        gtype = g.Type.0,
        num = g.NumBarriers,
        stride,
        sync_before = format_args!("{:#x}", head.sync_before),
        sync_after = format_args!("{:#x}", head.sync_after),
        access_before = format_args!("{:#x}", head.access_before),
        access_after = format_args!("{:#x}", head.access_after),
        "vk enhanced barrier sample"
    );
}

/// The title's resource states that write the resource: render target,
/// unordered access, depth write, copy and resolve destination.
const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x400 | 0x1000;

/// Whether an enhanced texture barrier hands its texture to a write: a
/// write layout after it, or a write access after it.
fn enhanced_writes(layout_after: i32, access_after: u32) -> bool {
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

#[cfg(test)]
mod tests;
