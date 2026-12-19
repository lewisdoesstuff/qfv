//! Held depth clears and `RESUMMARIZE_HTILE` (the bathroom mirror, 12-19).
//!
//! On the console a whole-view `ClearDepthStencilView` is a fast clear: it
//! writes only the HTile, not the depth and stencil memory. A following
//! `CopyResourceX(t, t, D3D12XBOX_COPY_FLAG_RESUMMARIZE_HTILE)` rebuilds the
//! HTile from that memory, so after the pair the planes read what the
//! memory holds. The title does this on its mirror depth (clear to 1.0,
//! stencil 7, then resummarize) at each of its two mirror passes a frame.
//!
//! The memory is not what vk's image holds. The resource denies only the
//! "expanded and clear" HTile state, not plane compression, so the depth the
//! mirror's draws leave on its planar tiles (the walls) stays in the HTile,
//! and the clear throws that away: the memory under those tiles still holds
//! what it held before any draw, the zeroed allocation (0.0, the far plane
//! in reversed Z). vk's image holds every draw's depth.
//!
//! - Recording the clear set the depth to 1.0 (the near plane), so every
//!   mirror G-buffer draw (depth test GE) failed: a black mirror (2a28ea410
//!   and the runs before it).
//! - Not recording it kept the previous mirror pass's depth, and the next
//!   pass's walls and the reflected player failed against it: only the
//!   hamper and the door frame drew, and the lit mirror was almost black
//!   (runs mirror-alltests: tests off, the walls draw; mirror-rszero).
//!
//! So a whole-view clear of a resource made with
//! `D3D12XBOX_RESOURCE_FLAG_DENY_DEPTH_COMPRESSION_EXPCLEAR` (resummarize
//! needs it) is held in the [`Side`] rather than recorded, and a resummarize
//! of that resource records it as a clear to depth 0.0 and stencil 0, what
//! untouched memory holds. (Tiles the console keeps expanded hold their
//! last depth in memory; vk cannot tell them apart, and the mirror reads
//! right with zero.) Between the two the title dispatches and draws a
//! stencil prepass into the main depth, so dispatches, structure builds and
//! draws into other targets keep the clear held, as do calls that set state,
//! clear a render target or move another resource between layouts. A draw
//! into its texture, copies and the other calls that record work record the
//! title's clear first ([`Side::flush_deferred`]: after the twins' copies
//! back, so a clear with no resummarize after it still wins over a
//! dispatch's UAV writes, as the console's HTile does). A barrier that
//! aliases or discards another resource records it too.
//! `VICTORY_VK_HOLD_EXPCLEAR=0` records every clear as the title gives it.
//! A draw that samples the held texture between the two reads its old
//! contents, not the clear's value (the console's would read the clear).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Foundation::RECT;

use super::Side;
use crate::descriptor::RtvRecord;

/// `D3D12XBOX_RESOURCE_FLAG_DENY_DEPTH_COMPRESSION_EXPCLEAR`.
const DENY_EXPCLEAR: u32 = 0x0100_0000;
/// `D3D12XBOX_COPY_FLAG_RESUMMARIZE_HTILE`.
pub(crate) const RESUMMARIZE_HTILE: u32 = 0x10;

/// A whole-view depth/stencil clear not yet recorded.
pub(super) struct HeldClear {
    record: RtvRecord,
    flags: u32,
    depth: f32,
    stencil: u8,
    /// The cleared texture's id, if it is made (a draw into it records
    /// the clear first).
    id: Option<u64>,
}

/// Clears held, held clears a resummarize made clears to zero, held clears
/// recorded as the title gave them, and resummarizes with no held clear
/// (logged in that order as `held_depth_clears`).
static HELD: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static RECORDED: AtomicU64 = AtomicU64::new(0);
static ALONE: AtomicU64 = AtomicU64::new(0);

fn on() -> bool {
    crate::toggled!("VICTORY_VK_HOLD_EXPCLEAR", on)
}

/// The counts, logged with the copies' (`copies::log_now`).
pub(crate) fn counts() -> [u64; 4] {
    [
        HELD.load(Relaxed),
        DROPPED.load(Relaxed),
        RECORDED.load(Relaxed),
        ALONE.load(Relaxed),
    ]
}

impl Side {
    /// Holds this `ClearDepthStencilView` (true) when it clears a whole view
    /// of an expclear-denied resource; what was deferred before goes in
    /// first.
    pub(super) fn hold_clear(
        &mut self,
        handle: u64,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects: &[RECT],
    ) -> bool {
        if !rects.is_empty() || flags & 3 == 0 || !on() {
            return false;
        }
        let Some(record) = crate::descriptor::dsv_record(handle) else {
            return false;
        };
        let resource_flags = crate::resource::resource_flags(record.resource).unwrap_or(0);
        if resource_flags & DENY_EXPCLEAR == 0 {
            return false;
        }
        self.flush_deferred();
        let id = crate::vk_tex::global()
            .lookup(&crate::vk_tex::TexKey::Resource(record.resource as usize))
            .map(|t| u64::from(t.texture_id().0));
        self.held_clear = Some(HeldClear {
            record,
            flags,
            depth,
            stencil,
            id,
        });
        HELD.fetch_add(1, Relaxed);
        true
    }

    /// Records the held clear, if there is one.
    pub(super) fn flush_held_clear(&mut self) {
        let Some(h) = self.held_clear.take() else {
            return;
        };
        RECORDED.fetch_add(1, Relaxed);
        self.record_held_clear(h.record, h.flags, h.depth, h.stencil);
    }

    /// Before barriers that hand `resources` new memory contents (an
    /// aliasing barrier's, a discard's, a texture's from an undefined
    /// layout; 0: not known which): records the held clear unless they are
    /// all its own resource. Memory it writes may be another resource's
    /// after them. A transition of another resource keeps it held.
    pub(crate) fn held_clear_before_barriers(
        &mut self,
        mut resources: impl Iterator<Item = usize>,
    ) {
        let Some(held) = self.held_clear.as_ref().map(|h| h.record.resource as usize) else {
            return;
        };
        if resources.any(|r| r != held) {
            self.flush_held_clear();
        }
    }

    /// Before a draw: whether the held clear stays held, its texture being
    /// none of the bound targets (the title draws a stencil prepass into
    /// the main depth between the mirror depth's clear and resummarize).
    pub(super) fn held_clear_outlives_draw(&self) -> bool {
        self.held_clear
            .as_ref()
            .and_then(|h| h.id)
            .is_some_and(|id| {
                self.targets.depth_id != Some(id) && !self.targets.notes.iter().any(|t| t.id == id)
            })
    }

    /// Whether a clear is held.
    pub(super) fn holds_clear(&self) -> bool {
        self.held_clear.is_some()
    }

    /// `CopyResourceX`: a resummarize of a resource onto itself records a
    /// clear held for it as a clear to zero (the module notes) and leaves
    /// the texture as it is otherwise; any other copy is a `CopyResource`.
    pub(crate) fn copy_resource_x(
        &mut self,
        dst: crate::object::This,
        src: crate::object::This,
        flags: u32,
    ) {
        if dst == src && flags & RESUMMARIZE_HTILE != 0 {
            if self
                .held_clear
                .as_ref()
                .is_some_and(|h| h.record.resource == dst)
            {
                if let Some(h) = self.held_clear.take() {
                    self.record_held_clear(h.record, h.flags, 0.0, 0);
                }
                if DROPPED.fetch_add(1, Relaxed) == 0 {
                    tracing::info!(
                        "vk: a depth clear a RESUMMARIZE_HTILE follows is recorded as a clear to zero (first)"
                    );
                }
            } else {
                ALONE.fetch_add(1, Relaxed);
            }
            return;
        }
        self.copy_resource(dst, src);
    }
}

/// The textures `groups` enhanced barrier groups at `groups_ptr` hand new
/// contents (a discard, or a layout before that is undefined), 0 for a
/// group that cannot be read. Global and buffer barriers hand none.
pub(super) fn group_acquires(groups: u32, groups_ptr: *const u8) -> Vec<usize> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_GROUP, D3D12_BARRIER_TYPE_BUFFER, D3D12_BARRIER_TYPE_GLOBAL,
        D3D12_BARRIER_TYPE_TEXTURE, D3D12_TEXTURE_BARRIER,
    };
    if groups_ptr.is_null() {
        return vec![0];
    }
    // SAFETY: the title passes `groups` barrier groups at `groups_ptr`.
    let slice = unsafe {
        std::slice::from_raw_parts(groups_ptr as *const D3D12_BARRIER_GROUP, groups as usize)
    };
    let mut out = Vec::new();
    for g in slice {
        let n = g.NumBarriers as usize;
        match g.Type {
            D3D12_BARRIER_TYPE_GLOBAL | D3D12_BARRIER_TYPE_BUFFER => {}
            D3D12_BARRIER_TYPE_TEXTURE => {
                // SAFETY: the union variant matches `g.Type`.
                let base = unsafe { g.Anonymous.pTextureBarriers } as *const u8;
                if base.is_null() {
                    out.push(0);
                    continue;
                }
                let stride = size_of::<D3D12_TEXTURE_BARRIER>();
                for i in 0..n {
                    // SAFETY: the title passes `n` barriers at `base`; the
                    // offsets are `copies::barrier_groups_in`'s (+16 layout
                    // before, +24 resource, +56 flags, bit 0 discard).
                    let (before, resource, flags) = unsafe {
                        let e = base.add(i * stride);
                        (
                            (e.add(16) as *const i32).read_unaligned(),
                            (e.add(24) as *const usize).read_unaligned(),
                            (e.add(56) as *const u32).read_unaligned(),
                        )
                    };
                    if before == -1 || flags & 1 != 0 {
                        out.push(resource);
                    }
                }
            }
            _ => out.push(0),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_BARRIER;

    /// [`super::group_acquires`] reads a texture barrier's layout before,
    /// resource and flags at these offsets.
    #[test]
    fn texture_barrier_fields_sit_where_they_are_read() {
        assert_eq!(
            std::mem::offset_of!(D3D12_TEXTURE_BARRIER, LayoutBefore),
            16
        );
        assert_eq!(std::mem::offset_of!(D3D12_TEXTURE_BARRIER, pResource), 24);
        assert_eq!(std::mem::offset_of!(D3D12_TEXTURE_BARRIER, Flags), 56);
    }
}
