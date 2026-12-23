//! Copies, clears, resolves and barriers of the title's lists under
//! `VICTORY_BACKEND=vk` (work package P6; `victory-notes/vk/WORK-PACKAGES.md`,
//! `frontend-surface-2026-12-02.md` §3.2 L06-L14 and §3.7 R11).
//!
//! `list.rs` calls in here at the start of each of these list methods,
//! before `defer!`, when the list has a vk [`Side`]. Everything goes to the
//! list's recording:
//!
//! - **Barriers** (L06, L07): the title's transitions, aliasing and unordered
//!   access barriers become `Recorder::barrier` calls. Images rest in
//!   `GENERAL`, so a transition is an execution and memory barrier, not a
//!   layout change; a barrier that names a buffer adds one unordered access
//!   barrier, as on D3D12 (the host's buffers there are copies, ours are
//!   title memory the card writes). The enhanced barrier groups (0x490) are
//!   global barriers with the title's own sync and access; only a group that
//!   cannot be read is one with full sync and access, counted
//!   (`coarse_barriers`).
//! - **Buffer copies** (L08, L09, L14): both ranges go through
//!   `Backend::resolve` on the recording's snapshot; the source is named,
//!   the destination is a GPU write.
//! - **Texture copies** (L09, L10, R11): textures come from
//!   `vk_tex::global().get_or_create`, as P5b's targets do, and the list
//!   holds them. A D3D12 subresource index is `mip + layer * mips + plane *
//!   mips * layers`; texture to texture is `copy_image`, a footprint in a
//!   title buffer to a texture is `copy_buffer_to_image`, and a texture to a
//!   footprint (a read back) is `copy_image_to_buffer` straight into the
//!   resolved title buffer, a GPU write: the buffer is title memory, so
//!   there is no read-back step. There are no stand-in formats: copies
//!   between formats of one view family go through, anything else is
//!   skipped and counted (`copy_format`).
//! - **Resolve** (L11): `Recorder::resolve` of the extent both images have.
//! - **Clears** (L12, L13): the view records are decoded as P5b's targets
//!   are (`target_view`); the title's rectangles (none: all) are clamped to
//!   the view.
//!
//! What is not done is skipped and counted, never guessed ([`counts`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use ash::vk;
use victory_decode::barrier::{Barrier as TitleBarrier, Decoded};
use victory_mem::Range;
use victory_vk::addr::{AddrTable, Resolved};
use victory_vk::backend::Backend;
use victory_vk::fmt::copy_format;
use victory_vk::list::{ColorTarget, DepthTarget, Recorder};
use victory_vk::sync::{ConsoleBarrier, barrier_access, barrier_sync};
use victory_vk::tex::Texture;
use windows::Win32::Foundation::RECT;

use super::{Phase, Side, TargetErr, TargetView, target_view};

/// Wave 19A: r1z2 depth planes copied by `Recorder::depth_to_depth` (no
/// buffer): `[copies, bytes]` (the `vk w19a (10 s)` line).
pub(crate) static W19A_R1Z2: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
use crate::object::This;
use crate::resource::PlacedFootprint;
use crate::vk_tex::{TexImage, TexKey, VkTexture};

mod barrier_plan;
mod barriers;
mod clears;
mod copy;
mod counters;
mod footprint;
mod subresource;

pub(in crate::vklist) use barrier_plan::TextureBarrier;
pub(crate) use barriers::*;
#[cfg(test)]
use clears::*;
pub(crate) use counters::*;
pub(crate) use footprint::*;
pub(crate) use subresource::*;

/// The use kind of a clear of `m`: `CLEAR_FULL` when `whole` (every texel
/// of the view, every aspect) and the view is all of the image (its only
/// mip and every layer at the image's size), else `CLEAR_PART`.
fn full_kind(m: &super::TargetView, whole: bool) -> u8 {
    use crate::vk_alias_own::kind;
    let d = &m.snap.desc;
    let all = m.mip == 0
        && d.mips == 1
        && m.first_layer == 0
        && m.layers >= d.layers
        && m.extent.width >= d.extent.width
        && m.extent.height >= d.extent.height
        && d.extent.depth <= 1;
    if whole && all {
        kind::CLEAR_FULL
    } else {
        kind::CLEAR_PART
    }
}

// ---- the title's arguments --------------------------------------------

/// A copy location as the title passes it (`list.rs`'s `CopyLocation`): a
/// resource, then a subresource index (kind 0, in the footprint's offset) or
/// a placed footprint (kind 1).
#[derive(Clone, Copy)]
pub(crate) struct Location {
    pub resource: This,
    pub kind: u32,
    pub footprint: PlacedFootprint,
}

const SUBRESOURCE: u32 = 0;
const FOOTPRINT: u32 = 1;

// ---- the recording ------------------------------------------------------

/// The open recording and what a copy needs of its list.
struct Open<'a> {
    b: &'static Backend,
    snap: &'a mut Arc<AddrTable>,
    rec: &'a mut Recorder,
    /// The textures the list names, at the images it records against
    /// (WP-20b snapshots): held until its recording has run.
    holds: &'a mut Vec<super::Held>,
    /// The recording's uses of alias-pool images (`vk_alias_own`).
    alias: &'a mut crate::vk_alias_own::InList<Arc<TexImage>>,
    /// The texback textures the recording writes (`crate::vk_texback`).
    back: &'a mut Vec<Arc<VkTexture>>,
    /// Wave 17A ([`Side::w17a`]).
    w17a: bool,
}

impl Side {
    /// The open recording for a copy, clear or resolve: what the recording
    /// deferred goes in first (Wave 17A, [`Side::flush_deferred`]).
    fn open(&mut self) -> Option<Open<'_>> {
        self.flush_deferred();
        self.open_raw()
    }

    /// [`Side::open`] without the flush: for barriers, which neither read
    /// nor write what was deferred.
    fn open_raw(&mut self) -> Option<Open<'_>> {
        let Side {
            b,
            snap,
            phase,
            holds,
            failed,
            alias,
            back,
            w17a,
            ..
        } = self;
        if failed.is_some() {
            skip(Why::NoRecording, "a call after a failure");
            return None;
        }
        let Phase::Open(rec) = phase else {
            skip(Why::NoRecording, "a call on a list that is not recording");
            return None;
        };
        Some(Open {
            b,
            snap,
            rec,
            holds,
            alias,
            back,
            w17a: *w17a,
        })
    }
}

/// Counts a skip, if there was one.
fn done(r: Result<(), Why>, what: &str) {
    if let Err(why) = r {
        skip(why, what);
    }
}

/// The title address of `len` bytes at `offset` of a title buffer, if they
/// are inside it.
fn title_range(buffer: This, offset: u64, len: u64) -> Result<u64, Why> {
    let (data, size) = crate::resource::buffer_bytes(buffer).ok_or(Why::Kind)?;
    let end = offset.checked_add(len).ok_or(Why::Bounds)?;
    if end > size {
        tracing::warn!(offset, len, size, "vk: a copy outside its buffer");
        return Err(Why::Bounds);
    }
    Ok(data as usize as u64 + offset)
}

/// The vk texture of a title texture (made at its first use, P2b). Every
/// caller is a copy, a footprint copy or a resolve, and a texture one of them
/// names, as source or destination, is flagged for good (WP-M28
/// `note_copy_src`): a list that is re-executed reads it later with no heap
/// slot to say so, so it never goes stale.
fn texture_of(resource: This) -> Result<Arc<VkTexture>, Why> {
    let (data, desc) = crate::resource::texture_memory(resource).ok_or(Why::Kind)?;
    crate::vk_tex::register();
    crate::vk_tex::global()
        .get_or_create(
            TexKey::Resource(resource as usize),
            &desc.plain(),
            data as usize as u64,
        )
        .inspect(|t| {
            t.note_copy_src();
        })
        .map_err(|e| {
            tracing::warn!(error = ?e, "vk: no texture for a copy");
            Why::NoTexture
        })
}

/// The array layers of `t` a title subresource index counts (a 3-D
/// texture's slices are depth, not layers).
fn layers_of(t: &Texture) -> u32 {
    if t.desc.image_type == vk::ImageType::TYPE_3D {
        1
    } else {
        t.desc.layers.max(1)
    }
}

/// The subresource index `index` of `t`.
fn sub_of(t: &Texture, index: u32) -> Result<Sub, Why> {
    let mut sub = split_subresource(index, t.desc.mips.max(1), layers_of(t)).ok_or(Why::Bounds)?;
    sub.level = sub.mip.checked_sub(t.first_level).ok_or(Why::NotHeld)?;
    Ok(sub)
}

/// The image layer `sub` is, for a Vulkan subresource.
fn base_layer(t: &Texture, sub: Sub) -> u32 {
    if t.desc.image_type == vk::ImageType::TYPE_3D {
        0
    } else {
        sub.layer
    }
}

/// The aspect `sub` of `t` is, if `t` has it.
fn aspect_of(t: &Texture, sub: Sub) -> Result<vk::ImageAspectFlags, Why> {
    plane_aspect(aspects_of(t.format), sub.plane).ok_or(Why::Bounds)
}

impl Open<'_> {
    /// The card's home of `len` bytes at title address `address`.
    fn card(&mut self, address: u64, len: u64) -> Result<Resolved, Why> {
        self.b
            .resolve(&mut *self.snap, address, Some(len))
            .map_err(|_| Why::Unresolved)
    }

    /// The current image of `resource`'s vk texture, held by the list with
    /// its texture (WP-20b: the copy records against this very image, which
    /// a swap may replace meanwhile; one hold per image).
    fn texture(&mut self, resource: This) -> Result<Arc<TexImage>, Why> {
        let held = super::Held::new(&texture_of(resource)?);
        let snap = held.snap.clone();
        if !self.holds.iter().any(|h| Arc::ptr_eq(&h.snap, &snap)) {
            self.holds.push(held);
        }
        Ok(snap)
    }

    /// A copy or resolve writes title texture `resource`: a texback texture
    /// is read back at the recording's close (`crate::vk_texback`).
    fn written(&mut self, resource: This) {
        if crate::texback::any()
            && let Some(t) = crate::vk_tex::global().lookup(&TexKey::Resource(resource as usize))
        {
            crate::vk_texback::note(self.back, &t);
        }
    }
}

#[cfg(test)]
mod tests;
