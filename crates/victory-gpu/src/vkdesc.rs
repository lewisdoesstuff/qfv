//! The vk side of the title's descriptors (`VICTORY_BACKEND=vk`, work package
//! P3; `victory-notes/vk/WORK-PACKAGES.md`, `frontend-surface-2026-12-02.md`
//! §3.5, H01-H09).
//!
//! The title writes records into descriptor memory of its own (`descriptor.rs`
//! gives them their own format: a tag and two words naming a view). Under vk,
//! every way a record changes ends in [`mirror`]: the `Create*View` calls
//! (H02-H06) and the copies (H07) through `descriptor::mirror`, and the raw
//! writes of records into a placed heap (H08) through
//! `descriptor::sync_heaps` and [`sync_record`]. The record is decoded
//! (`victory_decode::view`, P0) and written to victory-vk's heaps; nothing
//! D3D12 runs.
//!
//! **Slots.** The title makes one shader-visible view heap (1,245,184 slots)
//! and one 128-slot sampler heap (runs 1109/1111). Title slot = vk slot: the
//! first heap of each kind that is made claims victory-vk's heap
//! ([`heap_made`]); a second one is logged once, counted, and gets none.
//!
//! **Kinds.** Each view slot remembers the null kind of what it last held, so
//! a record that goes (a stale generation, a released resource, the title
//! zeroing it) writes a null of the kind the shader expects (L14); a slot
//! that never held anything is left as it is.
//!
//! **Textures** (P3b). [`texture_view_fast`] gets the texture a record names from
//! `vk_tex` (`lookup`, else `get_or_create`, keyed by the resource as the
//! recorder keys it), makes its view with `ViewCache::get` ([`look`] decodes
//! the record, formats through `pc_format` and `fmt::from_dxgi`, the pair
//! `vk_tex::texture_desc` made the image with), writes the image descriptor
//! and notes the slot with `ViewCache::note_slot`. A texture that cannot be
//! made yet leaves a null of the slot's kind and a count
//! ([`Counts::textures_pending`]); a record the texture cannot show
//! ([`TexCounts::unsupported`]) the same.
//!
//! **The reverse map** (TexKey → slots, [`Rev`]) holds every slot whose
//! record names a texture, with the record, and is kept on texture writes,
//! on the writes that take a slot away (nulls, buffers: before the new
//! descriptor is stored) and on copies. [`repoint`] re-decodes a key's slots
//! against a texture's image (WP-20b's grow and shrink): `note_slot` moves to
//! the new image first, so vk-mem's `forget_image(old)` finds none of them.
//!
//! **One sampler mapping.** [`sampler_desc`] (the 13- and 27-word records) and
//! [`static_sampler_desc`] (the immediate samplers of P4's `vkpipe`) share
//! the address, comparison and filter decoding.

use std::collections::HashMap;
use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed,
};
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

use ash::vk;
use victory_decode::format::pc_format;
use victory_decode::view::{Reduction, Sampler};
use victory_mem::Range;
use victory_shader::emit::StaticSampler;
use victory_vk::Format;
use victory_vk::backend::Backend;
use victory_vk::desc::{BufferDesc, CopyFlags, NullKind, SamplerDesc, TITLE_SLOTS, ViewDesc};
use victory_vk::{fmt, tex};

use crate::descriptor::{Heap, View};
use crate::object::This;
use crate::sharded::ShardedSet;
use crate::vk_tex::{TexKey, VkTexture};

/// B4: the sync's card path (`VICTORY_VK_GPU_DESC=1`).
pub(crate) mod gpu;

/// True Architecture A: the sync's plain slots decoded on the card
/// (`VICTORY_VK_GPU_DESC_XLAT`, on unless `=0`).
pub(crate) mod arch_a;

/// XLAT-2 (T2.1): the process-wide translated-record cache.
pub(crate) mod xlat2;

/// T3.1 Phase 1: the bindless view table's events
/// (`VICTORY_VK_BINDLESS_VIEWS=1`, default off).
pub(crate) mod bindless;

/// vk-fix-mottled-tex: the image array's consistency audit
/// (`VICTORY_VK_SLOT_AUDIT=1`, diagnostic, default off).
mod slot_audit;

/// Wave 31: the page sync's scan (`VICTORY_VK_W31_DESC_OPT`).
pub(crate) mod w31;

/// Wave 35: constant views and lasting nulls without the full path
/// (`VICTORY_VK_W35_OPT`).
pub(crate) mod w35;

/// Copies that change nothing (`VICTORY_VK_COPY_SAME`).
pub(crate) mod copy_same;

mod copy;
mod counters;
mod fill;
mod heap;
mod key_slots;
mod kinds;
mod leave;
mod look;
mod meters;
mod mirror;
mod own_writes;
mod plan;
mod put;
mod repoint;
mod resolve;
mod rev;
mod rev_shards;
mod sampler;
mod slot_map;
mod sync_page;
mod sync_switches;
mod texture_source;
mod write_view;
mod xlat_buffer;
mod xlat_texture;
mod young;

pub(crate) use copy::*;
pub(crate) use counters::*;
pub(crate) use fill::*;
pub(crate) use heap::*;
pub(crate) use key_slots::*;
pub(crate) use kinds::*;
use leave::*;
pub(crate) use look::*;
pub(crate) use meters::*;
pub(crate) use mirror::*;
pub(crate) use own_writes::*;
pub(crate) use plan::*;
pub(crate) use put::*;
pub(crate) use repoint::*;
use resolve::*;
pub(crate) use rev::*;
pub(crate) use rev_shards::*;
pub(crate) use sampler::*;
pub(crate) use slot_map::*;
pub(crate) use sync_page::*;
pub(crate) use sync_switches::*;
pub(crate) use texture_source::*;
use write_view::*;
pub(crate) use xlat_buffer::*;
pub(crate) use xlat_texture::*;
pub(crate) use young::*;

/// B4's 10 s line and CHECK pass (nothing with the card path off), and
/// T3.1's (nothing with `VICTORY_VK_BINDLESS_VIEWS` off).
pub(crate) fn gpu_log_10s() {
    if let Some(b) = active() {
        gpu::log_10s(b);
        arch_a::log_10s(b);
    }
    bindless::log_10s();
}

/// Sampler slots kept apart for the title's heap (the backend's heap has
/// 4,096; the title's has 128).
const SAMPLER_SLOTS: usize = 4096;

/// Whether this process runs the Vulkan backend.
pub(crate) fn selected() -> bool {
    crate::backend::on()
}

/// The vk backend, when this process runs on it and it was made.
fn active() -> Option<&'static Backend> {
    if !selected() {
        return None;
    }
    if cfg!(test) {
        crate::backend::vk_if_made()
    } else {
        crate::backend::vk()
    }
}

/// The translated-record cache: per thread, direct-mapped, keyed by the
/// record's [`crate::descriptor::record_key`] and valid for one address
/// table (a new table is a new generation: nothing kept from the old one is
/// read). A hit stands only while the record still names its view
/// ([`crate::descriptor::record_still_names`]: an entry's `LIVE`
/// generation; a constant or placed view is whole in its words), checked at
/// each use. Pure (no backend), for the tests.
pub(crate) mod xlat;

/// What a change of the reverse map asks of the view cache's index.
use victory_vk::desc::cache::IndexOp;

#[cfg(test)]
mod tests;
