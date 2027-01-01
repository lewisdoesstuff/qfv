//! True Architecture A (`VICTORY_VK_GPU_DESC_XLAT`, on unless `=0` / `off`):
//! the descriptor sync's plain slots are **decoded on the card**. See
//! `victory_vk::desc::xlat` for the card's program, the runs, the ownership
//! bits and the ordering rules.
//!
//! Per dirty page of the claimed view heap ([`page()`]), per 128-slot group:
//! the page's records are copied (4 KiB, from the sync's own frozen copy of
//! the page) into a staging run of the open batch, and a one-load pre-filter
//! sorts each record:
//!
//! - **Done here** (a CPU slot, nothing to write; as the CPU path's top does
//!   it): an unchanged record (its fingerprint seen; the texture use stamp),
//!   a record not ours over an empty slot or (`VICTORY_VK_DESC_LAZY_NOT_OURS`)
//!   a nonzero one over any slot (its fingerprint noted).
//! - **The card's** (nothing else on the CPU): a record that is not ours
//!   (zeros, garbage), a constant buffer view, a placed raw or structured
//!   buffer view whose shape is on the card, a table entry whose plan is a
//!   plain buffer view (the view dictionary), V3: a table entry whose plan is
//!   a typed buffer view (its texel descriptor packed here for the card
//!   address it resolves to, checked again at each new address table; the
//!   card writes binding 1 too), a null plan or a zero-length view. Class B
//!   sections too: the sparse pool maps them linearly, and their pages are
//!   pinned at the view's creation (`VICTORY_VK_CREATE_TIME_PIN`, required).
//!   Over a slot the card owns: nothing at all. Over a CPU slot whose state is
//!   plain (no image, structure, texture id; V3: a texel
//!   descriptor in binding 1 is fine, seeded so) the slot is handed over
//!   (seeded with whether it holds a buffer descriptor). A buffer view over a
//!   CPU slot holding a plain image (no texel or structure) is
//!   handed over too, its image let go of here first (the reverse map and the
//!   view index, binding 2's null, its title range; V3: one reverse-map hold
//!   a page), as the CPU path does before it writes a buffer over an image.
//! - **The CPU's** (masked in the run): textures, TLAS, samplers, image
//!   nulls, an unknown shape or a dead table entry, and any record over a CPU
//!   slot that holds state the CPU must undo. A card slot taken back gets the
//!   CPU's conservative state (no fingerprint, a storage buffer with a strides
//!   entry, V3: a texel descriptor when the card may have written binding 1),
//!   so the CPU path rewrites all of binding 0 and the strides entry, in the
//!   group's open run's lane (`XCore::take_slot_lit`: the card makes them, in
//!   single-writer order behind its earlier writes), and binding 1 behind the
//!   card's writes (`Core::cpu_write_texel`).
//!
//! The CPU slots of a page then run the CPU path once ([`sync_page_body`],
//! inner) over the pre-filter's list, their words and fingerprints decoded.
//!
//! Copies (`copy_views`) into or out of card slots stage their destination
//! records the same way; a single record (`mirror`) over a card slot is staged
//! alone. Slots the card deferred (unbound arenas) are synced by the CPU at
//! the next page (`take_deferred`).
//!
//! `VICTORY_VK_GPU_DESC_XLAT_VERIFY=<n>`: one card slot in `n` a batch (`1`:
//! every one, seconds a frame): its expected binding 0
//! and strides entry is made by the CPU path's own resolve and packing (the
//! sync's address table snapshot) and compared with what the card wrote once
//! its batch is done (`verify_mismatches`, the first ones in full). A slot
//! staged again by a later batch since (whose prelude may have run already),
//! or deferred by the card (the CPU syncs it again), is skipped.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_vk::desc::gpu::{GpuDesc, Writer};
use victory_vk::desc::xlat::{self as xl, GROUP_SLOTS, XCore, XlatGpu};

use super::*;

// V4: texture views on the card (the image table's book and its hooks).
pub(super) mod img;

mod classify;
mod counters;
mod lanes;
mod page;
mod report;
mod stage;
mod verify;

pub(crate) use counters::*;
// `vkdesc` has counters of its own by these names.
use classify::*;
use counters::COUNTS;
use lanes::*;
pub(in crate::vkdesc) use page::*;
pub(crate) use report::*;
pub(crate) use stage::LockBatchScope;
use stage::*;
use verify::*;

pub(crate) use img::met_lately as entry_met_lately;

// ---- switches ------------------------------------------------------------------

/// V4 part 1 (`VICTORY_VK_GPU_DESC_XLAT_NULL_IMG`, on unless `=0` / `off`):
/// image null plans of the view dictionary made on the card (binding 0's
/// null of the kind; binding 2's where the card's image was).
fn null_img_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_VK_GPU_DESC_XLAT_NULL_IMG")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "off")
        )
    })
}

std::thread_local! {
    /// Set while this thread runs the CPU path for slots the pre-filter
    /// left to it (no staging inside).
    static INNER: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` with the CPU path's own handling (no staging).
fn inner<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            let _ = INNER.try_with(|c| c.set(self.0));
        }
    }
    let was = INNER.try_with(|c| c.replace(true)).unwrap_or(true);
    let _r = Reset(was);
    f()
}

#[inline(always)]
fn in_inner() -> bool {
    INNER.try_with(Cell::get).unwrap_or(true)
}

/// The card's writer, when true Architecture A runs this sync: the writer
/// is on, create-time pins are on (class B on the card), and nothing the
/// pre-filter does not mirror is on (the bindless view table, the sync's
/// A/B, the view split's timers).
#[inline]
pub(super) fn on(b: &Backend) -> Option<(&GpuDesc, &XlatGpu, &XCore)> {
    let g = b.heap.gpu_desc()?;
    let xg = g.xlat.as_ref()?;
    let x = g.core.x.as_ref()?;
    if !crate::create_pin::on() || bindless::on() || sync_ab_mask() != 0 || view_split_on() {
        once_off();
        return None;
    }
    Some((g, xg, x))
}

fn once_off() {
    static SAID: AtomicBool = AtomicBool::new(false);
    once(&SAID, || {
        let why = if !crate::create_pin::on() {
            "VICTORY_VK_CREATE_TIME_PIN is off (class B slots pin per slot)"
        } else if bindless::on() {
            "the bindless view table is on"
        } else if sync_ab_mask() != 0 {
            "VICTORY_VK_SYNC_AB is set"
        } else {
            "VICTORY_VK_VIEW_SPLIT is on"
        };
        tracing::info!(why, "vk true-arch-a: the sync stays on the CPU");
        eprintln!("victory-vk: true-arch-a: the sync stays on the CPU: {why}");
    });
}

/// Whether the card owns `slot` (its sync state is stale).
#[inline]
pub(super) fn gpu_owned(b: &Backend, slot: u32) -> bool {
    b.heap
        .gpu_desc()
        .and_then(|g| g.core.x.as_ref())
        .is_some_and(|x| x.gpu.get(slot))
}

#[cfg(test)]
mod tests;
