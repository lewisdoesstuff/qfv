//! vk_mem: victory-mem's homes as Vulkan memory. One file per package
//! (review E1).
//!
//! | class | home | here | package |
//! |---|---|---|---|
//! | A in place (`0x2004`, `0x22004`) | the title's PC pages | [`host_import`] | WP-12 |
//! | C card arena (`0x2404` class C) | ReBAR card memory at the title's address, whole | [`bar`] | WP-13 |
//! | B sections | one card backing page per physical page, made when named; every alias bound to it | [`sparse`] | vk-lead |
//! | textures, targets | card images in sub-allocated arenas; render-target aliasing | [`image_arena`], [`residency`] | WP-14, WP-20 |
//! | uploads, copy-backs | timeline-recycled write-combined slabs | [`staging`] | WP-19 |
//!
//! Every allocation here is **zero-filled on the card before it is first
//! exposed** (Vulkan does not zero memory; review B3c, L28), and destroyed
//! only through `submit::Retire` after its last use (R8).
//!
//! M0 condition 1 (as written in vk/M0-2026-12-02.md): "Pre-touch the
//! sparse pool's 2 MiB regions; keep pages bound and remap rather than
//! unbind." Probe Q2 (12-02): 65,536 regions of 128 GiB in 1.47 s once,
//! 0 MiB of card memory; afterwards 950 binds take 6.0 ms against 23.1.

pub mod bar;
pub mod coalesce;
pub mod host_import;
pub mod image_arena;
pub mod residency;
pub mod sparse;
pub mod staging;

pub use coalesce::{BindRun, coalesce};

use crate::device::Device;

/// Bytes of one sparse page (the card's sparse block: 64 KiB on NVIDIA).
pub const SPARSE_PAGE: u64 = 0x1_0000;

/// The budget now (`VK_EXT_memory_budget`, plus the WDDM figure on Windows).
pub fn budget(dev: &Device) -> victory_mem::Budget {
    todo!("WP-14")
}
