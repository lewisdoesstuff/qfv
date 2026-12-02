//! victory-vk: the Vulkan host backend (`VICTORY_BACKEND=vk`).
//! Plan: victory-notes/redesign/major-redesign-plan-2026-12-02.md (Stage 2);
//! gate: victory-notes/vk/M0-2026-12-02.md; packages: victory-notes/vk/WORK-PACKAGES.md.
//!
//! Platform rule: this crate builds and tests natively on Linux (t3's RTX 3070 Ti)
//! as well as on Windows; Windows-only pieces live behind [`platform`] (with
//! Linux stubs), and nothing else uses `#[cfg(windows)]`.
//!
//! Test names: CPU tests `vk_cpu_…`; card tests `vk_gpu_…`, which open the
//! card only through a GPU lock (`VICTORY_GPU_LOCK=1`: gpu-test.sh here,
//! t3-gpu-test.sh on t3). A package's tests are `#[ignore]`d until it lands.
//!
//! Hard seams (vk-lead only): [`sync`] (barriers, memory ordering, device
//! loss), [`submit`] (order, holdback, fences, retirement), [`mem::sparse`]
//! (sparse ordering and backing), `shader::pipeline::Layouts` and the
//! multi-stage remap in `shader::dxil`, the indirect clamp contract, the
//! [`backend`] integration and victory-gpu's seam. victory-mem's interfaces
//! belong to vk-mem.
//!
//! Revised 12-02 after Neon's review: vk/review-triage-2026-12-02.md.

#![allow(unused_variables)] // skeleton: goes when the last todo!() does

pub mod addr;
pub mod backend;
pub mod desc;
pub mod device;
pub mod error;
pub mod fmt;
pub mod list;
pub mod mem;
pub mod platform;
pub mod query;
pub mod rt;
pub mod shader;
pub mod submit;
pub(crate) mod submit_core;
pub mod sync;
pub mod testkit;
pub mod tex;

/// For the frontend (victory-gpu under feature `vk`): the Vulkan types of `GraphicsKey` and friends.
pub use ash;
pub use ash::vk::Format;
pub use error::{Error, Result};
/// The memory engine crate, so users of the seam name the same types.
pub use victory_mem;
