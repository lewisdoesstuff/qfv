//! victory-vk: the Vulkan host backend (`VICTORY_BACKEND=vk`).
//! Plan: victory-notes/redesign/major-redesign-plan-2026-12-02.md (Stage 2);
//! gate: victory-notes/vk/M0-2026-12-02.md; packages: victory-notes/vk/WORK-PACKAGES.md.
//!
//! Platform rule: this crate builds and tests natively on Linux (t3's RTX 3070 Ti)
//! as well as on Windows; Windows-only pieces live behind [`platform`].

pub mod device;
pub mod shader;
pub mod testkit;

pub use ash::vk::Format;
