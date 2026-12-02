//! Rung 0.5: the core proves itself without the title (BRINGUP.md). One
//! in-process test over the real [`Backend`](crate::backend::Backend), the
//! real engine, `MemRelease`, `CopyBack`, `HostImport` and `add_arena`, with
//! the memory half's inputs (what xmem registers) played by [`fixture`]. No
//! P2-P8 frontend wiring.
//!
//! - [`fixture`]: vk-mem's stand-in for xmem (class B pages with two aliases,
//!   a class A host reservation, page bytes, a recording protector, CPU
//!   touches) and the accessors the pass conditions read.
//! - The test body (graphics and compute lists, value wait, fence slots,
//!   copy-back while work is held, ring wrap): vk-lead, on top of this.

#[cfg(test)]
mod core;
pub(crate) mod fixture;
mod flip;
