//! The console's GPU object encodings, decoded to plain data that both host
//! paths (victory-gpu's D3D12 and victory-vk's Vulkan) build from, so the
//! two can't read the title differently (frontend-surface note §4, P0).
//!
//! Rules: no `windows` or `ash` types, no I/O, no globals; every decoder is a
//! pure function of its input and has golden tests whose inputs come from
//! victory-gpu's existing tests or logs (cite the source). Builds and tests
//! on t3 as well as Windows.
//!
//! Modules (helpers E1-E9 of the note; P0a: E1, E2, E8, E9; P0b: E3-E7):
//! - [`texture`] E1: texture layout, footprints, subresources.
//! - [`format`] E2: format rules.
//! - [`view`] E3: view words to neutral views; console samplers.
//! - [`pso`] E4: PSO stream state.
//! - [`root`] E6: root arguments to user-data words.
//! - [`barrier`] E7: barriers and barrier groups.
//! - [`input`] E8: index/vertex views, topology.
//! - [`misc`] E9: command signatures, query kinds, value-wait compares.
//!
//! E5 (translated shader to `RootLayout`) lives in victory-shader.

pub mod barrier;
pub mod format;
pub mod input;
pub mod misc;
pub mod pso;
pub mod root;
pub mod texture;
pub mod view;
