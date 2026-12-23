//! The vk side of the title's pipeline states (`VICTORY_BACKEND=vk`, work
//! package P4; `victory-notes/vk/WORK-PACKAGES.md`, `frontend-surface-2026-12-02.md`
//! §3.6 X01-X03 and X08).
//!
//! `pipeline.rs` calls [`make`] at the end of each create entry point, when
//! this process runs on vk and the backend was made. A pipeline then holds a
//! [`VkPso`]:
//!
//! - **compute**: the shader's translation (`Shader::translated`, the same
//!   one the D3D12 host uses) is converted from DXIL to SPIR-V with the
//!   root layout its [`victory_shader::emit::HostShader`] names
//!   (`RootLayout::for_title`, bounded root views: D3, main 12-02; with
//!   `VICTORY_VK_W30_BDA_ROOTS` room-checked device addresses instead,
//!   `RootLayout::bda_rooms`), and the
//!   backend's compile pool is asked for the pipeline at once; the ticket
//!   stays on the PSO ([`VkPso::compute_ticket`]).
//! - **graphics**: every stage is converted at create, each at its own place
//!   in the push block (`RootLayout::push_base`, the vertex or mesh stage
//!   first, then pixel, then geometry), and kept with the [`PsoState`] of the
//!   stream. No Vulkan pipeline exists yet: a `GraphicsKey` bakes the formats
//!   of the targets *as bound* (run 289), so the recorder (P5) asks
//!   [`graphics`] at the draw with the bound formats and gets a ticket, one
//!   per distinct key, cached on the PSO.
//!
//! [`key_of`] is the pure part: the title's [`PsoState`] and the bound
//! formats to a `GraphicsKey`.
//!
//! Not translated (as on the D3D12 host): domain, hull and amplification
//! stages, a title geometry shader beside rectangle lists, and a plain
//! graphics description (`create_graphics`), which carries no state. Such a
//! PSO is [`Kind::Refused`], with the reason, once logged.

use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use ash::vk;
use victory_decode::pso::{InputElement, PsoState, subobject_len};
use victory_shader::emit::StaticSampler;
use victory_shader::{Container, FourCC};
use victory_vk::backend::Backend;
use victory_vk::desc::SamplerDesc;
use victory_vk::shader::cache::Key;
use victory_vk::shader::keep::Kept;
use victory_vk::shader::layout::{RootLayout, Spirv, Stage, Target};
use victory_vk::shader::pipeline::{
    Blend, DepthStencil, GraphicsKey, Layouts, PrimeReport, Raster, StencilFace, Ticket,
    VertexAttr, Warmed,
};
use victory_vk::shader::times::{self, Work};

use crate::pipeline::{Shader, Translated};

mod bound;
mod key;
mod make;
mod passes;
mod pso;
mod revision;
mod stream;
mod translate;

pub(crate) use bound::*;
pub(crate) use key::*;
pub(crate) use make::*;
use passes::*;
pub(crate) use pso::*;
pub use revision::*;
pub(crate) use stream::*;
pub(crate) use translate::*;

/// The console's own primitive topology types (`pipeline/host.rs`).
const RECTANGLES: u32 = 19;
const QUADS: u32 = 32;

/// `E_FAIL`-free errors: every failure here is a reason in words.
type Why = String;

/// r1z4: why a rectangle-list draw has no pipeline, as `vklist` counts it:
/// the title's own geometry shader needs the stage the rectangles need.
pub(crate) const WHY_RECT_TITLE_GS: &str =
    "a geometry shader drawing rectangle lists (both need the geometry stage)";
/// Whether a pipeline's topology type is the console's rectangle list.
pub(crate) fn is_rect_type(topology_type: u32) -> bool {
    topology_type == RECTANGLES
}

/// r1z4: the rectangle stage could not be made (the reason follows).
pub(crate) const WHY_RECT_NO_STAGE: &str = "no rectangle geometry stage";

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The vk backend, when this process runs on it and it was made.
fn active() -> Option<&'static Backend> {
    if !crate::backend::on() {
        return None;
    }
    if cfg!(test) {
        crate::backend::vk_if_made()
    } else {
        crate::backend::vk()
    }
}

/// The pipeline compile pool's load, for the stats overlay: compile jobs
/// queued or being made (the last count if the pool's lock is busy just now:
/// `busy_try` never waits) and jobs finished so far. `(0, 0)` without a
/// backend. Looked at four times a second, by the sampler's thread.
pub(crate) fn compile_load(last_busy: usize) -> (usize, u64) {
    match active() {
        Some(b) => (
            b.compile.busy_try().unwrap_or(last_busy),
            victory_vk::shader::pipeline::jobs_finished(),
        ),
        None => (0, 0),
    }
}

/// Whether this process runs on vk (the stream's state is only read then).
pub(crate) fn wanted() -> bool {
    crate::backend::on()
}

#[cfg(test)]
mod test_spirv;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod h23_tests;
