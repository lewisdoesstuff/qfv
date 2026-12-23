//! The vk side of the title's command lists (`VICTORY_BACKEND=vk`, work
//! package P5; `victory-notes/vk/WORK-PACKAGES.md`, `frontend-surface-2026-12-02.md`
//! §3.2 L01-L05, L15, L16, L18-L30).
//!
//! `list.rs` calls in here at the start of each list method, before
//! `defer!`, when the list was made while the vk backend existed: it then
//! holds a [`Side`], a `victory_vk::list::Recorder` per recording. The
//! recording is begun at `CreateCommandList[X]` and at `Reset[X]`, finished
//! at `Close` into a `Recorded` kept on the list, and handed to the
//! submitter by `ExecuteCommandLists` ([`execute`]).
//!
//! What the title sets is kept as it is on D3D12 (`draw::State`): a root
//! array per bind point (tables hold the handle, constants the values, views
//! the address), the bound pipeline and heaps. At each dispatch or draw the
//! stage's user-data words are computed as `draw::State::bind` computes them
//! (`victory_decode::root`; a table's word is its byte offset in its heap,
//! which is the vk heap slot times 32: the vk heap's slots are the title
//! heap's indices, P3), then given to the recorder once per stage together
//! with the stage's root views.
//!
//! Card addresses always go through `Backend::resolve` with the recording's
//! address snapshot (`Backend::addr`, taken at `begin`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use ash::vk;
use victory_decode::input::{IndexView, RECTANGLES, VertexView};
use victory_decode::root::{HostWord, Root, UserValue, Wants, host_word, user_value, view_bias};
use victory_mem::Range;
use victory_shader::RootType;
use victory_shader::emit::{
    HostShader, SLOT_STRIDES, USER_MEMORY_BASE, USER_VIEW_ADDRESS, USER_VIEW_BIAS, UserData,
};
use victory_vk::addr::AddrTable;
use victory_vk::backend::Backend;
use victory_vk::desc::ViewDesc;
use victory_vk::list::{Bind, ColorTarget, DepthTarget, Recorder};
use victory_vk::shader::layout::{RootLayout, RootViewKind, Stage};
use victory_vk::shader::pipeline::Pipeline;
use victory_vk::submit::Executable;
use victory_vk::submit::QueueKind;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

use crate::object::This;
use crate::pipeline::Shader;
use crate::vk_tex::{TexImage, TexKey, VkTexture};
use pipe_wait::{Wait, wait_ticket};

/// Copies, clears, resolves and barriers (P6).
pub(crate) mod copies;
/// DLSS Super Resolution in place of the title's FidelityFX upscale.
pub(crate) mod dlss;
/// Draws into R9G9B9E5 targets through an RGBA16F stand-in (`VICTORY_VK_E5_TARGETS`).
pub(crate) mod e5_targets;
/// DLSS Frame Generation's inputs (`VICTORY_DLSS_G`): the HUD-less and UI
/// copies at the interface composite, the depth and motion vectors at the
/// upscale.
pub(crate) mod fg;
/// PresentX: the flip into the title's window and the capture (P8).
pub(crate) mod flip;
/// Depth clears held for a following `RESUMMARIZE_HTILE` (the mirror, 12-19).
pub(crate) mod held_clear;
/// `VICTORY_VK_MESH_YZ_AUDIT`: which mesh programs run X-only indirect records.
pub(crate) mod mesh_audit;
/// Black mirrors: the mirror TAA's root table 1 entry 6 CBV checked for a zero address.
pub(crate) mod mirror_cbv;
/// A recording's wait for a pipeline of the compile pool.
mod pipe_wait;
/// DLSS Ray Reconstruction (Wave C): the G-buffer and hit-distance captures
/// and the evaluation.
pub(crate) mod rr;
/// Value writes and waits, ExecuteIndirect and queries (P7).
pub(crate) mod values;

mod held;
pub(crate) use held::*;
mod wait_budget;
use wait_budget::*;
mod counters;
pub(crate) use counters::*;
mod user_words;
pub(crate) use user_words::*;
mod stage_facts;
pub(crate) use stage_facts::*;
mod pipe_cache;
use pipe_cache::*;
mod keep;
pub(crate) use keep::*;
mod alias;
pub(crate) use alias::*;
mod targets;
pub(crate) use targets::*;
mod side;
pub(crate) use side::*;
mod bind_memo;
pub(crate) use bind_memo::*;
mod roots;
pub(crate) use roots::*;
mod rec_split;
pub(crate) use rec_split::*;
mod dispatch;
mod draw;
mod lifecycle;
mod state_calls;
pub(crate) use draw::*;
mod watched;
pub(crate) use watched::*;
mod snapshots;
pub(crate) use snapshots::*;
mod calls;
use calls::*;
mod args;
use args::*;
mod table_uavs;
use table_uavs::*;
mod twins;
pub(crate) use twins::*;
mod describe;
use describe::*;
mod program_fences;
use program_fences::*;
mod root_views;
pub(crate) use root_views::*;
mod execute;
pub(crate) use execute::*;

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

static OPEN_SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn say_once(flag: &std::sync::atomic::AtomicBool, what: &str) {
    if !flag.swap(true, Relaxed) {
        tracing::warn!("vk: {what} (said once)");
    }
}

#[cfg(test)]
mod tests;
