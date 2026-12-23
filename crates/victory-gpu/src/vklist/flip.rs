//! PresentX under vk (`VICTORY_BACKEND=vk`, work package P8;
//! `victory-notes/vk/WORK-PACKAGES.md`, `frontend-surface-2026-12-02.md` §3.8
//! P01-P03 and §3.9 B01, B07).
//!
//! `queue.rs`'s `present_now` calls [`present`] on a vk queue instead of the
//! D3D12 host (no held-work release, no `Host::present`, no shot, renderdoc,
//! dump or reload). The backend-independent parts of the present keep
//! running there: `FRAMES`, the power-of-two line, the frame log, `ab`,
//! `bench` and `samestores`.
//!
//! The flip: plane 0's first resource is the title's back buffer. Its vk
//! texture (the one the lists drew into: [`crate::vk_tex`]) becomes a
//! `FlipSource` of its own level-0 extent and format, and `Backend::present`
//! queues the blit and the present on the graphics queue behind whatever the
//! queue holds (the submitter orders it, as any item). The source texture
//! rests in `GENERAL`, as every image does; the flip's item keeps the
//! `Arc<VkTexture>` until it has run.
//!
//! The window is made at the first flip (`window::window`, once the D3D12 presenter's
//! own, at the source's size) and handed to `Backend::attach_window` with the
//! D3D12 presenter's vsync choice (`Present(0, 0)`: off).
//!
//! The capture (B07): at the frames `crate::capture::wanted` names (the
//! `capture-now` trigger, `VICTORY_CAPTURE_FRAMES`, and in diagnostics builds
//! the power-of-two frames), the source is read back once the flip's epoch
//! has passed, converted to RGBA8 and saved as the D3D12 path saves it
//! (`capture::save`: `frame-<n>.png` in the capture folder, at half size).
//!
//! Frame pacing (P03) stays shared; R13's two frames in flight are in
//! `Backend::present`.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};

use ash::vk;
use victory_vk::backend::{Backend, FlipOverlay, FlipPlane, FlipSource, OverlayBuf, Presented};
use victory_vk::platform::Window;
use victory_vk::submit::GpuEpoch;

use crate::object::This;
use crate::vk_tex::{TexKey, VkTexture};

mod pacer;

mod capture;
mod capture_picks;
mod counters;
mod magenta;
mod overlay;
mod present;
mod small_textures;
mod window;
mod writes;

pub(crate) use capture::*;
pub(crate) use capture_picks::*;
pub(crate) use counters::*;
use magenta::*;
pub(crate) use overlay::*;
pub(crate) use present::*;
pub(crate) use small_textures::*;
pub(crate) use window::*;
pub(crate) use writes::*;

/// `VICTORY_VSYNC`: wait for the display's vertical blank. Off unless
/// `1`/`true`/`on` (the D3D12 presenter's `Present(0, 0)`, not
/// synchronised, as it always was). Read once.
fn vsync_enabled() -> bool {
    static VSYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VSYNC.get_or_init(|| pacer::vsync_from(std::env::var("VICTORY_VSYNC").ok().as_deref()))
}

/// Frames between two tries to attach the window after a failure.
const RETRY_FRAMES: u64 = 300;

/// Counts this present for the frame line and the window's caption, as the
/// D3D12 presenter does. The draws vklist recorded since the last present go
/// into the shared draw count first, so the line's draws/frame counts them.
fn meter_present() {
    static DRAWS_SEEN: AtomicU64 = AtomicU64::new(0);
    // Frame pacing (12-09/12-10): read each frame so the in-run A/B flips
    // them. The present gate and the present skip are off (`=1` on); the
    // card-base stock is on (`=0` off; vk-tic-rt-alloc-opt, epoch-gated).
    victory_vk::submit::set_present_gate(crate::toggled!("VICTORY_VK_PRESENT_GATE"));
    victory_vk::submit::set_present_skip(crate::toggled!("VICTORY_VK_PRESENT_SKIP"));
    // H26: opt-in wait before `vkQueuePresentKHR` and flip run-ahead (off by
    // default after Windows NVIDIA 4K A/B showed +2.5 ms mean / +8.4 ms p99;
    // `=1` / `on` or A/B bit enables).
    victory_vk::submit::set_present_wait_before_khr(
        crate::toggled!("VICTORY_VK_PRESENT_WAIT_BEFORE_KHR")
            || victory_vk::submit::present_wait_before_khr_env(),
    );
    victory_vk::mem::cardbase::set_stock(crate::toggled!("VICTORY_VK_CARD_BASE_STOCK", on));
    let Some(hwnd) = attached_window() else {
        return;
    };
    crate::draw::add_drawn(draws_since(&DRAWS_SEEN, crate::vklist::counts().draws));
    crate::frame_line::vk_presented(hwnd);
}

/// Live frame-rate pacer controls exposed to the in-game menu.
pub(crate) fn current_fps_limit() -> u32 {
    pacer::current_fps_limit()
}

pub(crate) fn set_fps_limit(fps: u32) {
    pacer::set_fps_limit(fps);
}

/// Tests only: the window is hidden, never shown on the desktop.
#[cfg(test)]
static HIDDEN: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
mod tests;
