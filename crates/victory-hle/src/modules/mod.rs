//! Implementations, one module per area of the console API.
//!
//! Adding an API: write an `extern "system"` function named exactly like
//! the import, then list it with `hle_export!` in the module's `module()`.
//! Run `victory census` over your titles to see what is still missing.
//!
//! Planned areas (driven by census results, not by completeness):
//! `file` (package paths), `thread` (TLS callbacks for title threads),
//! `xaudio2`, `xstore` stubs.

#[cfg(windows)]
mod affinity;
#[cfg(windows)]
pub mod apu;
pub mod audio;
pub mod d3d12x;
pub mod display;
pub mod dsp;
#[cfg(windows)]
pub mod dstorage;
#[cfg(windows)]
pub mod fidelityfx;
#[cfg(windows)]
pub mod files;
pub mod gameinput;
pub mod kernel;
#[cfg(windows)]
pub mod lifecycle;
pub mod live_prompts;
#[cfg(windows)]
pub mod media;
#[cfg(windows)]
pub(crate) mod memory;
pub mod mouselook;
#[cfg(windows)]
pub mod net;
mod prompts;
pub mod speech;
pub mod storage;
#[cfg(windows)]
mod waits;
pub mod xasync;
pub mod xboxbvh;
pub mod xg;
pub mod xgame;
pub mod xgameruntime;
pub mod xgamesave;
pub mod xgameui;
#[cfg(windows)]
pub mod xmem;
pub mod xnetworking;
pub mod xpackage;
pub mod xstore;
pub mod xsystem;
pub mod xuser;

use crate::HleModule;

pub(crate) fn all() -> Vec<HleModule> {
    let mut all = vec![
        kernel::module(),
        xgameruntime::module(),
        gameinput::module(),
        d3d12x::module(),
        audio::module(),
        dsp::module(),
        xg::module(),
    ];
    #[cfg(windows)]
    all.push(apu::module());
    #[cfg(windows)]
    all.push(media::module());
    #[cfg(windows)]
    all.push(dstorage::module());
    #[cfg(windows)]
    all.push(files::module());
    #[cfg(windows)]
    all.push(lifecycle::module());
    #[cfg(windows)]
    all.push(net::module());
    #[cfg(windows)]
    all.push(xmem::module());
    // W43 (`VICTORY_VK_CLASS_A_FAST_COMMIT`, on; `=0`: these imports stay
    // the host's): the title's commits and frees, noted for class A uploads.
    #[cfg(windows)]
    if memory::serving() {
        all.push(memory::module());
    }
    // `VICTORY_TITLE_WAITS`, with a card timeline only: the title's own waits,
    // timed. Without one these imports stay the host's.
    #[cfg(windows)]
    if waits::serving() {
        all.push(waits::module());
    }
    #[cfg(windows)]
    all.push(xsystem::module());
    // Vulkan RT cores (`VICTORY_VK_HW_RT=1`, step 5c/d/e/f): the title's
    // `XboxBvhBuilder.dll` is ours, its structures are built by the card.
    if victory_gpu::vkrt::requested() {
        all.push(xboxbvh::module());
    }
    // `VICTORY_TITLE_AFFINITY=ignore` only (PR #3635): unset, these imports
    // stay the host's.
    #[cfg(windows)]
    if affinity::serving() {
        all.push(affinity::module());
    }
    all
}
