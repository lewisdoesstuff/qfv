//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
mod buffer_view;
#[cfg(windows)]
pub(crate) use buffer_view::buffer_range;
/// Views at texture handles go with the handle.
#[cfg(windows)]
mod handle_views;
// vk-sync-page-fast: the submit thread's sync as one pipeline.
#[cfg(windows)]
mod sync_pipe;
#[cfg(windows)]
pub(crate) use handle_views::{handle_gone, handles_waited};

mod heaps;
pub(crate) use heaps::*;
mod sync_take;
use sync_take::*;
mod sync_background;
use sync_background::*;
mod sync_vk;
pub(crate) use sync_vk::*;
mod sync_report;
use sync_report::*;
mod sync_pages;
pub(crate) use sync_pages::*;
mod target_records;
pub(crate) use target_records::*;
mod view_table;
pub(crate) use view_table::*;
mod record_words;
pub(crate) use record_words::*;
mod shapes;
pub(crate) use shapes::*;
mod entry_memo;
use entry_memo::*;
mod quick;
pub(crate) use quick::*;
mod records;
pub(crate) use records::*;
mod create;
pub(crate) use create::*;
mod copy;
pub(crate) use copy::*;

/// A shader view or sampler as the title described it: the neutral type in
/// victory-decode, shared with the Vulkan path.
pub(crate) use victory_decode::view::View;

/// T3.1's hooks into the view table (`crate::vkdesc::bindless`): nothing in
/// a build without vk, nothing with `VICTORY_VK_BINDLESS_VIEWS` off.
mod bindless {
    #[cfg(windows)]
    const _: () = assert!(
        super::GENERATIONS == victory_vk::desc::view_table::abi::GEN_MASK,
        "the view table's generation bits are the records'"
    );

    #[inline]
    pub(super) fn on() -> bool {
        #[cfg(windows)]
        {
            crate::vkdesc::bindless::on()
        }
        #[cfg(not(windows))]
        {
            false
        }
    }

    /// `Views::entry` made entry `i` (under the view lock: noted only).
    #[inline]
    pub(super) fn made(i: u32, generation: u32) {
        #[cfg(windows)]
        crate::vkdesc::bindless::made(i, generation);
        #[cfg(not(windows))]
        let _ = (i, generation);
    }

    /// `forget` let entry `i` at `generation` go (under the view lock).
    #[inline]
    pub(super) fn forgot(i: u32, generation: u32) {
        #[cfg(windows)]
        crate::vkdesc::bindless::forgot(i, generation);
        #[cfg(not(windows))]
        let _ = (i, generation);
    }

    /// `record` wrote a record naming entry `i` (no lock held).
    #[inline]
    pub(super) fn recorded(i: u32, generation: u32, view: &super::View) {
        #[cfg(windows)]
        crate::vkdesc::bindless::recorded(i, generation, view);
        #[cfg(not(windows))]
        let _ = (i, generation, view);
    }
}

#[cfg(test)]
mod tests;

#[cfg(all(windows, test))]
mod snap_tests;
