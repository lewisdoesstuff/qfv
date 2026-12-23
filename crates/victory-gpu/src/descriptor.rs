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
/// Views at texture handles go with the handle.
#[cfg(windows)]
mod handle_views;
// vk-sync-page-fast: the submit thread's sync as one pipeline.
#[cfg(windows)]
mod sync_pipe;

#[cfg(windows)]
pub(crate) use buffer_view::buffer_range;
#[cfg(windows)]
pub(crate) use handle_views::{handle_gone, handles_waited};

mod copy;
mod create;
mod entry_memo;
mod heaps;
mod quick;
mod record_words;
mod records;
mod shapes;
mod sync_background;
mod sync_pages;
mod sync_report;
mod sync_take;
mod sync_vk;
mod target_records;
mod view_table;

pub(crate) use copy::*;
pub(crate) use create::*;
use entry_memo::*;
pub(crate) use heaps::*;
pub(crate) use quick::*;
pub(crate) use record_words::*;
pub(crate) use records::*;
pub(crate) use shapes::*;
use sync_background::*;
pub(crate) use sync_pages::*;
use sync_report::*;
use sync_take::*;
pub(crate) use sync_vk::*;
pub(crate) use target_records::*;
pub(crate) use view_table::*;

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
