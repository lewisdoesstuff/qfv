//! Mip streaming's functions that name memory, replaced whole.
//!
//! Ported from larpcity/larp (GPL-3.0), `apps/larp/src/mips.rs`, with the
//! title's lines as LARP transcribed them; the layer it calls is
//! [`super`] (vk_tex's), the table [`super::table`], and the patching is
//! victory-loader's `mips_tex_hooks` ([`sites`], [`installed`]).
//!
//! The title kept the address of a range of its memory where a texture's
//! levels lived: in the texture's memory field (+0x18) and in a job entry's
//! memory field (+8); it read the levels' bytes into the range, made its
//! views at the address, mapped and unmapped the range's pages and gave it
//! back to its allocator. The functions that did so are replaced whole here
//! (`larp_loader::replace`, no original kept, no byte edited): each is the
//! title's function transcribed branch for branch from its decompilation and
//! its disassembly, its slot, entry and texture writes and its calls as the
//! title's, and only the lines that named memory changed. Where the title
//! asked its allocator for a range, the layer hands out a handle
//! (`larp_gpu::mips`); a read's destination is the layer's buffer for the
//! handle's open change, and no read is made for a change the layer
//! answered from a texture it has on the card (the kept textures: the
//! handle's range names its content, [`At::content`]); a mapping command is
//! a change of the handle's level set or nothing; a free is the handle's
//! release; a view at a handle is the
//! layer's view. The functions run where the title's did: the mip functions
//! on the stream tick's thread under `g_tex_mip_lock`, the address getter and
//! the view writers on whatever thread makes or views a texture, the reader
//! where the title calls it.
//!
//! The count of the stream pool (`xmem_stream_pool_release`) is the title's,
//! except that a small range (one whose rounded size is not a multiple of
//! 64 KiB: the title's own test at its release) is counted at its size where
//! the console counted the bucket blocks the range lay in: added to the
//! residency update's counter when it is handed out, taken from it (or
//! released) when it is given back. The size each small handle was counted
//! at is kept until its release.
//!
//! A loaded texture (a resource's, placed by `tex_init_loaded_q`) is held
//! under the third kind of handle (`larp_gpu::mips::hand_out_loaded`),
//! handed out with the texture's bytes at its place. Replaced whole for
//! it: `tex_init_loaded_q`, which hands out the handle where the title
//! passed the texture's memory to `tex_create_d3d_resource` and tells the
//! layer whether the memory field names it once that call has returned;
//! `tex_release`, for every texture, which tells the layer the field no
//! longer names a loaded handle; the title's CPU readers of loaded texels:
//! the eight CPU sampler view fills (`tex_cpu_view_fill_*_q`), which give
//! their view a plain image of the texture's level, kept for the process's
//! life, and a layout object of this module's ([`plain_layout`]) whose
//! vtable answers for a plain image; and the wind's two
//! (`tex_bc_readback_sync_level0_q`,
//! `tex_wind_entry_level_readbacks_create_q`), which make their readback
//! items as the title does with no copy out and give each a plain image of
//! its level in the title's own allocation, as the title's copy out does,
//! so that the item owns it and frees it with itself. The images come from
//! the layer (`level_image`), on the reader's thread, which waits for the
//! card if it must. A reader's texture with no handle (the title's own
//! fallback textures) goes the title's way. The colour ramp's sampler
//! (`tex_colour_ramp_sample_cpu_q`) stands, and the two calls in it that
//! name texture memory call this module ([`ramp_address`], [`ramp_layout`]).
//! One reader takes no plain image: `tex_rows_u32_read_from_memory_q` reads
//! the texture's memory itself, linearly, and is given the memory's start
//! as it was placed ([`rows_from_memory`]). A view of
//! any texture whose address is a handle is the layer's view of the handle,
//! with a resource object or without one ([`placed_view`]).
//!
//! Notation: `cur` the levels an entry holds now (qword 0 bits 0-2), `w` the
//! levels it wants (bits 61-63), `n` the class's count of levels that reload
//! whole (class dword +4 bits 24-26), `E` the class's level entries (dword +4
//! bits 0-2, one more when the class key is 0x10000000 or above); a count of
//! `k` levels starts at entry `E - k`. Branch labels are the title's addresses.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use super as layer;
use super::table::{self as game, Function};
use super::{Kind, Range};

mod fills;
mod handles;
mod loaded;
mod plain_layout;
mod readback;
mod residency;
mod rows;
mod sites;
mod title;
mod views;

use fills::*;
use handles::*;
use loaded::*;
pub use plain_layout::*;
use readback::*;
use residency::*;
use rows::*;
pub use sites::*;
use title::*;
use views::*;

#[cfg(test)]
mod row_tests;
