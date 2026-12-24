use super::*;
use crate::object::{HRESULT, Iid, S_OK, slot};
use ash::vk::Handle;
use victory_vk::desc::heap::{ADDRESSES_AT, STRIDES_BYTES};

const MIB: usize = 1 << 20;

/// A placed buffer view's description (16 words, the PC layout of the
/// shader view, then the address).
fn srv_words(first: u32, num: u32, stride: u32, flags: u32, format: u32, at: u64) -> [u32; 16] {
    [
        format,
        1,
        0x1688,
        0,
        first,
        0,
        num,
        stride,
        flags,
        0,
        at as u32,
        (at >> 32) as u32,
        0,
        0,
        0,
        0,
    ]
}

fn uav_words(first: u32, num: u32, stride: u32, flags: u32, format: u32, at: u64) -> [u32; 16] {
    [
        format,
        1,
        first,
        0,
        num,
        stride,
        0,
        0,
        flags,
        0,
        at as u32,
        (at >> 32) as u32,
        0,
        0,
        0,
        0,
    ]
}

fn buffer_resource(len: u64) -> [u32; 14] {
    let mut r = [0u32; 14];
    r[0] = 1;
    r[4] = len as u32;
    r[5] = (len >> 32) as u32;
    r
}

fn texture_resource() -> [u32; 14] {
    let mut r = [0u32; 14];
    r[0] = 3;
    r[4] = 64;
    r[6] = 64;
    r
}

/// Ranges [`take_cpu_writes`] adds to the engine's (the vk child has no
/// xmem protector, so its CPU watches are inert): what a fault would
/// have reported.
pub(super) static INJECTED_CPU_WRITES: Mutex<Vec<Range>> = Mutex::new(Vec::new());

// WP-M17: a slot filled before a grow reads the new image after it (a
// class B texture made with only its tail mapped; `slot_after_grow.rs`).
mod shard_masks;
mod slot_after_grow;

mod audit;
mod gpu_textures;
mod gpu_views;
mod harness;
mod looks;
mod placed_inline;
mod plans;
mod rev_map;
mod samplers;
mod translations;

use harness::*;
use looks::*;
