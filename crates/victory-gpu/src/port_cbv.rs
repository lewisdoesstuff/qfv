//! Renderer port 5 (`VICTORY_PORT_CBV=1`, off by default; upstream 3920dc26,
//! made for this tree): the constant buffers that descriptor tables name are
//! read by translated shaders as raw bytes (`victory_shader::emit::constants_raw`).
//!
//! The console takes a constant buffer anywhere on 16 bytes, a D3D12 constant
//! buffer view only on 256. So a table's constant buffer was read in place
//! from its host copy only where the copy had it on 256 bytes
//! (`crate::cbv_in_place`, ~700 a frame of the city in ref6); the others
//! (~12,800 a frame, "not 256-byte aligned in the copy") were filled: their
//! bytes copied out of title memory into the list's upload memory at
//! submission, on the submitting thread.
//!
//! With the port, every table's constant buffer is made a raw view in its
//! slot (shaders read it as one): of the host copy where it lies there on 16
//! bytes (`VICTORY_PORT_CBV_PLACE`, on with the port; `=0` keeps the 256-byte
//! rule of before, so only the reads change), else of the fill as before.
//! Root constant buffers and those picked from the heap are made as before.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// Whether the port is on: the shaders' side and the host's views follow the
/// same switch.
pub(crate) fn on() -> bool {
    victory_shader::emit::constants_raw()
}

/// Whether a table's constant buffer is read in place where its copy has it
/// on 16 bytes (on with the port; `VICTORY_PORT_CBV_PLACE=0`: on 256, as
/// before).
pub(crate) fn place() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    on() && *ON.get_or_init(|| std::env::var("VICTORY_PORT_CBV_PLACE").as_deref() != Ok("0"))
}

/// `VICTORY_PORT_CBV=aligned` (`victory_shader::emit::constants_aligned`):
/// tables' constant buffers stay constant buffer views, made on 256 bytes
/// below the title's address, and the shader adds the 16-byte rows they
/// start early by (`HostHeap::set_cbv_rows`).
pub(crate) fn aligned() -> bool {
    victory_shader::emit::constants_aligned()
}

/// The size of a constant buffer view of `size` bytes that starts `early`
/// bytes before them: 256-byte steps, the bytes past 64 KiB left out as a
/// constant buffer view of them would; `None` when the padding takes it over
/// 64 KiB (D3D12's largest).
pub(crate) fn padded(early: u64, size: u32) -> Option<u64> {
    let size = u64::from(size.min(4096 * 16));
    let padded = (early + size).next_multiple_of(256).max(256);
    (padded <= 4096 * 16).then_some(padded)
}

/// The alignment in its copy a table's constant buffer needs to be read in
/// place.
pub(crate) fn align() -> u64 {
    if place() || aligned() { 16 } else { 256 }
}

/// The bytes a raw view of a constant buffer of `size` bytes takes, with
/// `room` bytes left in its buffer: as a constant buffer view would (256-byte
/// steps, at most 64 KiB), within the buffer, whole dwords.
pub(crate) fn view_bytes(size: u32, room: u64) -> u64 {
    u64::from(size.min(4096 * 16).next_multiple_of(256)).min(room) & !3
}

/// Since the last line: raw views of a host copy in place, of fills; root
/// constant buffers filled because not on 256 bytes.
static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(crate) fn in_place() {
    STATS[0].fetch_add(1, Relaxed);
}

pub(crate) fn filled() {
    STATS[1].fetch_add(1, Relaxed);
}

/// A root constant buffer not on 256 bytes in its copy, filled (64 KiB).
pub(crate) fn root_filled() {
    STATS[2].fetch_add(1, Relaxed);
}

/// The report's line.
pub(crate) fn line(frames: f64) {
    let [placed, filled, root] =
        [0, 1, 2].map(|i| STATS[i].swap(0, Relaxed) as f64 / frames.max(1e-9));
    if !on() {
        return;
    }
    tracing::info!(
        "renderer port 5 (VICTORY_PORT_CBV=1, place on {} bytes) per frame: tables' constant buffers made raw views: \
         {placed:.0} of their copy in place, {filled:.0} of a fill; root constant buffers filled (not on 256 bytes): {root:.0}",
        align(),
    );
}

/// The offset of GPU address `gpu` in `buffer` and the bytes left there.
pub(crate) fn offset_in(buffer: &ID3D12Resource, gpu: u64) -> Option<(u64, u64)> {
    // SAFETY: a live buffer.
    let (base, width) = unsafe { (buffer.GetGPUVirtualAddress(), buffer.GetDesc().Width) };
    let offset = gpu.checked_sub(base).filter(|&o| o < width)?;
    Some((offset, width - offset))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_views_take_what_a_constant_buffer_view_would_within_the_buffer() {
        assert_eq!(view_bytes(16, 1 << 20), 256);
        assert_eq!(view_bytes(480, 1 << 20), 512);
        assert_eq!(view_bytes(480, 300), 300);
        assert_eq!(view_bytes(480, 302), 300);
        assert_eq!(view_bytes(1 << 20, 1 << 30), 65536);
        assert_eq!(view_bytes(0, 1 << 20), 0);
    }

    #[test]
    fn aligned_views_are_padded_by_the_bytes_they_start_early() {
        assert_eq!(padded(0, 480), Some(512));
        assert_eq!(padded(0x20, 480), Some(512));
        assert_eq!(padded(0x30, 480), Some(768));
        assert_eq!(padded(0xf0, 480), Some(768));
        assert_eq!(padded(0, 65536), Some(65536));
        assert_eq!(padded(0x10, 65536), None);
        assert_eq!(padded(0x10, 65536 - 16), Some(65536));
        assert_eq!(padded(0x10, 1 << 20), None);
    }
}
