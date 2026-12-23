//! Pictures of a watched draw's vertices and colour target, copied right after
//! it in the same recording.

use super::*;

/// r1z3: a watched draw's vertex buffer slot as the card had it right after
/// the draw (at most [`VSNAP_BYTES`]), copied into a host buffer that is
/// never freed (a list can run again and copy again).
pub(crate) struct VSnap {
    pub(super) slot: u32,
    pub(super) buf: victory_vk::device::Buf,
    pub(super) len: u64,
}

/// Bytes of a vertex buffer a [`VSnap`] keeps.
pub(super) const VSNAP_BYTES: u64 = 256;

impl VSnap {
    pub(super) fn read(&self) -> Vec<u8> {
        // SAFETY: host-coherent mapping of `len` bytes; read after the copy
        // passed (a later execution may be writing the same bytes again).
        unsafe { std::slice::from_raw_parts(self.buf.mapped, self.len as usize) }.to_vec()
    }
}

/// Bytes as f32 words and as hex, for the logs.
pub(super) fn words_text(bytes: &[u8]) -> String {
    let w: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap_or([0; 4])))
        .collect();
    let f: Vec<String> = w
        .iter()
        .map(|&x| format!("{}", f32::from_bits(x)))
        .collect();
    let h: Vec<String> = w.iter().map(|x| format!("{x:08x}")).collect();
    format!("f32 [{}] hex [{}]", f.join(" "), h.join(" "))
}

/// r1z2: a watched draw's colour target 0, copied right after the draw into
/// a host buffer (capture frames only). Read once the call's list has run
/// (t2); one dropped unread (pushed out of its ring first) leaks its buffer
/// rather than free memory a copy may still write.
pub(crate) struct Snap {
    pub(super) buf: victory_vk::device::Buf,
    pub(super) len: u64,
    pub(super) format: vk::Format,
    pub(super) extent: vk::Extent2D,
}

/// Records the copy of `rec`'s colour target 0 into a new host buffer.
/// r1z3: only with `VICTORY_VK_SNAPSHOT=1`, at most [`SNAPS_MAX`] in a run;
/// the buffers are never freed (each execution of the list copies again).
pub(super) fn snapshot(b: &Backend, rec: &mut Recorder) -> Option<Snap> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static MADE: AtomicU64 = AtomicU64::new(0);
    if !*ON.get_or_init(|| std::env::var("VICTORY_VK_SNAPSHOT").is_ok_and(|v| v == "1")) {
        return None;
    }
    if MADE.fetch_add(1, Relaxed) >= SNAPS_MAX {
        return None;
    }
    let (format, extent) = rec.color0()?;
    let texel = flip::texel_bytes(format)?;
    let len = u64::from(extent.width) * u64::from(extent.height) * u64::from(texel);
    let buf = b
        .dev
        .buffer(
            len,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .ok()?;
    if !rec.snapshot_color0(buf.buffer, len, texel) {
        b.dev.free(&buf);
        return None;
    }
    Some(Snap {
        buf,
        len,
        format,
        extent,
    })
}

/// Snapshots of colour targets a run makes at most (33 MB each at 4K).
const SNAPS_MAX: u64 = 8;

/// Reads, says and saves a snapshot whose copy has passed (never freed).
pub(super) fn say_snap(s: &Snap, name: &str) {
    // SAFETY: the caller waited for the copy; the mapping is host-coherent,
    // `len` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(s.buf.mapped, s.len as usize) }.to_vec();
    match flip::to_rgba8(s.format, &bytes) {
        Some(rgba) => {
            flip::say_texels(name, &rgba);
            let (w, h) = (s.extent.width, s.extent.height);
            crate::capture::save_as(name, w, h, w as usize * 4, false, &rgba);
        }
        None => {
            tracing::info!(name, format = ?s.format, "vk: a snapshot's format is not converted")
        }
    }
}
