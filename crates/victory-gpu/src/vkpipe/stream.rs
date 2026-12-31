//! A pipeline stream's graphics state and input layout, as victory-decode
//! keeps them.

use super::*;

// --- the state of a stream ---------------------------------------------------------------------

/// The title's 16-bit depth with stencil (mapped to PC D24S8 / format 45 by
/// `victory_decode::format::pc_format`).
const D16_S8: u32 = 118;

/// Whether a value of `VICTORY_D16_BIAS` leaves the `D16_S8` depth-bias
/// scaling on (default on; `0` or `off` disables it).
fn d16_bias_asked(value: Option<&str>) -> bool {
    !value.is_some_and(|value| {
        let value = value.trim();
        value == "0" || value.eq_ignore_ascii_case("off")
    })
}

fn d16_bias_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| d16_bias_asked(std::env::var("VICTORY_D16_BIAS").ok().as_deref()))
}

/// Scales the constant depth bias from 16-bit unorm steps (1/65535) to 24-bit
/// unorm steps (1/16777215) when the title requested console format `118`
/// (`D16_S8`). Adapted from `sanzaru-js/Bedrock` (`d16_bias.rs`,
/// larp-more-better v0.8.1 / Beer, GPL-3.0-or-later).
fn scale_d16_bias(steps: i32, d16_s8: bool, on: bool) -> i32 {
    if d16_s8 && on {
        steps.saturating_mul(256)
    } else {
        steps
    }
}

/// The graphics state of a pipeline stream, as victory-decode keeps it.
///
/// # Safety
/// `stream` points at `size` readable bytes of subobjects, each a type then
/// its data padded to 8 bytes, whose input layout (if any) names `NumElements`
/// elements with C-string semantic names.
pub(crate) unsafe fn read_stream(stream: *const u8, size: usize) -> PsoState {
    let mut state = PsoState::default();
    let mut d16_s8 = false;
    let mut at = 0;
    while at + 8 <= size {
        // SAFETY: inside the stream the caller passes.
        let kind = unsafe { stream.add(at).cast::<u32>().read_unaligned() };
        let Some((len, _)) = crate::pipeline::subobject(kind) else {
            break;
        };
        if at + len > size {
            break;
        }
        if kind == 12 {
            // SAFETY: a whole subobject of this kind lies at `at`.
            if let Some(elements) = unsafe { read_inputs(stream.add(at)) } {
                state.set_inputs(elements);
            }
        } else if let Some(n) = subobject_len(kind) {
            // SAFETY: the subobject's data is `n` bytes at +4, inside it.
            let data = unsafe { std::slice::from_raw_parts(stream.add(at + 4), n) };
            if kind == 16 {
                d16_s8 = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) == D16_S8;
            }
            state.read(kind, data, crate::resource::target_format);
        }
        at += len;
    }
    if d16_s8 && state.raster.depth_bias != 0 && d16_bias_on() {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let title = state.raster.depth_bias;
        let host = scale_d16_bias(title, true, true);
        state.raster.depth_bias = host;
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::info!(
                title,
                host,
                "vk: D16_S8 (format 118) depth bias scaled 256x for D24S8 host format (VICTORY_D16_BIAS=0 to disable)"
            );
        }
    }
    state
}

/// The elements of an input layout subobject (`{type, pad, pointer,
/// count}`; each element `{name, index, format, slot, offset, class,
/// step rate}`, 32 bytes); `None` for a layout without a pointer or past
/// victory-decode's limit.
///
/// # Safety
/// `at` points at a whole input layout subobject.
unsafe fn read_inputs(at: *const u8) -> Option<Vec<InputElement>> {
    // SAFETY: the layout description is at +8.
    let (descs, count) = unsafe {
        (
            at.add(8).cast::<*const u8>().read_unaligned(),
            at.add(16).cast::<u32>().read_unaligned() as usize,
        )
    };
    if descs.is_null() || count > 64 {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        // SAFETY: the layout names `count` elements of 32 bytes.
        let e = unsafe { descs.add(i * 32) };
        // SAFETY: as above; a name is a C string.
        let name = unsafe { CStr::from_ptr(e.cast::<*const std::ffi::c_char>().read_unaligned()) }
            .to_bytes()
            .to_vec();
        // SAFETY: a word within the element.
        let word = |at: usize| unsafe { e.add(at).cast::<u32>().read_unaligned() };
        out.push(InputElement {
            name,
            index: word(8),
            format: word(12),
            slot: word(16),
            offset: word(20),
            class: word(24),
            step_rate: word(28),
        });
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_subobject<T: Copy>(out: &mut Vec<u8>, kind: u32, data: T) {
        out.extend_from_slice(&kind.to_le_bytes());
        let bytes = unsafe {
            std::slice::from_raw_parts(std::ptr::from_ref(&data).cast::<u8>(), size_of::<T>())
        };
        out.extend_from_slice(bytes);
        let pad = (8 - (4 + bytes.len()) % 8) % 8;
        out.resize(out.len() + pad, 0);
    }

    fn rasterizer_bytes(depth_bias: i32) -> [u8; 44] {
        let mut b = [0u8; 44];
        b[0..4].copy_from_slice(&3u32.to_le_bytes()); // SOLID
        b[4..8].copy_from_slice(&3u32.to_le_bytes()); // BACK
        b[12..16].copy_from_slice(&(depth_bias as u32).to_le_bytes());
        b[16..20].copy_from_slice(&0.5f32.to_bits().to_le_bytes());
        b[20..24].copy_from_slice(&1.5f32.to_bits().to_le_bytes());
        b[24..28].copy_from_slice(&1u32.to_le_bytes());
        b
    }

    #[test]
    fn d16_s8_depth_bias_scales_256x_in_either_order() {
        for format_first in [false, true] {
            let mut stream = Vec::new();
            if format_first {
                push_subobject(&mut stream, 16, D16_S8);
            }
            push_subobject(&mut stream, 10, rasterizer_bytes(-4));
            if !format_first {
                push_subobject(&mut stream, 16, D16_S8);
            }
            let s = unsafe { read_stream(stream.as_ptr(), stream.len()) };
            assert_eq!(s.depth_format, 45);
            assert_eq!(s.raster.depth_bias, if d16_bias_on() { -1024 } else { -4 });
            assert_eq!(s.raster.depth_bias_clamp, 0.5);
            assert_eq!(s.raster.slope_scaled_depth_bias, 1.5);
        }
    }

    #[test]
    fn non_d16_s8_depth_bias_is_unchanged() {
        for fmt in [45u32, 20, 40, 55] {
            let mut stream = Vec::new();
            push_subobject(&mut stream, 10, rasterizer_bytes(-4));
            push_subobject(&mut stream, 16, fmt);
            let s = unsafe { read_stream(stream.as_ptr(), stream.len()) };
            assert_eq!(s.depth_format, fmt);
            assert_eq!(s.raster.depth_bias, -4);
        }
    }

    #[test]
    fn scale_d16_bias_saturates_and_respects_flag() {
        for (title, host) in [
            (0, 0),
            (2, 512),
            (-4, -1024),
            (i32::MAX, i32::MAX),
            (i32::MIN, i32::MIN),
        ] {
            assert_eq!(scale_d16_bias(title, true, true), host);
            assert_eq!(scale_d16_bias(title, false, true), title);
            assert_eq!(scale_d16_bias(title, true, false), title);
        }
        for off in ["0", " 0 ", "off", "OFF"] {
            assert!(!d16_bias_asked(Some(off)), "{off:?}");
        }
        for on in [None, Some(""), Some("1"), Some("on")] {
            assert!(d16_bias_asked(on), "{on:?}");
        }
    }
}
