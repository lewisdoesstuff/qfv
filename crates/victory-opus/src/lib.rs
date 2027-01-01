//! Minimal safe Rust wrapper around the vendored Xiph.Org `libopus` 1.5.2
//! floating-point decoder (`BSD-3-Clause`, `vendor/opus/COPYING`).
//!
//! Compiled directly with `cc` (no CMake) and x86-64 runtime CPU dispatch
//! (SSE / SSE2 / SSE4.1 / AVX2).

use std::ffi::c_int;
use std::ptr::NonNull;

#[repr(C)]
struct OpusDecoderRaw {
    _private: [u8; 0],
}

const OPUS_OK: c_int = 0;
const OPUS_RESET_STATE: c_int = 4028;

unsafe extern "C" {
    fn opus_decoder_create(fs: i32, channels: c_int, error: *mut c_int) -> *mut OpusDecoderRaw;
    fn opus_decode_float(
        st: *mut OpusDecoderRaw,
        data: *const u8,
        len: i32,
        pcm: *mut f32,
        frame_size: c_int,
        decode_fec: c_int,
    ) -> c_int;
    fn opus_decoder_destroy(st: *mut OpusDecoderRaw);
    fn opus_decoder_ctl(st: *mut OpusDecoderRaw, request: c_int, ...) -> c_int;
    fn opus_get_version_string() -> *const std::ffi::c_char;
}

/// Error code returned by `libopus`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Error(pub i32);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "libopus error {}", self.0)
    }
}

impl std::error::Error for Error {}

/// A single-stream Opus floating-point decoder backed by native C `libopus`.
pub struct OpusDecoder {
    raw: NonNull<OpusDecoderRaw>,
    channels: usize,
}

// SAFETY: Each `OpusDecoder` owns its independent heap-allocated `libopus`
// decoder state with no shared mutable globals.
unsafe impl Send for OpusDecoder {}

impl OpusDecoder {
    /// Creates a new decoder for `sample_rate` (e.g. `48_000`) and `channels`
    /// (`1` or `2`).
    pub fn new(sample_rate: u32, channels: usize) -> Result<Self, Error> {
        let mut err: c_int = 0;
        // SAFETY: `error` points to valid stack storage.
        let ptr =
            unsafe { opus_decoder_create(sample_rate as i32, channels as c_int, &raw mut err) };
        if err != OPUS_OK {
            if !ptr.is_null() {
                // SAFETY: destroy partially-returned pointer if any.
                unsafe { opus_decoder_destroy(ptr) };
            }
            return Err(Error(err));
        }
        let raw = NonNull::new(ptr).ok_or(Error(-7))?;
        Ok(Self { raw, channels })
    }

    /// Resets the decoder state to its initial freshly-created state.
    pub fn reset_state(&mut self) -> Result<(), Error> {
        // SAFETY: `self.raw` is a live `OpusDecoder` created by `opus_decoder_create`.
        let rc = unsafe { opus_decoder_ctl(self.raw.as_ptr(), OPUS_RESET_STATE) };
        if rc == OPUS_OK {
            Ok(())
        } else {
            Err(Error(rc))
        }
    }

    /// Decodes `packet` into interleaved float PCM in `pcm`, writing at most
    /// `frame_size` samples per channel. Returns the number of decoded samples
    /// per channel.
    pub fn decode(
        &mut self,
        packet: &[u8],
        frame_size: usize,
        pcm: &mut [f32],
    ) -> Result<usize, Error> {
        let max_frames = frame_size.min(pcm.len() / self.channels);
        let len = i32::try_from(packet.len()).map_err(|_| Error(-1))?;
        let fs = i32::try_from(max_frames).map_err(|_| Error(-1))?;
        // SAFETY: `self.raw` is live, `packet` has `len` readable bytes, and
        // `pcm` has at least `max_frames * self.channels` writable `f32`s.
        let n = unsafe {
            opus_decode_float(
                self.raw.as_ptr(),
                packet.as_ptr(),
                len,
                pcm.as_mut_ptr(),
                fs,
                0,
            )
        };
        if n < 0 { Err(Error(n)) } else { Ok(n as usize) }
    }

    /// Generates `frame_size` samples per channel of packet-loss concealment
    /// (PLC) into interleaved float PCM in `pcm`.
    pub fn decode_plc(&mut self, frame_size: usize, pcm: &mut [f32]) -> Result<usize, Error> {
        let max_frames = frame_size.min(pcm.len() / self.channels);
        let fs = i32::try_from(max_frames).map_err(|_| Error(-1))?;
        // SAFETY: Passing NULL/0 requests PLC from libopus; `pcm` holds at least
        // `max_frames * self.channels` writable `f32`s.
        let n = unsafe {
            opus_decode_float(
                self.raw.as_ptr(),
                std::ptr::null(),
                0,
                pcm.as_mut_ptr(),
                fs,
                0,
            )
        };
        if n < 0 { Err(Error(n)) } else { Ok(n as usize) }
    }
}

impl Drop for OpusDecoder {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is uniquely owned and freed once here.
        unsafe { opus_decoder_destroy(self.raw.as_ptr()) };
    }
}

/// Returns the vendored `libopus` version string (e.g. `"libopus 1.5.2"`).
pub fn version_string() -> &'static str {
    // SAFETY: `opus_get_version_string` returns a static NUL-terminated C string.
    let cstr = unsafe { std::ffi::CStr::from_ptr(opus_get_version_string()) };
    cstr.to_str().unwrap_or("libopus")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_resets_and_runs_plc() {
        assert!(version_string().contains("1.5.2"));
        for ch in [1, 2] {
            let mut dec = OpusDecoder::new(48_000, ch).unwrap();
            dec.reset_state().unwrap();
            let mut pcm = vec![0.0f32; 960 * ch];
            let n = dec.decode_plc(960, &mut pcm).unwrap();
            assert_eq!(n, 960);
        }
    }
}
