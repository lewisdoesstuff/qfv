//! Wave 13B (`VICTORY_SHADER_NAN_SCRUB=1`, off by default): a NaN or an infinity a pixel
//! program writes as a float colour, or a program stores to a float image, is written as 0.
//! One such pixel reaching the title's clouds, bloom, blur or temporal history spreads into
//! the black boxes and bars seen in the sky for a few frames (playtest 12-09). Not what the
//! console does, so it is a switch.
//!
//! Both host paths lower through here (`translate`, and `emit_spirv::translate_spirv`, which
//! runs the same lowering and writes its module as SPIR-V), so one switch covers DXIL and the
//! direct SPIR-V path (`VICTORY_VK_DIRECT_SPIRV=1`). With the switch off nothing is emitted
//! and [`settings_key`] is empty: the translation and the cache keys are those of a build
//! without it (unset and `=0` alike). On, [`settings_key`] goes into
//! [`crate::emit::translation_settings`], which the host's shader cache keys on
//! (`victory-gpu` `shader_cache::build`), so scrubbed and unscrubbed translations never share
//! an entry; the vk SPIR-V cache keys on the translated DXIL, which then differs too.
//!
//! The test is on the bits (`abs(bits) >= 0x7F80_0000`, an integer compare), so a host
//! compiler's fast-math cannot fold it away as it may an `isnan`/`isfinite`.
//!
//! Ported from Luna (`C:/vt-forks/luna-src`, GPL-3.0, `crates/victory-shader/src/emit/lower.rs`
//! `nan_scrub` / `Lower::scrub_nan` / `scrub_nan_value` and their two call sites, and the
//! cache key in `crates/victory-gpu/src/shader_cache.rs`), which ported it from rorodev6's
//! victory-nvidia-megafork (GPL-3.0). Luna's `VICTORY_HDR_CLAMP` beside it is not ported.

use super::*;

#[cfg(test)]
thread_local! {
    /// A test's choice for [`on`], for its thread only.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
type TestSpirv = Option<(
    crate::emit_spirv::SpirvLayout,
    Option<Result<Vec<u32>, String>>,
)>;

#[cfg(test)]
thread_local! {
    /// A test's SPIR-V capture, for its thread only: with a layout set, the lowering writes
    /// its module as the direct emitter does under `emit_spirv::translate_spirv`
    /// (`emit_spirv::emit_shader`, what `maybe_capture_spirv` calls) into the slot, and no
    /// DXIL. For programs a test builds, which have no title container to translate.
    pub(crate) static TEST_SPIRV: std::cell::RefCell<TestSpirv> = const { std::cell::RefCell::new(None) };
}

/// [`TEST_SPIRV`]'s capture: whether it ran.
#[cfg(test)]
pub(super) fn test_capture(s: &mut crate::emit::shader::Shader) -> bool {
    TEST_SPIRV.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some((layout, out)) = slot.as_mut() else {
            return false;
        };
        *out = Some(crate::emit_spirv::emit_shader(s, layout));
        true
    })
}

/// Whether `VICTORY_SHADER_NAN_SCRUB=1`.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SHADER_NAN_SCRUB").is_ok_and(|v| v.trim() == "1"))
}

/// What the switch adds to [`crate::emit::translation_settings`]: nothing while it is off.
pub(crate) fn settings_key() -> &'static str {
    if on() { " nan-scrub=1" } else { "" }
}

impl Lower<'_> {
    /// `f` (an f32), or 0 where it is a NaN or an infinity, with the switch on; `f` itself
    /// (nothing emitted) with it off.
    pub(super) fn scrub_nan(&mut self, f: V) -> V {
        if !on() {
            return f;
        }
        self.scrub_nan_value(f)
    }

    /// `f`, or 0 where its exponent bits are all set (NaN or infinity).
    pub(super) fn scrub_nan_value(&mut self, f: V) -> V {
        let c = self.cur;
        let bits = self.as_int(f);
        let mask = self.s.m.i32(0x7FFF_FFFF);
        let abs = self.s.m.bin(c, Bin::And, bits, mask);
        let inf = self.s.m.i32(0x7F80_0000);
        let bad = self.s.m.cmp(c, pred::IUGE, abs, inf);
        let zero = self.s.m.f32(0);
        self.s.m.select(c, bad, zero, f)
    }
}
