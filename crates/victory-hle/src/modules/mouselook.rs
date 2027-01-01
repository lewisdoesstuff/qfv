//! True 1:1 direct mouse look (`VICTORY_MOUSE_HOOK`, default ON when
//! `VICTORY_MNK` is active and not in bench mode; `=0` falls back to legacy
//! right-stick emulation).
//!
//! Hooks the title's look input function (`LOOK_PULL` at `+0x00e4_e3d0`,
//! verified by build BLAKE3 and exact 8-byte prologue) on return. Raw
//! `WM_INPUT` `(dx, dy)` deltas are scaled by sensitivity and the camera's
//! ADS/scope zoom factors (`block+0x30`, `block+0x34`) and added directly to
//! heading (`block+0x0`) and pitch (`block+0x4`), then marked dirty via
//! `+0x8c` (1.0f32), `+0x90` (`ENGINE_TIME_MS` u32), and `+0x94` (1u8).
//!
//! Automatically disables itself whenever:
//! - `ActiveDevice::Gamepad` is active (controller driving/play feels native),
//! - `victory_gpu::bench::on()` is true (bench routes stay 100% untouched),
//! - `victory_gpu::menu::is_open()` is true,
//! - the mouse is not captured, or
//! - the weapon wheel is held (switches cleanly to right-stick accumulation).
//!
//! Ported from `proneon/Vertex` (`engine/crates/larp-hle/src/modules/mouselook.rs`,
//! GPL-3.0-or-later), originally from Darner (`mousehook.rs`, GPL-3.0).

use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicUsize, Ordering::Relaxed,
};
use std::sync::{Mutex, PoisonError};

use victory_core::pad::{ActiveDevice, active_device};

/// Expected BLAKE3 of the retail 1.0.2.1 executable.
pub const BUILD_BLAKE3: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
/// The title's look input function (build 1.0.2.1).
pub const LOOK_PULL: usize = 0x00e4_e3d0;
/// Exact 8-byte prologue of `LOOK_PULL`:
/// `push r15; push r14; push rsi; push rdi; push rbp; push rbx`.
pub const LOOK_PULL_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53];
/// The engine's millisecond clock (build 1.0.2.1).
pub const ENGINE_TIME_MS: usize = 0x0abb_ef40;

/// Default radians-per-count sensitivity for 1:1 mouse look.
pub const DEFAULT_SENS: f32 = 0.0015;
pub const MIN_SENS: f32 = 0.00005;
pub const MAX_SENS: f32 = 0.05;
pub const MIN_ZOOM: f32 = 0.02;
pub const MAX_ZOOM: f32 = 2.0;

static BASE: AtomicUsize = AtomicUsize::new(0);
static AFTER: AtomicUsize = AtomicUsize::new(0);
static HOOK_INSTALLED: AtomicBool = AtomicBool::new(false);
static DX: AtomicI32 = AtomicI32::new(0);
static DY: AtomicI32 = AtomicI32::new(0);
static CAPTURED: AtomicBool = AtomicBool::new(false);
static WHEEL_HELD: AtomicBool = AtomicBool::new(false);
static WHEEL: Mutex<(f32, f32)> = Mutex::new((0.0, 0.0));
/// 0 = unset (env/default), 1 = force off, 2 = force on.
static ENABLED_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// 0 = unset (env/default), otherwise `f32::to_bits`.
static LIVE_SENS_BITS: AtomicU32 = AtomicU32::new(0);
/// 0 = unset (env/default), 1 = false, 2 = true.
static LIVE_INVERT_Y: AtomicU8 = AtomicU8::new(0);

/// Clamps an ADS/scope zoom factor to `0.02..=2.0`, guarding NaN/inf -> `1.0`.
#[must_use]
pub fn scale_zoom(zoom: f32) -> f32 {
    if zoom.is_finite() && (MIN_ZOOM..=MAX_ZOOM).contains(&zoom) {
        zoom
    } else {
        1.0
    }
}

/// Adds `add` to `now`, recovering cleanly if `now` is non-finite.
#[must_use]
pub fn add_finite(now: f32, add: f32) -> f32 {
    if now.is_finite() { now + add } else { add }
}

/// Computes `(heading_delta, pitch_delta)` for raw `(dx, dy)` counts.
#[must_use]
pub fn compute_look_delta(
    dx: i32,
    dy: i32,
    sens: f32,
    invert_y: bool,
    zoom_x: f32,
    zoom_y: f32,
) -> (f32, f32) {
    let s = if sens.is_finite() {
        sens.clamp(MIN_SENS, MAX_SENS)
    } else {
        DEFAULT_SENS
    };
    let heading = -(dx as f32) * s * scale_zoom(zoom_x);
    let up = if invert_y { dy as f32 } else { -(dy as f32) };
    let pitch = up * s * scale_zoom(zoom_y);
    (heading, pitch)
}

/// Pure predicate deciding whether 1:1 direct mouse look should apply right now.
#[must_use]
pub fn should_apply_direct_look(
    hook_enabled: bool,
    captured: bool,
    menu_open: bool,
    bench_on: bool,
    wheel_held: bool,
    device: ActiveDevice,
) -> bool {
    hook_enabled
        && captured
        && !menu_open
        && !bench_on
        && !wheel_held
        && device == ActiveDevice::KeyboardMouse
}

/// Pure helper parsing `VICTORY_MOUSE_HOOK` (default `true`; `0`/`off`/`false` disables).
#[must_use]
pub fn parse_hook_env(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

/// Whether the `VICTORY_MOUSE_HOOK` switch allows direct mouse look (ignoring
/// whether the hook was successfully installed).
#[must_use]
pub fn enabled() -> bool {
    match ENABLED_OVERRIDE.load(Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ENV_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENV_ON.get_or_init(|| parse_hook_env(std::env::var("VICTORY_MOUSE_HOOK").ok().as_deref()))
}

/// Live override for direct mouse look (for F1 menu / launcher integration).
pub fn set_enabled_override(on: Option<bool>) {
    ENABLED_OVERRIDE.store(
        match on {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Relaxed,
    );
}

/// Whether the `LOOK_PULL` hook was verified and installed on this build.
#[must_use]
pub fn hook_installed() -> bool {
    HOOK_INSTALLED.load(Relaxed)
}

/// Whether the mouse is currently captured by `gameinput::mouse`.
#[must_use]
pub fn captured() -> bool {
    CAPTURED.load(Relaxed)
}

/// Updates capture state from `gameinput::mouse`. Clears queued deltas on release.
pub fn set_captured(on: bool) {
    let was = CAPTURED.swap(on, Relaxed);
    if was && !on {
        DX.store(0, Relaxed);
        DY.store(0, Relaxed);
        WHEEL_HELD.store(false, Relaxed);
    }
}

/// Updates whether the weapon wheel is currently held (switches mouse to right stick).
pub fn set_wheel_held(held: bool) {
    let was = WHEEL_HELD.swap(held, Relaxed);
    if held && !was {
        let mut at = WHEEL.lock().unwrap_or_else(PoisonError::into_inner);
        *at = (0.0, 0.0);
        DX.store(0, Relaxed);
        DY.store(0, Relaxed);
    }
}

#[must_use]
pub fn wheel_held() -> bool {
    WHEEL_HELD.load(Relaxed)
}

/// Sets a live sensitivity override (radians/count, clamped to `MIN_SENS..=MAX_SENS`).
/// Passing `None` reverts to `VICTORY_MOUSE_SENS` / `DEFAULT_SENS`.
pub fn set_live_sens(sens: Option<f32>) {
    match sens {
        Some(s) if s.is_finite() => {
            LIVE_SENS_BITS.store(s.clamp(MIN_SENS, MAX_SENS).to_bits(), Relaxed);
        }
        _ => LIVE_SENS_BITS.store(0, Relaxed),
    }
}

/// Returns the active 1:1 mouse look sensitivity (radians/count).
#[must_use]
pub fn live_sens() -> f32 {
    let bits = LIVE_SENS_BITS.load(Relaxed);
    if bits != 0 {
        return f32::from_bits(bits);
    }
    if let Some(s) = victory_gpu::menu::live_mouse_sens()
        && s.is_finite()
    {
        return (s * DEFAULT_SENS).clamp(MIN_SENS, MAX_SENS);
    }
    static ENV_SENS: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *ENV_SENS.get_or_init(|| {
        std::env::var("VICTORY_MOUSE_SENS")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            // Map QFV's stick-multiplier sensitivity (default 1.0) into radians/count.
            .map_or(DEFAULT_SENS, |v| {
                (v * DEFAULT_SENS).clamp(MIN_SENS, MAX_SENS)
            })
    })
}

/// Sets a live invert-Y override (`None` reverts to `VICTORY_MOUSE_INVERT_Y`).
pub fn set_live_invert_y(invert: Option<bool>) {
    LIVE_INVERT_Y.store(
        match invert {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Relaxed,
    );
}

/// Returns whether Y-axis look is inverted.
#[must_use]
pub fn live_invert_y() -> bool {
    match LIVE_INVERT_Y.load(Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    if let Some(inv) = victory_gpu::menu::live_mouse_invert_y() {
        return inv;
    }
    static ENV_INV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENV_INV.get_or_init(|| std::env::var_os("VICTORY_MOUSE_INVERT_Y").is_some_and(|v| v == "1"))
}

/// Feeds raw relative mouse counts from `gameinput::mouse` into the 1:1 hook.
pub fn feed_raw_delta(dx: i32, dy: i32) {
    if dx != 0 {
        DX.fetch_add(dx, Relaxed);
    }
    if dy != 0 {
        DY.fetch_add(dy, Relaxed);
    }
}

/// Accumulates pending raw counts into a unit-clamped right-stick vector while
/// the weapon wheel is held.
#[must_use]
pub fn step_wheel_stick(at: &mut (f32, f32), dx: i32, dy: i32) -> (f32, f32) {
    let x = at.0 + dx as f32 / 120.0;
    let y = at.1 - dy as f32 / 120.0;
    let length = x.hypot(y).max(1.0);
    *at = (x / length, y / length);
    *at
}

/// Takes the weapon-wheel stick vector from pending raw deltas, if active.
#[must_use]
pub fn take_wheel_stick() -> Option<(f32, f32)> {
    if !captured() || !wheel_held() {
        return None;
    }
    let (dx, dy) = (DX.swap(0, Relaxed), DY.swap(0, Relaxed));
    let mut at = WHEEL.lock().unwrap_or_else(PoisonError::into_inner);
    Some(step_wheel_stick(&mut at, dx, dy))
}

#[cfg(windows)]
mod hook {
    use std::cell::RefCell;
    use victory_loader::callhook::{self, Regs};

    use super::*;

    thread_local! {
        /// Active `LOOK_PULL` invocations on this thread: `(real_ret, block_ptr)`.
        static CALLS: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
    }

    unsafe extern "C" fn look_entered(regs: *mut Regs) {
        // SAFETY: `callhook`'s saved registers and return slot.
        let regs = unsafe { &mut *regs };
        let block = regs.rcx;
        if block < 0x1_0000 || block >> 47 != 0 || block & 3 != 0 {
            return;
        }
        CALLS.with(|c| c.borrow_mut().push((regs.ret, block)));
        regs.ret = AFTER.load(Relaxed) as u64;
    }

    unsafe extern "C" fn look_returned(_rax: u64, slot: *mut u64) {
        let Some((ret, block)) = CALLS.with(|c| c.borrow_mut().pop()) else {
            std::process::abort();
        };
        // SAFETY: `after_stub`'s return address slot.
        unsafe { *slot = ret };

        let active = should_apply_direct_look(
            enabled(),
            captured(),
            victory_gpu::menu::is_open(),
            victory_gpu::bench::on(),
            wheel_held(),
            active_device(),
        );
        if !active {
            // Keep deltas while wheel is held so `take_wheel_stick` can consume them.
            if !wheel_held() {
                DX.store(0, Relaxed);
                DY.store(0, Relaxed);
            }
            return;
        }

        let (dx, dy) = (DX.swap(0, Relaxed), DY.swap(0, Relaxed));
        if dx == 0 && dy == 0 {
            return;
        }

        let base = BASE.load(Relaxed);
        // SAFETY: `block` is the look block `LOOK_PULL` just filled on the
        // verified build, and `ENGINE_TIME_MS` lies in the image's data.
        unsafe {
            let at = block as *mut u8;
            let zoom_x = at.add(0x30).cast::<f32>().read_unaligned();
            let zoom_y = at.add(0x34).cast::<f32>().read_unaligned();
            let (heading, pitch) =
                compute_look_delta(dx, dy, live_sens(), live_invert_y(), zoom_x, zoom_y);
            for (offset, add) in [(0usize, heading), (4usize, pitch)] {
                let value = at.add(offset).cast::<f32>();
                let now = value.read_unaligned();
                value.write_unaligned(add_finite(now, add));
            }
            let now_ms = ((base + ENGINE_TIME_MS) as *const u32).read_unaligned();
            at.add(0x8c).cast::<f32>().write_unaligned(1.0);
            at.add(0x90).cast::<u32>().write_unaligned(now_ms);
            at.add(0x94).write(1);
        }
    }

    /// Installs the 1:1 direct mouse look hook if enabled, not in bench mode,
    /// and both the build hash and `LOOK_PULL` prologue match.
    ///
    /// # Safety
    /// `base` is the mapped image of the title and no title thread runs yet.
    pub unsafe fn install(base: usize, blake3_hex: &str) -> bool {
        if !enabled() {
            tracing::info!(
                "mouselook: disabled (VICTORY_MOUSE_HOOK=0 or mod override), skipping direct look hook"
            );
            return false;
        }
        if victory_gpu::bench::on() {
            tracing::info!("mouselook: bench mode active, direct mouse look hook skipped");
            return false;
        }
        if !blake3_hex.eq_ignore_ascii_case(BUILD_BLAKE3) {
            tracing::warn!(
                build = blake3_hex,
                "mouselook: unknown build hash, falling back to legacy stick look"
            );
            return false;
        }
        let stub = match callhook::after_stub(look_returned) {
            Ok(stub) => stub,
            Err(error) => {
                tracing::warn!(%error, "mouselook: after_stub failed, using legacy stick look");
                return false;
            }
        };
        AFTER.store(stub, Relaxed);
        BASE.store(base, Relaxed);
        // SAFETY: caller guarantees `base` is mapped and no title thread runs yet;
        // `hook_entry` verifies `LOOK_PULL_PROLOGUE` byte-for-byte before writing.
        match unsafe { callhook::hook_entry(base + LOOK_PULL, &LOOK_PULL_PROLOGUE, look_entered) } {
            Ok(()) => {
                HOOK_INSTALLED.store(true, Relaxed);
                tracing::info!(
                    site = format_args!("{:#x}", base + LOOK_PULL),
                    "mouselook: 1:1 direct look hook installed"
                );
                true
            }
            Err(error) => {
                tracing::warn!(
                    %error,
                    "mouselook: prologue mismatch, falling back to legacy stick look"
                );
                false
            }
        }
    }
}

#[cfg(windows)]
pub use hook::install;

#[cfg(not(windows))]
pub unsafe fn install(_base: usize, _blake3_hex: &str) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zoom_clamps_and_guards_non_finite() {
        assert_eq!(scale_zoom(0.5), 0.5);
        assert_eq!(scale_zoom(0.02), 0.02);
        assert_eq!(scale_zoom(2.0), 2.0);
        assert_eq!(scale_zoom(0.0), 1.0);
        assert_eq!(scale_zoom(0.01), 1.0);
        assert_eq!(scale_zoom(2.5), 1.0);
        assert_eq!(scale_zoom(f32::NAN), 1.0);
        assert_eq!(scale_zoom(f32::INFINITY), 1.0);
        assert_eq!(scale_zoom(f32::NEG_INFINITY), 1.0);
    }

    #[test]
    fn compute_look_delta_scales_and_inverts() {
        let (h, p) = compute_look_delta(100, 50, 0.002, false, 0.5, 1.0);
        assert!((h - (-0.1)).abs() < 1e-6);
        assert!((p - (-0.1)).abs() < 1e-6);

        let (h_inv, p_inv) = compute_look_delta(100, 50, 0.002, true, 0.5, 0.5);
        assert!((h_inv - (-0.1)).abs() < 1e-6);
        assert!((p_inv - 0.05).abs() < 1e-6);

        // NaN zoom falls back to 1.0; NaN sensitivity falls back to DEFAULT_SENS.
        let (h_nan, p_nan) = compute_look_delta(10, -10, f32::NAN, false, f32::NAN, f32::INFINITY);
        assert!((h_nan - (-10.0 * DEFAULT_SENS)).abs() < 1e-6);
        assert!((p_nan - (10.0 * DEFAULT_SENS)).abs() < 1e-6);

        // Existing NaN in camera angle is replaced rather than propagated.
        assert_eq!(add_finite(f32::NAN, 0.25), 0.25);
        assert_eq!(add_finite(1.0, 0.25), 1.25);
    }

    #[test]
    fn should_apply_respects_device_bench_menu_and_wheel() {
        use ActiveDevice::*;
        assert!(should_apply_direct_look(
            true,
            true,
            false,
            false,
            false,
            KeyboardMouse
        ));
        assert!(!should_apply_direct_look(
            false,
            true,
            false,
            false,
            false,
            KeyboardMouse
        ));
        assert!(!should_apply_direct_look(
            true,
            false,
            false,
            false,
            false,
            KeyboardMouse
        ));
        assert!(!should_apply_direct_look(
            true,
            true,
            true,
            false,
            false,
            KeyboardMouse
        ));
        assert!(!should_apply_direct_look(
            true,
            true,
            false,
            true,
            false,
            KeyboardMouse
        ));
        assert!(!should_apply_direct_look(
            true,
            true,
            false,
            false,
            true,
            KeyboardMouse
        ));
        assert!(!should_apply_direct_look(
            true, true, false, false, false, Gamepad
        ));
    }

    #[test]
    fn wheel_stick_accumulates_and_clamps_to_unit_circle() {
        let mut at = (0.0, 0.0);
        let (x, y) = step_wheel_stick(&mut at, 60, -60);
        assert!((x - 0.5).abs() < 1e-6);
        assert!((y - 0.5).abs() < 1e-6);

        let (x2, y2) = step_wheel_stick(&mut at, 240, 0);
        let len = x2.hypot(y2);
        assert!((len - 1.0).abs() < 1e-5);
        assert!(x2 > y2);
    }

    #[test]
    fn parse_hook_env_defaults_on() {
        assert!(parse_hook_env(None));
        assert!(parse_hook_env(Some("")));
        assert!(parse_hook_env(Some("1")));
        assert!(parse_hook_env(Some("auto")));
        assert!(!parse_hook_env(Some("0")));
        assert!(!parse_hook_env(Some("off")));
        assert!(!parse_hook_env(Some("false")));
    }
}
