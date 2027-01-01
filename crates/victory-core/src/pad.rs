//! Active input device tracking, controller family detection, and live prompt
//! mode selection, shared across `victory-game`, `victory-loader`, and
//! `victory-hle`.
//!
//! Ported from `proneon/Vertex` (`engine/crates/larp-core/src/pad.rs`,
//! GPL-3.0-or-later) with QFV naming and convenience setters for live UI
//! integration.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::time::Instant;

/// The Windows virtual key of Backspace.
pub const VK_BACK: u8 = 0x08;
/// The Windows virtual key of Tab.
pub const VK_TAB: u8 = 0x09;
/// The Windows virtual key of Enter.
pub const VK_RETURN: u8 = 0x0D;
/// The Windows virtual key of Esc.
pub const VK_ESCAPE: u8 = 0x1B;
/// The Windows virtual key of the left arrow.
pub const VK_LEFT: u8 = 0x25;
/// The Windows virtual key of the up arrow.
pub const VK_UP: u8 = 0x26;
/// The Windows virtual key of the right arrow.
pub const VK_RIGHT: u8 = 0x27;
/// The Windows virtual key of the down arrow.
pub const VK_DOWN: u8 = 0x28;

/// Declares the gamepad's controls and the list of all of them from one
/// list, so that the list cannot miss a control.
macro_rules! pad_controls {
    ($($control:ident),* $(,)?) => {
        /// A control of a gamepad.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum PadControl {
            $($control),*
        }

        impl PadControl {
            /// Every control, in the order declared.
            pub const ALL: &[Self] = &[$(Self::$control),*];
        }
    };
}

pad_controls!(
    Menu,
    View,
    A,
    B,
    X,
    Y,
    Up,
    Down,
    Left,
    Right,
    LeftShoulder,
    RightShoulder,
    LeftStick,
    RightStick,
    LeftTrigger,
    RightTrigger,
    LeftStickUp,
    LeftStickDown,
    LeftStickLeft,
    LeftStickRight,
    RightStickUp,
    RightStickDown,
    RightStickLeft,
    RightStickRight,
);

/// Player gameplay situation for context-sensitive key-cap prompts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Situation {
    #[default]
    Foot,
    Vehicle,
    Menu,
    WeaponWheel,
    Radio,
    Safe,
    Aircraft,
    Helicopter,
}

/// The keys key-cap pictures show for each control, by the player's situation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PromptKeys {
    pub foot: Vec<(PadControl, Vec<u8>)>,
    pub vehicle: Vec<(PadControl, Vec<u8>)>,
    pub aircraft: Vec<(PadControl, Vec<u8>)>,
    pub helicopter: Vec<(PadControl, Vec<u8>)>,
    pub menu: Vec<(PadControl, Vec<u8>)>,
    pub weapon_wheel: Vec<(PadControl, Vec<u8>)>,
    pub radio: Vec<(PadControl, Vec<u8>)>,
    pub safe: Vec<(PadControl, Vec<u8>)>,
}

/// The virtual key that drives `control` on the keyboard's stand-in gamepad.
#[must_use]
pub const fn fallback_key(control: PadControl) -> u8 {
    match control {
        PadControl::Menu => VK_ESCAPE,
        PadControl::View => VK_TAB,
        PadControl::A => VK_RETURN,
        PadControl::B => VK_BACK,
        PadControl::X => b'X',
        PadControl::Y => b'Y',
        PadControl::Up => VK_UP,
        PadControl::Down => VK_DOWN,
        PadControl::Left => VK_LEFT,
        PadControl::Right => VK_RIGHT,
        PadControl::LeftShoulder => b'Q',
        PadControl::RightShoulder => b'E',
        PadControl::LeftStick => b'F',
        PadControl::RightStick => b'H',
        PadControl::LeftTrigger => b'Z',
        PadControl::RightTrigger => b'C',
        PadControl::LeftStickUp => b'W',
        PadControl::LeftStickDown => b'S',
        PadControl::LeftStickLeft => b'A',
        PadControl::LeftStickRight => b'D',
        PadControl::RightStickUp => b'I',
        PadControl::RightStickDown => b'K',
        PadControl::RightStickLeft => b'J',
        PadControl::RightStickRight => b'L',
    }
}

/// Where the stand-in pad's letters are on the keyboard: scan code (set 1)
/// and the letter a US layout prints there.
pub const LETTER_POSITIONS: [(u32, u8); 17] = [
    (0x10, b'Q'),
    (0x11, b'W'),
    (0x12, b'E'),
    (0x13, b'R'),
    (0x15, b'Y'),
    (0x17, b'I'),
    (0x1E, b'A'),
    (0x1F, b'S'),
    (0x20, b'D'),
    (0x21, b'F'),
    (0x23, b'H'),
    (0x24, b'J'),
    (0x25, b'K'),
    (0x26, b'L'),
    (0x2C, b'Z'),
    (0x2D, b'X'),
    (0x2E, b'C'),
];

/// The scan code of the stand-in pad's letter `vk` on a US layout.
#[must_use]
pub fn letter_position(vk: u8) -> Option<u32> {
    LETTER_POSITIONS
        .iter()
        .find(|(_, letter)| *letter == vk)
        .map(|&(scan, _)| scan)
}

/// The key a layout has where the US layout has `letter`.
#[must_use]
pub fn letter_in_layout(letter: u8, scan_to_vk: impl Fn(u32) -> u32) -> u8 {
    match letter_position(letter).map(scan_to_vk) {
        Some(vk @ 0x41..=0x5A) => vk as u8,
        _ => letter,
    }
}

/// Which physical input device the player used most recently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ActiveDevice {
    KeyboardMouse = 0,
    Gamepad = 1,
}

/// Layout family of the physical controller most recently used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PadFamily {
    Unknown = 0,
    Xbox = 1,
    PlayStation = 2,
}

impl PadFamily {
    #[must_use]
    pub fn from_name(name: &str) -> Self {
        let low = name.to_ascii_lowercase();
        if low.contains("playstation")
            || low.contains("dualsense")
            || low.contains("dualshock")
            || low.contains("ps5")
            || low.contains("ps4")
            || low.contains("ps3")
            || low.contains("sony")
        {
            Self::PlayStation
        } else {
            Self::Xbox
        }
    }
}

/// How button prompts in the title's Scaleform icon movie are selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PromptMode {
    /// Follow the most recently used physical device (KB/M, Xbox, or PlayStation).
    Auto = 0,
    /// Always show keyboard key caps.
    Keys = 1,
    /// Always show gamepad icons (PlayStation when a PS pad is active, otherwise Xbox).
    Gamepad = 2,
    /// Always show PlayStation symbols (Cross, Circle, Square, Triangle).
    PlayStation = 3,
    /// Always show original Xbox controller icons regardless of pad family.
    Xbox = 4,
}

impl PromptMode {
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Some(Self::Auto),
            "keys" | "keyboard" | "kbm" | "pc" | "1" | "on" => Some(Self::Keys),
            "gamepad" | "controller" | "0" | "off" => Some(Self::Gamepad),
            "xbox" => Some(Self::Xbox),
            "playstation" | "ps" | "ps5" | "ps4" | "dualsense" | "dualshock" => {
                Some(Self::PlayStation)
            }
            _ => None,
        }
    }
}

/// The concrete icon sheet style currently served to Scaleform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptStyle {
    KeyCaps,
    Xbox,
    PlayStation,
}

/// Pure selection rule: resolve `PromptStyle` from explicit inputs.
#[must_use]
pub const fn resolve_prompt_style(
    mode: PromptMode,
    device: ActiveDevice,
    family: PadFamily,
) -> PromptStyle {
    match mode {
        PromptMode::Keys => PromptStyle::KeyCaps,
        PromptMode::PlayStation => PromptStyle::PlayStation,
        PromptMode::Xbox => PromptStyle::Xbox,
        PromptMode::Gamepad => match family {
            PadFamily::PlayStation => PromptStyle::PlayStation,
            _ => PromptStyle::Xbox,
        },
        PromptMode::Auto => match device {
            ActiveDevice::KeyboardMouse => PromptStyle::KeyCaps,
            ActiveDevice::Gamepad => match family {
                PadFamily::PlayStation => PromptStyle::PlayStation,
                _ => PromptStyle::Xbox,
            },
        },
    }
}

static ACTIVE_DEVICE: AtomicU8 = AtomicU8::new(ActiveDevice::KeyboardMouse as u8);
static ACTIVE_FAMILY: AtomicU8 = AtomicU8::new(PadFamily::Unknown as u8);
static PROMPT_MODE: AtomicU8 = AtomicU8::new(PromptMode::Auto as u8);
static LAST_KEYBOARD_MOUSE_MS: AtomicU64 = AtomicU64::new(0);

fn since_start_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    // +1 so a use in the first millisecond is distinguishable from "never".
    START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

/// Records deliberate keyboard or mouse input.
pub fn note_keyboard_mouse() {
    ACTIVE_DEVICE.store(ActiveDevice::KeyboardMouse as u8, Ordering::Relaxed);
    LAST_KEYBOARD_MOUSE_MS.store(since_start_ms(), Ordering::Relaxed);
}

/// Whether the keyboard or mouse was used within `ms`.
#[must_use]
pub fn keyboard_mouse_within(ms: u64) -> bool {
    let last = LAST_KEYBOARD_MOUSE_MS.load(Ordering::Relaxed);
    last != 0 && since_start_ms().saturating_sub(last) < ms
}

/// Records deliberate physical gamepad input and its family (if known).
pub fn note_gamepad_family(family: PadFamily) {
    if family != PadFamily::Unknown {
        ACTIVE_FAMILY.store(family as u8, Ordering::Relaxed);
    }
    ACTIVE_DEVICE.store(ActiveDevice::Gamepad as u8, Ordering::Relaxed);
}

/// Most recently used physical input device.
#[must_use]
pub fn active_device() -> ActiveDevice {
    match ACTIVE_DEVICE.load(Ordering::Relaxed) {
        1 => ActiveDevice::Gamepad,
        _ => ActiveDevice::KeyboardMouse,
    }
}

/// Layout family of the most recently used physical controller.
#[must_use]
pub fn active_pad_family() -> PadFamily {
    match ACTIVE_FAMILY.load(Ordering::Relaxed) {
        1 => PadFamily::Xbox,
        2 => PadFamily::PlayStation,
        _ => PadFamily::Unknown,
    }
}

/// Sets the prompt selection mode.
pub fn set_prompt_mode(mode: PromptMode) {
    PROMPT_MODE.store(mode as u8, Ordering::Relaxed);
}

/// Convenience helper for setting the prompt mode from a string (returns
/// `true` if parsed and applied).
pub fn set_prompt_mode_str(s: &str) -> bool {
    if let Some(mode) = PromptMode::parse(s) {
        set_prompt_mode(mode);
        true
    } else {
        false
    }
}

/// Current prompt selection mode.
#[must_use]
pub fn prompt_mode() -> PromptMode {
    match PROMPT_MODE.load(Ordering::Relaxed) {
        1 => PromptMode::Keys,
        2 => PromptMode::Gamepad,
        3 => PromptMode::PlayStation,
        4 => PromptMode::Xbox,
        _ => PromptMode::Auto,
    }
}

/// Concrete prompt icon sheet to serve right now.
#[must_use]
pub fn active_prompt_style() -> PromptStyle {
    resolve_prompt_style(prompt_mode(), active_device(), active_pad_family())
}

pub const STICK_ACTIVE: f32 = 0.30;
pub const TRIGGER_ACTIVE: f32 = 0.20;

/// Reduced controller state used to detect new deliberate pad activity
/// without triggering on worn-stick drift or held triggers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PadUse {
    pub buttons: u32,
    pub triggers: (f32, f32),
    pub left: (f32, f32),
    pub right: (f32, f32),
}

#[must_use]
pub fn pad_became_active(before: PadUse, now: PadUse) -> bool {
    let radial = |(x, y): (f32, f32)| (x * x + y * y).sqrt();
    let crossed = |was: f32, is: f32, at: f32| was <= at && is > at;
    now.buttons & !before.buttons != 0
        || crossed(before.triggers.0, now.triggers.0, TRIGGER_ACTIVE)
        || crossed(before.triggers.1, now.triggers.1, TRIGGER_ACTIVE)
        || crossed(radial(before.left), radial(now.left), STICK_ACTIVE)
        || crossed(radial(before.right), radial(now.right), STICK_ACTIVE)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn azerty(scan: u32) -> u32 {
        match scan {
            0x10 => u32::from(b'A'),
            0x11 => u32::from(b'Z'),
            0x1E => u32::from(b'Q'),
            0x2C => u32::from(b'W'),
            0x32 => 0xBC,
            0x12 => u32::from(b'E'),
            0x1F => u32::from(b'S'),
            0x20 => u32::from(b'D'),
            _ => 0,
        }
    }

    #[test]
    fn letters_follow_layout() {
        let shown = |letter| letter_in_layout(letter, azerty);
        assert_eq!(b"WASDQZ".map(shown), *b"ZQSDAW");
        assert_eq!(shown(b'M'), b'M');
        assert_eq!(letter_in_layout(b'E', |_| 0), b'E');
        let us = |scan| {
            LETTER_POSITIONS
                .iter()
                .find(|(s, _)| *s == scan)
                .map_or(0, |&(_, l)| u32::from(l))
        };
        assert!(
            LETTER_POSITIONS
                .iter()
                .all(|&(_, l)| letter_in_layout(l, us) == l)
        );
    }

    #[test]
    fn every_control_has_a_key_of_its_own() {
        let mut keys: Vec<u8> = PadControl::ALL.iter().map(|&c| fallback_key(c)).collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), 24);
    }

    #[test]
    fn pad_family_from_name_detects_sony_and_xbox() {
        assert_eq!(PadFamily::from_name("DualSense"), PadFamily::PlayStation);
        assert_eq!(PadFamily::from_name("DualShock 4"), PadFamily::PlayStation);
        assert_eq!(PadFamily::from_name("DualShock 3"), PadFamily::PlayStation);
        assert_eq!(PadFamily::from_name("Sony PS5 Pad"), PadFamily::PlayStation);
        assert_eq!(PadFamily::from_name("Xbox Wireless"), PadFamily::Xbox);
        assert_eq!(PadFamily::from_name("Generic HID"), PadFamily::Xbox);
    }

    #[test]
    fn prompt_mode_parsing() {
        assert_eq!(PromptMode::parse(""), Some(PromptMode::Auto));
        assert_eq!(PromptMode::parse("auto"), Some(PromptMode::Auto));
        assert_eq!(PromptMode::parse("keys"), Some(PromptMode::Keys));
        assert_eq!(PromptMode::parse("kbm"), Some(PromptMode::Keys));
        assert_eq!(PromptMode::parse("gamepad"), Some(PromptMode::Gamepad));
        assert_eq!(PromptMode::parse("xbox"), Some(PromptMode::Xbox));
        assert_eq!(PromptMode::parse("ps5"), Some(PromptMode::PlayStation));
        assert_eq!(
            PromptMode::parse("playstation"),
            Some(PromptMode::PlayStation)
        );
        assert_eq!(PromptMode::parse("unknown"), None);
    }

    #[test]
    fn prompt_style_switching_transitions() {
        // Auto: KB/M -> Xbox -> PlayStation -> KB/M
        assert_eq!(
            resolve_prompt_style(
                PromptMode::Auto,
                ActiveDevice::KeyboardMouse,
                PadFamily::Unknown
            ),
            PromptStyle::KeyCaps
        );
        assert_eq!(
            resolve_prompt_style(PromptMode::Auto, ActiveDevice::Gamepad, PadFamily::Unknown),
            PromptStyle::Xbox
        );
        assert_eq!(
            resolve_prompt_style(PromptMode::Auto, ActiveDevice::Gamepad, PadFamily::Xbox),
            PromptStyle::Xbox
        );
        assert_eq!(
            resolve_prompt_style(
                PromptMode::Auto,
                ActiveDevice::Gamepad,
                PadFamily::PlayStation
            ),
            PromptStyle::PlayStation
        );
        assert_eq!(
            resolve_prompt_style(
                PromptMode::Auto,
                ActiveDevice::KeyboardMouse,
                PadFamily::PlayStation
            ),
            PromptStyle::KeyCaps
        );

        // Overrides
        assert_eq!(
            resolve_prompt_style(
                PromptMode::Keys,
                ActiveDevice::Gamepad,
                PadFamily::PlayStation
            ),
            PromptStyle::KeyCaps
        );
        assert_eq!(
            resolve_prompt_style(
                PromptMode::Xbox,
                ActiveDevice::KeyboardMouse,
                PadFamily::PlayStation
            ),
            PromptStyle::Xbox
        );
        assert_eq!(
            resolve_prompt_style(
                PromptMode::PlayStation,
                ActiveDevice::KeyboardMouse,
                PadFamily::Xbox
            ),
            PromptStyle::PlayStation
        );
        assert_eq!(
            resolve_prompt_style(
                PromptMode::Gamepad,
                ActiveDevice::KeyboardMouse,
                PadFamily::PlayStation
            ),
            PromptStyle::PlayStation
        );
        assert_eq!(
            resolve_prompt_style(
                PromptMode::Gamepad,
                ActiveDevice::KeyboardMouse,
                PadFamily::Xbox
            ),
            PromptStyle::Xbox
        );
    }

    #[test]
    fn pad_became_active_ignores_drift_and_held_state() {
        let idle = PadUse::default();
        // Tiny stick drift stays below threshold.
        assert!(!pad_became_active(
            idle,
            PadUse {
                left: (0.15, 0.10),
                ..idle
            }
        ));
        // Crossing stick threshold activates.
        assert!(pad_became_active(
            idle,
            PadUse {
                left: (0.35, 0.0),
                ..idle
            }
        ));
        // Holding past threshold does not re-trigger.
        let held = PadUse {
            buttons: 0x04,
            triggers: (0.5, 0.0),
            left: (0.5, 0.0),
            right: (0.0, 0.0),
        };
        assert!(!pad_became_active(held, held));
        // New button press triggers.
        assert!(pad_became_active(
            held,
            PadUse {
                buttons: 0x0C,
                ..held
            }
        ));
        // Trigger crossing threshold triggers.
        assert!(pad_became_active(
            idle,
            PadUse {
                triggers: (0.0, 0.25),
                ..idle
            }
        ));
    }
}
