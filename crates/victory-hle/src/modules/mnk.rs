//! Customizable mouse and keyboard controls: `bindings.ini`.
//!
//! Without the file nothing changes: the keyboard's stand-in gamepad keeps
//! its stock keys (`FALLBACK_BUTTONS`) and mouse look keeps its stock
//! buttons (left = right trigger, right = left trigger, middle = right
//! stick click). With it, the keys, the mouse buttons and the wheel are
//! bound to gamepad controls as the file says, and `Sensitivity` sets the
//! look. It is read once, when mouse look is on (`VICTORY_MNK`, [`super::mouse`]):
//! edit it while the game is closed.
//!
//! **Where it is looked for**, the first file that exists wins:
//! 1. the file `VICTORY_MNK_BINDINGS` names (it alone: a name that does not
//!    read is a warning and the stock controls, never another file);
//! 2. `%LOCALAPPDATA%\victory\bindings.ini` (where the launcher keeps it);
//! 3. `bindings.ini` beside the executable;
//! 4. `bindings.ini` in the working directory.
//!
//! A file that is missing is the stock controls. A line that does not parse
//! (an unknown key name, an unknown control) is logged with its line number
//! and the whole file is left out, so the stock controls stay playable
//! rather than half a profile. `bindings.ini` at the repository's root is
//! the shipped profile, to copy and edit.
//!
//! The format is one `Control = Key, Key, ...` per line, `#` starts a
//! comment. Controls: `A B X Y LB RB LS RS Menu View DpadUp DpadDown
//! DpadLeft DpadRight` (buttons), `LT RT` (triggers) and `MoveUp MoveDown
//! MoveLeft MoveRight` (the left stick); the right stick is the mouse. Keys:
//! `A`-`Z`, `0`-`9`, `Backspace Tab Enter Shift Ctrl Alt Esc Space Left Up
//! Right Down`, `Mouse1`-`Mouse5` (left, right, middle, back, forward),
//! `WheelUp`, `WheelDown`, or a virtual key code such as `0xA2`.
//! `Sensitivity` is the stick deflection per mouse count over 8 ms
//! (shipped: 0.135); `VICTORY_MOUSE_SENS` overrides it when set.
//!
//! The mouse buttons and the wheel are read from the mouse's raw input, so
//! they count while the mouse is captured (click in the window; F10,
//! Alt+Tab and Alt+Enter let go, [`super::mouse`]), and each button is its
//! own bit: left and right held together are both triggers. A wheel notch
//! is a short press (about 70 ms, 40 ms between queued ones) of its key.
//!
//! The format, the key names and the wheel are after SandBar-developer's
//! VIctory-SandBar (`crates/victory-hle/src/modules/mnk.rs`, with
//! trustno1-coder/VIctory-NVIDIA ba69a9b6e: `F` enters a vehicle, the
//! native path honors the file's buttons), GPL-3.0-or-later.
#![cfg_attr(not(windows), allow(dead_code))]

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use super::mouse::{self, Look};
use super::{
    A, B, DOWN, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y,
};

/// The file's name.
pub(super) const FILE: &str = "bindings.ini";

/// The buttons the file names, with their console pad bits.
const BUTTONS: &[(&str, u32)] = &[
    ("A", A),
    ("B", B),
    ("X", X),
    ("Y", Y),
    ("LB", LEFT_SHOULDER),
    ("RB", RIGHT_SHOULDER),
    ("LS", LEFT_STICK),
    ("RS", RIGHT_STICK),
    ("Menu", MENU),
    ("View", VIEW),
    ("DpadUp", UP),
    ("DpadDown", DOWN),
    ("DpadLeft", LEFT),
    ("DpadRight", RIGHT),
];
/// The axes the file names: triggers, then the left stick's four ways.
const AXES: [&str; 6] = ["LT", "RT", "MoveLeft", "MoveRight", "MoveDown", "MoveUp"];

/// The mouse wheel as two pseudo virtual keys. Real keyboards have no VK 0x0E
/// or 0x0F (both unassigned, above the mouse buttons 0x01-0x06), so they
/// cannot collide with a key.
pub(super) const WHEEL_UP: u8 = 0x0E;
pub(super) const WHEEL_DOWN: u8 = 0x0F;
/// One wheel notch, as the raw input counts (`WHEEL_DELTA`).
const WHEEL_DELTA: i32 = 120;
/// A notch presses its pseudo key this long, then lets go for `WHEEL_GAP_MS`:
/// a few polls of a title that reads the pad once a frame, so a press is not
/// missed, and notches queued behind each other are separate presses.
const WHEEL_PULSE_MS: u64 = 70;
const WHEEL_GAP_MS: u64 = 40;
/// Notches waiting to be pressed, at most: a wild spin is not played back
/// for seconds.
const WHEEL_QUEUE_MAX: usize = 16;

/// The file's `Sensitivity` is stick deflection per count (smoothed over
/// the 8 ms the file's format has always polled at); mouse look's own unit
/// ([`mouse::look_stick`], `VICTORY_MOUSE_SENS`) is 0.00125 per count at
/// 1.0, so a file's value times 0.008 / 0.00125 is mouse look's.
pub(super) const SENSITIVITY_UNIT: f32 = 6.4;

/// Turns wheel deltas into key presses. A wheel has no held state, so each
/// whole notch is one short press of its pseudo key, played one after
/// another.
#[derive(Default)]
pub(super) struct Wheel {
    /// Delta short of a whole notch (smooth-scroll wheels and touchpads send
    /// fractions).
    rest: i32,
    queue: std::collections::VecDeque<u8>,
    /// The key being pressed, and until when (ms).
    now: Option<(u8, u64)>,
    /// No new press before this time (ms).
    free_at: u64,
}

impl Wheel {
    /// Takes a wheel delta (positive: away from the user, up) and queues the
    /// notches it completes. A turn the other way drops what was left of the
    /// first.
    pub(super) fn scroll(&mut self, delta: i32) {
        if delta != 0 && self.rest != 0 && (delta < 0) != (self.rest < 0) {
            self.rest = 0;
        }
        self.rest = self.rest.saturating_add(delta);
        let key = if self.rest > 0 { WHEEL_UP } else { WHEEL_DOWN };
        let n = (self.rest / WHEEL_DELTA).unsigned_abs() as usize;
        self.rest %= WHEEL_DELTA;
        for _ in 0..n {
            if self.queue.len() < WHEEL_QUEUE_MAX {
                self.queue.push_back(key);
            }
        }
    }

    /// The pseudo key pressed at time `ms` (rising), if any.
    pub(super) fn poll(&mut self, ms: u64) -> Option<u8> {
        if let Some((key, until)) = self.now {
            if ms < until {
                return Some(key);
            }
            self.now = None;
            self.free_at = until + WHEEL_GAP_MS;
        }
        if ms >= self.free_at
            && let Some(key) = self.queue.pop_front()
        {
            self.now = Some((key, ms + WHEEL_PULSE_MS));
            return Some(key);
        }
        None
    }
}

/// A parsed `bindings.ini`.
#[derive(Debug)]
pub(super) struct Bindings {
    /// (key, pad button bit), a key per entry.
    buttons: Vec<(u8, u32)>,
    /// The keys of each of [`AXES`].
    axes: [Vec<u8>; 6],
    /// The file's `Sensitivity`, if it has one.
    pub(super) sensitivity: Option<f32>,
}

/// A key's virtual-key code by its name in the file.
fn key(name: &str) -> Option<u8> {
    let name = name.trim().to_ascii_uppercase();
    if name.len() == 1 && name.as_bytes()[0].is_ascii_alphanumeric() {
        return Some(name.as_bytes()[0]);
    }
    if let Some(hex) = name.strip_prefix("0X") {
        return u8::from_str_radix(hex, 16)
            .ok()
            .filter(|v| *v > 0 && *v < 255);
    }
    Some(match name.as_str() {
        "MOUSE1" => 1,
        "MOUSE2" => 2,
        "MOUSE3" => 4,
        "MOUSE4" => 5,
        "MOUSE5" => 6,
        "WHEELUP" => WHEEL_UP,
        "WHEELDOWN" => WHEEL_DOWN,
        "BACKSPACE" => 8,
        "TAB" => 9,
        "ENTER" => 13,
        "SHIFT" => 16,
        "CTRL" => 17,
        "ALT" => 18,
        "ESC" => 27,
        "SPACE" => 32,
        "LEFT" => 37,
        "UP" => 38,
        "RIGHT" => 39,
        "DOWN" => 40,
        _ => return None,
    })
}

/// Whether `vk` is one the mouse gives: a button or a wheel notch.
fn is_mouse(vk: u8) -> bool {
    matches!(vk, 1 | 2 | 4 | 5 | 6 | WHEEL_UP | WHEEL_DOWN)
}

/// Whether the keyboard's `keys` have `vk` down. The generic Shift, Ctrl and
/// Alt (16, 17, 18) are down when either side's key is: the devices report
/// the left and right ones.
fn key_down(keys: &[KeyState], vk: u8) -> bool {
    let sides: &[u8] = match vk {
        16 => &[0xA0, 0xA1],
        17 => &[0xA2, 0xA3],
        18 => &[0xA4, 0xA5],
        _ => &[],
    };
    keys.iter()
        .any(|k| k.virtual_key == vk || sides.contains(&k.virtual_key))
}

pub(super) fn parse(file: &str) -> Result<Bindings, String> {
    let mut b = Bindings {
        buttons: Vec::new(),
        axes: Default::default(),
        sensitivity: None,
    };
    for (i, line) in file.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let err = || format!("invalid binding on line {}: {}", i + 1, line);
        let (out, input) = line.split_once('=').ok_or_else(err)?;
        let out = out.trim();
        if out.eq_ignore_ascii_case("Sensitivity") {
            b.sensitivity = Some(
                input
                    .trim()
                    .parse::<f32>()
                    .ok()
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .ok_or_else(err)?,
            );
            continue;
        }
        let keys = input
            .split(',')
            .map(|k| key(k).ok_or_else(err))
            .collect::<Result<Vec<_>, _>>()?;
        if let Some((_, bit)) = BUTTONS
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(out))
        {
            b.buttons.extend(keys.into_iter().map(|k| (k, *bit)));
        } else {
            let index = AXES
                .iter()
                .position(|s| s.eq_ignore_ascii_case(out))
                .ok_or_else(err)?;
            b.axes[index].extend(keys);
        }
    }
    Ok(b)
}

impl Bindings {
    /// The keyboard keys the file binds (not the mouse's), as the keyboard
    /// sweep has to look at them.
    pub(super) fn keys(&self) -> Vec<u8> {
        let all = self.buttons.iter().map(|&(k, _)| k);
        let all = all.chain(self.axes.iter().flatten().copied());
        let mut keys: Vec<u8> = all.filter(|&k| !is_mouse(k)).collect();
        keys.sort_unstable();
        keys.dedup();
        keys
    }

    /// The pad's buttons, triggers and left stick with the keys `held` says
    /// are down.
    fn pad(&self, held: impl Fn(u8) -> bool) -> PadState {
        let axes = self
            .axes
            .each_ref()
            .map(|keys| f32::from(u8::from(keys.iter().any(|&k| held(k)))));
        PadState {
            buttons: self
                .buttons
                .iter()
                .filter(|&&(k, _)| held(k))
                .fold(0, |all, &(_, bit)| all | bit),
            left_trigger: axes[0],
            right_trigger: axes[1],
            left_x: axes[3] - axes[2],
            left_y: axes[5] - axes[4],
            ..Default::default()
        }
    }

    /// What the keyboard (`keys`) and the mouse (`look`, while captured) hold
    /// of the pad, with the mouse's stick as the right one: the keyboard's
    /// stand-in gamepad under the file.
    pub(super) fn stand_in(&self, keys: &[KeyState], look: Option<Look>) -> PadState {
        let mut pad = self.pad(|vk| key_down(keys, vk) || look.is_some_and(|l| l.holds(vk)));
        if let Some(look) = look {
            stick(&mut pad, look);
        }
        pad
    }

    /// The mouse over a pad that is not the stand-in (a real pad is used):
    /// the right stick where the mouse moves it, and the mouse buttons and
    /// wheel the file binds. The pad's own buttons and sticks stay.
    pub(super) fn overlay(&self, pad: &mut PadState, look: Look) {
        stick(pad, look);
        let held = |vk: u8| look.holds(vk);
        let mine = |keys: &[u8]| keys.iter().any(|&k| is_mouse(k) && held(k));
        for &(k, bit) in &self.buttons {
            if is_mouse(k) && held(k) {
                pad.buttons |= bit;
            }
        }
        let on = |i: usize| f32::from(u8::from(mine(&self.axes[i])));
        pad.left_trigger = pad.left_trigger.max(on(0));
        pad.right_trigger = pad.right_trigger.max(on(1));
        let (x, y) = (on(3) - on(2), on(5) - on(4));
        if x != 0.0 {
            pad.left_x = x;
        }
        if y != 0.0 {
            pad.left_y = y;
        }
    }
}

/// The look's right stick, where the mouse moves it.
fn stick(pad: &mut PadState, look: Look) {
    if look.right_x != 0.0 || look.right_y != 0.0 {
        pad.right_x = look.right_x;
        pad.right_y = look.right_y;
    }
}

/// The places to look for the file, in order ([module docs](self)): the
/// explicit file alone when there is one, else the file in each directory.
fn search_path(
    explicit: Option<PathBuf>,
    local_app_data: Option<PathBuf>,
    exe_dir: Option<PathBuf>,
    working_dir: Option<PathBuf>,
) -> Vec<PathBuf> {
    if let Some(file) = explicit.filter(|f| !f.as_os_str().is_empty()) {
        return vec![file];
    }
    let mut paths: Vec<PathBuf> = [
        local_app_data.map(|d| d.join("victory")),
        exe_dir,
        working_dir,
    ]
    .into_iter()
    .flatten()
    .map(|d| d.join(FILE))
    .collect();
    let mut seen = Vec::new();
    paths.retain(|p| {
        let new = !seen.contains(p);
        seen.push(p.clone());
        new
    });
    paths
}

/// Reads the first of `paths` that is a file: `None` when there is none
/// (the stock controls), or when it does not read (logged).
fn read_first(paths: &[PathBuf], explicit: bool) -> Option<Bindings> {
    let Some(path) = paths.iter().find(|p| p.is_file()) else {
        if explicit {
            tracing::warn!(?paths, "VICTORY_MNK_BINDINGS: no such file; stock controls");
        }
        return None;
    };
    read(path)
}

fn read(path: &Path) -> Option<Bindings> {
    match std::fs::read_to_string(path)
        .map_err(|e| e.to_string())
        .and_then(|text| parse(&text))
    {
        Ok(b) => {
            tracing::info!(file = %path.display(), "mouse and keyboard bindings");
            Some(b)
        }
        Err(e) => {
            tracing::warn!(file = %path.display(), "bindings.ini not used, stock controls: {e}");
            None
        }
    }
}

/// The bindings in use: the file when mouse look is on and one is found and
/// reads, else none. Read once.
pub(super) fn active() -> Option<&'static Bindings> {
    static BINDINGS: OnceLock<Option<Bindings>> = OnceLock::new();
    BINDINGS.get_or_init(discover).as_ref()
}

#[cfg(windows)]
fn discover() -> Option<Bindings> {
    // The file belongs to mouse look: with it off (`VICTORY_MNK=0`, or a
    // bench route under `auto`) the stock keyboard stays.
    if !mouse::wanted() {
        return None;
    }
    let explicit = std::env::var_os("VICTORY_MNK_BINDINGS").map(PathBuf::from);
    let exe = std::env::current_exe().ok();
    let paths = search_path(
        explicit.clone(),
        std::env::var_os("LOCALAPPDATA").map(PathBuf::from),
        exe.as_deref().and_then(Path::parent).map(Path::to_path_buf),
        std::env::current_dir().ok(),
    );
    read_first(&paths, explicit.is_some())
}

#[cfg(not(windows))]
fn discover() -> Option<Bindings> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(vks: &[u8]) -> Vec<KeyState> {
        vks.iter()
            .map(|&virtual_key| KeyState {
                virtual_key,
                ..Default::default()
            })
            .collect()
    }

    fn shipped() -> Bindings {
        parse(include_str!("../../../../bindings.ini")).unwrap()
    }

    #[test]
    fn shipped_profile_maps_triggers_and_vehicle() {
        let b = shipped();
        assert_eq!(b.axes[1], [1], "RT is Mouse1");
        assert_eq!(b.axes[0], [2], "LT is Mouse2");
        assert!(b.buttons.contains(&(b'F', Y)), "F enters a vehicle (Y)");
        assert!(
            !b.buttons.contains(&(b'F', LEFT_STICK)),
            "F is not the stand-in pad's stick click"
        );
        assert_eq!(b.sensitivity, Some(0.135));
        assert!(parse("RT=NotAKey").is_err());
    }

    #[test]
    fn the_shipped_profile_drives_the_stand_in_pad() {
        let b = shipped();
        // F is the Y button, W with D is the stick up and right.
        let pad = b.stand_in(&keys(&[b'F', b'W', b'D']), None);
        assert_eq!(pad.buttons, Y);
        assert_eq!((pad.left_x, pad.left_y), (1.0, 1.0));
        // The generic Shift is down when either side's key is.
        let pad = b.stand_in(&keys(&[0xA1]), None);
        assert_eq!(pad.buttons, A);
        assert_eq!(b.stand_in(&keys(&[0x1B]), None).buttons, MENU);
        // Nothing held, nothing pressed.
        assert_eq!(b.stand_in(&[], None), PadState::default());
    }

    /// Left and right held together are both triggers: each mouse button is
    /// its own bit of the raw input's, not one read of the mouse.
    #[test]
    fn lt_and_rt_can_be_held_together() {
        let b = shipped();
        let both = Look::new((0.0, 0.0), mouse::LEFT | mouse::RIGHT);
        let pad = b.stand_in(&[], Some(both));
        assert_eq!((pad.left_trigger, pad.right_trigger), (1.0, 1.0));
        let pad = b.stand_in(&[], Some(Look::new((0.0, 0.0), mouse::LEFT)));
        assert_eq!((pad.left_trigger, pad.right_trigger), (0.0, 1.0));
        // Not captured: no mouse.
        assert_eq!(b.stand_in(&[], None).right_trigger, 0.0);
        // The look's stick is the right stick.
        let pad = b.stand_in(&[], Some(Look::new((0.5, -0.25), 0)));
        assert_eq!((pad.right_x, pad.right_y), (0.5, -0.25));
        // The middle button is RS in the shipped file, the extra ones are free.
        let pad = b.stand_in(&[], Some(Look::new((0.0, 0.0), mouse::MIDDLE)));
        assert_eq!(pad.buttons, RIGHT_STICK);
    }

    #[test]
    fn mouse_buttons_follow_the_file_not_the_stock_map() {
        let b = parse("RT = Mouse2\nLT = Mouse1\nA = Mouse4\nX = WheelUp").unwrap();
        let mut pad = PadState::default();
        b.overlay(&mut pad, Look::new((0.0, 0.0), mouse::LEFT | mouse::X1));
        assert_eq!(
            (pad.left_trigger, pad.right_trigger, pad.buttons),
            (1.0, 0.0, A)
        );
        let wheel = Look {
            wheel: Some(WHEEL_UP),
            ..Default::default()
        };
        let mut pad = PadState::default();
        b.overlay(&mut pad, wheel);
        assert_eq!(pad.buttons, X);
    }

    /// With a real pad in use the mouse adds only what it holds: the pad's
    /// own buttons and sticks stay, and keyboard keys do nothing there.
    #[test]
    fn the_overlay_keeps_the_real_pads_state() {
        let b = shipped();
        let mut pad = PadState {
            buttons: B,
            left_x: -1.0,
            left_trigger: 0.4,
            ..Default::default()
        };
        b.overlay(&mut pad, Look::new((0.3, 0.2), mouse::LEFT | mouse::RIGHT));
        assert_eq!(pad.buttons, B);
        assert_eq!(pad.left_x, -1.0);
        assert_eq!((pad.left_trigger, pad.right_trigger), (1.0, 1.0));
        assert_eq!((pad.right_x, pad.right_y), (0.3, 0.2));
    }

    #[test]
    fn keys_to_sweep_are_the_keyboard_ones() {
        let b = parse("A = Shift, Enter, Mouse4\nRT = Mouse1\nMoveUp = W, W\nX = WheelUp").unwrap();
        assert_eq!(b.keys(), vec![13, 16, b'W']);
    }

    #[test]
    fn a_typo_leaves_the_whole_file_out() {
        let e = parse("RT = Mouse1\nA = Shift\nB = LeftClick").unwrap_err();
        assert!(e.contains("line 3"), "{e}");
        assert!(parse("Sensitivity = fast").is_err());
        assert!(parse("Sensitivity = 0").is_err());
        assert!(parse("Fire = Mouse1").is_err(), "an unknown control");
        assert!(parse("RT Mouse1").is_err(), "no =");
    }

    #[test]
    fn comments_blank_lines_and_case_are_allowed() {
        let b = parse("# profile\n\n  rt = mouse1 , Ctrl  # fire\nsensitivity=0.2\n").unwrap();
        assert_eq!(b.axes[1], [1, 17]);
        assert_eq!(b.sensitivity, Some(0.2));
        let empty = parse("").unwrap();
        assert!(empty.keys().is_empty());
        assert_eq!(empty.sensitivity, None);
    }

    #[test]
    fn key_names() {
        assert_eq!(key("w"), Some(b'W'));
        assert_eq!(key(" 7 "), Some(b'7'));
        assert_eq!(key("0xA2"), Some(0xA2));
        assert_eq!(key("0x00"), None);
        assert_eq!(key("0xFF"), None);
        assert_eq!(key("Mouse5"), Some(6));
        assert_eq!(key("Space"), Some(32));
        assert_eq!(key("nope"), None);
        // No real key is 0x0E or 0x0F.
        assert_eq!(key("0x0E"), Some(WHEEL_UP));
    }

    #[test]
    fn the_file_is_looked_for_in_order() {
        let p = |s: &str| Some(PathBuf::from(s));
        assert_eq!(
            search_path(p("custom/my.ini"), p("appdata"), p("exe"), p("work")),
            [PathBuf::from("custom/my.ini")],
            "an explicit file alone"
        );
        assert_eq!(
            search_path(p(""), p("appdata"), p("exe"), p("work")),
            [
                Path::new("appdata").join("victory").join(FILE),
                Path::new("exe").join(FILE),
                Path::new("work").join(FILE),
            ],
            "an empty name is none"
        );
        assert_eq!(
            search_path(None, None, p("exe"), p("exe")),
            [Path::new("exe").join(FILE)],
            "the same place once"
        );
        assert!(search_path(None, None, None, None).is_empty());
    }

    #[test]
    fn the_file_is_optional_and_a_bad_one_is_not_used() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join(FILE);
        let paths = [file.clone()];
        // No file: the stock controls, without an error.
        assert!(read_first(&paths, false).is_none());
        assert!(read_first(&paths, true).is_none());
        // A file is read, the first existing one.
        std::fs::write(&file, "RT = Mouse2\nSensitivity = 0.5").unwrap();
        let later = dir.path().join("later.ini");
        std::fs::write(&later, "RT = Mouse1").unwrap();
        let b = read_first(
            &[dir.path().join("missing.ini"), file.clone(), later],
            false,
        )
        .unwrap();
        assert_eq!(b.axes[1], [2]);
        assert_eq!(b.sensitivity, Some(0.5));
        // One that does not parse is not used (and no other is tried).
        std::fs::write(&file, "RT = Typo").unwrap();
        assert!(read_first(&paths, false).is_none());
    }

    #[test]
    fn wheel_names_parse_and_bind() {
        let b = parse("DpadUp = Up, WheelUp\nDpadDown = wheeldown").unwrap();
        assert!(b.buttons.contains(&(WHEEL_UP, UP)));
        assert!(b.buttons.contains(&(WHEEL_DOWN, DOWN)));
        assert!(b.buttons.contains(&(38, UP)));
    }

    #[test]
    fn wheel_notch_is_one_pulse_then_gap() {
        let mut w = Wheel::default();
        w.scroll(120);
        assert_eq!(w.poll(1000), Some(WHEEL_UP));
        assert_eq!(w.poll(1069), Some(WHEEL_UP));
        assert_eq!(w.poll(1070), None);
        w.scroll(-240);
        // Two queued notches are two presses, with a gap between.
        assert_eq!(w.poll(1080), None);
        assert_eq!(w.poll(1110), Some(WHEEL_DOWN));
        assert_eq!(w.poll(1179), Some(WHEEL_DOWN));
        assert_eq!(w.poll(1180), None);
        assert_eq!(w.poll(1219), None);
        assert_eq!(w.poll(1220), Some(WHEEL_DOWN));
        assert_eq!(w.poll(1290), None);
        assert_eq!(w.poll(2000), None);
    }

    #[test]
    fn wheel_fractions_add_up_and_reversal_drops_them() {
        let mut w = Wheel::default();
        w.scroll(60);
        assert_eq!(w.poll(0), None);
        w.scroll(60);
        assert_eq!(w.poll(0), Some(WHEEL_UP));
        let mut w = Wheel::default();
        w.scroll(100);
        w.scroll(-100);
        assert_eq!(w.poll(0), None);
        let mut w = Wheel::default();
        w.scroll(120 * 100);
        assert_eq!(w.queue.len(), WHEEL_QUEUE_MAX);
    }
}
