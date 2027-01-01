//! `gameinput.dll`: input devices from the host. Gamepads come from XInput
//! (host slots 0-3), then from HID for the slots XInput leaves free
//! ([`playstation`]: DualShock 4, DualSense, DualSense Edge; [`generic`]: any
//! other HID joystick or gamepad; `stadia`: Google's Stadia controller);
//! while none is connected, the keyboard drives one stand-in gamepad
//! (`FALLBACK_BUTTONS`, or the keys of a `bindings.ini`, [`mnk`]). The
//! keyboard is a device of its own too. A poll thread turns host state into readings (a new one per change)
//! and runs device callbacks on connect and disconnect.
//!
//! The poll runs every `VICTORY_INPUT_POLL_MS` (default 1; it was a fixed
//! 8 ms, up to 8 ms of input age before the title read it; `=8` is the old
//! pace). The keyboard is swept every 8 ms and at once when a key goes
//! down or up (raw input wakes the poll, [`mouse`]), so the faster poll
//! adds no key sweeps. Mouse look (`VICTORY_MNK`) is in [`mouse`]; the
//! optional `bindings.ini` that sets its keys, buttons and wheel is [`mnk`].
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleExport, HleModule};

/// A HID device present: its vendor and product ids, and whether it is
/// connected over Bluetooth ([`hid_devices`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HidDevice {
    pub(crate) vendor: u16,
    pub(crate) product: u16,
    pub(crate) bluetooth: bool,
}

/// The HID devices present now, listed and asked their ids on the calling
/// thread, each opened with no access rights and shared reading and writing
/// (a pad Steam Input or DS4Windows holds still answers). For the button
/// prompts' choice (`super::prompts`), which cannot wait for the
/// PlayStation pads' scan thread.
#[cfg(windows)]
pub(crate) fn hid_devices() -> Vec<HidDevice> {
    playstation::devices()
}

/// No HID devices off Windows.
#[cfg(not(windows))]
pub(crate) fn hid_devices() -> Vec<HidDevice> {
    Vec::new()
}

/// How many XInput pads are connected now, asked on the calling thread: for
/// the button prompts' choice (`super::prompts`).
#[cfg(windows)]
pub(crate) fn xinput_pads() -> usize {
    use windows_sys::Win32::UI::Input::XboxController::{XINPUT_STATE, XInputGetState};
    (0..PADS as u32)
        .filter(|&slot| {
            let mut state = XINPUT_STATE::default();
            // SAFETY: a slot number and room for its state.
            unsafe { XInputGetState(slot, &mut state) == 0 }
        })
        .count()
}

/// No XInput off Windows.
#[cfg(not(windows))]
pub(crate) fn xinput_pads() -> usize {
    0
}

/// The name of the PlayStation pad with these ids (`None`: not one): the
/// pads read here, and the DualShock 3, which is read as a generic pad or
/// through a driver that presents it as an Xbox one.
pub(crate) fn playstation_model(vendor: u16, product: u16) -> Option<&'static str> {
    playstation::model(vendor, product)
}

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// Gamepad buttons; the title maps each bit to one of its pad buttons.
const MENU: u32 = 0x1;
const VIEW: u32 = 0x2;
const A: u32 = 0x4;
const B: u32 = 0x8;
const X: u32 = 0x10;
const Y: u32 = 0x20;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LEFT_SHOULDER: u32 = 0x400;
const RIGHT_SHOULDER: u32 = 0x800;
const LEFT_STICK: u32 = 0x1000;
const RIGHT_STICK: u32 = 0x2000;

/// Devices: host pad slots, the keyboard's stand-in pad, the keyboard.
const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
const DEVICES: usize = PADS + 2;

/// `bindings.ini`: customizable mouse and keyboard controls (optional).
pub mod menumouse;
#[path = "mnk.rs"]
mod mnk;
mod mouse;

// PlayStation pads (DualShock 4, DualSense, DualSense Edge) read straight
// from HID, USB or Bluetooth; any other HID pad; the Stadia controller.
#[cfg(any(windows, test))]
mod generic;
#[cfg(any(windows, test))]
mod playstation;
#[cfg(windows)]
mod stadia;

/// `victory pads`: the pads XInput lists, then what each generic HID pad
/// sends for `seconds` (its button numbers, for `VICTORY_PAD_BUTTONS`).
#[cfg(windows)]
pub fn monitor_pads(seconds: u64) {
    use windows_sys::Win32::UI::Input::XboxController::{XINPUT_STATE, XInputGetState};
    let xinput: Vec<String> = (0..PADS as u32)
        .filter(|&slot| {
            let mut state = XINPUT_STATE::default();
            // SAFETY: room for the state.
            unsafe { XInputGetState(slot, &mut state) == 0 }
        })
        .map(|slot| slot.to_string())
        .collect();
    if xinput.is_empty() {
        println!("XInput pads: none.");
    } else {
        println!("XInput pads (read first) in slots {}.", xinput.join(", "));
    }
    if !generic::enabled() {
        println!("Generic HID pads: off (VICTORY_GENERIC_PADS=0).");
        return;
    }
    generic::monitor(seconds);
}

/// Stops the motors of the PlayStation pads read over HID, before the
/// process ends (XInput pads stop by themselves when it does).
pub(crate) fn stop_rumble() {
    #[cfg(windows)]
    if playstation::stop_rumble() {
        // Their readers send it with their next report.
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Readings kept per device for next/previous lookups (about two seconds
/// of a pad that changes every poll).
const HISTORY: usize = 2048;

/// How often the host is polled: `VICTORY_INPUT_POLL_MS` (1 to 100; 1 by
/// default, `=8` the old pace).
fn poll_interval() -> Duration {
    let ms = std::env::var("VICTORY_INPUT_POLL_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(1, |ms| ms.clamp(1, 100));
    Duration::from_millis(ms)
}

/// The longest the keys go unswept while our window has focus (between
/// sweeps a key change wakes the poll; this catches one missed).
const KEY_SWEEP: Duration = Duration::from_millis(8);

/// Allows the mod loader to stand down QFV's built-in KB/M mouse capture when
/// a pre-map input mod (such as `native_input.dll`) owns raw mouse / `ClipCursor`.
pub fn set_mnk_enabled_override(on: Option<bool>) {
    #[cfg(windows)]
    mouse::set_enabled_override(on);
    #[cfg(not(windows))]
    let _ = on;
}

/// The keyboard's stand-in gamepad (virtual key, button); README lists it.
/// Sticks: W/A/S/D left, I/J/K/L right; triggers Z and C.
const FALLBACK_BUTTONS: [(u8, u32); 14] = [
    (0x1B, MENU), // Esc
    (0x09, VIEW), // Tab
    (0x0D, A),    // Enter
    (0x08, B),    // Backspace
    (b'X', X),
    (b'Y', Y),
    (0x26, UP), // arrows
    (0x28, DOWN),
    (0x25, LEFT),
    (0x27, RIGHT),
    (b'Q', LEFT_SHOULDER),
    (b'E', RIGHT_SHOULDER),
    (b'F', LEFT_STICK),
    (b'H', RIGHT_STICK),
];

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadState {
    buttons: u32,
    left_trigger: f32,
    right_trigger: f32,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct KeyState {
    scan_code: u32,
    code_point: u32,
    virtual_key: u8,
    dead_key: bool,
}

const _: () = assert!(size_of::<KeyState>() == 12 && size_of::<PadState>() == 28);

/// Host input, or a fake in tests.
trait Source: Send {
    /// The pad in host slot `slot`, `None` when the slot is empty.
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    /// Keys held down; none while the title's window lacks focus.
    fn keys(&mut self) -> Vec<KeyState>;
    /// Motor speeds: low frequency (left), high frequency (right).
    fn rumble(&mut self, slot: usize, low: u16, high: u16);
    /// What mouse look adds to the pad this poll (after `pad` and `keys`).
    fn mouse(&mut self) -> Option<mouse::Look> {
        None
    }
    /// The `bindings.ini` in use, when mouse look is on and there is one.
    fn bindings(&self) -> Option<&'static mnk::Bindings> {
        None
    }
}

/// The keys polled with `VICTORY_QUIET_SYSCALLS`: the stand-in pad's
/// buttons, sticks and triggers ([`fallback`]), left/right Shift, Ctrl and
/// Alt, and space.
const QUIET_KEYS: [u8; 31] = [
    0x1B, 0x09, 0x0D, 0x08, b'X', b'Y', 0x26, 0x28, 0x25, 0x27, b'Q', b'E', b'F', b'H', b'W', b'A',
    b'S', b'D', b'I', b'J', b'K', b'L', b'Z', b'C', 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0x20,
];

fn fallback(keys: &[KeyState]) -> PadState {
    let on = |vk: u8| {
        if keys.iter().any(|k| k.virtual_key == vk) {
            1.0
        } else {
            0.0
        }
    };
    PadState {
        buttons: FALLBACK_BUTTONS
            .iter()
            .filter(|(vk, _)| on(*vk) != 0.0)
            .fold(0, |all, (_, bit)| all | bit),
        left_trigger: on(b'Z'),
        right_trigger: on(b'C'),
        left_x: on(b'D') - on(b'A'),
        left_y: on(b'W') - on(b'S'),
        right_x: on(b'L') - on(b'J'),
        right_y: on(b'I') - on(b'K'),
    }
}

/// Merges a keyboard stand-in reading onto a pad: its buttons added, and
/// its sticks and triggers wherever held off centre.
fn overlay_pad(pad: &mut PadState, add: PadState) {
    pad.buttons |= add.buttons;
    for (v, a) in [
        (&mut pad.left_trigger, add.left_trigger),
        (&mut pad.right_trigger, add.right_trigger),
        (&mut pad.left_x, add.left_x),
        (&mut pad.left_y, add.left_y),
        (&mut pad.right_x, add.right_x),
        (&mut pad.right_y, add.right_y),
    ] {
        if a != 0.0 {
            *v = a;
        }
    }
}

/// Minimum hold for ultra-short raw key-down taps (such as `pynput`'s 0 ms
/// `press+release` in `luna-benchmark-studio`) that already released before
/// `GetAsyncKeyState` polled them (~3 frames at 60 fps).
const TAP_HOLD: Duration = Duration::from_millis(50);

/// Latches keys that received a raw key-down event and already released before
/// the `GetAsyncKeyState` sweep ran, without adding release lag to keys that
/// are still physically held.
#[derive(Default)]
struct TapLatch {
    entries: Vec<(u8, Instant)>,
}

impl TapLatch {
    fn clear(&mut self) {
        self.entries.clear();
    }

    fn latch(&mut self, down_mask: [u64; 4], allowed: &[u8], held: &[u8], now: Instant) {
        self.entries.retain(|&(_, until)| now < until);
        // Any key physically held right now needs no synthetic latch (avoid
        // adding release lag to normal key presses).
        if !held.is_empty() {
            self.entries.retain(|&(vk, _)| !held.contains(&vk));
        }
        if down_mask == [0; 4] {
            return;
        }
        let until = now + TAP_HOLD;
        for &vk in allowed {
            if (0x10..=0x12).contains(&vk) || held.contains(&vk) {
                continue;
            }
            let idx = usize::from(vk);
            if (down_mask[idx / 64] & (1u64 << (idx % 64))) != 0 {
                if let Some(slot) = self.entries.iter_mut().find(|(k, _)| *k == vk) {
                    slot.1 = until;
                } else {
                    self.entries.push((vk, until));
                }
            }
        }
    }

    fn merge_into(&mut self, now: Instant, dst: &mut Vec<u8>) {
        self.entries.retain(|&(_, until)| now < until);
        for &(vk, _) in &self.entries {
            if !dst.contains(&vk) {
                dst.push(vk);
            }
        }
    }
}

/// Whether physical and HID pads are polled (`VICTORY_PADS=0`/`off`/`false`:
/// keyboard stand-in pad only; bench runs set this so stray HID devices such
/// as wheels or analog keyboards cannot steal pad slot 0).
fn pads_enabled_val(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

#[cfg(windows)]
fn pads_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pads_enabled_val(std::env::var("VICTORY_PADS").ok().as_deref()))
}

/// The bench route's pad (`VICTORY_BENCH`) over a reading: its buttons
/// added, and its sticks and triggers wherever it holds them off centre.
fn bench_overlay(pad: &mut PadState, route: Option<victory_gpu::bench::Pad>) {
    use victory_gpu::bench::buttons as b;
    let Some(r) = route else { return };
    for (bit, button) in [
        (b::UP, UP),
        (b::DOWN, DOWN),
        (b::LEFT, LEFT),
        (b::RIGHT, RIGHT),
        (b::A, A),
        (b::B, B),
        (b::X, X),
        (b::Y, Y),
    ] {
        if r.buttons & bit != 0 {
            pad.buttons |= button;
        }
    }
    for (v, r) in [
        (&mut pad.left_trigger, r.left_trigger),
        (&mut pad.right_trigger, r.right_trigger),
        (&mut pad.left_x, r.left_x),
        (&mut pad.left_y, r.left_y),
        (&mut pad.right_x, r.right_x),
        (&mut pad.right_y, r.right_y),
    ] {
        if r != 0.0 {
            *v = r;
        }
    }
}

#[test]
fn the_bench_route_drives_the_pad() {
    use victory_gpu::bench::{Pad, buttons};
    let mut pad = PadState {
        buttons: A,
        left_x: 1.0,
        ..Default::default()
    };
    bench_overlay(&mut pad, None);
    assert_eq!(pad.buttons, A);
    let route = Pad {
        buttons: buttons::RIGHT | buttons::Y,
        right_x: -0.4,
        left_trigger: 0.5,
        ..Default::default()
    };
    bench_overlay(&mut pad, Some(route));
    assert_eq!(pad.buttons, A | RIGHT | Y);
    assert_eq!(
        (pad.left_x, pad.right_x, pad.left_trigger, pad.right_y),
        (1.0, -0.4, 0.5, 0.0)
    );
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub struct Object {
    vtable: &'static Table<22>,
    hub: *const Hub,
}

#[repr(C)]
pub struct Device {
    vtable: &'static Table<21>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    if index == KEYBOARD {
        KEYBOARD_KIND
    } else {
        GAMEPAD_KIND
    }
}

impl Device {
    fn new(index: usize) -> Device {
        let mut id = [0; 32];
        id[..7].copy_from_slice(b"victory");
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            // Low and high frequency.
            rumble_motors: if index < PADS { 0x3 } else { 0 },
            ..Default::default()
        };
        Device {
            vtable: &DEVICE,
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(PartialEq)]
enum Value {
    Pad(PadState),
    Keys(Vec<KeyState>),
}

#[repr(C)]
pub struct Reading {
    vtable: &'static Table<25>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
    /// `VICTORY_INPUT_LATENCY_LOG=1`: when the poll made it, on the
    /// telemetry's clock (`victory_gpu::input_latency`); 0 when off.
    latency: u64,
}

impl Reading {
    fn kind(&self) -> u32 {
        match self.value {
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        Ref(NonNull::from(Box::leak(Box::new(reading))))
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

type DeviceCallback = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            registration: *self,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

struct Event {
    registration: Registration,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

#[derive(Default)]
struct Slot {
    connected: bool,
    sequence: u64,
    history: VecDeque<Ref>,
}

struct State {
    slots: [Slot; DEVICES],
    callbacks: Vec<Registration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Event>,
    /// Device callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
}

pub struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// Apart from the state: XInput can be slow, and the title reads
    /// readings every frame.
    source: Mutex<Box<dyn Source>>,
    state: Mutex<State>,
    /// A device callback returned.
    returned: Condvar,
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

impl Hub {
    fn new(source: Box<dyn Source>) -> &'static Hub {
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(Device::new),
            source: Mutex::new(source),
            state: Mutex::new(State {
                slots: Default::default(),
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
            }),
            returned: Condvar::new(),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    fn start(source: Box<dyn Source>) -> &'static Hub {
        let hub = Hub::new(source);
        hub.poll();
        let every = poll_interval();
        std::thread::spawn(move || {
            tracing::info!(
                poll_ms = every.as_millis() as u64,
                "gameinput: polling the host"
            );
            let waiter = Waiter::new(every);
            loop {
                waiter.wait(Instant::now() + every);
                hub.poll();
            }
        });
        hub
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Reads the host once; device callbacks run on the calling thread.
    fn poll(&self) {
        let (pads, keys, look, bindings) = {
            let mut source = lock(&self.source);
            let pads: [_; PADS] = std::array::from_fn(|slot| source.pad(slot));
            let keys = source.keys();
            (pads, keys, source.mouse(), source.bindings())
        };
        let events = self.state().poll(&self.devices, pads, keys, look, bindings);
        self.deliver(events);
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut state = self.state();
                if !state.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                state.running.push((r.token, me));
            }
            (r.callback)(
                r.token,
                r.context as *mut c_void,
                &self.devices[e.device],
                e.timestamp,
                e.current,
                e.previous,
            );
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (r.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

/// How the poll thread waits between polls: on Windows in its raw input
/// window (a key wakes it early when it polls faster than the key sweep;
/// mouse look's counts come in), else a sleep.
struct Waiter {
    #[cfg(windows)]
    raw: Option<mouse::Raw>,
    #[cfg(windows)]
    keys: bool,
}

impl Waiter {
    /// Made on the poll thread (the raw input window is that thread's).
    fn new(every: Duration) -> Waiter {
        #[cfg(windows)]
        {
            let keys = every < KEY_SWEEP;
            let raw = if keys || mouse::wanted() {
                mouse::Raw::new()
            } else {
                None
            };
            Waiter { raw, keys }
        }
        #[cfg(not(windows))]
        {
            let _ = every;
            Waiter {}
        }
    }

    fn wait(&self, until: Instant) {
        #[cfg(windows)]
        if let Some(raw) = &self.raw {
            raw.wait(until, self.keys);
            return;
        }
        std::thread::sleep(until.saturating_duration_since(Instant::now()));
    }
}

impl State {
    fn poll(
        &mut self,
        devices: &[Device; DEVICES],
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        look: Option<mouse::Look>,
        bindings: Option<&mnk::Bindings>,
    ) -> Vec<Event> {
        let now = now();
        let mut events = std::mem::take(&mut self.pending);
        // While the in-game settings menu is open, route the first real pad's
        // navigation to the menu and feed the title neutral inputs so it stays
        // connected without moving the camera or triggering game actions.
        #[cfg(windows)]
        if victory_gpu::menu::is_open() {
            if let Some(p) = pads.iter().flatten().next() {
                victory_gpu::menu::feed_gamepad(p.buttons, p.left_x, p.left_y);
            }
            let any_pad = pads.iter().any(Option::is_some);
            for (slot, pad) in pads.into_iter().enumerate() {
                let neutral = pad.map(|_| Value::Pad(PadState::default()));
                self.update(devices, slot, neutral, now, &mut events);
            }
            let fb = (!any_pad).then_some(Value::Pad(PadState::default()));
            self.update(devices, FALLBACK, fb, now, &mut events);
            self.update(
                devices,
                KEYBOARD,
                Some(Value::Keys(Vec::new())),
                now,
                &mut events,
            );
            return events;
        }
        let any_pad = pads.iter().any(Option::is_some);
        // `VICTORY_BENCH`: the route's pad over the first real pad, or
        // over the stand-in pad when there is none (None without it).
        let route = victory_gpu::bench::route_pad();
        // Mouse look goes on the pad the title reads (the first real one,
        // else the stand-in), and never while a bench route drives.
        let look = look.filter(|_| route.is_none());
        // A `bindings.ini` sets which of the mouse's buttons and wheel are
        // which controls, and the keys of the stand-in pad.
        let bindings = bindings.filter(|_| route.is_none());
        let mut pads = pads;
        // Keep keyboard controls working on the first connected pad so
        // keyboard + controller coexist seamlessly (and stray HID devices
        // such as sim wheels or analog keyboards cannot eat keyboard input).
        if !keys.is_empty()
            && let Some(pad) = pads.iter_mut().flatten().next()
        {
            let kbd = match bindings {
                Some(b) => b.stand_in(&keys, None),
                None => fallback(&keys),
            };
            overlay_pad(pad, kbd);
        }
        if let Some(look) = look
            && let Some(pad) = pads.iter_mut().flatten().next()
        {
            match bindings {
                Some(b) => b.overlay(pad, look),
                None => mouse::look_overlay(pad, look),
            }
        }
        if let Some(pad) = pads[0].as_mut() {
            bench_overlay(pad, route);
        }
        for (slot, pad) in pads.into_iter().enumerate() {
            self.update(devices, slot, pad.map(Value::Pad), now, &mut events);
        }
        let fallback = (!any_pad).then(|| {
            let mut pad = match bindings {
                Some(b) => b.stand_in(&keys, look),
                None => {
                    let mut pad = fallback(&keys);
                    if let Some(look) = look {
                        mouse::look_overlay(&mut pad, look);
                    }
                    pad
                }
            };
            bench_overlay(&mut pad, route);
            Value::Pad(pad)
        });
        let wheel_lb = if let Some(pad) = pads.iter().flatten().next() {
            (pad.buttons & LEFT_SHOULDER) != 0
        } else if let Some(Value::Pad(pad)) = &fallback {
            (pad.buttons & LEFT_SHOULDER) != 0
        } else {
            false
        };
        super::mouselook::set_wheel_held(wheel_lb && route.is_none());
        self.update(devices, FALLBACK, fallback, now, &mut events);
        self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
        events
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came or went.
    fn update(
        &mut self,
        devices: &[Device; DEVICES],
        index: usize,
        value: Option<Value>,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        let was = slot.connected;
        slot.connected = value.is_some();
        if let Some(value) = value
            && (!was || slot.history.back().is_none_or(|r| r.value != value))
        {
            slot.sequence += 1;
            if slot.history.len() == HISTORY {
                slot.history.pop_front();
            }
            slot.history.push_back(Ref::new(Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
                latency: victory_gpu::input_latency::stamp(),
            }));
        }
        if was != slot.connected {
            tracing::info!(device = index, connected = !was, "input device");
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index) && r.status & STATUS_CONNECTED != 0)
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
    }
}

#[cfg(windows)]
fn host() -> Box<dyn Source> {
    Box::new(host::Host::default())
}

#[cfg(not(windows))]
fn host() -> Box<dyn Source> {
    struct Nothing;
    impl Source for Nothing {
        fn pad(&mut self, _: usize) -> Option<PadState> {
            None
        }
        fn keys(&mut self) -> Vec<KeyState> {
            Vec::new()
        }
        fn rumble(&mut self, _: usize, _: u16, _: u16) {}
    }
    Box::new(Nothing)
}

static HUB: LazyLock<&'static Hub> = LazyLock::new(|| Hub::start(host()));

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
pub extern "system" fn GameInputCreate(out: *mut This) -> HRESULT {
    tracing::info!("GameInputCreate");
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(&HUB.object) };
    S_OK
}

fn hub(this: This) -> &'static Hub {
    // SAFETY: `this` is a hub's object; hubs are never freed.
    unsafe { &*(*this).hub }
}

/// Clears a COM out pointer and returns `hr`.
fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

/// Gives the title a reference to `reading`, or fails as with none.
fn hand(out: Out, reading: Option<&Ref>) -> HRESULT {
    match reading {
        _ if out.is_null() => E_INVALIDARG,
        Some(reading) => {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(reading.share().cast()) };
            S_OK
        }
        None => fail(out, READING_NOT_FOUND),
    }
}

extern "system" fn no_interface(_: *const c_void, _iid: *const c_void, out: Out) -> HRESULT {
    tracing::warn!("input QueryInterface not implemented");
    fail(out, E_NOINTERFACE)
}
/// The input object and devices live as long as the process.
extern "system" fn add_ref(_: *const c_void) -> u32 {
    1
}

extern "system" fn timestamp(_: This) -> u64 {
    now()
}

extern "system" fn current_reading(
    this: This,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let state = hub.state();
    let newest = |i: usize| {
        state.slots[i]
            .history
            .back()
            .filter(|r| r.kind() & kind != 0)
    };
    let found = if device.is_null() {
        (0..DEVICES)
            .filter(|&i| state.slots[i].connected)
            .filter_map(newest)
            .max_by_key(|r| r.timestamp)
    } else {
        match hub.index(device) {
            None => return fail(out, E_INVALIDARG),
            Some(i) if !state.slots[i].connected => return fail(out, DEVICE_DISCONNECTED),
            Some(i) => newest(i),
        }
    };
    tracing::trace!(
        kind = format_args!("{kind:#x}"),
        device = ?hub.index(device),
        sequence = found.map(|r| r.sequence),
        "current reading"
    );
    // `VICTORY_INPUT_LATENCY_LOG=1`: the title takes a new reading.
    if let Some(r) = found
        && r.latency != 0
    {
        victory_gpu::input_latency::read(r.latency);
    }
    hand(out, found)
}

/// The reading after (`forward`) or before `reference` on its device.
fn relative(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() {
        return fail(out, E_INVALIDARG);
    }
    let hub = hub(this);
    // SAFETY: a reading we handed out and the title still holds.
    let reference = unsafe { &*reference };
    // shortcut: with no device given only the reference's device is walked,
    // not every device's readings in time order; the title walks
    // only keyboard readings (one device) and the current pad's previous one.
    let Some(index) = hub.index(reference.device) else {
        return fail(out, E_INVALIDARG);
    };
    if !device.is_null() && !std::ptr::eq(device, reference.device) {
        return fail(out, E_INVALIDARG);
    }
    let state = hub.state();
    let history = &state.slots[index].history;
    if history
        .front()
        .is_none_or(|oldest| reference.sequence < oldest.sequence)
    {
        return fail(out, REFERENCE_TOO_OLD);
    }
    let wanted = |r: &&Ref| r.kind() & kind != 0;
    // Sequences rise along the history: start next to the reference.
    let found = if forward {
        let from = history.partition_point(|r| r.sequence <= reference.sequence);
        history.range(from..).find(wanted)
    } else {
        let to = history.partition_point(|r| r.sequence < reference.sequence);
        history.range(..to).rev().find(wanted)
    };
    hand(out, found)
}
extern "system" fn next_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, true)
}
extern "system" fn previous_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, false)
}
/// The device's reading at `time`, among those still kept.
extern "system" fn temporal_reading(
    this: This,
    time: u64,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let Some(index) = hub.index(device) else {
        return fail(out, E_INVALIDARG);
    };
    let state = hub.state();
    let history = &state.slots[index].history;
    hand(out, history.iter().rev().find(|r| r.timestamp <= time))
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; the title registers none
// (it polls).
extern "system" fn register_reading(
    _: This,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    tracing::warn!("input reading callbacks are never called");
    token(out)
}

/// Device callbacks run on our poll thread when a device comes or goes.
/// Enumeration reports the devices already there: blocking on the caller's
/// thread before we return (the title registers holding a lock its callback
/// takes again), asynchronous on the next poll.
extern "system" fn register_device(
    this: This,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let hub = hub(this);
    let registration = Registration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        kind,
        status,
        context: context as usize,
        callback,
    };
    let mut found = Vec::new();
    {
        let mut state = hub.state();
        if enumeration != 0 && status & STATUS_CONNECTED != 0 {
            let now = now();
            found = (0..DEVICES)
                .filter(|&i| state.slots[i].connected && registration.matches(&hub.devices, i))
                .map(|i| registration.event(i, now, STATUS_CONNECTED, 0))
                .collect();
        }
        tracing::info!(
            kind = format_args!("{kind:#x}"),
            enumeration,
            devices = found.len(),
            "input device callback"
        );
        state.callbacks.push(registration);
        if enumeration == ASYNC_ENUMERATION {
            state.pending.append(&mut found);
        }
    }
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(registration.token) };
    }
    hub.deliver(found);
    S_OK
}
/// Guide button and keyboard layout callbacks: neither ever changes here.
extern "system" fn register_other(
    _: This,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

fn forget(this: This, token: u64) {
    let mut state = hub(this).state();
    state.callbacks.retain(|r| r.token != token);
    state.pending.retain(|e| e.registration.token != token);
}
extern "system" fn stop_callback(this: This, token: u64) {
    forget(this, token);
}
/// Stops the callback, then waits up to `timeout` µs for a call of it that
/// is running; false on time-out, or from inside that callback (it cannot
/// wait for itself), as documented. Either way it is never called again.
extern "system" fn unregister_callback(this: This, token: u64, timeout: u64) -> bool {
    forget(this, token);
    let hub = hub(this);
    let me = std::thread::current().id();
    let deadline = Instant::now().checked_add(Duration::from_micros(timeout));
    let mut state = hub.state();
    loop {
        let running = state.running.iter().filter(|r| r.0 == token);
        if running.clone().any(|r| r.1 == me) {
            return false;
        }
        if running.count() == 0 {
            return true;
        }
        state = match deadline {
            None => hub
                .returned
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let waited = hub.returned.wait_timeout(state, left);
                waited.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// Dispatcher and aggregate device: no title of ours asks for them.
extern "system" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    tracing::warn!("input dispatcher not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn create_aggregate(_: This, _kind: u32, out: Out) -> HRESULT {
    tracing::warn!("aggregate input device not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn find_by_id(this: This, id: *const [u8; 32], out: Out) -> HRESULT {
    if id.is_null() || out.is_null() {
        return fail(out, E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a device id.
    let id = unsafe { &*id };
    match hub(this).devices.iter().find(|d| d.info.id == *id) {
        Some(device) => {
            // SAFETY: checked non-null.
            unsafe { out.write((device as *const Device).cast()) };
            S_OK
        }
        None => fail(out, DEVICE_NOT_FOUND),
    }
}
/// Lookup by object, platform handle or platform string: our devices have
/// none of these.
extern "system" fn find_device(_: This, _value: *const c_void, out: Out) -> HRESULT {
    fail(out, DEVICE_NOT_FOUND)
}
extern "system" fn enable_oem_device(
    _: This,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}
extern "system" fn set_focus_policy(_: This, _policy: u32) {}

static INPUT: Table<22> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    timestamp as *const (),           // 0x18
    current_reading as *const (),     // 0x20
    next_reading as *const (),        // 0x28
    previous_reading as *const (),    // 0x30
    temporal_reading as *const (),    // 0x38
    register_reading as *const (),    // 0x40
    register_device as *const (),     // 0x48
    register_other as *const (),      // 0x50 guide button
    register_other as *const (),      // 0x58 keyboard layout
    stop_callback as *const (),       // 0x60
    unregister_callback as *const (), // 0x68
    create_dispatcher as *const (),   // 0x70
    create_aggregate as *const (),    // 0x78
    find_by_id as *const (),          // 0x80
    find_device as *const (),         // 0x88 by object
    find_device as *const (),         // 0x90 by platform handle
    find_device as *const (),         // 0x98 by platform string
    enable_oem_device as *const (),   // 0xa0
    set_focus_policy as *const (),    // 0xa8
]);

extern "system" fn device_info(this: *const Device) -> *const DeviceInfo {
    // SAFETY: one of our devices.
    unsafe { &(*this).info }
}
extern "system" fn device_status(this: *const Device) -> u32 {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.hub().state().slots[device.index].connected {
        STATUS_CONNECTED
    } else {
        0
    }
}
// shortcut: trigger motors are dropped (XInput has none). The host API that
// drives them without a redistributable is Windows.Gaming.Input (WinRT
// `Gamepad.Vibration`), which needs WinRT bindings this crate lacks outside
// diagnostics builds; the title sends trigger levels in slot 0x50.
extern "system" fn set_rumble(this: *const Device, params: *const [f32; 4]) {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.index >= PADS {
        return;
    }
    let [low, high, ..] = if params.is_null() {
        [0.0; 4]
    } else {
        // SAFETY: checked non-null; four motor levels.
        unsafe { *params }
    };
    let speed = |level: f32| (level.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
    lock(&device.hub().source).rumble(device.index, speed(low), speed(high));
}
extern "system" fn unsupported<const SLOT: usize>(_: *const c_void) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "input device method not implemented"
    );
    E_NOTIMPL
}

static DEVICE: Table<21> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    device_info as *const (),         // 0x18
    device_status as *const (),       // 0x20
    unsupported::<0x28> as *const (), // battery
    unsupported::<0x30> as *const (), // force feedback
    unsupported::<0x38> as *const (), //
    unsupported::<0x40> as *const (), //
    unsupported::<0x48> as *const (), // haptics
    set_rumble as *const (),          // 0x50
    unsupported::<0x58> as *const (), // input synchronization
    unsupported::<0x60> as *const (), //
    unsupported::<0x68> as *const (), // power off
    unsupported::<0x70> as *const (), // raw device access
    unsupported::<0x78> as *const (), //
    unsupported::<0x80> as *const (), //
    unsupported::<0x88> as *const (), //
    unsupported::<0x90> as *const (), //
    unsupported::<0x98> as *const (), //
    unsupported::<0xa0> as *const (), //
]);

fn reading<'a>(this: *const Reading) -> &'a Reading {
    // SAFETY: a reading we handed out and the title still holds.
    unsafe { &*this }
}
extern "system" fn reading_add_ref(this: *const Reading) -> u32 {
    reading(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}
extern "system" fn reading_release(this: *const Reading) -> u32 {
    let left = reading(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; `Ref::new` boxed it.
        drop(unsafe { Box::from_raw(this.cast_mut()) });
    }
    left
}
extern "system" fn input_kind(this: *const Reading) -> u32 {
    reading(this).kind()
}
extern "system" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    let reading = reading(this);
    if reading.kind() & kind != 0 {
        reading.sequence
    } else {
        0
    }
}
extern "system" fn reading_timestamp(this: *const Reading) -> u64 {
    reading(this).timestamp
}
extern "system" fn reading_device(this: *const Reading, out: *mut *const Device) {
    if !out.is_null() {
        // SAFETY: checked non-null; devices need no reference.
        unsafe { out.write(reading(this).device) };
    }
}
extern "system" fn key_count(this: *const Reading) -> u32 {
    match &reading(this).value {
        Value::Keys(keys) => keys.len() as u32,
        Value::Pad(_) => 0,
    }
}
extern "system" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    let Value::Keys(keys) = &reading(this).value else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let n = keys.len().min(count as usize);
    // SAFETY: the title passes room for `count` keys.
    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, n) };
    n as u32
}
extern "system" fn gamepad_state(this: *const Reading, out: *mut PadState) -> bool {
    match &reading(this).value {
        Value::Pad(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}
/// Kinds our devices do not have: no count, no state.
extern "system" fn nothing(_: *const c_void) -> usize {
    0
}

static READING: Table<25> = Table([
    no_interface as *const (),      // 0x00
    reading_add_ref as *const (),   // 0x08
    reading_release as *const (),   // 0x10
    input_kind as *const (),        // 0x18
    sequence_number as *const (),   // 0x20
    reading_timestamp as *const (), // 0x28
    reading_device as *const (),    // 0x30
    nothing as *const (),           // 0x38 raw report
    nothing as *const (),           // 0x40 controller axes, buttons, switches
    nothing as *const (),           // 0x48
    nothing as *const (),           // 0x50
    nothing as *const (),           // 0x58
    nothing as *const (),           // 0x60
    nothing as *const (),           // 0x68
    key_count as *const (),         // 0x70
    key_state as *const (),         // 0x78
    nothing as *const (),           // 0x80 mouse
    nothing as *const (),           // 0x88 touch
    nothing as *const (),           // 0x90
    nothing as *const (),           // 0x98 motion
    nothing as *const (),           // 0xa0 arcade stick
    nothing as *const (),           // 0xa8 flight stick
    gamepad_state as *const (),     // 0xb0
    nothing as *const (),           // 0xb8 racing wheel
    nothing as *const (),           // 0xc0 UI navigation
]);

/// Lets mouse look's cursor go (the title is ending), from any thread.
pub(crate) fn release_mouse() {
    #[cfg(windows)]
    mouse::release_now();
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gameinput",
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: GameInputCreate as *const () as usize,
        }],
    }
}

/// Host input: XInput pads, the keyboard while our process has focus.
#[cfg(windows)]
mod host {
    use std::time::{Duration, Instant};

    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, MAPVK_VK_TO_VSC_EX, MapVirtualKeyW,
    };
    use windows_sys::Win32::UI::Input::XboxController::{
        XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
        XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
        XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
        XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
        XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
        XInputSetState,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };

    use super::*;

    /// Asking XInput about an empty slot is slow; look again this often.
    const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);

    const BUTTONS: [(u16, u32); 14] = [
        (XINPUT_GAMEPAD_START, MENU),
        (XINPUT_GAMEPAD_BACK, VIEW),
        (XINPUT_GAMEPAD_A, A),
        (XINPUT_GAMEPAD_B, B),
        (XINPUT_GAMEPAD_X, X),
        (XINPUT_GAMEPAD_Y, Y),
        (XINPUT_GAMEPAD_DPAD_UP, UP),
        (XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
        (XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
        (XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
        (XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
        (XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
    ];

    /// Raw values, no dead zone: titles apply their own.
    pub(super) fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
        let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
        PadState {
            buttons: BUTTONS
                .iter()
                .filter(|(host, _)| pad.wButtons & host != 0)
                .fold(0, |all, (_, bit)| all | bit),
            left_trigger: f32::from(pad.bLeftTrigger) / 255.0,
            right_trigger: f32::from(pad.bRightTrigger) / 255.0,
            left_x: stick(pad.sThumbLX),
            left_y: stick(pad.sThumbLY),
            right_x: stick(pad.sThumbRX),
            right_y: stick(pad.sThumbRY),
        }
    }

    pub(super) struct Host {
        empty_until: [Option<Instant>; PADS],
        /// The pads of the last refresh (at slot 0): XInput's, then the HID
        /// ones in the slots it leaves free.
        pads: [Option<PadState>; PADS],
        /// The HID pad (a connection id) each slot of `pads` holds, if one:
        /// its rumble goes there, and it keeps its slot while it is there.
        hid_slots: [Option<u64>; PADS],
        /// The keys a `bindings.ini` binds, swept besides the stand-in pad's
        /// under `VICTORY_QUIET_SYSCALLS` (empty without one).
        bound_keys: Vec<u8>,
        /// Our foreground window at the last `keys` (0: not ours).
        foreground: usize,
        /// The keys the last sweep found held, and when it ran.
        swept: Vec<u8>,
        swept_at: Option<Instant>,
        /// Ultra-short raw key-down taps held for [`TAP_HOLD`] so 0 ms
        /// synthetic taps still register on 60 Hz title menus.
        taps: super::TapLatch,
        /// Scan codes by virtual key, as looked up (0: not yet).
        scans: [u32; 256],
        /// A real pad was used this poll (mouse look hands back to it).
        pad_used: bool,
        /// Previous per-slot reduced pad state for edge-triggered device switching.
        prev_pad_use: [victory_core::pad::PadUse; PADS],
        look: super::mouse::Capture,
    }

    impl Default for Host {
        fn default() -> Host {
            Host {
                empty_until: Default::default(),
                pads: Default::default(),
                hid_slots: Default::default(),
                bound_keys: super::mnk::active().map_or_else(Vec::new, |b| b.keys()),
                foreground: 0,
                swept: Vec::new(),
                swept_at: None,
                taps: super::TapLatch::default(),
                scans: [0; 256],
                pad_used: false,
                prev_pad_use: [victory_core::pad::PadUse::default(); PADS],
                look: Default::default(),
            }
        }
    }

    impl Host {
        /// The keys held, as of a fresh sweep when one is due (a key went
        /// down or up, or [`KEY_SWEEP`] passed), else as last swept.
        fn held(&mut self, raw_downs: [u64; 4], now: Instant) -> &[u8] {
            let due = super::mouse::take_key_event()
                || raw_downs != [0; 4]
                || self.swept_at.is_none_or(|t| t.elapsed() >= KEY_SWEEP);
            if due {
                // Left/right modifier keys only, as devices report them; no
                // mouse buttons (below 0x08).
                // `VICTORY_QUIET_SYSCALLS`: only the keys the stand-in pad
                // maps, the modifiers and space (one syscall each; all 241
                // were 1.35 ms a frame of kernel time, run 961). The title
                // then sees no other key held.
                let all: Vec<u8> = if victory_gpu::quiet_syscalls() {
                    // A bound Shift, Ctrl or Alt is read as its left and
                    // right keys, as the devices report them.
                    let sides = |vk: u8| match vk {
                        16 => [0xA0, 0xA1],
                        17 => [0xA2, 0xA3],
                        18 => [0xA4, 0xA5],
                        _ => [vk, vk],
                    };
                    let mut all = QUIET_KEYS.to_vec();
                    all.extend(self.bound_keys.iter().flat_map(|&vk| sides(vk)));
                    all.sort_unstable();
                    all.dedup();
                    all
                } else {
                    (0x08..=0xFE_u8).collect()
                };
                self.swept = all
                    .iter()
                    .copied()
                    .filter(|vk| !(0x10..=0x12).contains(vk))
                    // SAFETY: plain queries.
                    .filter(|&vk| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0)
                    .collect();
                self.taps.latch(raw_downs, &all, &self.swept, now);
                self.swept_at = Some(now);
            }
            &self.swept
        }

        /// XInput's pad in host slot `slot`; `None` when it is empty (and
        /// not asked again for [`EMPTY_SLOT_RECHECK`]).
        fn xinput(&mut self, slot: usize) -> Option<PadState> {
            if self.empty_until[slot].is_some_and(|until| Instant::now() < until) {
                return None;
            }
            let mut state = XINPUT_STATE::default();
            // SAFETY: room for the state.
            if unsafe { XInputGetState(slot as u32, &mut state) } != 0 {
                self.empty_until[slot] = Some(Instant::now() + EMPTY_SLOT_RECHECK);
                return None;
            }
            self.empty_until[slot] = None;
            Some(convert(&state.Gamepad))
        }

        /// Reads every pad: XInput's, then HID ones in the slots left free,
        /// then a Stadia controller in the first slot still free
        /// (`VICTORY_HID_PADS=0`: not).
        fn refresh_pads(&mut self) {
            if !super::pads_enabled() {
                self.pads = Default::default();
                self.hid_slots = Default::default();
                self.pad_used = false;
                return;
            }
            use super::playstation::{Mode, mode, pads, slots};
            let xinput: [Option<PadState>; PADS] = std::array::from_fn(|slot| self.xinput(slot));
            let sony = mode();
            let generic = super::generic::enabled();
            let hid_mode = if sony == Mode::Off && generic {
                Mode::Auto
            } else {
                sony
            };
            self.pads = slots(hid_mode, xinput, &mut self.hid_slots, || {
                let mut found = if sony == Mode::Off {
                    Vec::new()
                } else {
                    pads()
                };
                if generic {
                    found.extend(super::generic::pads());
                }
                found
            });
            if let Some(stadia) = super::stadia::latest()
                && let Some(free) = self.pads.iter_mut().find(|p| p.is_none())
            {
                *free = Some(stadia);
            }
            self.pad_used = self.pads.iter().flatten().any(super::mouse::deliberate);
            // Update active input device & pad family on deliberate new pad activity.
            for (slot, pad) in self.pads.iter().enumerate() {
                let now = match pad {
                    Some(p) => victory_core::pad::PadUse {
                        buttons: p.buttons,
                        triggers: (p.left_trigger, p.right_trigger),
                        left: (p.left_x, p.left_y),
                        right: (p.right_x, p.right_y),
                    },
                    None => victory_core::pad::PadUse::default(),
                };
                if victory_core::pad::pad_became_active(self.prev_pad_use[slot], now) {
                    let family = if let Some(id) = self.hid_slots[slot] {
                        // HID slots occupied by PlayStation pads vs generic HID pads.
                        if id & super::generic::ID == 0 {
                            victory_core::pad::PadFamily::PlayStation
                        } else {
                            victory_core::pad::PadFamily::Xbox
                        }
                    } else {
                        victory_core::pad::PadFamily::Xbox
                    };
                    victory_core::pad::note_gamepad_family(family);
                }
                self.prev_pad_use[slot] = now;
            }
            // The scripted keys (`VICTORY_KEYS`) also press the first
            // pad's buttons, by the stand-in pad's table: with a real pad
            // connected the stand-in is not there, and a title that listens
            // to the pad (the title's start screen) saw nothing.
            if let Some(pad) = self.pads[0].as_mut() {
                for vk in scripted() {
                    if let Some(&(_, button)) =
                        super::FALLBACK_BUTTONS.iter().find(|(key, _)| *key == vk)
                    {
                        pad.buttons |= button;
                    }
                }
            }
        }

        fn scan(&mut self, vk: u8) -> u32 {
            let s = &mut self.scans[usize::from(vk)];
            if *s == 0 {
                // SAFETY: plain query.
                *s = unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) };
            }
            *s
        }
    }

    impl Source for Host {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            // XInput first; HID pads take the slots XInput leaves free:
            // PlayStation pads (PS4 and PS5; `VICTORY_DUALSENSE`: 0 off, 1
            // both) and generic ones (no-name USB pads and the like;
            // `VICTORY_GENERIC_PADS=0` off), which follow `VICTORY_DUALSENSE`'s
            // 1 too. All slots are read at slot 0, as one poll.
            if slot == 0 {
                self.refresh_pads();
            }
            self.pads[slot]
        }

        fn keys(&mut self) -> Vec<KeyState> {
            let mut down = scripted();
            let raw_downs = super::mouse::take_raw_key_downs();
            let now = Instant::now();
            self.foreground = foreground();
            if self.foreground != 0 {
                let held: Vec<u8> = self
                    .held(raw_downs, now)
                    .iter()
                    .copied()
                    .filter(|vk| !down.contains(vk))
                    .collect();
                down.extend(held);
                self.taps.merge_into(now, &mut down);
                if raw_downs != [0; 4] {
                    victory_core::pad::note_keyboard_mouse();
                }
            } else {
                // Swept afresh when focus comes back; discard background taps.
                self.swept.clear();
                self.swept_at = None;
                self.taps.clear();
            }
            down.into_iter()
                .map(|vk| KeyState {
                    scan_code: self.scan(vk),
                    virtual_key: vk,
                    // shortcut: no characters (code point 0);
                    // the title reads scan codes and virtual keys only.
                    ..Default::default()
                })
                .collect()
        }

        fn mouse(&mut self) -> Option<super::mouse::Look> {
            if !super::mouse::wanted() {
                return None;
            }
            self.look.poll(self.foreground, self.pad_used)
        }

        fn bindings(&self) -> Option<&'static super::mnk::Bindings> {
            super::mnk::active()
        }

        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            // A slot a HID pad has is one XInput left empty. Generic pads
            // do not rumble.
            if let Some(id) = self.hid_slots[slot] {
                if id & super::generic::ID == 0 {
                    super::playstation::rumble(id, low, high);
                }
                return;
            }
            let speeds = XINPUT_VIBRATION {
                wLeftMotorSpeed: low,
                wRightMotorSpeed: high,
            };
            // SAFETY: a valid vibration; an empty slot just fails.
            unsafe { XInputSetState(slot as u32, &speeds) };
        }
    }

    /// Debugging aid: `VICTORY_KEYS=<seconds>:<key>[:<hold seconds>],...`
    /// holds each key that long after input starts (0.2 s when no hold is
    /// given), with or without focus. A key is a letter, a digit, or
    /// `Enter`, `Esc`, `Tab`, `Back`, `Up`, `Down`, `Left`, `Right` (the
    /// stand-in pad's table maps them to buttons). A long hold skips a
    /// cutscene that asks for the button held (`20:Enter:3`).
    /// In every build, not only diagnostics ones: the run queue drives the
    /// menus with it, release builds included (without it they sat at the
    /// account picker). Unset, it costs one empty list per poll.
    fn scripted() -> Vec<u8> {
        static SCRIPT: LazyLock<(Instant, Vec<(Duration, Duration, u8)>)> = LazyLock::new(|| {
            let list = std::env::var("VICTORY_KEYS").unwrap_or_default();
            (Instant::now(), parse_script(&list))
        });
        let (start, keys) = &*SCRIPT;
        held_at(keys, start.elapsed())
    }

    /// The entries of a `VICTORY_KEYS` list ([`scripted`]): when, for how
    /// long, which virtual key. Entries that do not parse are left out.
    fn parse_script(list: &str) -> Vec<(Duration, Duration, u8)> {
        let seconds = |s: &str| Duration::try_from_secs_f64(s.trim().parse().ok()?).ok();
        list.split(',')
            .filter_map(|entry| {
                let mut fields = entry.splitn(3, ':');
                let at = seconds(fields.next()?)?;
                let vk = match fields.next()?.trim() {
                    "Enter" => 0x0D,
                    "Esc" => 0x1B,
                    "Tab" => 0x09,
                    "Back" => 0x08,
                    "Up" => 0x26,
                    "Down" => 0x28,
                    "Left" => 0x25,
                    "Right" => 0x27,
                    k if k.len() == 1 && k.as_bytes()[0].is_ascii_alphanumeric() => {
                        k.as_bytes()[0].to_ascii_uppercase()
                    }
                    _ => return None,
                };
                let hold = match fields.next() {
                    None => Duration::from_millis(200),
                    Some(hold) => seconds(hold)?,
                };
                Some((at, hold, vk))
            })
            .collect()
    }

    /// The keys of `keys` ([`parse_script`]) held `now` after input started.
    fn held_at(keys: &[(Duration, Duration, u8)], now: Duration) -> Vec<u8> {
        keys.iter()
            .filter(|&&(at, hold, _)| (at..at + hold).contains(&now))
            .map(|&(_, _, vk)| vk)
            .collect()
    }

    #[test]
    fn scripted_keys_take_an_optional_hold() {
        let ms = Duration::from_millis;
        let keys = parse_script("1:Enter, 2.5:a:3 ,4:Esc:0.5,5:Nope,x:Enter,6:Up:bad");
        assert_eq!(
            keys,
            vec![
                (ms(1000), ms(200), 0x0D),
                (ms(2500), ms(3000), b'A'),
                (ms(4000), ms(500), 0x1B),
            ]
        );
        assert_eq!(held_at(&keys, ms(1100)), vec![0x0D]);
        assert!(
            held_at(&keys, ms(1200)).is_empty(),
            "the default hold is 0.2 s"
        );
        assert_eq!(held_at(&keys, ms(4200)), vec![b'A', 0x1B]);
        assert_eq!(held_at(&keys, ms(5400)), vec![b'A']);
        assert!(held_at(&keys, ms(5500)).is_empty());
        assert!(parse_script("").is_empty());
    }

    /// The foreground window if it is one of ours (the title's or our
    /// flip window), else 0.
    fn foreground() -> usize {
        let mut process = 0;
        // SAFETY: plain queries; a null window gives process 0.
        unsafe {
            let window = GetForegroundWindow();
            GetWindowThreadProcessId(window, &mut process);
            if process == GetCurrentProcessId() {
                window as usize
            } else {
                0
            }
        }
    }

    #[test]
    fn host_pads_convert_to_console_pads() {
        let pad = XINPUT_GAMEPAD {
            wButtons: XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START | XINPUT_GAMEPAD_DPAD_LEFT,
            bLeftTrigger: 255,
            sThumbLX: -32768,
            sThumbLY: 32767,
            ..Default::default()
        };
        let state = convert(&pad);
        assert_eq!(state.buttons, A | MENU | LEFT);
        assert_eq!(
            (
                state.left_trigger,
                state.left_x,
                state.left_y,
                state.right_x
            ),
            (1.0, -1.0, 1.0, 0.0)
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::HleResolver;
    use crate::HostPolicy;
    use victory_loader::Provenance;
    use victory_pe::ImportSymbol;

    #[derive(Default)]
    struct FakeHost {
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        rumble: Vec<(usize, u16, u16)>,
        look: Option<mouse::Look>,
        bindings: Option<&'static mnk::Bindings>,
    }

    struct Fake(Arc<Mutex<FakeHost>>);

    impl Source for Fake {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            self.0.lock().unwrap().pads[slot]
        }
        fn keys(&mut self) -> Vec<KeyState> {
            self.0.lock().unwrap().keys.clone()
        }
        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            self.0.lock().unwrap().rumble.push((slot, low, high));
        }
        fn mouse(&mut self) -> Option<mouse::Look> {
            self.0.lock().unwrap().look
        }
        fn bindings(&self) -> Option<&'static mnk::Bindings> {
            self.0.lock().unwrap().bindings
        }
    }

    /// The shipped `bindings.ini`, parsed once for the tests.
    fn shipped() -> &'static mnk::Bindings {
        static B: LazyLock<mnk::Bindings> =
            LazyLock::new(|| mnk::parse(include_str!("../../../../bindings.ini")).unwrap());
        &B
    }

    /// With a `bindings.ini` the stand-in pad takes its keys from the file
    /// (`F` is Y, get in a vehicle, not the stock stick click), the mouse's
    /// buttons are the file's and two triggers can be held at once; the
    /// stock keys that are not in the file do nothing.
    #[test]
    fn a_bindings_file_drives_the_stand_in_pad() {
        let (hub, host) = fake();
        host.lock().unwrap().bindings = Some(shipped());
        host.lock().unwrap().keys = vec![key(b'F'), key(b'W'), key(b'Z'), key(b'L')];
        host.lock().unwrap().look =
            Some(mouse::Look::new((0.5, -0.25), mouse::LEFT | mouse::RIGHT));
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: Y,
                left_trigger: 1.0,
                right_trigger: 1.0,
                left_y: 1.0,
                right_x: 0.5,
                right_y: -0.25,
                ..Default::default()
            }
        );
        release(r);
        // The wheel notch is a press of the file's key for it.
        let wheeled = mnk::parse("X = WheelUp").unwrap();
        host.lock().unwrap().bindings = Some(Box::leak(Box::new(wheeled)));
        host.lock().unwrap().keys = Vec::new();
        host.lock().unwrap().look = Some(mouse::Look {
            wheel: Some(mnk::WHEEL_UP),
            ..Default::default()
        });
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(r).buttons, X);
        release(r);
    }

    /// A real pad keeps its own state under the file when no keys are pressed,
    /// while mouse look/buttons and bound keyboard keys overlay onto it cleanly.
    #[test]
    fn a_real_pad_keeps_its_state_under_a_bindings_file() {
        let (hub, host) = fake();
        host.lock().unwrap().bindings = Some(shipped());
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: B,
            left_x: -0.5,
            ..Default::default()
        });
        host.lock().unwrap().keys = Vec::new();
        host.lock().unwrap().look = Some(mouse::Look::new((0.1, 0.2), mouse::RIGHT));
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, 0).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: B,
                left_x: -0.5,
                left_trigger: 1.0,
                right_x: 0.1,
                right_y: 0.2,
                ..Default::default()
            }
        );
        release(r);
        // No stand-in pad beside a real one.
        assert_eq!(
            current(hub, GAMEPAD_KIND, FALLBACK),
            Err(DEVICE_DISCONNECTED)
        );
    }

    /// With a connected controller AND a parsed `bindings.ini`, keyboard movement
    /// and button presses overlay onto the connected pad instead of being dropped.
    #[test]
    fn bindings_keyboard_overlays_onto_connected_pad() {
        let (hub, host) = fake();
        let parsed = mnk::parse("MoveUp = W\nX = Space\nLT = Mouse2\n").unwrap();
        host.lock().unwrap().bindings = Some(Box::leak(Box::new(parsed)));
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: B,
            left_x: -0.5,
            ..Default::default()
        });
        host.lock().unwrap().keys = vec![key(b'W'), key(0x20)]; // W + Space
        host.lock().unwrap().look = Some(mouse::Look::new((0.1, 0.2), mouse::RIGHT));
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, 0).unwrap();
        let p = pad(r);
        assert!(
            p.left_y > 0.0,
            "expected W to overlay left_y > 0, got {}",
            p.left_y
        );
        assert_ne!(p.buttons & X, 0, "expected Space to overlay button X");
        assert_ne!(
            p.buttons & B,
            0,
            "expected connected pad's own button B to remain"
        );
        assert_eq!(
            p.left_x, -0.5,
            "unpressed keyboard axes leave pad stick intact"
        );
        assert_eq!(p.left_trigger, 1.0, "mouse button binding still overlays");
        assert_eq!((p.right_x, p.right_y), (0.1, 0.2));
        release(r);
    }

    /// Without a `bindings.ini`, stock keyboard keys (e.g. Enter = A) still
    /// drive the first connected pad so stray HID devices (analog keyboards,
    /// wheels) cannot block start-screen / bench input.
    #[test]
    fn stock_keyboard_still_drives_first_real_pad_without_bindings() {
        let (hub, host) = fake();
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: B,
            left_x: -0.5,
            ..Default::default()
        });
        host.lock().unwrap().keys = vec![key(0x0D), key(b'W')];
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, 0).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: B | A,
                left_x: -0.5,
                left_y: 1.0,
                ..Default::default()
            }
        );
        release(r);
        assert!(pads_enabled_val(None));
        assert!(pads_enabled_val(Some("1")));
        assert!(!pads_enabled_val(Some("0")));
        assert!(!pads_enabled_val(Some("off")));
    }

    #[test]
    fn tap_latch_holds_zero_ms_synthetic_enter_without_lagging_held_keys() {
        let mut latch = TapLatch::default();
        let t0 = Instant::now();
        let mut mask = [0u64; 4];
        // Enter (0x0D) and W (0x57) both saw raw key-downs, but Enter already
        // released before GetAsyncKeyState polled while W is still held.
        mask[0] |= 1u64 << 0x0D;
        mask[1] |= 1u64 << (b'W' - 64);
        latch.latch(mask, &QUIET_KEYS, b"W", t0);

        let mut out = vec![b'W'];
        latch.merge_into(t0 + Duration::from_millis(20), &mut out);
        assert_eq!(out, vec![b'W', 0x0D]);

        // Once W is released, it was never latched (zero release lag).
        let mut out_after_w_up = Vec::new();
        latch.merge_into(t0 + Duration::from_millis(25), &mut out_after_w_up);
        assert_eq!(out_after_w_up, vec![0x0D]);

        // After TAP_HOLD (50 ms), Enter expires cleanly.
        let mut out_expired = Vec::new();
        latch.merge_into(t0 + TAP_HOLD, &mut out_expired);
        assert!(out_expired.is_empty());

        // Focus loss clears pending taps immediately.
        latch.latch(mask, &QUIET_KEYS, &[], t0);
        latch.clear();
        let mut out_cleared = Vec::new();
        latch.merge_into(t0 + Duration::from_millis(5), &mut out_cleared);
        assert!(out_cleared.is_empty());
    }

    /// Mouse look turns the stand-in pad's right stick, or the first real
    /// pad's when one is connected (no bench route runs in tests).
    #[test]
    fn mouse_look_drives_the_pad_the_title_reads() {
        let (hub, host) = fake();
        let look = mouse::Look::new((0.5, -0.25), mouse::LEFT);
        host.lock().unwrap().look = Some(look);
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        let p = pad(r);
        assert_eq!((p.right_x, p.right_y, p.right_trigger), (0.5, -0.25, 1.0));
        release(r);
        let real = PadState {
            left_x: 0.75,
            ..Default::default()
        };
        host.lock().unwrap().pads[1] = Some(real);
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, 1).unwrap();
        let p = pad(r);
        assert_eq!((p.left_x, p.right_x, p.right_trigger), (0.75, 0.5, 1.0));
        release(r);
    }

    fn fake() -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let hub = Hub::new(Box::new(Fake(Arc::clone(&host))));
        hub.poll();
        (hub, host)
    }

    fn key(virtual_key: u8) -> KeyState {
        KeyState {
            scan_code: u32::from(virtual_key) + 0x100,
            virtual_key,
            ..Default::default()
        }
    }

    /// `VICTORY_MNK=0` (what a bench run sets) leaves no `bindings.ini` in
    /// use, and the stand-in pad is then the stock one: W/A/S/D the left
    /// stick, I/J/K/L the right, Enter the A button. (A bench run's keys
    /// are read from the keyboard like these.)
    #[test]
    fn the_stock_stand_in_pad_is_wasd_ijkl_and_enter() {
        // No mouse look, no bindings: not even under a bench route (`auto`).
        assert!(!mouse::mnk_wanted(mouse::mnk_mode(Some("0")), false));
        assert!(!mouse::mnk_wanted(mouse::mnk_mode(Some("off")), true));
        let pad = fallback(&[key(b'W'), key(b'D'), key(0x0D)]);
        assert_eq!((pad.left_x, pad.left_y), (1.0, 1.0));
        assert_eq!(pad.buttons, A);
        let pad = fallback(&[key(b'S'), key(b'A')]);
        assert_eq!((pad.left_x, pad.left_y), (-1.0, -1.0));
        // I up, K down, J left, L right on the right stick (the camera).
        let pad = fallback(&[key(b'I'), key(b'L')]);
        assert_eq!((pad.right_x, pad.right_y), (1.0, 1.0));
        let pad = fallback(&[key(b'K'), key(b'J')]);
        assert_eq!((pad.right_x, pad.right_y), (-1.0, -1.0));
        // Opposite keys cancel; no key is a centred pad.
        assert_eq!(fallback(&[key(b'W'), key(b'S')]).left_y, 0.0);
        assert_eq!(fallback(&[]), PadState::default());
    }

    fn slot<F: Copy, T>(object: *const T, offset: usize) -> F {
        // SAFETY: our objects start with their table, which has the slot.
        let f = unsafe { *(*(object as *const *const *const ())).add(offset / 8) };
        // SAFETY: the caller names the slot's signature.
        unsafe { std::mem::transmute_copy(&f) }
    }

    /// Device callbacks seen: device index, current and previous status.
    type Log = Mutex<Vec<(usize, u32, u32)>>;

    extern "system" fn record(
        _token: u64,
        context: *mut c_void,
        device: *const Device,
        _timestamp: u64,
        current: u32,
        previous: u32,
    ) {
        // SAFETY: the test passes its log and one of the hub's devices.
        let (log, index) = unsafe { (&*(context as *const Log), (*device).index) };
        log.lock().unwrap().push((index, current, previous));
    }

    fn register(hub: &Hub, kind: u32, enumeration: u32, log: &Log) -> u64 {
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let mut token = 0;
        let context = log as *const Log as *mut c_void;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let hr = register(
            &hub.object,
            std::ptr::null(),
            kind,
            1,
            enumeration,
            context,
            Some(record),
            &mut token,
        );
        assert_eq!(hr, S_OK);
        assert_ne!(token, 0);
        token
    }

    fn result(hr: HRESULT, out: *const c_void) -> Result<*const Reading, HRESULT> {
        if hr == S_OK {
            Ok(out.cast())
        } else {
            assert!(out.is_null());
            Err(hr)
        }
    }

    fn current(hub: &Hub, kind: u32, device: usize) -> Result<*const Reading, HRESULT> {
        type Current = extern "system" fn(This, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let hr = slot::<Current, _>(&hub.object, 0x20)(
            &hub.object,
            kind,
            &hub.devices[device],
            &mut out,
        );
        result(hr, out)
    }

    fn walk(hub: &Hub, offset: usize, from: *const Reading) -> Result<*const Reading, HRESULT> {
        type Walk = extern "system" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let device = reading(from).device;
        let hr =
            slot::<Walk, _>(&hub.object, offset)(&hub.object, from, GAMEPAD_KIND, device, &mut out);
        result(hr, out)
    }

    fn pad(reading: *const Reading) -> PadState {
        let mut state = PadState::default();
        let get =
            slot::<extern "system" fn(*const Reading, *mut PadState) -> bool, _>(reading, 0xb0);
        assert!(get(reading, &mut state));
        state
    }

    fn stamp(reading: *const Reading) -> (u64, u64) {
        let time = slot::<extern "system" fn(*const Reading) -> u64, _>(reading, 0x28);
        let sequence = slot::<extern "system" fn(*const Reading, u32) -> u64, _>(reading, 0x20);
        (time(reading), sequence(reading, GAMEPAD_KIND))
    }

    fn release(reading: *const Reading) {
        slot::<extern "system" fn(*const Reading) -> u32, _>(reading, 0x10)(reading);
    }

    #[test]
    fn ordinal_one_resolves_to_create() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("GameInput.dll", &ImportSymbol::Ordinal(1)),
            Some(Provenance::Hle)
        );
        assert_eq!(r.classify("GameInput.dll", &ImportSymbol::Ordinal(2)), None);
    }

    #[test]
    fn pads_connect_report_and_disconnect() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        // Blocking enumeration ran before registration returned: with no
        // host pad the keyboard's stand-in is the only one.
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            left_x: 0.5,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[1..],
            [(1, STATUS_CONNECTED, 0), (FALLBACK, 0, STATUS_CONNECTED)]
        );

        let first = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(first).buttons, A);
        assert_eq!(pad(first).left_x, 0.5);
        // No change, no new reading.
        hub.poll();
        let again = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(again, first);
        release(again);

        std::thread::sleep(Duration::from_millis(2));
        host.lock().unwrap().pads[1].as_mut().unwrap().buttons = B;
        hub.poll();
        let second = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(second).buttons, B);
        let (t1, s1) = stamp(first);
        let (t2, s2) = stamp(second);
        assert!(t2 > t1 && s2 == s1 + 1);
        assert!(t2 <= now());

        // The title's edge check: previous of current, and back again.
        assert_eq!(walk(hub, 0x30, second), Ok(first));
        assert_eq!(walk(hub, 0x28, first), Ok(second));
        assert_eq!(walk(hub, 0x28, second), Err(READING_NOT_FOUND));
        assert_eq!(walk(hub, 0x30, first), Err(READING_NOT_FOUND));
        for r in [first, first, second, second] {
            release(r);
        }

        host.lock().unwrap().pads[1] = None;
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[3..],
            [(1, 0, STATUS_CONNECTED), (FALLBACK, STATUS_CONNECTED, 0)]
        );
        assert_eq!(current(hub, GAMEPAD_KIND, 1), Err(DEVICE_DISCONNECTED));
        // The stand-in is back, at rest.
        let rest = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rest), PadState::default());
        release(rest);
    }

    #[test]
    fn keys_feed_the_keyboard_and_the_stand_in_pad() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, KEYBOARD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(KEYBOARD, STATUS_CONNECTED, 0)]);

        let keys = vec![key(b'W'), key(0x0D), key(b'L'), key(b'C')];
        host.lock().unwrap().keys = keys.clone();
        hub.poll();
        let r = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        let count = slot::<extern "system" fn(*const Reading) -> u32, _>(r, 0x70);
        let state =
            slot::<extern "system" fn(*const Reading, u32, *mut KeyState) -> u32, _>(r, 0x78);
        assert_eq!(count(r), 4);
        let mut got = [KeyState::default(); 8];
        assert_eq!(state(r, 8, got.as_mut_ptr()), 4);
        assert_eq!(got[..4], keys[..]);
        release(r);

        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: A,
                left_y: 1.0,
                right_x: 1.0,
                right_trigger: 1.0,
                ..Default::default()
            }
        );
        release(r);
        // A keyboard reading is no gamepad reading.
        assert_eq!(current(hub, GAMEPAD_KIND, KEYBOARD), Err(READING_NOT_FOUND));
    }

    #[test]
    fn async_enumeration_waits_for_the_poll_and_unregistering_stops_callbacks() {
        let (hub, host) = fake();
        let log = Log::default();
        let token = register(hub, GAMEPAD_KIND, ASYNC_ENUMERATION, &log);
        assert!(log.lock().unwrap().is_empty());
        hub.poll();
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(unregister(&hub.object, token, 5000));
        host.lock().unwrap().pads[0] = Some(PadState::default());
        hub.poll();
        assert_eq!(log.lock().unwrap().len(), 1);
    }

    #[test]
    fn unregistering_waits_for_a_running_callback() {
        use std::sync::atomic::AtomicBool;
        static INSIDE: AtomicBool = AtomicBool::new(false);
        static LEAVE: AtomicBool = AtomicBool::new(false);
        static FROM_INSIDE: AtomicU32 = AtomicU32::new(0);
        extern "system" fn slow(
            token: u64,
            context: *mut c_void,
            _: *const Device,
            _: u64,
            _: u32,
            _: u32,
        ) {
            // From inside its own callback, unregistering fails at once.
            let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(context, 0x68);
            if !unregister(context.cast(), token, 0) {
                FROM_INSIDE.fetch_add(1, Ordering::SeqCst);
            }
            INSIDE.store(true, Ordering::SeqCst);
            while !LEAVE.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let (hub, host) = fake();
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let mut token = 0;
        let context = (&raw const hub.object).cast_mut().cast();
        assert_eq!(
            register(
                &hub.object,
                std::ptr::null(),
                GAMEPAD_KIND,
                1,
                0,
                context,
                Some(slow),
                &mut token
            ),
            S_OK
        );
        host.lock().unwrap().pads[1] = Some(PadState::default());
        let poller = std::thread::spawn(|| hub.poll());
        while !INSIDE.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(
            !unregister(&hub.object, token, 5000),
            "times out while it runs"
        );
        let leave = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(50));
            LEAVE.store(true, Ordering::SeqCst);
        });
        let start = Instant::now();
        assert!(unregister(&hub.object, token, u64::MAX), "waits for it");
        assert!(start.elapsed() >= Duration::from_millis(40));
        assert_eq!(FROM_INSIDE.load(Ordering::SeqCst), 1);
        poller.join().unwrap();
        leave.join().unwrap();
    }

    #[test]
    fn devices_are_found_by_id_and_rumble_reaches_the_host() {
        let (hub, host) = fake();
        host.lock().unwrap().pads[2] = Some(PadState::default());
        hub.poll();
        let device = &hub.devices[2] as *const Device;
        let info = slot::<extern "system" fn(*const Device) -> *const u8, _>(device, 0x18);
        // SAFETY: the info has the id at +0x20.
        let id = unsafe { *(info(device).add(0x20) as *const [u8; 32]) };
        assert_ne!(id, [0; 32]);

        type Find = extern "system" fn(This, *const [u8; 32], Out) -> HRESULT;
        let find = slot::<Find, _>(&hub.object, 0x80);
        let mut out = std::ptr::null();
        assert_eq!(find(&hub.object, &id, &mut out), S_OK);
        assert_eq!(out, device.cast());
        assert_eq!(find(&hub.object, &[1; 32], &mut out), DEVICE_NOT_FOUND);
        assert!(out.is_null());

        type Rumble = extern "system" fn(*const Device, *const [f32; 4]);
        let rumble = slot::<Rumble, _>(device, 0x50);
        rumble(device, &[0.5, 1.0, 1.0, 1.0]);
        rumble(&hub.devices[FALLBACK], &[1.0; 4]);
        rumble(device, std::ptr::null());
        assert_eq!(host.lock().unwrap().rumble, [(2, 32767, 65535), (2, 0, 0)]);
    }
}
