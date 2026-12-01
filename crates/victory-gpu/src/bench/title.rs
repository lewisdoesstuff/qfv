//! The bench's world holds (P1): the title's clock and weather held still
//! by calling the title's own script commands on a title thread, after its
//! script runs (`victory_loader::after_scripts`). Route lines
//! `hold-clock <HH:MM|keep>` and `hold-weather <NAME|0x<hash>|keep>`; off
//! without them. Every hold reads its effect back (`BENCH_HOLD ... ok=`).
//!
//! The command table, the frame layout, the weather tables and the hold
//! method (the title's own clock stop belongs to a script, so the clock is
//! set back whenever it moved) are from steenax (gitlab.com/Steenax6/victory,
//! ef70b7147: `crates/victory-game/src/director/commands.rs`,
//! `apps/victory/src/director/title.rs`, GPL-3.0; its addresses and
//! command numbers from modpapi/scripthook-vi `nativedb/db`, CC BY 4.0).
//! Only the commands below; each is called only if its 64-bit number
//! stands in its code (checked at start), so another build calls nothing.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::route::{ClockHold, WeatherHold};

/// Image words the title keeps its state in (1.0.2.1).
const PLAYER_OBJECT: usize = 0xab56e38;
const HOUR: usize = 0xab5cdd0;
const MINUTE: usize = 0xab5cdd4;
/// 1 while the title runs its scripts of a frame.
const SCRIPTS_RUN: usize = 0xab7f998;
/// Weathers the title takes another one for (pairs of hashes), and all it
/// has (the hash first in each): how many, and where.
const WEATHER_PAIRS: (usize, usize) = (0xab45ed4, 0xab45ed8);
const WEATHERS: (usize, usize) = (0xab45e80, 0xab45eb8);
const WEATHER_SIZE: usize = 0x38;

/// One of the title's commands: image offset, the number in its code, the
/// argument cells it takes.
#[derive(Clone, Copy, Debug)]
struct Command {
    name: &'static str,
    rva: usize,
    id: u64,
    argc: usize,
}

const fn cmd(name: &'static str, rva: usize, id: u64, argc: usize) -> Command {
    Command {
        name,
        rva,
        id,
        argc,
    }
}

const PLAYER: Command = cmd("PLAYER", 0x4504480, 0x6471F11FF69D8A77, 0);
const ENTITY_PLACE: Command = cmd("ENTITY_PLACE", 0x3C09D00, 0x6C660BB25792A0F9, 3);
const ENTITY_HEADING: Command = cmd("ENTITY_HEADING", 0x3C09ED0, 0x91D0AAF83DCF226A, 2);
const CLOCK_SET: Command = cmd("CLOCK_SET", 0x3CD69A0, 0x04D21127C5AD3A60, 4);
const WEATHER_SET: Command = cmd("WEATHER_SET", 0x3E920D0, 0x01F6A4A5A6E8B0E5, 7);
const WEATHER_NEXT: Command = cmd("WEATHER_NEXT", 0x3E86810, 0x09D5557CAEFDE2C9, 0);
const WEATHER_BEFORE: Command = cmd("WEATHER_BEFORE", 0x3E86EC0, 0x4358CD16B414BD51, 0);
const RAIN: Command = cmd("RAIN", 0x3E87050, 0x3ECFDDB46CE4A0B3, 0);
const SEEN_FROM: Command = cmd("SEEN_FROM", 0x3CD2F10, 0x13D4BE90ACAD1FDA, 0);
const SEEN_TOWARDS: Command = cmd("SEEN_TOWARDS", 0x3CD3090, 0x7A22D9359FD97A42, 1);
const SEEN_WIDE: Command = cmd("SEEN_WIDE", 0x3CD2FD0, 0xE1AF7095FB508868, 0);

const USED: [Command; 11] = [
    PLAYER,
    ENTITY_PLACE,
    ENTITY_HEADING,
    CLOCK_SET,
    WEATHER_SET,
    WEATHER_NEXT,
    WEATHER_BEFORE,
    RAIN,
    SEEN_FROM,
    SEEN_TOWARDS,
    SEEN_WIDE,
];

/// How far into a command's code its number stands at most.
const ID_WITHIN: usize = 0x180;

/// Weather names worth trying (another title's; whether this title has them is
/// what the first `BENCH_HOLD` line says).
const WEATHER_NAMES: [&str; 15] = [
    "CLEAR",
    "EXTRASUNNY",
    "CLOUDS",
    "OVERCAST",
    "RAIN",
    "CLEARING",
    "THUNDER",
    "SMOG",
    "FOGGY",
    "NEUTRAL",
    "SNOW",
    "SNOWLIGHT",
    "BLIZZARD",
    "XMAS",
    "HALLOWEEN",
];

/// The title's hash of a name (letters as lower case).
pub fn hash(name: &str) -> u32 {
    let mut h = 0u32;
    for b in name.bytes() {
        h = h.wrapping_add(u32::from(b.to_ascii_lowercase()));
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// Whether `code` (from a command's start) holds its number.
fn is_at(c: &Command, code: &[u8]) -> bool {
    code.windows(8).any(|w| w == c.id.to_le_bytes())
}

/// What a command is handed.
#[repr(C)]
struct Frame {
    args: *mut u64,
    ret: *mut u64,
    argc: i32,
    retc: i32,
}

type Entity = (u64, u64);

fn vec_of(ret: [u64; 4]) -> [f32; 3] {
    [
        f32::from_bits(ret[0] as u32),
        f32::from_bits((ret[0] >> 32) as u32),
        f32::from_bits(ret[1] as u32),
    ]
}

/// The title's image base once its commands were checked; 0 before.
static BASE: AtomicUsize = AtomicUsize::new(0);

struct Title {
    base: usize,
}

impl Title {
    fn call(&self, c: Command, cells: &[u64]) -> [u64; 4] {
        assert_eq!(cells.len(), c.argc, "{}", c.name);
        // Room for a command that writes more cells than it is said to.
        let mut args = [0u64; 32];
        let mut ret = [0u64; 32];
        args[..cells.len()].copy_from_slice(cells);
        let mut frame = Frame {
            args: args.as_mut_ptr(),
            ret: ret.as_mut_ptr(),
            argc: c.argc as i32,
            retc: 4,
        };
        // SAFETY: the command's number was found in its code ([`check`]),
        // it is of this type, the frame's arrays outlive the call, and this
        // is a title thread between two script runs.
        unsafe {
            let f: unsafe extern "system-unwind" fn(*mut Frame) =
                std::mem::transmute(self.base + c.rva);
            f(&mut frame);
        }
        [ret[0], ret[1], ret[2], ret[3]]
    }

    fn word(&self, rva: usize) -> u32 {
        // SAFETY: a word of the title's data in the checked image.
        unsafe { ((self.base + rva) as *const u32).read_volatile() }
    }

    /// The table of `size`d entries the title counts and points to there,
    /// the first `N` words of each; none if it is empty or absurd.
    fn table<const N: usize>(&self, (count, at): (usize, usize), size: usize) -> Vec<[u32; N]> {
        let count = self.word(count) as usize;
        // SAFETY: as in `word`.
        let at = unsafe { ((self.base + at) as *const usize).read_volatile() };
        if at == 0 || count > 1024 {
            return Vec::new();
        }
        // SAFETY: the title's own routine walks these entries the same
        // way; they are loaded once, before there is a player.
        (0..count)
            .map(|i| unsafe { ((at + i * size) as *const [u32; N]).read_unaligned() })
            .collect()
    }

    fn weathers(&self) -> Vec<u32> {
        self.table::<1>(WEATHERS, WEATHER_SIZE)
            .into_iter()
            .map(|[h]| h)
            .collect()
    }

    /// The weather the title takes for `hash`; none if it has none.
    fn weather_meant(&self, hash: u32) -> Option<u32> {
        let mut meant = hash;
        for [from, to] in self.table::<2>(WEATHER_PAIRS, 8) {
            if from == meant {
                meant = to;
            }
        }
        self.weathers().contains(&meant).then_some(meant)
    }

    fn has_player(&self) -> bool {
        // SAFETY: as in `word`.
        unsafe { ((self.base + PLAYER_OBJECT) as *const usize).read_volatile() != 0 }
    }

    fn player(&self) -> Option<Entity> {
        if !self.has_player() {
            return None;
        }
        let r = self.call(PLAYER, &[]);
        ((r[0], r[1]) != (0, 0)).then_some((r[0], r[1]))
    }

    fn place(&self, e: Entity) -> [f32; 3] {
        vec_of(self.call(ENTITY_PLACE, &[e.0, e.1, 0]))
    }

    fn heading(&self, e: Entity) -> f32 {
        f32::from_bits(self.call(ENTITY_HEADING, &[e.0, e.1])[0] as u32).to_degrees()
    }

    fn clock(&self) -> (u8, u8) {
        (self.word(HOUR) as u8, self.word(MINUTE) as u8)
    }

    fn set_clock(&self, hour: u8, minute: u8) {
        self.call(CLOCK_SET, &[u64::from(hour), u64::from(minute), 0, 0]);
    }

    /// The weathers it goes from and to.
    fn weather(&self) -> (u32, u32) {
        let next = self.call(WEATHER_NEXT, &[])[0] as u32;
        (self.call(WEATHER_BEFORE, &[])[0] as u32, next)
    }

    /// At once, and kept.
    fn set_weather(&self, hash: u32) {
        let f = |v: f32| u64::from(v.to_bits());
        self.call(WEATHER_SET, &[u64::from(hash), 1, 1, 0, f(0.0), 0, 1]);
    }

    fn rain(&self) -> f32 {
        f32::from_bits(self.call(RAIN, &[])[0] as u32)
    }

    /// Where the picture is seen from, towards (degrees), and how wide.
    fn view(&self) -> ([f32; 3], [f32; 3], f32) {
        let towards = vec_of(self.call(SEEN_TOWARDS, &[2])).map(f32::to_degrees);
        (
            vec_of(self.call(SEEN_FROM, &[])),
            towards,
            f32::from_bits(self.call(SEEN_WIDE, &[])[0] as u32),
        )
    }
}

/// Every command used stands where the table says, in the image at `base`
/// (`size` bytes); then the holds may start.
pub fn check(base: usize, size: usize) -> Result<(), String> {
    for c in &USED {
        if c.rva + ID_WITHIN > size {
            return Err(format!("{} is outside the image", c.name));
        }
        // SAFETY: inside the mapped image, its code (read only).
        let code = unsafe { std::slice::from_raw_parts((base + c.rva) as *const u8, ID_WITHIN) };
        if !is_at(c, code) {
            return Err(format!("{} is not where it should be", c.name));
        }
    }
    BASE.store(base, Relaxed);
    Ok(())
}

/// What became of [`check`] and the hook (run.rs).
pub fn said(r: Result<(), String>) {
    match r {
        Ok(()) => tracing::info!(
            "BENCH_HOLD state=ready commands={} (after the title's script runs)",
            USED.len()
        ),
        Err(e) => {
            BASE.store(0, Relaxed);
            tracing::warn!("BENCH_HOLD state=FAILED why={e:?}: no clock or weather hold");
        }
    }
}

struct Hold {
    resolved: bool,
    clock: Option<(u8, u8)>,
    weather: Option<u32>,
    last: Option<Instant>,
    report: Option<Instant>,
    clock_sets: u32,
    weather_sets: u32,
}

static HOLD: Mutex<Hold> = Mutex::new(Hold {
    resolved: false,
    clock: None,
    weather: None,
    last: None,
    report: None,
    clock_sets: 0,
    weather_sets: 0,
});
/// One title thread at a time.
static TURN: Mutex<()> = Mutex::new(());

const HOLD_EVERY: Duration = Duration::from_millis(500);
const REPORT_EVERY: Duration = Duration::from_secs(5);

/// On a title thread, after its outermost script run.
pub fn after_script() {
    let base = BASE.load(Relaxed);
    if base == 0 || super::WORLD_US.load(Relaxed) == 0 {
        return;
    }
    let t = Title { base };
    if t.word(SCRIPTS_RUN) as u8 != 1 || !t.has_player() {
        return;
    }
    let Ok(_turn) = TURN.try_lock() else { return };
    // A panic must not unwind into the title.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| hold(&t)));
}

fn hhmm((h, m): (u8, u8)) -> String {
    format!("{h:02}:{m:02}")
}

fn hold(t: &Title) {
    let Some(b) = super::bench() else { return };
    let Ok(mut h) = HOLD.try_lock() else { return };
    let now = Instant::now();
    if h.last.is_some_and(|l| now - l < HOLD_EVERY) {
        return;
    }
    h.last = Some(now);
    if !h.resolved {
        h.resolved = true;
        h.clock = b.route.hold_clock.map(|c| match c {
            ClockHold::Keep => t.clock(),
            ClockHold::At(hh, mm) => (hh, mm),
        });
        let (from, to) = t.weather();
        let asked = b.route.hold_weather.as_ref().map(|w| match w {
            WeatherHold::Keep => Some(to),
            WeatherHold::Name(n) => t.weather_meant(hash(n)),
            WeatherHold::Hash(x) => t.weather_meant(*x),
        });
        h.weather = asked.flatten();
        let names: Vec<&str> = WEATHER_NAMES
            .iter()
            .copied()
            .filter(|n| t.weather_meant(hash(n)).is_some())
            .collect();
        let all: Vec<String> = t.weathers().iter().map(|w| format!("{w:#010x}")).collect();
        tracing::info!(
            "BENCH_HOLD state=start clock_was={} weather_was={from:#010x}/{to:#010x} hold_clock={} hold_weather={} weather_names={} weathers={}",
            hhmm(t.clock()),
            h.clock.map_or("-".into(), hhmm),
            match (&b.route.hold_weather, h.weather) {
                (None, _) => "-".to_string(),
                (Some(_), Some(w)) => format!("{w:#010x}"),
                (Some(_), None) => "FAILED(no such weather)".to_string(),
            },
            names.join("+"),
            all.join("+")
        );
    }
    if let Some((hh, mm)) = h.clock
        && t.clock() != (hh, mm)
    {
        t.set_clock(hh, mm);
        h.clock_sets += 1;
    }
    if let Some(w) = h.weather
        && t.weather().1 != w
    {
        t.set_weather(w);
        h.weather_sets += 1;
    }
    if h.report.is_some_and(|r| now - r < REPORT_EVERY) {
        return;
    }
    h.report = Some(now);
    let clock = t.clock();
    let (from, to) = t.weather();
    let ok_clock = h.clock.is_none_or(|c| c == clock);
    let ok_weather = h.weather.is_none_or(|w| w == to && w == from);
    let (place, heading) = t
        .player()
        .map_or(([f32::NAN; 3], f32::NAN), |p| (t.place(p), t.heading(p)));
    let (from_at, towards, wide) = t.view();
    let v = |a: [f32; 3]| format!("{:.2},{:.2},{:.2}", a[0], a[1], a[2]);
    tracing::info!(
        "BENCH_HOLD state=hold ok={} clock={} weather={from:#010x}/{to:#010x} rain={:.2} clock_sets={} weather_sets={} place={} heading={heading:.1} view_from={} view_towards={} view_wide={wide:.1}",
        u8::from(ok_clock && ok_weather),
        hhmm(clock),
        t.rain(),
        h.clock_sets,
        h.weather_sets,
        v(place),
        v(from_at),
        v(towards),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_hash_as_the_title_hashes_them() {
        assert_eq!(hash(""), 0);
        assert_eq!(hash("a"), 0xca2e_9442);
        assert_eq!(hash("ABC"), hash("abc"));
    }

    #[test]
    fn a_command_is_found_by_its_number() {
        let mut code = vec![0u8; 64];
        code[20..28].copy_from_slice(&PLAYER.id.to_le_bytes());
        assert!(is_at(&PLAYER, &code));
        assert!(!is_at(&CLOCK_SET, &code));
        for (i, c) in USED.iter().enumerate() {
            assert!(
                USED[..i].iter().all(|o| o.rva != c.rva && o.id != c.id),
                "{}",
                c.name
            );
        }
    }

    #[test]
    fn nothing_holds_without_a_checked_image() {
        after_script();
    }
}
