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

use std::fmt::Write as _;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::route::{self, ClockHold, WeatherHold};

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

// P2: the player put somewhere (the title's own teleport, which loads the
// place), and a fixed script camera.
const TASKS_CLEAR: Command = cmd("TASKS_CLEAR", 0x44BD5C0, 0x834CDF67555CB075, 4);
const TELEPORT_START: Command = cmd("TELEPORT_START", 0x4509330, 0xA12259A42077DD3A, 10);
const TELEPORT_ON: Command = cmd("TELEPORT_ON", 0x4503460, 0x787C014AF7A11514, 0);
const TELEPORT_STOP: Command = cmd("TELEPORT_STOP", 0x45093D0, 0xB99FE417F7A7479E, 0);
const ENTITY_GROUND_LOADED: Command = cmd("ENTITY_GROUND_LOADED", 0x3C0CE60, 0xAD4630A3414E9FF6, 2);
/// `(entity, on)`: the player takes no harm (a search drop may fall far).
/// From steenax ef70b7147 commands.rs, checked against the image as the rest.
const ENTITY_INVINCIBLE: Command = cmd("ENTITY_INVINCIBLE", 0x3C14370, 0x3BD903475A3C78C9, 3);
/// Not in [`USED`]: only a route with `explode=` calls it, and an image
/// without it takes away that, not the clock, weather or camera holds
/// ([`check`], [`explode_ready`]). `(x y z, kind, damage scale, audible,
/// invisible, camera shake)`; steenax ef70b7147 commands.rs and its
/// director's `explode` (kind 2 is its menu's "Explosion").
const EXPLODE: Command = cmd("EXPLODE", 0x3C04930, 0x6256DACF8290A709, 7);
const CAMERA_PUT: Command = cmd("CAMERA_PUT", 0x3CD6730, 0x47C2B2F55B844000, 12);
const CAMERA_ON: Command = cmd("CAMERA_ON", 0x3CD64A0, 0x9EC7FF3778D6A435, 2);
const CAMERA_DROP: Command = cmd("CAMERA_DROP", 0x3CD00E0, 0x2802AEBAB1981F49, 2);
const CAMERAS_SHOWN: Command = cmd("CAMERAS_SHOWN", 0x3CD5EE0, 0x1B6BD1B0CCD7EE98, 6);
const FOCUS_PUT: Command = cmd("FOCUS_PUT", 0x446A220, 0x99BABF1DDA091077, 4);
const FOCUS_FREE: Command = cmd("FOCUS_FREE", 0x445C750, 0x1B6C104179335083, 0);

/// The routine the title's command for a new camera calls, `(&Camera,
/// kind, active)`: a camera of no script. And the lock every command takes.
const NEW_CAMERA: usize = 0x5a733a0;
const LOCK: usize = 0xaad44e0;
const LOCK_TAKE: usize = 0x4b40;
const LOCK_GIVE: usize = 0x4d9dab0;

/// What [`NEW_CAMERA`] fills in; the number is -1 if there is none.
#[repr(C, align(16))]
struct Camera {
    head: [u32; 4],
    number: i32,
    rest: [u32; 27],
}

const USED: [Command; 23] = [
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
    TASKS_CLEAR,
    TELEPORT_START,
    TELEPORT_ON,
    TELEPORT_STOP,
    ENTITY_GROUND_LOADED,
    ENTITY_INVINCIBLE,
    CAMERA_PUT,
    CAMERA_ON,
    CAMERA_DROP,
    CAMERAS_SHOWN,
    FOCUS_PUT,
    FOCUS_FREE,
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

/// A place or direction in two argument cells.
fn vec_cells(v: [f32; 3]) -> [u64; 2] {
    [
        u64::from(v[0].to_bits()) | u64::from(v[1].to_bits()) << 32,
        u64::from(v[2].to_bits()),
    ]
}

/// Where [`CAMERA_PUT`]'s cut flag stands among its cells.
const PUT_DURATION_CELL: usize = 6;
const PUT_CUT_CELL: usize = 10;

/// The argument cells of [`CAMERA_PUT`] (`Title::put_camera`): the camera,
/// its place (2 cells), angles in radians (2), the width, then the duration
/// (0, at once), two graph kinds, the rotation order (2), the cut flag and
/// the cell only an interpolated put reads.
fn put_cells(camera: i32, v: &Cam, cut: bool) -> Vec<u64> {
    let mut cells = vec![camera as u32 as u64];
    cells.extend(vec_cells(v.at));
    cells.extend(vec_cells(v.towards.map(f32::to_radians)));
    cells.push(u64::from(v.wide.to_bits()));
    cells.extend([0, 0, 0, 2, 0, 0]);
    // A duration other than 0 is an interpolated put: no cut bits at all.
    debug_assert_eq!(cells[PUT_DURATION_CELL], 0);
    cells[PUT_CUT_CELL] = u64::from(cut);
    cells
}

fn vec_of(ret: [u64; 4]) -> [f32; 3] {
    [
        f32::from_bits(ret[0] as u32),
        f32::from_bits((ret[0] >> 32) as u32),
        f32::from_bits(ret[1] as u32),
    ]
}

/// The kind of explosion a burst sets off.
const EXPLODE_KIND: u64 = 2;

/// The title's image base once its commands were checked; 0 before.
static BASE: AtomicUsize = AtomicUsize::new(0);
/// [`EXPLODE`] stands in the checked image's code.
static EXPLODE_OK: AtomicBool = AtomicBool::new(false);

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

    fn flag(&self, c: Command, cells: &[u64]) -> bool {
        self.call(c, cells)[0] as u32 != 0
    }

    /// Begins the title's own teleport, which loads the place; what the
    /// player is busy with ends first.
    fn teleport(&self, p: Entity, to: [f32; 3], heading: f32, land: Option<u8>) {
        self.call(TASKS_CLEAR, &[p.0, p.1, 0, 0]);
        let mut cells = vec![0];
        cells.extend(vec_cells(to));
        cells.push(u64::from(heading.to_radians().to_bits()));
        // A car the player sits in comes along; the rest off, but for the
        // route's `land=` flag.
        let mut flags = [1, 0, 0, 0, 0, 0];
        if let Some(n) = land {
            flags[usize::from(n)] = 1;
        }
        cells.extend(flags);
        self.call(TELEPORT_START, &cells);
    }

    fn invincible(&self, p: Entity) {
        self.call(ENTITY_INVINCIBLE, &[p.0, p.1, 1]);
    }

    /// An explosion at `at`: full damage, heard and seen, the camera shaken.
    fn explode(&self, at: [f32; 3]) {
        let f = |v: f32| u64::from(v.to_bits());
        let [a, b] = vec_cells(at);
        self.call(EXPLODE, &[a, b, EXPLODE_KIND, f(1.0), 1, 0, f(1.0)]);
    }

    fn teleporting(&self) -> bool {
        self.flag(TELEPORT_ON, &[])
    }

    fn ground_loaded(&self, p: Entity) -> bool {
        self.flag(ENTITY_GROUND_LOADED, &[p.0, p.1])
    }

    /// A script camera, shown from here on; its number.
    fn make_camera(&self, v: &Cam) -> Result<i32, String> {
        let mut made = Camera {
            head: [0; 4],
            number: -1,
            rest: [0; 27],
        };
        // SAFETY: the title's routines of these types on the checked build,
        // on a title thread after its scripts; `made` outlives the call and
        // is larger than what is filled in. The lock is given back.
        unsafe {
            let take: unsafe extern "system-unwind" fn(usize) =
                std::mem::transmute(self.base + LOCK_TAKE);
            let give: unsafe extern "system-unwind" fn(usize) =
                std::mem::transmute(self.base + LOCK_GIVE);
            let new: unsafe extern "system-unwind" fn(*mut Camera, u32, bool) -> *mut Camera =
                std::mem::transmute(self.base + NEW_CAMERA);
            take(self.base + LOCK);
            new(&mut made, hash("DEFAULT_SCRIPTED_CAMERA"), true);
            give(self.base + LOCK);
        }
        let _ = (made.head, made.rest);
        if made.number == -1 {
            return Err("the title made no camera".into());
        }
        // A new camera is a cut.
        self.put_camera(made.number, v, true);
        self.call(CAMERA_ON, &[made.number as u32 as u64, 1]);
        self.show_cameras(true);
        Ok(made.number)
    }

    fn show_cameras(&self, on: bool) {
        self.call(CAMERAS_SHOWN, &[u64::from(on), 0, 0, 1, 0, 0]);
    }

    /// The camera put at `v`. Cells after the width, read from the title's
    /// command and its routine (12-16): the duration (0: at once), two
    /// graph kinds (used by an interpolated put only), the rotation order
    /// (2), `cut` and one more cell (an interpolated put's). With a duration
    /// of 0, `cut` ORs the camera frame's cut position and cut orientation
    /// bits (camera +0xc4, 4 and 8) on every call, which the temporal filters
    /// take for a jump: set it for a new camera or a jump only
    /// ([`super::fly::put_cut`]), not for every frame of a flight.
    fn put_camera(&self, camera: i32, v: &Cam, cut: bool) {
        self.call(CAMERA_PUT, &put_cells(camera, v, cut));
    }

    fn drop_camera(&self, camera: i32) {
        self.show_cameras(false);
        self.call(CAMERA_DROP, &[camera as u32 as u64, 1]);
        self.call(FOCUS_FREE, &[]);
    }

    /// The world is loaded around `at` instead of around the player.
    fn focus(&self, at: [f32; 3]) {
        let mut cells = vec_cells(at).to_vec();
        cells.extend(vec_cells([0.0; 3]));
        self.call(FOCUS_PUT, &cells);
    }

    /// Where the picture is seen from.
    fn seen_from(&self) -> [f32; 3] {
        vec_of(self.call(SEEN_FROM, &[]))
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
    // The optional command: a miss only turns `explode=` off.
    let there = EXPLODE.rva + ID_WITHIN <= size
        // SAFETY: inside the mapped image, its code (read only).
        && is_at(&EXPLODE, unsafe {
            std::slice::from_raw_parts((base + EXPLODE.rva) as *const u8, ID_WITHIN)
        });
    EXPLODE_OK.store(there, Relaxed);
    BASE.store(base, Relaxed);
    Ok(())
}

/// Whether a route sets off explosions and the command is there.
pub(super) fn explode_ready() -> bool {
    ready() && EXPLODE_OK.load(Relaxed)
}

/// Whether the route asks for any of the chaos lines (`hold-invincible`,
/// `hold-wanted`, `explode=`): the log lines of `BENCH_CHAOS` are theirs.
fn chaos_asked(b: &super::Bench) -> bool {
    b.route.hold_invincible
        || b.route.hold_wanted.is_some()
        || b.route.segs.iter().any(|s| s.explode.is_some())
}

/// What became of [`check`] and the hook (run.rs).
pub fn said(r: Result<(), String>) {
    match r {
        Ok(()) => {
            tracing::info!(
                "BENCH_HOLD state=ready commands={} (after the title's script runs)",
                USED.len()
            );
            // How the camera puts set the title's camera cut bits (12-16).
            if super::fly::no_cut_on() {
                tracing::info!(
                    "BENCH_CAM state=mode cut_bits=on_jumps_only (a new camera or segment, a step over {} m or a turn over {} deg; VICTORY_BENCH_CAM_NO_CUT=0: every put)",
                    super::fly::CUT_M,
                    super::fly::CUT_TURN_DEG
                );
            } else {
                tracing::info!(
                    "BENCH_CAM state=mode cut_bits=every_put (VICTORY_BENCH_CAM_NO_CUT=0, the old puts)"
                );
            }
            if super::bench().is_some_and(chaos_asked) {
                tracing::info!(
                    "BENCH_CHAOS state=ready explode_command={}",
                    if EXPLODE_OK.load(Relaxed) {
                        "ok"
                    } else {
                        "MISSING(no explosions)"
                    }
                );
            }
        }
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
    invincible_sets: u32,
}

static HOLD: Mutex<Hold> = Mutex::new(Hold {
    resolved: false,
    clock: None,
    weather: None,
    last: None,
    report: None,
    clock_sets: 0,
    weather_sets: 0,
    invincible_sets: 0,
});

/// An explosion burst asked for ([`ask_explode`]): where it falls from (a
/// place and heading in degrees; none: the player's) and its size.
#[derive(Clone, Copy, Debug)]
struct Burst {
    from: Option<([f32; 3], f32)>,
    count: u32,
    radius: f32,
}

static BURSTS: Mutex<Vec<Burst>> = Mutex::new(Vec::new());
/// Bursts and explosions set off so far.
static BURSTS_FIRED: AtomicU32 = AtomicU32::new(0);
static EXPLOSIONS: AtomicU32 = AtomicU32::new(0);
/// More bursts than this waiting: the oldest go (a title that has stopped
/// running scripts).
const BURSTS_MAX: usize = 16;

/// The bench asks for a burst of `count` explosions `radius` metres ahead of
/// `from` (a place at the height they fall, and a heading in degrees), or of
/// the player. They go off on the next title thread after its scripts.
pub(super) fn ask_explode(from: Option<([f32; 3], f32)>, count: u32, radius: f32) {
    let mut q = BURSTS.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() >= BURSTS_MAX {
        q.remove(0);
    }
    q.push(Burst {
        from,
        count,
        radius,
    });
}

/// Bursts not yet set off are dropped (a segment opens, the route ends).
pub(super) fn clear_explosions() {
    BURSTS.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// Sets off the bursts asked for, all of them, on a title thread.
fn explode_bursts(t: &Title) {
    let Ok(mut q) = BURSTS.try_lock() else { return };
    if q.is_empty() {
        return;
    }
    let asked: Vec<Burst> = std::mem::take(&mut *q);
    drop(q);
    for burst in asked {
        let from = burst.from.or_else(|| {
            let p = t.player()?;
            let at = t.place(p);
            Some(([at[0], at[1], at[2] + route::PLAYER_RISE_M], t.heading(p)))
        });
        let Some((at, yaw)) = from else {
            tracing::warn!("BENCH_EXPLODE state=FAILED why=\"no player\"");
            continue;
        };
        let points = route::burst_points(at, yaw, burst.count, burst.radius);
        for p in &points {
            t.explode(*p);
        }
        let n = BURSTS_FIRED.fetch_add(1, Relaxed) + 1;
        EXPLOSIONS.fetch_add(points.len() as u32, Relaxed);
        tracing::info!(
            "BENCH_EXPLODE state=fired n={n} count={} first={} last={}",
            points.len(),
            v3(points[0]),
            v3(points[points.len() - 1])
        );
    }
}
/// One title thread at a time.
static TURN: Mutex<()> = Mutex::new(());

/// A fixed camera's place, direction (pitch, roll, yaw in degrees) and
/// opening.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Cam {
    pub(super) at: [f32; 3],
    pub(super) towards: [f32; 3],
    pub(super) wide: f32,
}

/// The teleport under way (P2).
enum Go {
    Idle,
    Asked {
        to: [f32; 3],
        heading: f32,
        land: Option<u8>,
    },
    Moving {
        to: [f32; 3],
        since: Instant,
        land: Option<u8>,
    },
    /// The teleport is over: the player's height must hold still (on
    /// ground) before the place counts. Neon's 03:00 review: several stops
    /// ended below the ground (z -3 to -298) after a clean read-back.
    Landing(Landing),
    Done {
        ok: bool,
        what: String,
    },
}

struct Landing {
    to: [f32; 3],
    /// Put down by the title's `land=` flag: the height asked is not known
    /// ground, so no drop retry and no floor check.
    land: Option<u8>,
    heading: f32,
    began: Instant,
    last_look: Instant,
    last_z: f32,
    still_since: Instant,
    /// Teleported again from above after a fall.
    dropped: bool,
    ground: bool,
}

/// A place holds when the player's height moves less than this...
const STILL_M: f32 = 0.1;
/// ... for this long.
const STILL_S: f32 = 1.5;
/// A fall this far below the asked height: teleported again from above.
const FELL_M: f32 = 3.0;
const DROP_FROM_M: f32 = 60.0;
const LANDING_MAX_S: f32 = 25.0;

static GO: Mutex<Go> = Mutex::new(Go::Idle);

/// The bench asks for the player at `to`, facing `heading` degrees.
/// Where the player stood when the holds began (relative places and
/// views are offsets from it).
static ORIGIN: Mutex<Option<[f32; 3]>> = Mutex::new(None);

pub(super) fn origin() -> Option<[f32; 3]> {
    *ORIGIN.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn ask_go(to: [f32; 3], heading: f32, land: Option<u8>) {
    *GO.lock().unwrap_or_else(|e| e.into_inner()) = Go::Asked { to, heading, land };
}

/// The teleport's outcome once it is over (then idle again).
pub(super) fn go_result() -> Option<(bool, String)> {
    let mut g = GO.lock().unwrap_or_else(|e| e.into_inner());
    if let Go::Done { ok, what } = &*g {
        let r = (*ok, what.clone());
        *g = Go::Idle;
        return Some(r);
    }
    None
}

/// Whether the hook can run commands at all (the checks passed).
pub(super) fn ready() -> bool {
    BASE.load(Relaxed) != 0
}

struct CamHold {
    want: Option<Cam>,
    camera: Option<i32>,
    since: Option<Instant>,
    checked: bool,
    seldom: Option<Instant>,
    /// The camera is flown ([`update_camera`] moved it): the title shows
    /// it a frame or two late, so the check allows for that.
    flying: bool,
    /// One put a frame ([`super::fly`], `VICTORY_BENCH_CAM_GUARD`).
    gate: super::fly::FrameGate,
    /// Where the camera was put lately (the re-show's measure).
    recent: super::fly::Recent,
    /// The puts' figures since the last `BENCH_CAM state=stats`.
    stats: super::fly::PutStats,
    stats_at: Option<Instant>,
    /// The next put is a camera cut: the camera or its segment is new
    /// ([`want_camera`]). Flight after it is not ([`super::fly::put_cut`]).
    cut_next: bool,
    /// Place and angles of the last put (a jump is a cut).
    last_put: Option<super::fly::Put>,
}

static CAM: Mutex<CamHold> = Mutex::new(CamHold {
    want: None,
    camera: None,
    since: None,
    checked: false,
    seldom: None,
    flying: false,
    gate: super::fly::FrameGate::new(),
    recent: super::fly::Recent::new(),
    stats: super::fly::PutStats::new(),
    stats_at: None,
    cut_next: true,
    last_put: None,
});

/// The bench wants this fixed camera from now on (none: the game's own).
pub(super) fn want_camera(v: Option<Cam>) {
    let mut c = CAM.lock().unwrap_or_else(|e| e.into_inner());
    if c.want != v {
        c.want = v;
        c.checked = false;
        c.since = Some(Instant::now());
        c.flying = false;
        c.gate.reset();
        c.recent.clear();
        c.stats.forget_place();
        // A new view or segment: the first put of it is a cut.
        c.cut_next = true;
        c.last_put = None;
    }
}

/// The camera wanted now stays, still (no more flight), its focus kept: the
/// route's last view held after `BENCH_DONE` (`bench::hold_end_on`).
pub(super) fn hold_camera() {
    let mut c = CAM.lock().unwrap_or_else(|e| e.into_inner());
    c.flying = false;
}

/// How far the picture's camera may trail a flown camera's place (m):
/// a frame or two at 40 m/s, and the script's tick.
const FLY_LAG_M: f32 = 6.0;

fn v3(a: [f32; 3]) -> String {
    format!("{:.2},{:.2},{:.2}", a[0], a[1], a[2])
}

fn step_go(t: &Title) {
    let Ok(mut g) = GO.try_lock() else { return };
    match *g {
        Go::Idle | Go::Done { .. } => {}
        Go::Landing(ref mut l) => {
            let now = Instant::now();
            if (now - l.last_look).as_secs_f32() < 0.2 {
                return;
            }
            l.last_look = now;
            let Some(p) = t.player() else { return };
            let at = t.place(p);
            let fell = at[2] < l.to[2] - FELL_M;
            if fell && !l.dropped && l.land.is_none() {
                // Below the ground: from above, so the fall ends on it.
                let from = [l.to[0], l.to[1], l.to[2] + DROP_FROM_M];
                tracing::info!("BENCH_GO state=drop to={} fell_to_z={:.1}", v3(from), at[2]);
                t.teleport(p, from, l.heading, None);
                l.dropped = true;
                l.still_since = now;
                l.last_z = from[2];
                return;
            }
            if (at[2] - l.last_z).abs() > STILL_M {
                l.still_since = now;
            }
            l.last_z = at[2];
            let still = (now - l.still_since).as_secs_f32() >= STILL_S && !t.teleporting();
            let secs = (now - l.began).as_secs_f32();
            if !still && secs < LANDING_MAX_S {
                return;
            }
            let off = ((at[0] - l.to[0]).powi(2) + (at[1] - l.to[1]).powi(2)).sqrt();
            // Held still, near the place, and not below the floor it was asked
            // at (a drop may land higher, on a roof or a street).
            let ok = still && off <= 5.0 && (l.land.is_some() || at[2] >= l.to[2] - FELL_M);
            *g = Go::Done {
                ok,
                what: format!(
                    "place={} heading={:.1} off_m={off:.1} ground={} dropped={} still={} secs={secs:.1}",
                    v3(at),
                    t.heading(p),
                    u8::from(l.ground),
                    u8::from(l.dropped),
                    u8::from(still)
                ),
            };
        }
        Go::Asked { to, heading, land } => match t.player() {
            None => {
                *g = Go::Done {
                    ok: false,
                    what: "no player".into(),
                }
            }
            Some(p) => {
                tracing::info!(
                    "BENCH_GO state=start to={} heading={heading:.1} land={}",
                    v3(to),
                    land.unwrap_or(0)
                );
                // Every teleport: a fall or a drop is not to end the route.
                t.invincible(p);
                t.teleport(p, to, heading, land);
                *g = Go::Moving {
                    to,
                    since: Instant::now(),
                    land,
                };
            }
        },
        Go::Moving { to, since, land } => {
            let secs = since.elapsed().as_secs_f32();
            // The title takes a frame or two to begin.
            if secs < 0.5 {
                return;
            }
            let Some(p) = t.player() else { return };
            if t.teleporting() {
                if secs > 60.0 {
                    t.call(TELEPORT_STOP, &[]);
                    *g = Go::Done {
                        ok: false,
                        what: format!(
                            "the title's teleport did not end in 60 s (stopped); secs={secs:.1}"
                        ),
                    };
                }
                return;
            }
            let ground = t.ground_loaded(p);
            if !ground && secs < 30.0 {
                return;
            }
            let now = Instant::now();
            *g = Go::Landing(Landing {
                to,
                land,
                heading: t.heading(p),
                began: now,
                last_look: now,
                last_z: t.place(p)[2],
                still_since: now,
                dropped: false,
                ground,
            });
        }
    }
}

fn step_camera(t: &Title) {
    let Ok(mut c) = CAM.try_lock() else { return };
    match (c.want, c.camera) {
        (Some(v), None) => match t.make_camera(&v) {
            Ok(n) => {
                c.camera = Some(n);
                c.gate.reset();
                c.recent.clear();
                c.recent.push(v.at);
                c.stats.forget_place();
                // `make_camera` put it as a cut.
                c.cut_next = false;
                c.last_put = Some((v.at, v.towards));
                tracing::info!(
                    "BENCH_CAM state=made camera={n} at={} towards={}",
                    v3(v.at),
                    v3(v.towards)
                );
            }
            Err(e) => {
                tracing::warn!("BENCH_CAM state=FAILED why={e:?}");
                c.want = None;
            }
        },
        (Some(v), Some(n)) => {
            let guard = super::fly::guard_on();
            // The scripts run dozens of times a frame and each run calls
            // here: the camera and the focus are put once per engine frame
            // and clock tick, not once per run. The gate comes first: the
            // flown place is worked out (a retimed spline) once a frame, not
            // on every one of the ~14 runs of the title's own thread.
            if guard && !c.gate.fresh(super::engine_clock()) {
                c.stats.dups += 1;
                return;
            }
            // For `fly=` paths, sample on this simulation thread 1:1 with the
            // title's sim clock so camera motion vectors never beat against
            // the async present thread (eliminates 1-frame TAA/foliage shimmer).
            let v = if let Some(live) = super::live_fly_cam() {
                c.want = Some(live);
                c.flying = true;
                live
            } else {
                v
            };
            // The title reads the cut bits of a put as a jump of the camera
            // and its temporal filters drop what they know: only a new
            // camera or segment, or a real jump, sets them (`fly` module
            // doc; `VICTORY_BENCH_CAM_NO_CUT=0`: every put, as before).
            let cut = super::fly::put_cut(
                super::fly::no_cut_on(),
                c.cut_next,
                c.last_put,
                v.at,
                v.towards,
            );
            t.put_camera(n, &v, cut);
            c.cut_next = false;
            c.last_put = Some((v.at, v.towards));
            t.focus(v.at);
            c.stats.put(v.at);
            if cut {
                c.stats.cuts += 1;
            }
            // What the title's camera has done since the last put: with a
            // stutter (no update, then two) a temporal filter sees motion
            // that is not there (`fly` module doc).
            if c.flying && super::fly::seen_on() {
                c.stats.seen(t.seen_from());
            }
            c.recent.push(v.at);
            let now = Instant::now();
            if c.flying && c.stats_at.is_none_or(|s| now - s >= STATS_EVERY) {
                if c.stats_at.is_some() {
                    tracing::info!("BENCH_CAM state=stats {}", c.stats.take());
                }
                c.stats_at = Some(now);
            }
            if c.seldom.is_some_and(|s| now - s < HOLD_EVERY) {
                return;
            }
            c.seldom = Some(now);
            let (seen, towards, wide) = t.view();
            let off_latest = ((seen[0] - v.at[0]).powi(2)
                + (seen[1] - v.at[1]).powi(2)
                + (seen[2] - v.at[2]).powi(2))
            .sqrt();
            // The picture's camera trails the put by a frame or two (more on
            // a long frame): near any place put in the last second is shown.
            let off = if guard {
                c.recent.nearest(seen)
            } else {
                off_latest
            };
            // The title's scripts turn script cameras off at the end of a scene.
            // The re-show is a camera cut for the title, so it is only made
            // when the camera really is not shown (`fly` module doc).
            if off > 5.0 {
                t.show_cameras(true);
                c.stats.reshows += 1;
                tracing::info!(
                    "BENCH_CAM state=reshow off_m={off:.2} latest_m={off_latest:.2} seen_from={} put={}",
                    v3(seen),
                    v3(v.at)
                );
            }
            if !c.checked && c.since.is_some_and(|s| now - s > Duration::from_secs(1)) {
                c.checked = true;
                // A flown camera is seen from where it was a frame or two ago.
                let within = if c.flying { FLY_LAG_M } else { 1.0 };
                tracing::info!(
                    "BENCH_CAM state=check ok={} off_m={off:.2} seen_from={} towards={} wide={wide:.1}",
                    u8::from(off <= within),
                    v3(seen),
                    v3(towards)
                );
            }
        }
        (None, Some(n)) => {
            t.drop_camera(n);
            c.camera = None;
            tracing::info!("BENCH_CAM state=dropped camera={n}");
        }
        (None, None) => {}
    }
}

const HOLD_EVERY: Duration = Duration::from_millis(500);
/// How often a flown camera's `BENCH_CAM state=stats` line is made.
const STATS_EVERY: Duration = Duration::from_secs(5);
const REPORT_EVERY: Duration = Duration::from_secs(5);
const RECORD_SAMPLE_EVERY: Duration = Duration::from_millis(250);
const RECORD_MIN_MOVE_M: f64 = 1.5;
const RECORD_MIN_TURN_DEG: f32 = 8.0;

#[derive(Clone, Copy, Debug)]
struct RecordedSample {
    t_s: f64,
    at: [f32; 3],
    towards: [f32; 3],
    wide: f32,
}

#[derive(Clone, Debug)]
struct RecordedSeg {
    place: [f32; 3],
    heading: f32,
    samples: Vec<RecordedSample>,
    duration_s: f64,
}

struct Recorder {
    active: bool,
    started: Option<Instant>,
    last_sample: Option<Instant>,
    clock: Option<(u8, u8)>,
    weather: Option<String>,
    cur_place: [f32; 3],
    cur_heading: f32,
    cur_samples: Vec<RecordedSample>,
    segs: Vec<RecordedSeg>,
}

static RECORDER: Mutex<Recorder> = Mutex::new(Recorder {
    active: false,
    started: None,
    last_sample: None,
    clock: None,
    weather: None,
    cur_place: [0.0; 3],
    cur_heading: 0.0,
    cur_samples: Vec::new(),
    segs: Vec::new(),
});

/// Number of F9 toggle requests queued from the window thread.
static RECORD_TOGGLES: AtomicUsize = AtomicUsize::new(0);
/// Snapshot for the stats overlay: recording flag, saved seg count, elapsed s, wp count.
static RECORD_ACTIVE: AtomicBool = AtomicBool::new(false);
static RECORD_SEGS: AtomicUsize = AtomicUsize::new(0);
static RECORD_SECS: AtomicU32 = AtomicU32::new(0);
static RECORD_WPS: AtomicUsize = AtomicUsize::new(0);

/// Queues a start/stop toggle from the F9 hotkey on the window thread.
pub fn toggle_record() {
    RECORD_TOGGLES.fetch_add(1, Relaxed);
}

/// Current route recorder status for the stats overlay:
/// `Some((is_recording, saved_segments, elapsed_seconds, waypoints))`.
pub fn record_status() -> Option<(bool, usize, u32, usize)> {
    super::record_path()?;
    Some((
        RECORD_ACTIVE.load(Relaxed),
        RECORD_SEGS.load(Relaxed),
        RECORD_SECS.load(Relaxed),
        RECORD_WPS.load(Relaxed),
    ))
}

fn dist3(a: [f32; 3], b: [f32; 3]) -> f64 {
    (0..3)
        .map(|k| (f64::from(b[k]) - f64::from(a[k])).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn angle_diff_deg(a: f32, b: f32) -> f32 {
    let d = (b - a).rem_euclid(360.0);
    if d > 180.0 { 360.0 - d } else { d }
}

fn turn_deg(a: [f32; 3], b: [f32; 3]) -> f32 {
    angle_diff_deg(a[0], b[0])
        .max(angle_diff_deg(a[1], b[1]))
        .max(angle_diff_deg(a[2], b[2]))
}

fn route_name_from_path(path: &Path) -> String {
    let raw = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("recorded-route");
    let clean: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    if clean.is_empty() {
        "recorded-route".into()
    } else {
        clean
    }
}

fn render_recorded_route(
    name: &str,
    clock: Option<(u8, u8)>,
    weather: Option<&str>,
    segs: &[RecordedSeg],
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Recorded in-game via VICTORY_BENCH_RECORD (F9).");
    let _ = writeln!(out, "route {name}");
    let _ = writeln!(out, "save m1-save1");
    let _ = writeln!(out, "start world+10 steady max=45");
    let _ = writeln!(out, "clock sim");
    let _ = writeln!(out, "keepalive dpad 20");
    let _ = writeln!(out, "trim 1.0");
    let _ = writeln!(out, "laps 2");
    if let Some(c) = clock {
        let _ = writeln!(out, "hold-clock {}", hhmm(c));
    } else {
        let _ = writeln!(out, "hold-clock keep");
    }
    if let Some(w) = weather {
        let _ = writeln!(out, "hold-weather {w}");
    } else {
        let _ = writeln!(out, "hold-weather keep");
    }
    let _ = writeln!(out, "hold-invincible");
    let _ = writeln!(out);

    for (idx, seg) in segs.iter().enumerate() {
        let n = idx + 1;
        let _ = writeln!(
            out,
            "place p{n} {:.2} {:.2} {:.2} {:.1}",
            seg.place[0], seg.place[1], seg.place[2], seg.heading
        );
    }
    let _ = writeln!(out);

    let mut seg_lines = Vec::with_capacity(segs.len());
    for (idx, seg) in segs.iter().enumerate() {
        let n = idx + 1;
        if seg.samples.len() < 2 {
            let s = seg.samples.first().copied().unwrap_or(RecordedSample {
                t_s: 0.0,
                at: [seg.place[0], seg.place[1], seg.place[2] + 2.0],
                towards: [0.0, 0.0, seg.heading],
                wide: 55.0,
            });
            let _ = writeln!(
                out,
                "view v{n} {:.2} {:.2} {:.2} {:.2} {:.2} {:.2} {:.1}",
                s.at[0], s.at[1], s.at[2], s.towards[0], s.towards[1], s.towards[2], s.wide
            );
            seg_lines.push(format!("seg seg{n} 10.0 go=p{n} settle=6 cam=v{n}"));
            continue;
        }

        let total_m: f64 = seg
            .samples
            .windows(2)
            .map(|w| dist3(w[0].at, w[1].at))
            .sum();
        let path_name = format!("seg{n}-fly");
        let _ = writeln!(out, "path {path_name}");

        if total_m >= 1.0 {
            let mut kept: Vec<RecordedSample> = Vec::with_capacity(seg.samples.len());
            kept.push(seg.samples[0]);
            for &s in &seg.samples[1..seg.samples.len() - 1] {
                if dist3(kept.last().unwrap().at, s.at) >= RECORD_MIN_MOVE_M {
                    kept.push(s);
                }
            }
            let last = *seg.samples.last().unwrap();
            if dist3(kept.last().unwrap().at, last.at) >= 0.25 || kept.len() < 2 {
                kept.push(last);
            }
            let mut dur = 0.0f64;
            for i in 0..kept.len() {
                let s = kept[i];
                if i + 1 < kept.len() {
                    let next = kept[i + 1];
                    let d = dist3(s.at, next.at);
                    let dt = (next.t_s - s.t_s).max(0.05);
                    let spd = (d / dt).clamp(0.5, 120.0);
                    dur += d / spd;
                    let _ = writeln!(
                        out,
                        "wp {path_name} {:.2} {:.2} {:.2} {:.2} {:.2} {:.2} {:.1} speed={spd:.2}",
                        s.at[0], s.at[1], s.at[2], s.towards[0], s.towards[1], s.towards[2], s.wide
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "wp {path_name} {:.2} {:.2} {:.2} {:.2} {:.2} {:.2} {:.1}",
                        s.at[0], s.at[1], s.at[2], s.towards[0], s.towards[1], s.towards[2], s.wide
                    );
                }
            }
            let dur = dur.max(1.0);
            seg_lines.push(format!(
                "seg seg{n} {dur:.1} go=p{n} settle=6 fly={path_name}"
            ));
        } else {
            // Stationary pan (e.g. looking around indoors): omit `speed=` so
            // `Path::sample` spreads the segment's seconds across the legs.
            for &s in &seg.samples {
                let _ = writeln!(
                    out,
                    "wp {path_name} {:.2} {:.2} {:.2} {:.2} {:.2} {:.2} {:.1}",
                    s.at[0], s.at[1], s.at[2], s.towards[0], s.towards[1], s.towards[2], s.wide
                );
            }
            let dur = seg.duration_s.max(2.0);
            seg_lines.push(format!(
                "seg seg{n} {dur:.1} go=p{n} settle=6 fly={path_name}"
            ));
        }
        let _ = writeln!(out);
    }

    for line in seg_lines {
        let _ = writeln!(out, "{line}");
    }
    out
}

fn write_recorded_route(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("route.part");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)
}

fn weather_label(t: &Title, hash_val: u32) -> String {
    for n in WEATHER_NAMES {
        if t.weather_meant(hash(n)) == Some(hash_val) {
            return n.to_owned();
        }
    }
    format!("{hash_val:#010x}")
}

fn step_record(t: &Title) {
    let Some(out_path) = super::record_path() else {
        return;
    };
    let Ok(mut r) = RECORDER.try_lock() else {
        return;
    };
    let toggles = RECORD_TOGGLES.swap(0, Relaxed);
    let now = Instant::now();

    if toggles % 2 == 1 {
        if !r.active {
            let Some(p) = t.player() else { return };
            let place = t.place(p);
            let heading = t.heading(p);
            let (at, towards, wide) = t.view();
            if r.clock.is_none() {
                r.clock = Some(t.clock());
                let (_, to_w) = t.weather();
                r.weather = Some(weather_label(t, to_w));
            }
            r.active = true;
            r.started = Some(now);
            r.last_sample = Some(now);
            r.cur_place = place;
            r.cur_heading = heading;
            r.cur_samples.clear();
            r.cur_samples.push(RecordedSample {
                t_s: 0.0,
                at,
                towards,
                wide,
            });
            RECORD_ACTIVE.store(true, Relaxed);
            RECORD_SECS.store(0, Relaxed);
            RECORD_WPS.store(1, Relaxed);
            tracing::info!(
                "BENCH_RECORD state=start seg={} place={} heading={heading:.1} view_from={} view_towards={} wide={wide:.1} out={}",
                r.segs.len() + 1,
                v3(place),
                v3(at),
                v3(towards),
                out_path.display()
            );
            return;
        } else {
            let (at, towards, wide) = t.view();
            let dur = r
                .started
                .map_or(0.0, |s| now.saturating_duration_since(s).as_secs_f64());
            if r.cur_samples.last().is_none_or(|prev| {
                dist3(prev.at, at) >= 0.25 || turn_deg(prev.towards, towards) >= 2.0
            }) {
                r.cur_samples.push(RecordedSample {
                    t_s: dur,
                    at,
                    towards,
                    wide,
                });
            }
            let seg = RecordedSeg {
                place: r.cur_place,
                heading: r.cur_heading,
                samples: std::mem::take(&mut r.cur_samples),
                duration_s: dur,
            };
            let wps = seg.samples.len();
            r.segs.push(seg);
            r.active = false;
            r.started = None;
            r.last_sample = None;
            RECORD_ACTIVE.store(false, Relaxed);
            RECORD_SEGS.store(r.segs.len(), Relaxed);
            RECORD_SECS.store(0, Relaxed);
            RECORD_WPS.store(0, Relaxed);
            let name = route_name_from_path(out_path);
            let text = render_recorded_route(&name, r.clock, r.weather.as_deref(), &r.segs);
            match write_recorded_route(out_path, &text) {
                Ok(()) => tracing::info!(
                    "BENCH_RECORD state=saved seg={} waypoints={wps} secs={dur:.1} total_segs={} out={}",
                    r.segs.len(),
                    r.segs.len(),
                    out_path.display()
                ),
                Err(e) => tracing::warn!(
                    "BENCH_RECORD state=FAILED seg={} err={e:?} out={}",
                    r.segs.len(),
                    out_path.display()
                ),
            }
            return;
        }
    }

    if !r.active {
        return;
    }
    let elapsed = r
        .started
        .map_or(0.0, |s| now.saturating_duration_since(s).as_secs_f64());
    RECORD_SECS.store(elapsed as u32, Relaxed);
    if r.last_sample
        .is_some_and(|l| now.saturating_duration_since(l) < RECORD_SAMPLE_EVERY)
    {
        return;
    }
    r.last_sample = Some(now);
    let (at, towards, wide) = t.view();
    let keep = match r.cur_samples.last() {
        None => true,
        Some(prev) => {
            dist3(prev.at, at) >= RECORD_MIN_MOVE_M
                || (elapsed - prev.t_s >= 0.5
                    && turn_deg(prev.towards, towards) >= RECORD_MIN_TURN_DEG)
        }
    };
    if keep {
        r.cur_samples.push(RecordedSample {
            t_s: elapsed,
            at,
            towards,
            wide,
        });
        RECORD_WPS.store(r.cur_samples.len(), Relaxed);
    }
}

/// On a title thread, after its outermost script run.
pub fn after_script() {
    let base = BASE.load(Relaxed);
    if base == 0 || (super::WORLD_US.load(Relaxed) == 0 && !super::recording_enabled()) {
        return;
    }
    let t = Title { base };
    if t.word(SCRIPTS_RUN) as u8 != 1 || !t.has_player() {
        return;
    }
    let Ok(_turn) = TURN.try_lock() else { return };
    // A panic must not unwind into the title.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        step_go(&t);
        step_camera(&t);
        hold(&t);
        explode_bursts(&t);
        step_record(&t);
    }));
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
        if let Some(p) = t.player() {
            *ORIGIN.lock().unwrap_or_else(|e| e.into_inner()) = Some(t.place(p));
        }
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
        if chaos_asked(b) {
            tracing::info!(
                "BENCH_CHAOS state=start invincible={} wanted={} explode={}",
                u8::from(b.route.hold_invincible),
                match b.route.hold_wanted {
                    None => "-".to_string(),
                    // No wanted-level command of this build is known (none
                    // of the forks or notes has one, and its number would
                    // have to stand in the image's code): not guessed at.
                    Some(n) => format!("unsupported level={n}"),
                },
                match (
                    b.route.segs.iter().any(|s| s.explode.is_some()),
                    explode_ready()
                ) {
                    (false, _) => "-",
                    (true, true) => "ok",
                    (true, false) => "unsupported",
                }
            );
        }
    }
    // The player's own hurt is held off all through, not only on a teleport.
    if b.route.hold_invincible
        && let Some(p) = t.player()
    {
        t.invincible(p);
        h.invincible_sets += 1;
    }
    if let Some((hh, mm)) = h.clock
        && t.clock() != (hh, mm)
    {
        t.set_clock(hh, mm);
        h.clock_sets += 1;
    }
    // Both sides of the blend: a save that starts mid-change (run 1066:
    // 0x065b91ae to 0xffc32da9 for its whole run) is set to the one weather.
    if let Some(w) = h.weather
        && t.weather() != (w, w)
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
    if chaos_asked(b) {
        tracing::info!(
            "BENCH_CHAOS state=hold invincible_sets={} bursts={} explosions={}",
            h.invincible_sets,
            BURSTS_FIRED.load(Relaxed),
            EXPLOSIONS.load(Relaxed)
        );
    }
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

    /// The cut flag is the one cell that differs, a put is at once (duration
    /// 0, the only path that sets the cut bits), and the cells fit the command.
    #[test]
    fn a_put_sets_the_cut_cell_only_for_a_cut() {
        let v = Cam {
            at: [1.0, 2.0, 3.0],
            towards: [-4.0, 0.0, 90.0],
            wide: 50.0,
        };
        let cut = put_cells(7, &v, true);
        let flight = put_cells(7, &v, false);
        assert_eq!(cut.len(), CAMERA_PUT.argc);
        assert_eq!(flight.len(), CAMERA_PUT.argc);
        assert_eq!(cut[PUT_CUT_CELL], 1);
        assert_eq!(flight[PUT_CUT_CELL], 0);
        for i in 0..cut.len() {
            if i != PUT_CUT_CELL {
                assert_eq!(cut[i], flight[i], "cell {i}");
            }
        }
        assert_eq!(flight[0], 7);
        assert_eq!(
            flight[PUT_DURATION_CELL], 0,
            "an interpolated put has no cut bits"
        );
        assert_eq!(f32::from_bits(flight[5] as u32), 50.0);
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
        // the optional command is none of the others
        assert!(
            USED.iter()
                .all(|o| o.rva != EXPLODE.rva && o.id != EXPLODE.id)
        );
        assert_eq!(EXPLODE.argc, 7);
    }

    #[test]
    fn bursts_wait_and_are_dropped() {
        clear_explosions();
        ask_explode(Some(([1.0, 2.0, 3.0], 90.0)), 3, 22.0);
        ask_explode(None, 1, 10.0);
        assert_eq!(BURSTS.lock().unwrap().len(), 2);
        for _ in 0..40 {
            ask_explode(None, 1, 10.0);
        }
        assert_eq!(BURSTS.lock().unwrap().len(), BURSTS_MAX);
        clear_explosions();
        assert!(BURSTS.lock().unwrap().is_empty());
        assert!(!explode_ready());
    }

    #[test]
    fn nothing_holds_without_a_checked_image() {
        after_script();
    }

    #[test]
    fn recorded_route_renders_and_parses_moving_stationary_and_static_segs() {
        let drive = RecordedSeg {
            place: [-100.0, 200.0, 4.5],
            heading: 90.0,
            duration_s: 3.0,
            samples: vec![
                RecordedSample {
                    t_s: 0.0,
                    at: [-100.0, 200.0, 6.0],
                    towards: [-8.0, 0.0, 90.0],
                    wide: 55.0,
                },
                RecordedSample {
                    t_s: 1.0,
                    at: [-115.0, 200.0, 6.0],
                    towards: [-8.0, 0.0, 92.0],
                    wide: 55.0,
                },
                RecordedSample {
                    t_s: 3.0,
                    at: [-155.0, 205.0, 6.2],
                    towards: [-6.0, 0.0, 85.0],
                    wide: 55.0,
                },
            ],
        };
        let indoor_pan = RecordedSeg {
            place: [10.0, 20.0, 3.0],
            heading: 0.0,
            duration_s: 8.0,
            samples: vec![
                RecordedSample {
                    t_s: 0.0,
                    at: [10.0, 20.0, 4.5],
                    towards: [-5.0, 0.0, 0.0],
                    wide: 50.0,
                },
                RecordedSample {
                    t_s: 4.0,
                    at: [10.0, 20.0, 4.5],
                    towards: [-5.0, 0.0, 60.0],
                    wide: 50.0,
                },
                RecordedSample {
                    t_s: 8.0,
                    at: [10.0, 20.0, 4.5],
                    towards: [-5.0, 0.0, -40.0],
                    wide: 50.0,
                },
            ],
        };
        let single_shot = RecordedSeg {
            place: [50.0, 60.0, 5.0],
            heading: 180.0,
            duration_s: 0.2,
            samples: vec![RecordedSample {
                t_s: 0.0,
                at: [50.0, 60.0, 6.5],
                towards: [-10.0, 0.0, 180.0],
                wide: 50.0,
            }],
        };

        let text = render_recorded_route(
            "city-drive",
            Some((14, 30)),
            Some("CLEAR"),
            &[drive, indoor_pan, single_shot],
        );
        let parsed = super::super::route::parse(&text).expect("recorded route must parse");
        assert_eq!(parsed.name, "city-drive");
        assert_eq!(parsed.places.len(), 3);
        assert_eq!(parsed.paths.len(), 2);
        assert_eq!(parsed.views.len(), 1);
        assert_eq!(parsed.segs.len(), 3);
        // Driving segment has per-leg speeds matching ~3 s travel time.
        assert!(parsed.paths[0].waypoints[0].speed.is_some());
        assert!((parsed.segs[0].seconds - 3.0).abs() < 0.2);
        // Stationary pan omits speed= so Path::sample spreads 8 s evenly.
        assert!(parsed.paths[1].waypoints.iter().all(|w| w.speed.is_none()));
        assert!((parsed.segs[1].seconds - 8.0).abs() < 0.1);
        // Single-point tap becomes a fixed view camera.
        assert!(parsed.segs[2].cam.is_some());
    }
}
