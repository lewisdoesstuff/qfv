//! A bench route (`VICTORY_BENCH=<file>`): plain `key value` lines, parsed
//! here and nowhere else (no script engine). `#` starts a comment.
//!
//! ```text
//! route house-deck
//! save m1-save1
//! start world+90 steady max=240   # route clock from here (seconds after the world)
//! clock wall
//! keepalive dpad 20               # a D-pad tap every 20 s (Right, Left, ...), 0.1 s
//! trim 1.0                        # seconds of each segment not counted
//! laps 2                          # scored laps after the warm-up lap 0
//! seg pan-slow  35  RX=0.30
//! seg pan-fast  20  RX=-0.80 ramp=0.5
//! seg look-down 10  RY=-0.60
//! seg hold-still 20
//! seg walk-pan  30  LY=0.50 RX=0.20 buttons=A
//! ```
//!
//! A moving camera: `path <name>`, then `wp <name> [rel] x y z pitch roll
//! yaw wide [speed=<m/s>]` lines (2 or more), flown by `seg ... fly=<name>`
//! (not with `cam=`). `speed=` on a waypoint is the speed on the leg that
//! leaves it and on later legs without one; with no `speed=` at all the
//! path is flown at one speed over the segment's seconds (see
//! [`Path::sample`]).
//!
//! ```text
//! path sweep
//! wp sweep rel 0 0 30 -20 0 170 60 speed=8
//! wp sweep rel 40 0 30 -20 0 -170 60 speed=20
//! wp sweep rel 120 0 30 -20 0 -100 60
//! seg fly-sweep 12 fly=sweep
//! ```
//!
//! World chaos, for a heavy picture (all off without these lines; title
//! commands, so they need the hook of `hold-clock` and friends, `title.rs`):
//! `hold-invincible` keeps the player unhurt, `hold-wanted <0..5>` asks for a
//! police level (this build has no checked command for it: the log says
//! `BENCH_CHAOS wanted=unsupported`), and a segment's `explode=<every_s>`
//! `[explode-n=<1..16>] [explode-r=<m>]` sets off bursts of explosions in
//! front of its camera (or the player), the same ones in every lap (see
//! [`burst_points`]).
//!
//! ```text
//! hold-invincible
//! hold-wanted 5
//! seg fly-city 60 fly=sweep explode=1.5 explode-n=4 explode-r=25
//! ```
//!
//! The route's hash covers its lines as parsed (comments and spacing left
//! out), so two runs compare only when they drove the same route.

/// The pad buttons a route can press, as bits (gameinput maps them onto the
/// title's pad).
pub mod buttons {
    pub const UP: u32 = 1;
    pub const DOWN: u32 = 2;
    pub const LEFT: u32 = 4;
    pub const RIGHT: u32 = 8;
    pub const A: u32 = 16;
    pub const B: u32 = 32;
    pub const X: u32 = 64;
    pub const Y: u32 = 128;
}

/// What the route holds on the pad at one moment: buttons ([`buttons`]),
/// triggers 0 to 1, sticks -1 to 1 (up and right positive).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pad {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_x: f32,
    pub left_y: f32,
    pub right_x: f32,
    pub right_y: f32,
}

impl Pad {
    /// Whether any stick or trigger is off centre (a moving segment).
    pub fn moves(&self) -> bool {
        [
            self.left_trigger,
            self.right_trigger,
            self.left_x,
            self.left_y,
            self.right_x,
            self.right_y,
        ]
        .iter()
        .any(|v| *v != 0.0)
    }

    fn axes(&self) -> [f32; 6] {
        [
            self.left_trigger,
            self.right_trigger,
            self.left_x,
            self.left_y,
            self.right_x,
            self.right_y,
        ]
    }

    fn with_axes(buttons: u32, a: [f32; 6]) -> Pad {
        Pad {
            buttons,
            left_trigger: a[0],
            right_trigger: a[1],
            left_x: a[2],
            left_y: a[3],
            right_x: a[4],
            right_y: a[5],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Seg {
    pub name: String,
    pub seconds: f64,
    pub pad: Pad,
    /// Seconds over which the sticks move from the last segment's values.
    pub ramp: f64,
    /// P2: before the segment, the player is put at this place (an index
    /// of [`Route::places`]); the route clock waits for it, then `settle`
    /// seconds more.
    pub go: Option<usize>,
    pub settle: f64,
    /// P2: through the segment, a fixed camera at this view (an index of
    /// [`Route::views`]).
    pub cam: Option<usize>,
    /// `fly=<path>`: through the segment, a moving camera along this path
    /// (an index of [`Route::paths`]); not with `cam`.
    pub fly: Option<usize>,
    /// `explode=<every_s>`: explosion bursts through the segment.
    pub explode: Option<Explode>,
}

/// A segment's explosion bursts: burst `k` at `EXPLODE_FIRST_S + k *
/// every_s` seconds into the segment on the route clock, `count` explosions
/// each, at `radius` metres ahead ([`burst_points`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Explode {
    pub every_s: f64,
    pub count: u32,
    pub radius: f32,
}

/// Seconds into a segment of the first burst (the camera is in place).
pub const EXPLODE_FIRST_S: f64 = 0.5;
/// Most explosions in a burst, and the default count and radius (m).
pub const EXPLODE_MAX: u32 = 16;
const EXPLODE_COUNT: u32 = 3;
const EXPLODE_RADIUS: f32 = 22.0;
/// A burst's fan: half its width in degrees either side of straight ahead.
const FAN_HALF_DEG: f32 = 40.0;
/// Burst height: below a camera, and above the player's feet (m).
pub const CAM_DROP_M: f32 = 4.0;
pub const PLAYER_RISE_M: f32 = 1.0;

/// Where a burst of `count` explosions falls: in a fan ahead of `from`
/// looking `yaw_deg` (the title's heading: 0 is +Y, turning left is
/// positive), evenly across [`FAN_HALF_DEG`] either side, at 0.75, 1 and 1.25
/// times `radius` in turn (one explosion: straight ahead at `radius`), at
/// `from`'s height. A pure function: the same burst in every lap.
pub fn burst_points(from: [f32; 3], yaw_deg: f32, count: u32, radius: f32) -> Vec<[f32; 3]> {
    let n = count.clamp(1, EXPLODE_MAX) as usize;
    (0..n)
        .map(|i| {
            let side = if n == 1 {
                0.0
            } else {
                (i as f32 / (n - 1) as f32 - 0.5) * 2.0 * FAN_HALF_DEG
            };
            let dist = if n == 1 {
                radius
            } else {
                radius * (1.0 + 0.25 * ((i % 3) as f32 - 1.0))
            };
            let heading = (yaw_deg + side).to_radians();
            [
                from[0] - heading.sin() * dist,
                from[1] + heading.cos() * dist,
                from[2],
            ]
        })
        .collect()
}

impl Seg {
    /// Whether the picture moves in this segment: the sticks are off
    /// centre, or a camera flies.
    pub fn moves(&self) -> bool {
        self.pad.moves() || self.fly.is_some()
    }
}

/// `place <name> <x> <y> <z> <heading>`: where the player is put.
#[derive(Clone, Debug, PartialEq)]
pub struct Place {
    pub name: String,
    /// `place <name> rel ...`: `at` is an offset from where the player
    /// stood when the holds began (at the world).
    pub rel: bool,
    pub at: [f32; 3],
    /// Degrees.
    pub heading: f32,
    /// `land=<n>` (1-5): the teleport's flag `n` after the car one is set
    /// (a downtown search, 12-02: which flag puts the player on the ground
    /// below a place whose height is not known). None: all off, as before.
    pub land: Option<u8>,
}

/// `view <name> <x> <y> <z> <pitch> <roll> <yaw> <wide>`: a fixed camera
/// (degrees).
#[derive(Clone, Debug, PartialEq)]
pub struct View {
    pub name: String,
    /// As [`Place::rel`].
    pub rel: bool,
    pub at: [f32; 3],
    pub towards: [f32; 3],
    pub wide: f32,
}

/// `wp <path> [rel] <x> <y> <z> <pitch> <roll> <yaw> <wide> [speed=<m/s>]`:
/// one point of a camera path (degrees; metres).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Waypoint {
    pub at: [f32; 3],
    /// Pitch, roll, yaw (degrees).
    pub towards: [f32; 3],
    pub wide: f32,
    /// The speed (m/s) on the leg that leaves this waypoint, and on the
    /// legs after it that name none. Not used on the last waypoint.
    pub speed: Option<f64>,
}

/// `path <name>` and its `wp` lines: a camera path, flown by `seg ... fly=<name>`.
#[derive(Clone, Debug, PartialEq)]
pub struct Path {
    pub name: String,
    /// As [`Place::rel`]; the same for every waypoint of a path (distances
    /// between an absolute and a relative point are not known when the
    /// route is read).
    pub rel: bool,
    pub waypoints: Vec<Waypoint>,
}

/// Where a flown camera is: [`View`]'s fields, as [`Path::sample`] finds them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    pub at: [f32; 3],
    pub towards: [f32; 3],
    pub wide: f32,
}

impl Path {
    pub(super) fn leg_m(&self, i: usize) -> f64 {
        let (a, b) = (self.waypoints[i].at, self.waypoints[i + 1].at);
        (0..3)
            .map(|k| (f64::from(b[k]) - f64::from(a[k])).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    pub(super) fn total_m(&self) -> f64 {
        (0..self.waypoints.len() - 1).map(|i| self.leg_m(i)).sum()
    }

    /// Seconds on leg `i` (from waypoint `i` to `i + 1`) in a segment of
    /// `seg_seconds`, given the path's whole length `total_m`.
    ///
    /// - Waypoint `i`'s `speed=`, else the last `speed=` of an earlier
    ///   waypoint: the leg takes `distance / speed` (0 s for no distance).
    /// - No `speed=` yet (none at all, or only on later waypoints): the
    ///   uniform speed that covers the whole path in `seg_seconds`
    ///   (`total_m / seg_seconds`). With no distance at all, the legs share
    ///   `seg_seconds` equally.
    pub(super) fn leg_s(&self, i: usize, seg_seconds: f64, total_m: f64) -> f64 {
        let d = self.leg_m(i);
        let speed = self.waypoints[..=i].iter().rev().find_map(|w| w.speed);
        match speed {
            Some(v) => d / v,
            None if total_m > 0.0 => d / total_m * seg_seconds,
            None => seg_seconds / (self.waypoints.len() - 1) as f64,
        }
    }

    /// Seconds the path takes in a segment of `seg_seconds`: `seg_seconds`
    /// if no waypoint names a speed, else the legs' sum (which may be more
    /// or less than the segment; the camera then holds the last waypoint,
    /// or the segment ends first).
    pub fn duration_s(&self, seg_seconds: f64) -> f64 {
        let total_m = self.total_m();
        (0..self.waypoints.len() - 1)
            .map(|i| self.leg_s(i, seg_seconds, total_m))
            .sum()
    }

    /// The camera `into_s` seconds into a segment of `seg_seconds`: the
    /// position, pitch, roll and width linear along the leg, the yaw the
    /// short way round (never a turn the long way over 180 degrees).
    /// Before the start the first waypoint holds, after the path's duration
    /// the last. A pure function of its arguments: the same on any run.
    pub fn sample(&self, into_s: f64, seg_seconds: f64) -> Sample {
        let n = self.waypoints.len();
        let pick = |w: &Waypoint| Sample {
            at: w.at,
            towards: [w.towards[0], w.towards[1], wrap_deg(w.towards[2])],
            wide: w.wide,
        };
        let total_m = self.total_m();
        let mut t = if into_s.is_nan() { 0.0 } else { into_s };
        for i in 0..n - 1 {
            let s = self.leg_s(i, seg_seconds, total_m);
            if t < s {
                let k = (t.max(0.0) / s) as f32;
                let (a, b) = (&self.waypoints[i], &self.waypoints[i + 1]);
                let lerp = |x: f32, y: f32| x + (y - x) * k;
                let yaw = a.towards[2] + short_deg(a.towards[2], b.towards[2]) * k;
                return Sample {
                    at: std::array::from_fn(|c| lerp(a.at[c], b.at[c])),
                    towards: [
                        lerp(a.towards[0], b.towards[0]),
                        lerp(a.towards[1], b.towards[1]),
                        wrap_deg(yaw),
                    ],
                    wide: lerp(a.wide, b.wide),
                };
            }
            t -= s;
        }
        pick(&self.waypoints[if into_s <= 0.0 { 0 } else { n - 1 }])
    }
}

/// An angle in degrees brought into [-180, 180).
pub(super) fn wrap_deg(a: f32) -> f32 {
    (a + 180.0).rem_euclid(360.0) - 180.0
}

/// The signed turn from `a` to `b` the short way, in [-180, 180].
pub(super) fn short_deg(a: f32, b: f32) -> f32 {
    let d = (b - a).rem_euclid(360.0);
    if d > 180.0 { d - 360.0 } else { d }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Clock {
    Wall,
    /// The title's engine clock (its time step is clamped at low frame
    /// rates, run 1061: 0.9 of wall at 16 fps, 0.4 under 12), so a slow
    /// exe still drives the same route in game time.
    Sim,
}

/// `hold-clock`: the title's clock held at a time, or where it was at the
/// world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClockHold {
    Keep,
    At(u8, u8),
}

/// `hold-weather`: a weather by name, by hash, or the one at the world.
#[derive(Clone, Debug, PartialEq)]
pub enum WeatherHold {
    Keep,
    Name(String),
    Hash(u32),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Keepalive {
    /// Buttons tapped in turn ([`buttons`]).
    pub taps: [u32; 2],
    pub period: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Route {
    pub name: String,
    pub save: String,
    /// Seconds after the world before the route may start.
    pub start_s: f64,
    /// Also wait for steady frames (the measure.py rule).
    pub steady: bool,
    /// Seconds after the world when the route starts anyway.
    pub max_s: f64,
    pub clock: Clock,
    pub keepalive: Option<Keepalive>,
    pub trim_s: f64,
    /// Scored laps after the warm-up lap 0.
    pub laps: u32,
    pub segs: Vec<Seg>,
    pub places: Vec<Place>,
    pub views: Vec<View>,
    pub paths: Vec<Path>,
    /// World holds through the title's commands (`bench/title.rs`).
    pub hold_clock: Option<ClockHold>,
    pub hold_weather: Option<WeatherHold>,
    /// `hold-invincible`, `hold-wanted <0..5>`.
    pub hold_invincible: bool,
    pub hold_wanted: Option<u8>,
    /// FNV-1a over the parsed lines.
    pub hash: u64,
}

/// Where the route is: lap (0 = warm-up), segment, seconds into it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct At {
    pub lap: u32,
    pub seg: usize,
    pub into: f64,
}

/// Seconds a keepalive tap is held.
const TAP_S: f64 = 0.1;

fn fnv(hash: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(hash, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn number(s: &str, what: &str) -> Result<f64, String> {
    s.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("{what}: not a number: {s}"))
}

fn button(name: &str) -> Result<u32, String> {
    Ok(match name {
        "Up" | "dpad-up" => buttons::UP,
        "Down" | "dpad-down" => buttons::DOWN,
        "Left" | "dpad-left" => buttons::LEFT,
        "Right" | "dpad-right" => buttons::RIGHT,
        "A" => buttons::A,
        "B" => buttons::B,
        "X" => buttons::X,
        "Y" => buttons::Y,
        _ => return Err(format!("unknown button {name}")),
    })
}

/// Parses a route file's text.
pub fn parse(text: &str) -> Result<Route, String> {
    let mut r = Route {
        name: String::new(),
        save: String::new(),
        start_s: 90.0,
        steady: true,
        max_s: 240.0,
        clock: Clock::Wall,
        keepalive: Some(Keepalive {
            taps: [buttons::RIGHT, buttons::LEFT],
            period: 20.0,
        }),
        trim_s: 1.0,
        laps: 2,
        segs: Vec::new(),
        places: Vec::new(),
        views: Vec::new(),
        paths: Vec::new(),
        hold_clock: None,
        hold_weather: None,
        hold_invincible: false,
        hold_wanted: None,
        hash: 0xcbf2_9ce4_8422_2325,
    };
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("");
        let words: Vec<&str> = line.split_whitespace().collect();
        let Some((&key, rest)) = words.split_first() else {
            continue;
        };
        r.hash = fnv(r.hash, words.join(" ").as_bytes());
        r.hash = fnv(r.hash, b"\n");
        let at = |e: String| format!("line {}: {e}", n + 1);
        match (key, rest) {
            ("route", [name]) => r.name = name.to_string(),
            ("save", [name]) => r.save = name.to_string(),
            ("start", [when, more @ ..]) => {
                let s = when
                    .strip_prefix("world+")
                    .ok_or_else(|| at(format!("start must be world+<s>: {when}")))?;
                r.start_s = number(s, "start").map_err(at)?;
                r.steady = false;
                for m in more {
                    match *m {
                        "steady" => r.steady = true,
                        m if m.starts_with("max=") => {
                            r.max_s = number(&m[4..], "max").map_err(at)?
                        }
                        m => return Err(at(format!("start: unknown {m}"))),
                    }
                }
                r.max_s = r.max_s.max(r.start_s);
            }
            ("clock", ["wall"]) => r.clock = Clock::Wall,
            ("clock", ["sim"]) => r.clock = Clock::Sim,
            ("keepalive", ["off"]) => r.keepalive = None,
            ("keepalive", [kind, period]) => {
                let taps = match *kind {
                    "dpad" => [buttons::RIGHT, buttons::LEFT],
                    b => [button(b).map_err(at)?; 2],
                };
                let period = number(period, "keepalive").map_err(at)?;
                if period <= TAP_S {
                    return Err(at("keepalive period too short".into()));
                }
                r.keepalive = Some(Keepalive { taps, period });
            }
            ("hold-clock", ["keep"]) => r.hold_clock = Some(ClockHold::Keep),
            ("hold-clock", [hhmm]) => {
                let bad = || at(format!("hold-clock wants HH:MM or keep: {hhmm}"));
                let (h, m) = hhmm.split_once(':').ok_or_else(bad)?;
                let (h, m) = (
                    h.parse::<u8>().map_err(|_| bad())?,
                    m.parse::<u8>().map_err(|_| bad())?,
                );
                if h > 23 || m > 59 {
                    return Err(bad());
                }
                r.hold_clock = Some(ClockHold::At(h, m));
            }
            ("hold-weather", ["keep"]) => r.hold_weather = Some(WeatherHold::Keep),
            ("hold-weather", [w]) => {
                r.hold_weather = Some(match w.strip_prefix("0x") {
                    Some(x) => WeatherHold::Hash(
                        u32::from_str_radix(x, 16)
                            .map_err(|_| at(format!("hold-weather: bad hash {w}")))?,
                    ),
                    None => WeatherHold::Name(w.to_string()),
                })
            }
            ("hold-invincible", []) => r.hold_invincible = true,
            ("hold-wanted", [n]) => {
                r.hold_wanted = Some(
                    n.parse::<u8>()
                        .ok()
                        .filter(|n| *n <= 5)
                        .ok_or_else(|| at(format!("hold-wanted wants 0-5: {n}")))?,
                )
            }
            ("trim", [s]) => r.trim_s = number(s, "trim").map_err(at)?.max(0.0),
            ("laps", [n]) => {
                r.laps = n
                    .parse()
                    .map_err(|_| at(format!("laps: not a count: {n}")))?
            }
            ("place", [name, more @ ..]) if matches!(more.len(), 4..=6) => {
                let (land, more) = match more {
                    [v @ .., last] if last.starts_with("land=") => {
                        let n: u8 = last[5..]
                            .parse()
                            .ok()
                            .filter(|n| (1..=5).contains(n))
                            .ok_or_else(|| at(format!("place: land wants 1-5: {last}")))?;
                        (Some(n), v)
                    }
                    v => (None, v),
                };
                let (rel, v) = match more {
                    ["rel", v @ ..] => (true, v),
                    v => (false, v),
                };
                let [x, y, z, h] = v else {
                    return Err(at("place wants <name> [rel] x y z heading".into()));
                };
                let n = |s: &str| number(s, "place").map_err(at).map(|v| v as f32);
                r.places.push(Place {
                    name: name.to_string(),
                    rel,
                    at: [n(x)?, n(y)?, n(z)?],
                    heading: n(h)?,
                    land,
                });
            }
            ("view", [name, more @ ..]) if matches!(more.len(), 7 | 8) => {
                let (rel, v) = match more {
                    ["rel", v @ ..] => (true, v),
                    v => (false, v),
                };
                let [x, y, z, p, ro, ya, w] = v else {
                    return Err(at(
                        "view wants <name> [rel] x y z pitch roll yaw wide".into()
                    ));
                };
                let n = |s: &str| number(s, "view").map_err(at).map(|v| v as f32);
                r.views.push(View {
                    name: name.to_string(),
                    rel,
                    at: [n(x)?, n(y)?, n(z)?],
                    towards: [n(p)?, n(ro)?, n(ya)?],
                    wide: n(w)?,
                });
            }
            ("path", [name]) => {
                if r.paths.iter().any(|p| p.name == *name) {
                    return Err(at(format!("path {name} is declared twice")));
                }
                r.paths.push(Path {
                    name: name.to_string(),
                    rel: false,
                    waypoints: Vec::new(),
                });
            }
            ("wp", [name, more @ ..]) if matches!(more.len(), 7..=9) => {
                let (speed, more) = match more {
                    [v @ .., last] if last.starts_with("speed=") => {
                        let s = number(&last[6..], "wp speed").map_err(at)?;
                        if s <= 0.0 {
                            return Err(at(format!("wp: speed must be over 0: {last}")));
                        }
                        (Some(s), v)
                    }
                    v => (None, v),
                };
                let (rel, v) = match more {
                    ["rel", v @ ..] => (true, v),
                    v => (false, v),
                };
                let [x, y, z, p, ro, ya, w] = v else {
                    return Err(at(
                        "wp wants <path> [rel] x y z pitch roll yaw wide [speed=<m/s>]".into(),
                    ));
                };
                let n = |s: &str| number(s, "wp").map_err(at).map(|v| v as f32);
                let wp = Waypoint {
                    at: [n(x)?, n(y)?, n(z)?],
                    towards: [n(p)?, n(ro)?, n(ya)?],
                    wide: n(w)?,
                    speed,
                };
                let path = r
                    .paths
                    .iter_mut()
                    .find(|p| p.name == *name)
                    .ok_or_else(|| at(format!("wp {name}: no such path (path line first)")))?;
                if path.waypoints.is_empty() {
                    path.rel = rel;
                } else if path.rel != rel {
                    return Err(at(format!(
                        "wp {name}: rel must be the same on every waypoint of a path"
                    )));
                }
                path.waypoints.push(wp);
            }
            ("seg", [name, seconds, fields @ ..]) => {
                let seconds = number(seconds, "seg seconds").map_err(at)?;
                if seconds <= 0.0 {
                    return Err(at("seg seconds must be over 0".into()));
                }
                let mut axes = [0.0f32; 6];
                let (mut pressed, mut ramp) = (0, 0.5);
                let (mut go, mut settle, mut cam, mut fly) = (None, 5.0, None, None);
                let (mut every, mut count, mut radius) = (None, None, None);
                for f in fields {
                    let (k, v) = f
                        .split_once('=')
                        .ok_or_else(|| at(format!("seg field {f}: want K=V")))?;
                    let axis = |lo: f64| -> Result<f32, String> {
                        let x = number(v, k).map_err(at)?;
                        if !(lo..=1.0).contains(&x) {
                            return Err(at(format!("{k}={v} out of range")));
                        }
                        Ok(x as f32)
                    };
                    match k {
                        "LT" => axes[0] = axis(0.0)?,
                        "RT" => axes[1] = axis(0.0)?,
                        "LX" => axes[2] = axis(-1.0)?,
                        "LY" => axes[3] = axis(-1.0)?,
                        "RX" => axes[4] = axis(-1.0)?,
                        "RY" => axes[5] = axis(-1.0)?,
                        "ramp" => ramp = number(v, "ramp").map_err(at)?.max(0.0),
                        "go" => {
                            go = Some(r.places.iter().position(|p| p.name == v).ok_or_else(
                                || at(format!("go={v}: no such place (place lines first)")),
                            )?)
                        }
                        "settle" => settle = number(v, "settle").map_err(at)?.max(0.0),
                        "cam" => {
                            cam =
                                Some(r.views.iter().position(|p| p.name == v).ok_or_else(|| {
                                    at(format!("cam={v}: no such view (view lines first)"))
                                })?)
                        }
                        "fly" => {
                            let i = r.paths.iter().position(|p| p.name == v).ok_or_else(|| {
                                at(format!("fly={v}: no such path (path lines first)"))
                            })?;
                            if r.paths[i].waypoints.len() < 2 {
                                return Err(at(format!("fly={v}: a path needs 2 waypoints")));
                            }
                            fly = Some(i);
                        }
                        "explode" => {
                            let s = number(v, "explode").map_err(at)?;
                            if s <= 0.0 {
                                return Err(at(format!("explode wants seconds over 0: {v}")));
                            }
                            every = Some(s);
                        }
                        "explode-n" => {
                            let n: u32 = v
                                .parse()
                                .map_err(|_| at(format!("explode-n: not a count: {v}")))?;
                            count = Some(n.clamp(1, EXPLODE_MAX));
                        }
                        "explode-r" => {
                            let m = number(v, "explode-r").map_err(at)?;
                            if m <= 0.0 {
                                return Err(at(format!("explode-r wants metres over 0: {v}")));
                            }
                            radius = Some(m as f32);
                        }
                        "buttons" => {
                            for b in v.split('+') {
                                pressed |= button(b).map_err(at)?;
                            }
                        }
                        _ => return Err(at(format!("seg: unknown field {k}"))),
                    }
                }
                if cam.is_some() && fly.is_some() {
                    return Err(at("seg: cam= and fly= are exclusive".into()));
                }
                if every.is_none() && (count.is_some() || radius.is_some()) {
                    return Err(at("seg: explode-n= and explode-r= need explode=".into()));
                }
                r.segs.push(Seg {
                    name: name.to_string(),
                    seconds,
                    pad: Pad::with_axes(pressed, axes),
                    ramp,
                    go,
                    settle,
                    cam,
                    fly,
                    explode: every.map(|every_s| Explode {
                        every_s,
                        count: count.unwrap_or(EXPLODE_COUNT),
                        radius: radius.unwrap_or(EXPLODE_RADIUS),
                    }),
                });
            }
            _ => return Err(at(format!("not understood: {}", words.join(" ")))),
        }
    }
    if r.name.is_empty() || r.segs.is_empty() {
        return Err("a route needs a `route` line and at least one `seg`".into());
    }
    Ok(r)
}

impl Route {
    pub fn lap_s(&self) -> f64 {
        self.segs.iter().map(|s| s.seconds).sum()
    }

    /// Seconds of the whole route: the warm-up lap and `laps` more.
    pub fn total_s(&self, laps: u32) -> f64 {
        self.lap_s() * f64::from(laps + 1)
    }

    /// Where the route is `t` seconds after its start; none past its end.
    pub fn at(&self, t: f64, laps: u32) -> Option<At> {
        if !(0.0..self.total_s(laps)).contains(&t) {
            return None;
        }
        let lap_s = self.lap_s();
        let lap = ((t / lap_s) as u32).min(laps);
        let mut into = t - f64::from(lap) * lap_s;
        for (seg, s) in self.segs.iter().enumerate() {
            if into < s.seconds || seg + 1 == self.segs.len() {
                return Some(At { lap, seg, into });
            }
            into -= s.seconds;
        }
        None
    }

    /// The pad `t` seconds after the start: the segment's sticks, ramped
    /// from the previous segment's (from centre for the first of lap 0).
    pub fn pad(&self, t: f64, laps: u32) -> Option<Pad> {
        let at = self.at(t, laps)?;
        let seg = &self.segs[at.seg];
        let prev = if at.seg > 0 {
            self.segs[at.seg - 1].pad
        } else if at.lap > 0 {
            self.segs[self.segs.len() - 1].pad
        } else {
            Pad::default()
        };
        let k = if seg.ramp > 0.0 {
            (at.into / seg.ramp).min(1.0) as f32
        } else {
            1.0
        };
        let (a, b) = (prev.axes(), seg.pad.axes());
        Some(Pad::with_axes(
            seg.pad.buttons,
            std::array::from_fn(|i| a[i] + (b[i] - a[i]) * k),
        ))
    }

    /// The keepalive buttons held `t` seconds after its anchor: tap `k`
    /// at `(k + 1) * period` for 0.1 s, the taps in turn.
    pub fn keepalive(&self, t: f64) -> u32 {
        let Some(k) = self.keepalive else { return 0 };
        if t < k.period {
            return 0;
        }
        let n = (t / k.period) as u64;
        if t - n as f64 * k.period < TAP_S {
            k.taps[((n - 1) % 2) as usize]
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOUSE: &str = "route house-deck\nsave m1-save1   # the deck\n\
        start world+90 steady max=200\nclock wall\nkeepalive dpad 20\n\
        seg pan-slow 35 RX=0.30\nseg pan-fast 20 RX=-0.80 ramp=0.5\n\
        seg hold-still 20\nseg walk 10 LY=0.5 buttons=A+dpad-up ramp=0\n";

    #[test]
    fn a_route_is_read() {
        let r = parse(HOUSE).unwrap();
        assert_eq!(
            (r.name.as_str(), r.save.as_str()),
            ("house-deck", "m1-save1")
        );
        assert_eq!((r.start_s, r.steady, r.max_s), (90.0, true, 200.0));
        assert_eq!(r.segs.len(), 4);
        assert_eq!(r.segs[1].pad.right_x, -0.8);
        assert_eq!(r.segs[3].pad.buttons, buttons::A | buttons::UP);
        assert!(!r.segs[2].pad.moves() && r.segs[0].pad.moves());
        assert_eq!(r.lap_s(), 85.0);
        assert_eq!(r.total_s(2), 255.0);
    }

    #[test]
    fn the_hash_ignores_comments_and_spacing_but_not_content() {
        let a = parse(HOUSE).unwrap().hash;
        let spaced = HOUSE.replace(
            "seg pan-slow 35 RX=0.30",
            "seg   pan-slow\t35  RX=0.30 # slow",
        );
        assert_eq!(parse(&spaced).unwrap().hash, a);
        let changed = HOUSE.replace("RX=0.30", "RX=0.31");
        assert_ne!(parse(&changed).unwrap().hash, a);
    }

    #[test]
    fn holds_are_read() {
        let r = parse(
            "route x
hold-clock 12:30
hold-weather EXTRASUNNY
seg a 5",
        )
        .unwrap();
        assert_eq!(r.hold_clock, Some(ClockHold::At(12, 30)));
        assert_eq!(r.hold_weather, Some(WeatherHold::Name("EXTRASUNNY".into())));
        let r = parse(
            "route x
hold-clock keep
hold-weather 0x36a83d84
seg a 5",
        )
        .unwrap();
        assert_eq!(
            (r.hold_clock, r.hold_weather),
            (Some(ClockHold::Keep), Some(WeatherHold::Hash(0x36a83d84)))
        );
        assert_eq!(parse(HOUSE).unwrap().hold_clock, None);
        assert!(
            parse(
                "route x
hold-clock 25:00
seg a 5"
            )
            .is_err()
        );
        assert!(
            parse(
                "route x
hold-clock noon
seg a 5"
            )
            .is_err()
        );
        assert!(
            parse(
                "route x
hold-weather 0xzz
seg a 5"
            )
            .is_err()
        );
    }

    #[test]
    fn chaos_holds_are_read() {
        let off = parse(HOUSE).unwrap();
        assert!(!off.hold_invincible && off.hold_wanted.is_none());
        assert!(off.segs.iter().all(|s| s.explode.is_none()));
        let r = parse("route x\nhold-invincible\nhold-wanted 5\nseg a 5").unwrap();
        assert!(r.hold_invincible);
        assert_eq!(r.hold_wanted, Some(5));
        assert_eq!(
            parse("route x\nhold-wanted 0\nseg a 5")
                .unwrap()
                .hold_wanted,
            Some(0)
        );
        assert!(parse("route x\nhold-wanted 6\nseg a 5").is_err());
        assert!(parse("route x\nhold-wanted -1\nseg a 5").is_err());
        assert!(parse("route x\nhold-wanted many\nseg a 5").is_err());
        assert!(parse("route x\nhold-wanted\nseg a 5").is_err());
        assert!(parse("route x\nhold-invincible yes\nseg a 5").is_err());
        // they change the route's hash
        assert_ne!(
            parse("route x\nhold-invincible\nseg a 5").unwrap().hash,
            parse("route x\nseg a 5").unwrap().hash
        );
    }

    #[test]
    fn explosions_are_read() {
        let e = |t: &str| parse(&format!("route x\n{t}")).map(|r| r.segs[0].explode);
        assert_eq!(e("seg a 5"), Ok(None));
        assert_eq!(
            e("seg a 5 explode=1.5"),
            Ok(Some(Explode {
                every_s: 1.5,
                count: 3,
                radius: 22.0
            }))
        );
        assert_eq!(
            e("seg a 5 explode-r=30 explode=2 explode-n=5"),
            Ok(Some(Explode {
                every_s: 2.0,
                count: 5,
                radius: 30.0
            }))
        );
        // the count is clamped to 1..=16
        assert_eq!(
            e("seg a 5 explode=1 explode-n=0").unwrap().unwrap().count,
            1
        );
        assert_eq!(
            e("seg a 5 explode=1 explode-n=99").unwrap().unwrap().count,
            16
        );
        for bad in [
            "seg a 5 explode=0",
            "seg a 5 explode=-1",
            "seg a 5 explode=soon",
            "seg a 5 explode=inf",
            "seg a 5 explode=1 explode-n=2.5",
            "seg a 5 explode=1 explode-n=-2",
            "seg a 5 explode=1 explode-r=0",
            "seg a 5 explode=1 explode-r=-4",
            "seg a 5 explode=1 explode-r=far",
            "seg a 5 explode-n=3",
            "seg a 5 explode-r=20",
        ] {
            assert!(e(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_burst_falls_ahead_in_a_fan_and_is_repeatable() {
        let from = [100.0, 200.0, 10.0];
        for yaw in [0.0f32, 90.0, -135.0, 300.0] {
            let h = yaw.to_radians();
            let fwd = [-h.sin(), h.cos()];
            let pts = burst_points(from, yaw, 5, 20.0);
            assert_eq!(pts.len(), 5);
            assert_eq!(pts, burst_points(from, yaw, 5, 20.0));
            for p in &pts {
                assert_eq!(p[2], 10.0);
                let d = [p[0] - from[0], p[1] - from[1]];
                let dist = (d[0] * d[0] + d[1] * d[1]).sqrt();
                assert!((15.0 - 1e-3..=25.0 + 1e-3).contains(&dist), "{dist}");
                // within the fan, and in front
                let cos = (d[0] * fwd[0] + d[1] * fwd[1]) / dist;
                assert!(cos >= FAN_HALF_DEG.to_radians().cos() - 1e-4, "{cos}");
            }
        }
        // yaw 0 looks along +Y: a single explosion is straight ahead
        let one = burst_points(from, 0.0, 1, 22.0);
        near(one[0][0], 100.0);
        near(one[0][1], 222.0);
        // turning left (yaw 90) looks along -X
        let left = burst_points(from, 90.0, 1, 22.0);
        near(left[0][0], 78.0);
        near(left[0][1], 200.0);
        // the count is clamped; two explosions sit at the fan's ends, the
        // first on the right (0.75 of the radius), the second on the left
        assert_eq!(burst_points(from, 0.0, 99, 20.0).len(), 16);
        assert_eq!(burst_points(from, 0.0, 0, 20.0).len(), 1);
        let two = burst_points(from, 0.0, 2, 20.0);
        let s = FAN_HALF_DEG.to_radians().sin();
        near(two[0][0] - from[0], 15.0 * s);
        near(two[1][0] - from[0], -20.0 * s);
    }

    #[test]
    fn places_and_views_are_read() {
        let r = parse(
            "route x\nplace deck 1.5 -2 30 90\nview v 1 2 3 -10 0 45 50\n\
             seg a 5 go=deck settle=3 cam=v\nseg b 5 go=deck\nseg c 5",
        )
        .unwrap();
        assert_eq!(r.places[0].at, [1.5, -2.0, 30.0]);
        assert_eq!(r.views[0].towards, [-10.0, 0.0, 45.0]);
        assert_eq!(
            (r.segs[0].go, r.segs[0].settle, r.segs[0].cam),
            (Some(0), 3.0, Some(0))
        );
        assert_eq!((r.segs[1].settle, r.segs[1].cam), (5.0, None));
        assert_eq!(r.segs[2].go, None);
        assert!(parse("route x\nseg a 5 go=nowhere").is_err());
        assert!(parse("route x\nseg a 5 cam=nothing").is_err());
        assert!(parse("route x\nplace p 1 2 3\nseg a 5").is_err());
        let r = parse(
            "route x\nplace p rel 100 0 0 90\nview v rel 0 0 30 -30 0 0 60\nseg a 5 go=p cam=v",
        )
        .unwrap();
        assert!(r.places[0].rel && r.views[0].rel && r.places[0].at == [100.0, 0.0, 0.0]);
        assert!(!parse("route x\nplace p 1 2 3 4\nseg a 5").unwrap().places[0].rel);
        assert!(parse("route x\nplace p rel 1 2 3\nseg a 5").is_err());
        assert_eq!(
            parse("route x\nplace p 1 2 3 4\nseg a 5").unwrap().places[0].land,
            None
        );
        let r = parse("route x\nplace p rel 1 2 3 4 land=2\nseg a 5").unwrap();
        assert!(r.places[0].rel && r.places[0].land == Some(2) && r.places[0].heading == 4.0);
        assert_eq!(
            parse("route x\nplace p 1 2 3 4 land=1\nseg a 5")
                .unwrap()
                .places[0]
                .land,
            Some(1)
        );
        assert!(parse("route x\nplace p 1 2 3 4 land=6\nseg a 5").is_err());
        assert!(parse("route x\nplace p 1 2 3 land=1\nseg a 5").is_err());
    }

    #[test]
    fn bad_routes_are_refused() {
        assert!(parse("").is_err());
        assert!(parse("route x").is_err());
        assert!(parse("route x\nseg a 0").is_err());
        assert!(parse("route x\nseg a 5 RX=1.5").is_err());
        assert!(parse("route x\nseg a 5 LT=-0.5").is_err());
        assert!(parse("route x\nseg a 5 Q=1").is_err());
        assert!(parse("route x\nclock game\nseg a 5").is_err());
        assert_eq!(
            parse("route x\nclock sim\nseg a 5").unwrap().clock,
            Clock::Sim
        );
        assert!(parse("route x\nstart 90\nseg a 5").is_err());
        assert!(parse("route x\nfly away\nseg a 5").is_err());
        assert!(parse("route x\nseg a 5 buttons=Start").is_err());
    }

    const SWEEP: &str = "route x\npath p\nwp p rel 0 0 30 -20 0 170 60 speed=8\n\
        wp p rel 40 0 30 -10 5 -170 50 speed=20\nwp p rel 120 0 30 0 0 -100 40 speed=40\n\
        wp p rel 120 30 30 0 0 -100 40\n";

    fn near(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-3, "{a} vs {b}");
    }

    #[test]
    fn paths_and_flights_are_read() {
        let r = parse(&format!("{SWEEP}seg a 5\nseg b 9 fly=p")).unwrap();
        assert_eq!(r.paths.len(), 1);
        let p = &r.paths[0];
        assert!(p.rel && p.waypoints.len() == 4);
        assert_eq!(p.waypoints[0].speed, Some(8.0));
        assert_eq!(p.waypoints[3].speed, None);
        assert_eq!(p.waypoints[1].towards, [-10.0, 5.0, -170.0]);
        assert_eq!((r.segs[0].fly, r.segs[1].fly), (None, Some(0)));
        assert!(r.segs[1].moves() && !r.segs[0].moves());
        assert!(!r.segs[1].pad.moves());
        // absolute, no speeds
        let r = parse("route x\npath q\nwp q 1 2 3 0 0 0 60\nwp q 4 6 3 0 0 90 60\nseg a 5 fly=q")
            .unwrap();
        assert!(!r.paths[0].rel && r.paths[0].waypoints[1].speed.is_none());
        // the route's hash covers the path lines
        let h = parse(&format!("{SWEEP}seg a 5 fly=p")).unwrap().hash;
        let changed = SWEEP.replace("speed=8", "speed=9");
        assert_ne!(parse(&format!("{changed}seg a 5 fly=p")).unwrap().hash, h);
        // a pad segment with sticks and a flight at once is fine
        assert!(parse(&format!("{SWEEP}seg a 5 RX=0.3 fly=p")).is_ok());
    }

    #[test]
    fn bad_paths_are_refused() {
        let two = "route x\npath p\nwp p 0 0 0 0 0 0 60\nwp p 9 0 0 0 0 0 60\n";
        assert!(parse(&format!("{two}seg a 5 fly=p")).is_ok());
        // unknown path, a path with one waypoint, or none
        assert!(parse(&format!("{two}seg a 5 fly=nowhere")).is_err());
        assert!(parse("route x\npath p\nwp p 0 0 0 0 0 0 60\nseg a 5 fly=p").is_err());
        assert!(parse("route x\npath p\nseg a 5 fly=p").is_err());
        // wp before its path; a path twice
        assert!(parse("route x\nwp p 0 0 0 0 0 0 60\nseg a 5").is_err());
        assert!(parse(&format!("{two}path p\nseg a 5")).is_err());
        // fly with cam
        let view = "view v 0 0 0 0 0 0 60\n";
        assert!(parse(&format!("{two}{view}seg a 5 cam=v fly=p")).is_err());
        assert!(parse(&format!("{two}{view}seg a 5 fly=p cam=v")).is_err());
        // speeds
        assert!(parse(&format!("{two}wp p 1 0 0 0 0 0 60 speed=0\nseg a 5")).is_err());
        assert!(parse(&format!("{two}wp p 1 0 0 0 0 0 60 speed=-3\nseg a 5")).is_err());
        assert!(parse(&format!("{two}wp p 1 0 0 0 0 0 60 speed=fast\nseg a 5")).is_err());
        // rel disagrees with the path's first waypoint
        assert!(parse(&format!("{two}wp p rel 1 0 0 0 0 0 60\nseg a 5")).is_err());
        assert!(
            parse("route x\npath p\nwp p rel 0 0 0 0 0 0 60\nwp p 1 0 0 0 0 0 60\nseg a 5")
                .is_err()
        );
        // wrong counts, and a top-level fly
        assert!(parse(&format!("{two}wp p 1 0 0 0 0 60\nseg a 5")).is_err());
        assert!(parse(&format!("{two}wp p 1 0 0 0 0 0 60 speed=1 extra\nseg a 5")).is_err());
        assert!(parse("route x\nfly away\nseg a 5").is_err());
    }

    #[test]
    fn a_path_at_one_speed_covers_the_segment() {
        let r = parse(
            "route x\npath p\nwp p 0 0 0 0 0 0 60\nwp p 10 0 0 0 0 0 60\n\
             wp p 10 30 0 -40 10 90 40\nseg a 8 fly=p",
        )
        .unwrap();
        let p = &r.paths[0];
        // 40 m in 8 s: 5 m/s; the first leg takes 2 s, the second 6 s.
        assert!((p.duration_s(8.0) - 8.0).abs() < 1e-9);
        near(p.sample(0.0, 8.0).at[0], 0.0);
        near(p.sample(1.0, 8.0).at[0], 5.0);
        near(p.sample(2.0, 8.0).at[0], 10.0);
        let m = p.sample(5.0, 8.0);
        near(m.at[1], 15.0);
        near(m.towards[0], -20.0);
        near(m.towards[1], 5.0);
        near(m.towards[2], 45.0);
        near(m.wide, 50.0);
        // the end holds the last waypoint, and so does any time after
        for t in [8.0, 8.5, 1e9] {
            let e = p.sample(t, 8.0);
            assert_eq!(
                (e.at, e.towards, e.wide),
                ([10.0, 30.0, 0.0], [-40.0, 10.0, 90.0], 40.0)
            );
        }
        // and before the start, the first
        for t in [0.0, -3.0, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(p.sample(t, 8.0).at, [0.0, 0.0, 0.0]);
        }
    }

    #[test]
    fn a_path_takes_each_legs_speed() {
        // 40 m at 8, 80 m at 20, 30 m at 40 (the last waypoint names none, so
        // the third leg's speed 40 stays): 5 s, 4 s, 0.75 s.
        let r = parse(&format!("{SWEEP}seg a 30 fly=p")).unwrap();
        let p = &r.paths[0];
        assert!((p.duration_s(30.0) - 9.75).abs() < 1e-9);
        // The segment's seconds do not matter once the speeds are named.
        assert!((p.duration_s(5.0) - 9.75).abs() < 1e-9);
        near(p.sample(2.5, 30.0).at[0], 20.0);
        near(p.sample(5.0, 30.0).at[0], 40.0);
        near(p.sample(7.0, 30.0).at[0], 80.0);
        near(p.sample(9.0, 30.0).at[0], 120.0);
        near(p.sample(9.0, 30.0).at[1], 0.0);
        near(p.sample(9.375, 30.0).at[1], 15.0);
        near(p.sample(9.75, 30.0).at[1], 30.0);
        near(p.sample(20.0, 30.0).at[1], 30.0);
        near(p.sample(1.0, 30.0).wide, 60.0 - 10.0 / 5.0);
    }

    #[test]
    fn unnamed_speeds_carry_forward_or_fall_back_to_uniform() {
        // Speed on the middle waypoint only: the first leg has none yet and
        // flies at the uniform speed (total 30 m over 6 s = 5 m/s: 2 s), the
        // second at 10 m/s (1 s) and the third (named by carry-over) too.
        let r = parse(
            "route x\npath p\nwp p 0 0 0 0 0 0 60\nwp p 10 0 0 0 0 0 60 speed=10\n\
             wp p 20 0 0 0 0 0 60\nwp p 30 0 0 0 0 0 60\nseg a 6 fly=p",
        )
        .unwrap();
        let p = &r.paths[0];
        assert!((p.duration_s(6.0) - 4.0).abs() < 1e-9);
        near(p.sample(1.0, 6.0).at[0], 5.0);
        near(p.sample(2.0, 6.0).at[0], 10.0);
        near(p.sample(2.5, 6.0).at[0], 15.0);
        near(p.sample(3.5, 6.0).at[0], 25.0);
        near(p.sample(4.0, 6.0).at[0], 30.0);
        near(p.sample(6.0, 6.0).at[0], 30.0);
        // A speed on the first waypoint holds for the rest of the path.
        let r = parse(
            "route x\npath p\nwp p 0 0 0 0 0 0 60 speed=10\nwp p 10 0 0 0 0 0 60\n\
             wp p 30 0 0 0 0 0 60\nseg a 6 fly=p",
        )
        .unwrap();
        assert!((r.paths[0].duration_s(6.0) - 3.0).abs() < 1e-9);
        near(r.paths[0].sample(2.0, 6.0).at[0], 20.0);
    }

    #[test]
    fn a_still_path_and_a_zero_leg_do_not_divide_by_zero() {
        // No distance at all, no speeds: the legs share the seconds.
        let r = parse(
            "route x\npath p\nwp p 0 0 0 0 0 0 60\nwp p 0 0 0 -30 0 0 60\n\
             wp p 0 0 0 -30 0 90 60\nseg a 4 fly=p",
        )
        .unwrap();
        let p = &r.paths[0];
        assert!((p.duration_s(4.0) - 4.0).abs() < 1e-9);
        near(p.sample(1.0, 4.0).towards[0], -15.0);
        near(p.sample(3.0, 4.0).towards[2], 45.0);
        // A leg of no length with a speed takes no time.
        let r = parse(
            "route x\npath p\nwp p 0 0 0 0 0 0 60 speed=5\nwp p 0 0 0 0 0 0 60\n\
             wp p 10 0 0 0 0 0 60\nseg a 4 fly=p",
        )
        .unwrap();
        assert!((r.paths[0].duration_s(4.0) - 2.0).abs() < 1e-9);
        near(r.paths[0].sample(1.0, 4.0).at[0], 5.0);
    }

    #[test]
    fn the_yaw_turns_the_short_way() {
        let r = parse(
            "route x\npath p\nwp p 0 0 0 0 0 170 60\nwp p 10 0 0 0 0 -170 60\n\
             wp p 20 0 0 0 0 -10 60\nwp p 30 0 0 0 0 10 60\nseg a 3 fly=p",
        )
        .unwrap();
        let p = &r.paths[0];
        let yaw = |t| p.sample(t, 3.0).towards[2];
        near(yaw(0.0), 170.0);
        // 170 to -170 goes up through 180 (20 degrees), not down through 0.
        near(yaw(0.5).abs(), 180.0);
        near(yaw(0.25), 175.0);
        near(yaw(0.75), -175.0);
        near(yaw(1.0), -170.0);
        // -10 to 10 passes 0.
        near(yaw(2.5), 0.0);
        // Never a jump over a frame near the wrap.
        let mut last = yaw(0.0);
        for i in 1..=300 {
            let y = yaw(f64::from(i) * 0.01);
            let d = (y - last).rem_euclid(360.0);
            assert!(d.min(360.0 - d) < 3.0, "jump {last} -> {y}");
            last = y;
        }
        // And the other way: -170 to 170 goes down through -180.
        let r =
            parse("route x\npath p\nwp p 0 0 0 0 0 -170 60\nwp p 10 0 0 0 0 170 60\nseg a 2 fly=p")
                .unwrap();
        near(r.paths[0].sample(0.5, 2.0).towards[2], -175.0);
        near(r.paths[0].sample(1.5, 2.0).towards[2], 175.0);
    }

    #[test]
    fn the_timeline_walks_laps_and_segments() {
        let r = parse(HOUSE).unwrap();
        let at = |t| r.at(t, 2).map(|a| (a.lap, a.seg));
        assert_eq!(at(0.0), Some((0, 0)));
        assert_eq!(at(34.9), Some((0, 0)));
        assert_eq!(at(35.0), Some((0, 1)));
        assert_eq!(at(84.9), Some((0, 3)));
        assert_eq!(at(85.0), Some((1, 0)));
        assert_eq!(at(170.0 + 56.0), Some((2, 2)));
        assert_eq!(at(254.9), Some((2, 3)));
        assert_eq!(at(255.0), None);
        assert_eq!(at(-0.1), None);
        assert!((r.at(36.5, 2).unwrap().into - 1.5).abs() < 1e-9);
    }

    #[test]
    fn sticks_ramp_from_the_last_segment() {
        let r = parse(HOUSE).unwrap();
        // lap 0 starts from centre: half-way through the 0.5 s ramp.
        assert!((r.pad(0.25, 2).unwrap().right_x - 0.15).abs() < 1e-6);
        assert!((r.pad(1.0, 2).unwrap().right_x - 0.3).abs() < 1e-6);
        // pan-fast ramps from 0.3 to -0.8.
        assert!((r.pad(35.25, 2).unwrap().right_x - (-0.25)).abs() < 1e-6);
        // ramp=0 snaps.
        let walk = r.pad(75.0, 2).unwrap();
        assert_eq!((walk.left_y, walk.right_x), (0.5, 0.0));
        // lap 1 starts from the last segment of lap 0 (walk: LY 0.5).
        let p = r.pad(85.25, 2).unwrap();
        assert!((p.left_y - 0.25).abs() < 1e-6 && (p.right_x - 0.15).abs() < 1e-6);
        assert_eq!(r.pad(300.0, 2), None);
    }

    #[test]
    fn keepalive_taps_in_turn() {
        let r = parse(HOUSE).unwrap();
        assert_eq!(r.keepalive(0.05), 0);
        assert_eq!(r.keepalive(19.9), 0);
        assert_eq!(r.keepalive(20.05), buttons::RIGHT);
        assert_eq!(r.keepalive(20.2), 0);
        assert_eq!(r.keepalive(40.05), buttons::LEFT);
        assert_eq!(r.keepalive(60.05), buttons::RIGHT);
        let off = parse("route x\nkeepalive off\nseg a 5").unwrap();
        assert_eq!(off.keepalive(20.05), 0);
        let right = parse("route x\nkeepalive dpad-right 10\nseg a 5").unwrap();
        assert_eq!(right.keepalive(20.05), buttons::RIGHT);
    }
}
