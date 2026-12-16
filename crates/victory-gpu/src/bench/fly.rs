//! The flown camera (`seg ... fly=<path>`): how a path is sampled, and the
//! guards around putting the sample into the title (12-16, `city-drive`
//! flicker).
//!
//! What was wrong with the straight reading of a recorded path
//! ([`Path::sample`], kept as the reference and for `VICTORY_BENCH_FLY_SMOOTH=0`):
//!
//! - **Velocity steps.** A path is a polyline in time: position, angles and
//!   width go linearly along a leg and change direction at once at every
//!   waypoint. The recorder (F9) writes one waypoint about every 0.25 s, with
//!   the leg's speed from the distance and the recorder's own time stamps,
//!   which jitter by a frame against the position it read. `city-drive` has
//!   legs of 20 m/s between legs of 28 and 30 m/s (and 21.6 between 28.2 and
//!   29.9): the flown camera slows by a third for ~8 frames and speeds up
//!   again, four times a second. Nothing on the road does that, and TAA
//!   shows it as a shimmer of every edge.
//! - **Lap seams.** The title's thread sampled the path from the route
//!   clock before the present thread had seen the segment end: for a frame
//!   or two at each lap seam the camera sat at the next lap's first
//!   waypoint (hundreds of metres away) while the player was still at the
//!   end. [`open_code`] / [`may_fly`] close that.
//! - **Re-showing the script camera while it was fine.** The title's scripts
//!   turn script cameras off at the end of a scene, so the bench re-asserts
//!   `RENDER_SCRIPT_CAMS` when the picture's camera is over 5 m from where it
//!   put it. The picture's camera trails by a frame or two (more on a long
//!   frame), so at 35-40 m/s the check could trip with nothing wrong, and the
//!   re-assert is a camera cut for the title. [`Recent`] compares with every
//!   place put in the last second instead of the latest.
//! - **Many puts in a frame.** `after_script` runs after every outermost
//!   script run (dozens a frame): the camera and the streaming focus were
//!   put again each time with the same place. [`FrameGate`] puts once per
//!   engine frame and clock tick.
//!
//! - **A camera cut on every put (12-16, the root cause of the shimmer on
//!   every moving edge).** The command the bench puts the camera with
//!   (`SET_CAM_PARAMS`: camera, place, angles, width, duration, 2 graph
//!   cells, rotation order, `set_cut`, 1 more cell used by an interpolated
//!   put only) takes a `set_cut` flag; with a duration of 0 and the flag set
//!   it ORs bit 4 (cut position) and bit 8 (cut orientation) into the
//!   camera frame's flag byte (camera +0xc4) on every call. The title reads
//!   those bits as "the camera jumped here" (a per-viewport cut flag among
//!   others), so a camera flown at 30 m/s was cut every frame: the temporal
//!   filters take no motion for it and ghost every edge, while a still camera
//!   and the game's own pans (no cut bits) were clean. `SET_CAM_COORD` and
//!   `SET_CAM_ROT` have the same flag as their last cell, and `SET_CAM_FOV`
//!   none. [`put_cut`] sets it only where the camera really jumps (the first
//!   put of a camera or of a segment, a step over [`CUT_M`] or a turn over
//!   [`CUT_TURN_DEG`]); `VICTORY_BENCH_CAM_NO_CUT=0` is the old puts (always).
//!
//! The smooth sample keeps the path's waypoints (position, angles, width) and
//! its total time, and changes two things:
//!
//! 1. The time of each leg comes from the speed averaged over the legs
//!    around it (5 legs, triangle weights, distance over time), then the
//!    legs are scaled to the original total: the recorder's timing noise
//!    goes, a real brake or a real turn (4+ legs) stays. Turns in place
//!    (legs under 5 cm) keep their time.
//! 2. Between waypoints each of the seven channels (x, y, z, pitch, roll,
//!    yaw unwrapped, width) is a monotone cubic Hermite (Fritsch-Carlson,
//!    "PCHIP"): the velocity is continuous at the waypoints, a channel that
//!    rises through three waypoints never dips between them, and nothing
//!    overshoots a waypoint.
//!
//! `VICTORY_BENCH_FLY_SMOOTH=0` is the old polyline; `VICTORY_BENCH_CAM_GUARD=0`
//! the old puts (every call, re-show on the latest place only, no lap-seam
//! check).

use std::collections::VecDeque;

use super::route::{Path, Sample, Waypoint, short_deg, wrap_deg};

/// Legs each side of a leg that its speed is averaged over.
const HALF_WINDOW: usize = 2;
/// A leg shorter than this (m) is a turn in place: its time is kept.
const MOVING_M: f64 = 0.05;
/// Times closer than this (s) are one time (the later waypoint wins).
const SAME_S: f64 = 1e-9;

/// `VICTORY_BENCH_FLY_SMOOTH` (on; `=0`: the polyline, [`Path::sample`]).
pub fn smooth_on() -> bool {
    crate::toggled!("VICTORY_BENCH_FLY_SMOOTH", on)
}

/// `VICTORY_BENCH_CAM_SEEN` (on; `=0`: the picture's camera is not read after
/// each put, and the stats line has no `seen_` figures).
pub fn seen_on() -> bool {
    crate::toggled!("VICTORY_BENCH_CAM_SEEN", on)
}

/// `VICTORY_BENCH_CAM_GUARD` (on; `=0`: every call puts the camera, the
/// re-show looks at the latest place only, no lap-seam check).
pub fn guard_on() -> bool {
    crate::toggled!("VICTORY_BENCH_CAM_GUARD", on)
}

/// `VICTORY_BENCH_CAM_NO_CUT` (on; `=0`: every put sets the title's camera
/// cut bits, as before 12-16). See the module doc.
pub fn no_cut_on() -> bool {
    crate::toggled!("VICTORY_BENCH_CAM_NO_CUT", on)
}

/// A step of more than this (m) between two puts is a teleport (a lap's
/// seam, a segment's start), not flight: the put is a cut. A recorded drive
/// goes at most 120 m/s, and a frame is rarely over 250 ms.
pub const CUT_M: f32 = 40.0;
/// A turn of more than this (degrees, pitch, roll or yaw) between two puts
/// is a cut as well.
pub const CUT_TURN_DEG: f32 = 45.0;

/// Place and angles (pitch, roll, yaw in degrees) of the last put.
pub type Put = ([f32; 3], [f32; 3]);

/// Whether a put of `(at, towards)` after `prev` is a jump of the camera: the
/// first put (none before), a step over [`CUT_M`] or a turn over
/// [`CUT_TURN_DEG`].
pub fn is_jump(prev: Option<Put>, at: [f32; 3], towards: [f32; 3]) -> bool {
    let Some((p, t)) = prev else { return true };
    let step = dist(at, p);
    if step.is_nan() || step > CUT_M {
        return true;
    }
    (0..3).any(|k| {
        let d = short_deg(t[k], towards[k]).abs();
        d.is_nan() || d > CUT_TURN_DEG
    })
}

/// Whether the put sets the title's camera cut bits (module doc): with
/// `no_cut` (the default, [`no_cut_on`]) only when `pending` (the camera or
/// its segment is new) or the camera jumps ([`is_jump`]); with it off every
/// put is a cut.
pub fn put_cut(
    no_cut: bool,
    pending: bool,
    prev: Option<Put>,
    at: [f32; 3],
    towards: [f32; 3],
) -> bool {
    !no_cut || pending || is_jump(prev, at, towards)
}

/// The time (s from the segment's start) of every waypoint after the legs
/// are retimed (module doc, 1.); the same length as the path, from 0 to
/// [`Path::duration_s`].
pub fn knot_times(path: &Path, seg_seconds: f64) -> Vec<f64> {
    let n = path.waypoints.len();
    if n < 2 {
        return vec![0.0; n];
    }
    let legs = n - 1;
    let total_m = path.total_m();
    let d: Vec<f64> = (0..legs).map(|i| path.leg_m(i)).collect();
    let s: Vec<f64> = (0..legs)
        .map(|i| path.leg_s(i, seg_seconds, total_m))
        .collect();
    let moving: Vec<bool> = (0..legs).map(|i| d[i] > MOVING_M && s[i] > 0.0).collect();
    let mut new_s = s.clone();
    let (mut old_sum, mut new_sum) = (0.0, 0.0);
    for i in 0..legs {
        if !moving[i] {
            continue;
        }
        let (mut dist, mut secs) = (0.0, 0.0);
        for j in i.saturating_sub(HALF_WINDOW)..=(i + HALF_WINDOW).min(legs - 1) {
            if !moving[j] {
                continue;
            }
            let w = (HALF_WINDOW + 1 - i.abs_diff(j)) as f64;
            dist += w * d[j];
            secs += w * s[j];
        }
        new_s[i] = d[i] / (dist / secs);
        old_sum += s[i];
        new_sum += new_s[i];
    }
    if new_sum > 0.0 {
        let k = old_sum / new_sum;
        for i in 0..legs {
            if moving[i] {
                new_s[i] *= k;
            }
        }
    }
    let mut t = Vec::with_capacity(n);
    let mut at = 0.0;
    t.push(at);
    for s in new_s {
        at += s;
        t.push(at);
    }
    t
}

/// The slope at knot `j` of the monotone cubic through `(ts, ys)` (the
/// Fritsch-Butland harmonic mean inside, the one-sided three point formula
/// with its two guards at the ends; 0 where the data turns).
fn slope(ts: &[f64], ys: &[f64], j: usize) -> f64 {
    let m = ts.len();
    if m < 2 {
        return 0.0;
    }
    let delta = |i: usize| (ys[i + 1] - ys[i]) / (ts[i + 1] - ts[i]);
    let h = |i: usize| ts[i + 1] - ts[i];
    let sign = |x: f64| {
        if x > 0.0 {
            1
        } else if x < 0.0 {
            -1
        } else {
            0
        }
    };
    if m == 2 {
        return delta(0);
    }
    let edge = |h0: f64, h1: f64, d0: f64, d1: f64| {
        let mut s = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
        if sign(s) != sign(d0) {
            s = 0.0;
        } else if sign(d0) != sign(d1) && s.abs() > 3.0 * d0.abs() {
            s = 3.0 * d0;
        }
        s
    };
    if j == 0 {
        return edge(h(0), h(1), delta(0), delta(1));
    }
    if j == m - 1 {
        return edge(h(m - 2), h(m - 3), delta(m - 2), delta(m - 3));
    }
    let (d0, d1) = (delta(j - 1), delta(j));
    if d0 * d1 <= 0.0 {
        return 0.0;
    }
    let (w1, w2) = (2.0 * h(j) + h(j - 1), h(j) + 2.0 * h(j - 1));
    (w1 + w2) / (w1 / d0 + w2 / d1)
}

/// The cubic Hermite of interval `k` at `t`.
fn hermite(ts: &[f64], ys: &[f64], k: usize, t: f64) -> f64 {
    let h = ts[k + 1] - ts[k];
    let s = (t - ts[k]) / h;
    let (m0, m1) = (slope(ts, ys, k), slope(ts, ys, k + 1));
    let (s2, s3) = (s * s, s * s * s);
    (2.0 * s3 - 3.0 * s2 + 1.0) * ys[k]
        + (s3 - 2.0 * s2 + s) * h * m0
        + (-2.0 * s3 + 3.0 * s2) * ys[k + 1]
        + (s3 - s2) * h * m1
}

/// The camera `into_s` seconds into a segment of `seg_seconds` (module doc):
/// before the first time the first waypoint holds, after the last the last.
/// A pure function of its arguments.
pub fn sample(path: &Path, into_s: f64, seg_seconds: f64) -> Sample {
    let wps = &path.waypoints;
    let pick = |w: &Waypoint| Sample {
        at: w.at,
        towards: [w.towards[0], w.towards[1], wrap_deg(w.towards[2])],
        wide: w.wide,
    };
    if wps.len() < 2 {
        return pick(&wps[0]);
    }
    let t = if into_s.is_nan() { 0.0 } else { into_s };
    let all = knot_times(path, seg_seconds);
    // One knot per time: of waypoints with no time between them (a leg of no
    // duration) the later holds, as in the polyline.
    let keep: Vec<usize> = (0..wps.len())
        .filter(|&i| i + 1 == wps.len() || all[i + 1] - all[i] > SAME_S)
        .collect();
    let ts: Vec<f64> = keep.iter().map(|&i| all[i]).collect();
    let last = keep.len() - 1;
    if keep.len() < 2 || t <= ts[0] {
        return pick(&wps[keep[0]]);
    }
    if t >= ts[last] {
        return pick(&wps[keep[last]]);
    }
    let k = (ts.partition_point(|&x| x <= t) - 1).min(last - 1);
    // The channels; yaw goes the short way round from knot to knot.
    let mut yaw = Vec::with_capacity(keep.len());
    for (n, &i) in keep.iter().enumerate() {
        let raw = wps[i].towards[2];
        yaw.push(match n {
            0 => f64::from(raw),
            _ => yaw[n - 1] + f64::from(short_deg(yaw[n - 1] as f32, raw)),
        });
    }
    let chan = |f: &dyn Fn(&Waypoint) -> f64| -> f64 {
        let ys: Vec<f64> = keep.iter().map(|&i| f(&wps[i])).collect();
        hermite(&ts, &ys, k, t)
    };
    Sample {
        at: [
            chan(&|w| f64::from(w.at[0])) as f32,
            chan(&|w| f64::from(w.at[1])) as f32,
            chan(&|w| f64::from(w.at[2])) as f32,
        ],
        towards: [
            chan(&|w| f64::from(w.towards[0])) as f32,
            chan(&|w| f64::from(w.towards[1])) as f32,
            wrap_deg(hermite(&ts, &yaw, k, t) as f32),
        ],
        wide: chan(&|w| f64::from(w.wide)) as f32,
    }
}

// ---- guards ----------------------------------------------------------------

/// The code of an open segment (lap and segment), for [`may_fly`]; never 0.
pub fn open_code(lap: u32, seg: usize) -> u64 {
    (u64::from(lap) << 32) | (seg as u64 + 1)
}

/// Whether the title's thread may fly the route clock's segment `(lap,
/// seg)`: the present thread has opened it (`open`). Between the route
/// clock passing a segment's end and the present thread seeing it, nothing
/// is sampled and the camera stays where it is (instead of jumping to the
/// next lap's first waypoint).
pub fn may_fly(open: u64, lap: u32, seg: usize) -> bool {
    open != 0 && open == open_code(lap, seg)
}

/// Places the script camera was put at lately: how far the picture's camera
/// is from the nearest of them says whether the script camera is shown.
#[derive(Debug, Default)]
pub struct Recent {
    ring: VecDeque<[f32; 3]>,
}

/// The puts kept (about a second of frames).
const RECENT: usize = 48;

impl Recent {
    pub const fn new() -> Recent {
        Recent {
            ring: VecDeque::new(),
        }
    }

    pub fn push(&mut self, at: [f32; 3]) {
        if self.ring.len() == RECENT {
            self.ring.pop_front();
        }
        self.ring.push_back(at);
    }

    pub fn clear(&mut self) {
        self.ring.clear();
    }

    /// The distance (m) from `seen` to the nearest place put; infinite when
    /// none was.
    pub fn nearest(&self, seen: [f32; 3]) -> f32 {
        self.ring
            .iter()
            .map(|p| {
                ((p[0] - seen[0]).powi(2) + (p[1] - seen[1]).powi(2) + (p[2] - seen[2]).powi(2))
                    .sqrt()
            })
            .fold(f32::INFINITY, f32::min)
    }
}

/// One put of the camera per engine frame and clock tick.
#[derive(Debug, Default)]
pub struct FrameGate {
    last: Option<(u32, u32)>,
}

impl FrameGate {
    pub const fn new() -> FrameGate {
        FrameGate { last: None }
    }

    /// Whether a put is due at the engine clock `(frame, ms)`: not when the
    /// last one was made at the same frame and millisecond. With no reading
    /// of the clock always.
    pub fn fresh(&mut self, clock: Option<(u32, u32)>) -> bool {
        match clock {
            None => true,
            Some(c) if self.last == Some(c) => false,
            Some(c) => {
                self.last = Some(c);
                true
            }
        }
    }

    pub fn reset(&mut self) {
        self.last = None;
    }
}

/// Per-window figures of the puts, for `BENCH_CAM state=stats`.
#[derive(Debug, Default)]
pub struct PutStats {
    pub puts: u64,
    /// Puts that set the title's camera cut bits ([`put_cut`]): about one a
    /// segment when the cut is off for flight, all of `puts` with it on.
    pub cuts: u64,
    pub dups: u64,
    pub reshows: u64,
    /// The longest step (m) between two puts of the window.
    pub max_step: f32,
    /// Steps of more than [`JUMP_M`] (a seam jump, not flight).
    pub jumps: u64,
    /// What the title showed ([`PutStats::seen`], once a put): looks taken,
    /// looks where the picture's camera had not moved since the one before
    /// (the camera was not updated between two puts), and looks where it
    /// moved by more than [`SEEN_BIG`] of a put's step (two updates for one
    /// put). The title's pipeline makes either one a camera that steps 0
    /// and 2x in turn, which a temporal filter reads as motion that is not.
    pub seen_n: u64,
    pub seen_same: u64,
    pub seen_big: u64,
    /// The longest step (m) the picture's camera made between two looks.
    pub seen_max: f32,
    /// A running mean of the puts' steps (m), the measure of those.
    step_ema: f32,
    last: Option<[f32; 3]>,
    seen_last: Option<[f32; 3]>,
}

/// A look's step above this many puts' steps is a double step.
pub const SEEN_BIG: f32 = 1.8;
/// A look's step below this many puts' steps is no step.
pub const SEEN_SAME: f32 = 0.1;
/// The mean's weight for the newest step.
const EMA_NEW: f32 = 0.1;

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// A step of more than this (m) between two puts is a jump, not flight (a
/// frame of 100 ms at 60 m/s is 6 m).
pub const JUMP_M: f32 = 8.0;

impl PutStats {
    pub const fn new() -> PutStats {
        PutStats {
            puts: 0,
            cuts: 0,
            dups: 0,
            reshows: 0,
            max_step: 0.0,
            jumps: 0,
            seen_n: 0,
            seen_same: 0,
            seen_big: 0,
            seen_max: 0.0,
            step_ema: 0.0,
            last: None,
            seen_last: None,
        }
    }

    pub fn put(&mut self, at: [f32; 3]) {
        self.puts += 1;
        if let Some(p) = self.last {
            let step = dist(at, p);
            self.max_step = self.max_step.max(step);
            if step > JUMP_M {
                self.jumps += 1;
            } else if self.step_ema == 0.0 {
                self.step_ema = step;
            } else {
                self.step_ema += EMA_NEW * (step - self.step_ema);
            }
        }
        self.last = Some(at);
    }

    /// The place the picture's camera is at, read after a put: its step
    /// since the last look against the puts' mean step.
    pub fn seen(&mut self, at: [f32; 3]) {
        if let Some(p) = self.seen_last {
            let step = dist(at, p);
            // A moving camera only: a stopped one has nothing to compare.
            if self.step_ema > 0.05 && step <= JUMP_M {
                self.seen_n += 1;
                self.seen_max = self.seen_max.max(step);
                if step < SEEN_SAME * self.step_ema {
                    self.seen_same += 1;
                } else if step > SEEN_BIG * self.step_ema {
                    self.seen_big += 1;
                }
            }
        }
        self.seen_last = Some(at);
    }

    /// The line's fields; the window starts again (the last place stays).
    pub fn take(&mut self) -> String {
        let s = format!(
            "puts={} cuts={} dups={} reshows={} max_step_m={:.2} jumps={} seen_n={} seen_same={} seen_big={} seen_max_m={:.2}",
            self.puts,
            self.cuts,
            self.dups,
            self.reshows,
            self.max_step,
            self.jumps,
            self.seen_n,
            self.seen_same,
            self.seen_big,
            self.seen_max
        );
        *self = PutStats {
            last: self.last,
            seen_last: self.seen_last,
            step_ema: self.step_ema,
            ..PutStats::default()
        };
        s
    }

    pub fn forget_place(&mut self) {
        self.last = None;
        self.seen_last = None;
        self.step_ema = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wp(x: f32, y: f32, yaw: f32, speed: Option<f64>) -> Waypoint {
        Waypoint {
            at: [x, y, 10.0],
            towards: [-4.0, 0.0, yaw],
            wide: 50.0,
            speed,
        }
    }

    /// A recorded drive: a straight road along y at a true 28 m/s, one
    /// waypoint a quarter second (7 m), the recorder's time stamps a frame
    /// out in turn (leg speeds 20 / 28 / 36 m/s as in `city-drive`).
    fn noisy_road() -> Path {
        let speeds = [28.0, 21.6, 29.9, 32.6, 20.4, 28.4, 27.5, 30.0, 22.5, 31.0];
        let mut y = 0.0f32;
        let mut waypoints = Vec::new();
        for (i, v) in speeds.iter().enumerate() {
            waypoints.push(wp(0.0, y, 0.0, Some(*v)));
            if i + 1 < speeds.len() {
                y += 7.0;
            }
        }
        waypoints.push(wp(0.0, y + 7.0, 0.0, None));
        Path {
            name: "road".into(),
            rel: false,
            waypoints,
        }
    }

    fn pos(p: &Path, t: f64, smooth: bool) -> Sample {
        if smooth {
            sample(p, t, 100.0)
        } else {
            p.sample(t, 100.0)
        }
    }

    /// Speed (m/s) by a central difference of 1/60 s.
    fn speed(p: &Path, t: f64, smooth: bool) -> f64 {
        let e = 1.0 / 120.0;
        let (a, b) = (pos(p, t - e, smooth).at, pos(p, t + e, smooth).at);
        f64::from(b[1] - a[1]) / (2.0 * e)
    }

    #[test]
    fn retiming_keeps_the_total_time_and_the_order() {
        let p = noisy_road();
        let k = knot_times(&p, 100.0);
        assert_eq!(k.len(), p.waypoints.len());
        assert_eq!(k[0], 0.0);
        assert!((k[k.len() - 1] - p.duration_s(100.0)).abs() < 1e-9);
        assert!(k.windows(2).all(|w| w[1] > w[0]));
    }

    #[test]
    fn retimed_legs_have_a_steady_speed() {
        let p = noisy_road();
        let k = knot_times(&p, 100.0);
        let v: Vec<f64> = (0..k.len() - 2)
            .map(|i| p.leg_m(i) / (k[i + 1] - k[i]))
            .collect();
        let (lo, hi) = v
            .iter()
            .fold((f64::MAX, f64::MIN), |(l, h), &x| (l.min(x), h.max(x)));
        // The recorded legs ran 20.4..32.6 m/s.
        assert!(hi - lo < 4.5, "{lo} .. {hi} m/s");
        assert!(lo > 23.0 && hi < 30.0, "{lo} .. {hi} m/s");
    }

    #[test]
    fn the_path_still_goes_through_its_waypoints() {
        let p = noisy_road();
        let k = knot_times(&p, 100.0);
        for (i, w) in p.waypoints.iter().enumerate() {
            let s = sample(&p, k[i], 100.0);
            assert!((s.at[1] - w.at[1]).abs() < 1e-3, "waypoint {i}: {:?}", s.at);
            assert_eq!(s.at[2], w.at[2]);
        }
        // Before the start the first holds, after the end the last.
        assert_eq!(sample(&p, -3.0, 100.0).at, p.waypoints[0].at);
        let last = p.waypoints.len() - 1;
        assert_eq!(sample(&p, 1e6, 100.0).at, p.waypoints[last].at);
        assert_eq!(sample(&p, f64::NAN, 100.0).at, p.waypoints[0].at);
    }

    #[test]
    fn the_smooth_camera_never_goes_back_and_never_dips_between_waypoints() {
        let p = noisy_road();
        let end = knot_times(&p, 100.0)[p.waypoints.len() - 1];
        let mut prev = f32::MIN;
        let mut t = 0.0;
        while t <= end {
            let y = sample(&p, t, 100.0).at[1];
            assert!(y >= prev, "went back at {t}: {y} < {prev}");
            prev = y;
            t += 0.001;
        }
    }

    #[test]
    fn the_speed_has_no_steps_where_the_polyline_has_them() {
        let p = noisy_road();
        let k = knot_times(&p, 100.0);
        let polyline = knot_times_linear(&p);
        // The largest jump in speed across any waypoint.
        let step = |ts: &[f64], smooth: bool| -> f64 {
            (1..ts.len() - 2)
                .map(|i| {
                    // Clear of the central difference's own 8 ms.
                    let e = 0.02;
                    (speed(&p, ts[i] + e, smooth) - speed(&p, ts[i] - e, smooth)).abs()
                })
                .fold(0.0, f64::max)
        };
        let old = step(&polyline, false);
        let new = step(&k, true);
        assert!(old > 6.0, "the polyline steps by {old} m/s");
        assert!(new < 1.0, "the smooth path steps by {new} m/s");
    }

    /// The knot times of the polyline ([`Path::sample`]).
    fn knot_times_linear(p: &Path) -> Vec<f64> {
        let total = p.total_m();
        let mut t = vec![0.0];
        for i in 0..p.waypoints.len() - 1 {
            t.push(t[i] + p.leg_s(i, 100.0, total));
        }
        t
    }

    /// The engine clock steps by the title's frame time: 22..58 ms, whole
    /// milliseconds (BENCH_CLOCK of runs 2418/2420). The camera of each frame
    /// is the path at that clock.
    fn frame_times() -> Vec<f64> {
        let steps = [
            27, 25, 33, 29, 41, 24, 22, 58, 30, 26, 28, 55, 31, 27, 24, 36, 44, 30, 29, 25, 27, 33,
            28, 52, 26, 24, 31, 29, 35, 27,
        ];
        let mut t = 0.0;
        let mut out = vec![0.0];
        for _ in 0..8 {
            for s in steps {
                t += f64::from(s) / 1000.0;
                out.push(t);
            }
        }
        out
    }

    #[test]
    fn frame_to_frame_the_camera_moves_forward_by_speed_times_time() {
        let p = noisy_road();
        let ts: Vec<f64> = frame_times()
            .into_iter()
            .map(|t| t + knot_times(&p, 100.0)[1])
            .collect();
        let end = knot_times(&p, 100.0)[p.waypoints.len() - 1];
        let mut worst_ratio = 0.0f64;
        let mut worst_ratio_old = 0.0f64;
        for w in ts.windows(2).filter(|w| w[1] < end) {
            let dt = w[1] - w[0];
            let new = f64::from(sample(&p, w[1], 100.0).at[1] - sample(&p, w[0], 100.0).at[1]);
            let old = f64::from(p.sample(w[1], 100.0).at[1] - p.sample(w[0], 100.0).at[1]);
            // Forward, never a teleport: under 3 frames of the fastest leg.
            assert!(new > 0.0 && new < 36.0 * 3.0 * dt, "{new} m in {dt} s");
            worst_ratio = worst_ratio.max((new / dt - 27.0).abs());
            worst_ratio_old = worst_ratio_old.max((old / dt - 27.0).abs());
        }
        // Speed seen frame to frame stays near the road's own 27 m/s ...
        assert!(worst_ratio < 4.0, "{worst_ratio} m/s off");
        // ... where the polyline swings by 8 m/s or more.
        assert!(worst_ratio_old > 6.0, "{worst_ratio_old} m/s off (old)");
    }

    #[test]
    fn a_turn_the_short_way_round_wraps_and_is_smooth() {
        let p = Path {
            name: "turn".into(),
            rel: false,
            waypoints: vec![
                wp(0.0, 0.0, 170.0, Some(10.0)),
                wp(0.0, 5.0, 178.0, Some(10.0)),
                wp(0.0, 10.0, -175.0, Some(10.0)),
                wp(0.0, 15.0, -168.0, None),
            ],
        };
        let mut prev = sample(&p, 0.0, 10.0).towards[2];
        let mut t = 0.001;
        while t < 1.5 {
            let yaw = sample(&p, t, 10.0).towards[2];
            let d = short_deg(prev, yaw);
            // 18 degrees over 1.5 s: never more than 0.1 degree a millisecond,
            // and always the same way round.
            assert!(d > 0.0 && d < 0.1, "yaw {prev} -> {yaw} at {t}");
            prev = yaw;
            t += 0.001;
        }
    }

    #[test]
    fn a_leg_of_no_time_holds_the_later_waypoint() {
        let p = Path {
            name: "stop".into(),
            rel: false,
            waypoints: vec![
                wp(0.0, 0.0, 0.0, Some(10.0)),
                wp(0.0, 10.0, 0.0, Some(10.0)),
                // no distance, so no time: the camera turns at once
                wp(0.0, 10.0, 90.0, Some(10.0)),
                wp(0.0, 20.0, 90.0, None),
            ],
        };
        let k = knot_times(&p, 10.0);
        assert!(
            (k[1] - 1.0).abs() < 1e-9 && (k[2] - 1.0).abs() < 1e-9,
            "{k:?}"
        );
        assert!((k[3] - 2.0).abs() < 1e-9, "{k:?}");
        // A zero-time leg: the later waypoint holds from its time on.
        let s = sample(&p, 1.0, 10.0);
        assert_eq!(s.at[1], 10.0);
        assert!((s.towards[2] - 90.0).abs() < 1e-3, "{s:?}");
    }

    #[test]
    fn a_path_of_even_speed_is_not_retimed() {
        let p = Path {
            name: "even".into(),
            rel: false,
            waypoints: vec![
                wp(0.0, 0.0, 0.0, Some(10.0)),
                wp(0.0, 10.0, 0.0, Some(10.0)),
                wp(0.0, 20.0, 0.0, Some(10.0)),
                wp(0.0, 30.0, 0.0, None),
            ],
        };
        let k = knot_times(&p, 3.0);
        for (i, t) in k.iter().enumerate() {
            assert!((t - i as f64).abs() < 1e-9, "{k:?}");
        }
        for i in 0..300 {
            let t = f64::from(i) / 100.0;
            assert!((f64::from(sample(&p, t, 3.0).at[1]) - 10.0 * t).abs() < 1e-3);
        }
    }

    #[test]
    fn a_lap_seam_is_not_flown_before_the_present_thread_opens_it() {
        let open = open_code(0, 0);
        assert!(may_fly(open, 0, 0));
        // The route clock passed into lap 1 first.
        assert!(!may_fly(open, 1, 0));
        assert!(!may_fly(open, 0, 1));
        // Nothing open (a teleport under way, the route over).
        assert!(!may_fly(0, 0, 0));
        assert_ne!(open_code(0, 0), 0);
        assert!(may_fly(open_code(2, 3), 2, 3));
    }

    #[test]
    fn the_camera_is_put_once_a_frame() {
        let mut g = FrameGate::default();
        assert!(g.fresh(Some((100, 5000))));
        // Dozens of script runs in the same frame.
        for _ in 0..50 {
            assert!(!g.fresh(Some((100, 5000))));
        }
        assert!(g.fresh(Some((101, 5027))));
        // The clock moved inside the frame: put again.
        assert!(g.fresh(Some((101, 5030))));
        // No clock (not the title's build): every call.
        assert!(g.fresh(None) && g.fresh(None));
        g.reset();
        assert!(g.fresh(Some((101, 5030))));
    }

    #[test]
    fn a_trailing_picture_camera_does_not_trip_the_re_show() {
        // 40 m/s, a frame of 28 ms is 1.1 m; the picture's camera shows the
        // place put 6 frames ago (a long frame in the pipeline).
        let mut r = Recent::default();
        let places: Vec<[f32; 3]> = (0..30).map(|i| [0.0, i as f32 * 1.12, 10.0]).collect();
        for p in &places {
            r.push(*p);
        }
        let seen = places[places.len() - 1 - 6];
        let latest = places[places.len() - 1];
        let old_off = ((seen[1] - latest[1]).powi(2)).sqrt();
        assert!(old_off > 5.0, "the old check would have fired at {old_off}");
        assert!(r.nearest(seen) < 0.01);
        // A camera that is somewhere else entirely is not shown.
        assert!(r.nearest([300.0, 0.0, 10.0]) > 5.0);
        // None put yet: not near.
        assert!(Recent::default().nearest(seen).is_infinite());
        r.clear();
        assert!(r.nearest(seen).is_infinite());
    }

    #[test]
    fn the_recent_places_are_a_second_of_frames() {
        let mut r = Recent::default();
        for i in 0..200 {
            r.push([i as f32, 0.0, 0.0]);
        }
        assert!(r.nearest([0.0, 0.0, 0.0]) > 100.0);
        assert!(r.nearest([199.0, 0.0, 0.0]) < 0.01);
    }

    /// A camera the title updates once a put shows a step each look; one it
    /// updates 0 and 2 times in turn shows the pattern the filter reads as
    /// motion, and the line counts it.
    #[test]
    fn put_stats_count_a_picture_camera_that_stutters() {
        let mut even = PutStats::default();
        for i in 0..200 {
            let at = [0.0, i as f32 * 1.0, 0.0];
            even.put(at);
            // The picture's camera is the previous put's place.
            even.seen([0.0, (i as f32 - 1.0).max(0.0), 0.0]);
        }
        // (The first look has no put step to compare with yet.)
        assert!(even.seen_same <= 1 && even.seen_big == 0, "{even:?}");
        assert!(even.seen_n >= 190);
        let mut odd = PutStats::default();
        let mut shown = 0.0f32;
        for i in 0..200 {
            odd.put([0.0, i as f32, 0.0]);
            // Not updated, then updated twice.
            if i % 2 == 1 {
                shown = i as f32;
            }
            odd.seen([0.0, shown, 0.0]);
        }
        assert!(odd.seen_same > 20, "{}", odd.seen_same);
        assert!(odd.seen_big > 20, "{}", odd.seen_big);
        let line = odd.take();
        assert!(
            line.contains("seen_same=") && line.contains("seen_big="),
            "{line}"
        );
        // The window starts again; the mean and the look carry over.
        odd.seen([0.0, 199.0, 0.0]);
        assert!(odd.take().contains("seen_n=1 "));
    }

    #[test]
    fn put_stats_see_a_seam_jump_and_not_flight() {
        let mut s = PutStats::default();
        for i in 0..100 {
            s.put([0.0, i as f32 * 1.1, 0.0]);
        }
        assert_eq!(s.jumps, 0);
        // The next lap's first waypoint, 700 m away.
        s.put([0.0, -700.0, 0.0]);
        assert_eq!(s.jumps, 1);
        assert!(s.max_step > 600.0);
        let line = s.take();
        assert!(
            line.contains("jumps=1") && line.contains("puts=101"),
            "{line}"
        );
        // The window starts again; the place carries over.
        s.put([0.0, -698.9, 0.0]);
        assert!(
            s.take()
                .contains("puts=1 cuts=0 dups=0 reshows=0 max_step_m=1.10 jumps=0")
        );
    }

    // ---- camera cut bits (module doc) --------------------------------------

    /// A drive at 30 m/s, a put a frame (0.5 m), the car turning slowly.
    fn drive(i: usize) -> ([f32; 3], [f32; 3]) {
        (
            [0.0, i as f32 * 0.5, 10.0],
            [-4.0, 0.0, 10.0 + i as f32 * 0.05],
        )
    }

    #[test]
    fn steady_flight_is_no_cut() {
        let mut prev = None;
        let mut cuts = 0;
        for i in 0..2000 {
            let (at, towards) = drive(i);
            // The first put of a camera is pending (it was made or its
            // segment opened); all after it are flight.
            if put_cut(true, i == 0, prev, at, towards) {
                cuts += 1;
            }
            prev = Some((at, towards));
        }
        assert_eq!(cuts, 1, "only the first put is a cut");
    }

    #[test]
    fn a_jump_or_a_pending_put_is_a_cut() {
        let (at, towards) = drive(100);
        let prev = Some((at, towards));
        // No put before: the camera is new.
        assert!(is_jump(None, at, towards));
        assert!(put_cut(true, false, None, at, towards));
        // A segment opened (pending), the camera right where it was.
        assert!(put_cut(true, true, prev, at, towards));
        // The next lap's first waypoint, 700 m away.
        assert!(put_cut(true, false, prev, [0.0, -600.0, 10.0], towards));
        // Just under the limit is flight; just over is a jump.
        assert!(!is_jump(prev, [at[0], at[1] + CUT_M - 1.0, at[2]], towards));
        assert!(is_jump(prev, [at[0], at[1] + CUT_M + 1.0, at[2]], towards));
        // A turn over the limit, the short way round the yaw seam.
        assert!(!is_jump(
            prev,
            at,
            [towards[0], towards[1], towards[2] + 20.0]
        ));
        assert!(is_jump(
            prev,
            at,
            [towards[0], towards[1], towards[2] + 90.0]
        ));
        let seam = Some((at, [0.0, 0.0, 179.0]));
        assert!(
            !is_jump(seam, at, [0.0, 0.0, -179.0]),
            "2 degrees across the seam"
        );
        assert!(is_jump(seam, at, [0.0, 0.0, -100.0]));
        // A place or angle that is not a number is no flight.
        assert!(is_jump(prev, [f32::NAN, 0.0, 0.0], towards));
        assert!(is_jump(prev, at, [f32::NAN, 0.0, 0.0]));
    }

    #[test]
    fn with_the_switch_off_every_put_is_a_cut() {
        let mut prev = None;
        for i in 0..100 {
            let (at, towards) = drive(i);
            assert!(put_cut(false, false, prev, at, towards), "put {i}");
            prev = Some((at, towards));
        }
    }

    #[test]
    fn the_cut_count_is_in_the_stats_line() {
        let mut s = PutStats::default();
        s.put([0.0; 3]);
        s.cuts += 1;
        let line = s.take();
        assert!(line.contains("puts=1 cuts=1 "), "{line}");
        // The next window starts at none.
        assert!(s.take().contains("puts=0 cuts=0 "));
    }
}
