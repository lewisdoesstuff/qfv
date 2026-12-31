//! DLSS Ray Reconstruction (`VICTORY_DLSS_RR=1`, Wave C): what the CPU
//! keeps between the passes that feed it. The title's camera, read from its
//! reflections' constant buffer ([`RrView`]); the G-buffer copies and hit
//! snapshots noted as they are recorded (`vklist::rr`), with the generation
//! of their size and format; and the gate each upscaling passes before it
//! is evaluated by RR instead of SR ([`gate`]).
//!
//! The card picks the freshest copy itself (`victory_vk::list::rr_guides`,
//! the stamps): lists from the title's threads record in another order
//! than they run. The CPU only stops RR from running for long stretches
//! without guides or a camera, and then (after [`GIVE_UP_AFTER`] misses in a
//! row) stops asking for [`PAUSE`] upscalings, saying why once.
//!
//! The view block's layout, its checks and the guides' decoding are ported
//! from tequila (`recompdev/tequila`, GPL-3.0-or-later; `f53c546`,
//! `544dc3b`, `531b151`: `rr.rs` `View::of_constants`, `rr/gbuffer.rs`) and
//! vodka (`skuza-oss/vodka`, GPL-3.0; `779af6e`, `08aa0a4`, `8c65543`: the
//! same lineage). Both drive NGX directly; the Streamline plumbing is ours.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use super::abi::Float4x4;
use super::{Upscale, plan};

/// Words of the title's view block (table 1 + 152 dwords of the reflections'
/// resolve, `71883e40620a567a`).
pub const VIEW_WORDS: usize = 120;
/// The reflections' resolve program (its hash prefix).
pub const REFLECTIONS: &str = "71883e40620a567a";
/// The drawn raw-reflection trace programs (used to read the camera when
/// Beer RR skips `71883e40620a567a`; Bedrock `rrraw.rs`, GPL-3.0-or-later).
pub const RAW_TRACE_VERTEX: &str = "66d484832187660b";
pub const RAW_TRACE_PIXELS: [&str; 2] = ["b0b1393933688a5a", "791a92afb55bdaf6"];
/// The raw trace camera view block: graphics root table 1, 96 dwords in.
pub const RAW_TRACE_VIEW_TABLE: usize = 1;
pub const RAW_TRACE_VIEW_DWORDS: u64 = 96;
/// The raw trace specular hit-distance SRV (`R32_SFLOAT`, full render res,
/// written by `CS_RayPrePass_Opaque` and bound at graphics root table 1 + 56
/// dwords on `791a92afb55bdaf6` / `b0b1393933688a5a` — same slot as
/// `CS_SpatialFilter_Std` `63381c3250b287fa`).
pub const RAW_TRACE_HIT_TABLE: usize = 1;
pub const RAW_TRACE_HIT_DWORDS: u64 = 56;
/// The view block: compute root table 1, this many dwords in.
pub const VIEW_TABLE: usize = 1;
pub const VIEW_DWORDS: u64 = 152;
/// The hit-distance SRV: table 1, 16 dwords in.
pub const HIT_TABLE: usize = 1;
pub const HIT_DWORDS: u64 = 16;
/// The active region `[w, h]` (f32): table 0, 1032 dwords in.
pub const ACTIVE_TABLE: usize = 0;
pub const ACTIVE_DWORDS: u64 = 1032;
/// The G-buffer pass's colour formats (DXGI view formats): RT0 sRGB albedo,
/// RT1 gloss + normal, RT2 specular, RT3..5 unused here.
pub const GBUFFER_FORMATS: [u32; 6] = [29, 28, 28, 28, 34, 28];
/// Misses in a row before RR stops asking, and for how many upscalings.
pub const GIVE_UP_AFTER: u32 = 30;
pub const PAUSE: u64 = 600;

/// The title's camera for one frame: its view-to-world rotation (rows
/// right, up, back, in the world), position (metres) and projection scales.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RrView {
    pub vtw: [[f32; 3]; 3],
    pub pos: [f32; 3],
    /// `sx`, `sy`: the projection's x and y scales.
    pub scale: [f32; 2],
    /// The frame it was read in (`crate::frame::current`).
    pub frame: u64,
}

impl RrView {
    /// The view of the title's 120-word block, or why it is refused:
    /// words 0..15 the world-to-view rotation `R` (row-vector form, row 3
    /// and column 3 `[0,0,0,1]`), 16..31 the projection (`w16` = sx, `w21` =
    /// sy), 32..47 `Rᵀ` (rows right, up, back), 48..50 `-pos` (negated world
    /// position, matching `BENCH_HOLD view_from` and tequila `rr.rs`
    /// `View::of`). Every word used must be finite, `R`'s rows orthonormal
    /// (1e-3), block 32 its transpose (1e-3), the scales above 0 and the
    /// position within 1e6 m.
    pub fn of_constants(w: &[u32]) -> Result<RrView, &'static str> {
        if w.len() < 51 {
            return Err("the view block is short");
        }
        let f = |i: usize| f32::from_bits(w[i]);
        if (0..51).any(|i| !f(i).is_finite()) {
            return Err("a word of the view block is not finite");
        }
        let r = |row: usize, col: usize| f(row * 4 + col);
        let t = |row: usize, col: usize| f(32 + row * 4 + col);
        for k in 0..3 {
            if (r(3, k)).abs() > 1e-3 || (r(k, 3)).abs() > 1e-3 {
                return Err("the view rotation has a translation");
            }
        }
        if (r(3, 3) - 1.0).abs() > 1e-3 {
            return Err("the view rotation's corner is not 1");
        }
        for i in 0..3 {
            for j in i..3 {
                let dot: f32 = (0..3).map(|k| r(i, k) * r(j, k)).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                if (dot - want).abs() > 1e-3 {
                    return Err("the view rotation is not orthonormal");
                }
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                if (t(i, j) - r(j, i)).abs() > 1e-3 {
                    return Err("the view-to-world block is not the rotation's transpose");
                }
            }
        }
        let scale = [f(16), f(21)];
        if !(scale[0] > 0.0 && scale[1] > 0.0) {
            return Err("a projection scale is not above 0");
        }
        let pos = [-f(48), -f(49), -f(50)];
        if pos.iter().map(|p| p * p).sum::<f32>().sqrt() >= 1e6 {
            return Err("the camera is too far out");
        }
        Ok(RrView {
            vtw: std::array::from_fn(|i| std::array::from_fn(|j| t(i, j))),
            pos,
            scale,
            frame: 0,
        })
    }

    /// `worldToCameraView`, row-vector form (`[p, 1]·WTV` = the view-space
    /// point): the upper 3×3 is `vtwᵀ`, row 3 is `−pos·vtwᵀ`.
    pub fn world_to_view(&self) -> Float4x4 {
        let v = &self.vtw;
        let mut m = [[0.0f32; 4]; 4];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] = v[j][i];
            }
        }
        for j in 0..3 {
            m[3][j] = -(self.pos[0] * v[j][0] + self.pos[1] * v[j][1] + self.pos[2] * v[j][2]);
        }
        m[3][3] = 1.0;
        m
    }

    /// `cameraViewToWorld`: rows right, up, back, `[pos, 1]`.
    pub fn view_to_world(&self) -> Float4x4 {
        let v = &self.vtw;
        [
            [v[0][0], v[0][1], v[0][2], 0.0],
            [v[1][0], v[1][1], v[1][2], 0.0],
            [v[2][0], v[2][1], v[2][2], 0.0],
            [self.pos[0], self.pos[1], self.pos[2], 1.0],
        ]
    }
}

/// A G-buffer copy recorded (`vklist::rr`): its number, the set it went
/// into, the size, whether RT0 is sRGB, the frame and the generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GbNote {
    pub k: u32,
    pub set: u32,
    pub extent: [u32; 2],
    pub srgb: bool,
    pub frame: u64,
    pub generation: u32,
}

/// A hit-distance snapshot recorded: its number, slot, active region,
/// frame and generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HitNote {
    pub h: u32,
    pub slot: u32,
    pub active: [u32; 2],
    pub frame: u64,
    pub generation: u32,
}

#[derive(Default)]
struct Notes {
    gb: Option<GbNote>,
    gb_key: Option<([u32; 2], bool)>,
    gb_gen: u32,
    hit: Option<HitNote>,
    hit_key: Option<(i32, [u32; 2], [u32; 2])>,
    hit_gen: u32,
    view: Option<RrView>,
    /// The render size the last upscaling named.
    render: Option<[u32; 2]>,
}

static NOTES: Mutex<Notes> = Mutex::new(Notes {
    gb: None,
    gb_key: None,
    gb_gen: 0,
    hit: None,
    hit_key: None,
    hit_gen: 0,
    view: None,
    render: None,
});

fn notes() -> std::sync::MutexGuard<'static, Notes> {
    NOTES.lock().unwrap_or_else(|e| e.into_inner())
}

static COPIES: AtomicU32 = AtomicU32::new(0);
static HITS: AtomicU32 = AtomicU32::new(0);
static EVALS: AtomicU32 = AtomicU32::new(0);
/// Last frame on which the Beer RR drawn raw-reflection trace ran (`u64::MAX`: never).
static RAW_TRACE_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

/// Records that Beer RR's drawn raw-reflection trace ran on `frame`.
pub fn note_raw_trace(frame: u64) {
    RAW_TRACE_FRAME.store(frame, Relaxed);
}

/// Whether Beer RR's drawn raw-reflection trace ran within the last 2 frames.
pub fn raw_trace_recent(frame: u64) -> bool {
    let last = RAW_TRACE_FRAME.load(Relaxed);
    last != u64::MAX && frame.saturating_sub(last) <= 2
}

/// A counter's next number, never 0 (0 is "never" in the stamps).
fn next(c: &AtomicU32) -> u32 {
    loop {
        let v = c.fetch_add(1, Relaxed).wrapping_add(1);
        if v != 0 {
            return v;
        }
    }
}

/// The next G-buffer copy's number (its set is the frame's parity).
pub fn next_copy() -> u32 {
    next(&COPIES)
}

/// The next hit snapshot's number (its slot is `h & 1`).
pub fn next_hit() -> u32 {
    next(&HITS)
}

/// The next RR evaluation's number.
pub fn next_eval() -> u32 {
    next(&EVALS)
}

/// A generation (16 bits; the shader compares the low or high half).
fn bump(generation: &mut u32) -> u32 {
    *generation = (*generation + 1) & 0xffff;
    *generation
}

/// The G-buffer copies' generation for copies of `extent` and `srgb`
/// (bumped when either changes: older copies then never match).
pub fn gb_gen(extent: [u32; 2], srgb: bool) -> u32 {
    let mut n = notes();
    if n.gb_key != Some((extent, srgb)) {
        n.gb_key = Some((extent, srgb));
        bump(&mut n.gb_gen);
    }
    n.gb_gen
}

/// The hit snapshots' generation for snapshots of `format`, `extent` and
/// the active region `active`.
pub fn hit_gen(format: i32, extent: [u32; 2], active: [u32; 2]) -> u32 {
    let mut n = notes();
    if n.hit_key != Some((format, extent, active)) {
        n.hit_key = Some((format, extent, active));
        bump(&mut n.hit_gen);
    }
    n.hit_gen
}

pub fn note_copy(c: GbNote) {
    notes().gb = Some(c);
}

pub fn note_hit(h: HitNote) {
    notes().hit = Some(h);
}

/// The camera read at the reflections' dispatch of frame `view.frame`.
pub fn publish_view(view: RrView) {
    notes().view = Some(view);
}

/// The render size the last upscaling named.
pub fn render_size() -> Option<[u32; 2]> {
    notes().render
}

/// Whether a 6-target pass of `extent` can be the scene's G-buffer: the
/// render size the last upscaling named, or any before the first.
pub fn size_plausible(extent: [u32; 2]) -> bool {
    notes().render.is_none_or(|r| r == extent)
}

/// Why an upscaling was not evaluated by RR (the give-up line counts them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Miss {
    NotHdr = 0,
    NoCopy,
    OldCopy,
    CopySize,
    NoView,
    OldView,
}

const MISSES: usize = 6;
const MISS_NAMES: [&str; MISSES] = [
    "colour not HDR",
    "no G-buffer copy",
    "G-buffer copy too old",
    "G-buffer copy of another size",
    "no camera",
    "camera too old",
];

/// What an RR evaluation is given: the G-buffer copy and the hit snapshot
/// noted last (the card picks between the double-buffered ones), their
/// generations, and the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RrInputs {
    pub gb: GbNote,
    pub hit: Option<HitNote>,
    pub hit_gen: u32,
    pub view: RrView,
}

/// The checks of §4.6 at frame `frame`: HDR colour, a G-buffer copy of the
/// render size and the current generation noted in `[frame − 2, frame]`,
/// a camera of `[frame − 1, frame]`.
pub fn check(up: &Upscale, frame: u64) -> Result<RrInputs, Miss> {
    let mut n = notes();
    n.render = Some(up.camera.render);
    if up.camera.flags & plan::FFX_HIGH_DYNAMIC_RANGE == 0 {
        return Err(Miss::NotHdr);
    }
    let gb = n.gb.ok_or(Miss::NoCopy)?;
    if frame.saturating_sub(gb.frame) > 2 {
        return Err(Miss::OldCopy);
    }
    if gb.extent != up.camera.render
        || n.gb_key.map(|k| k.0) != Some(gb.extent)
        || gb.generation != n.gb_gen
    {
        return Err(Miss::CopySize);
    }
    let view = n.view.ok_or(Miss::NoView)?;
    if frame.saturating_sub(view.frame) > 1 {
        return Err(Miss::OldView);
    }
    Ok(RrInputs {
        gb,
        hit: n.hit.filter(|h| h.generation == n.hit_gen),
        hit_gen: n.hit_gen,
        view,
    })
}

/// The give-up counter: misses in a row, misses by reason, and the
/// upscaling count until which RR is not asked.
#[derive(Default)]
struct Gate {
    in_row: u32,
    by_reason: [u64; MISSES],
    upscalings: u64,
    paused_until: u64,
}

static GATE: Mutex<Gate> = Mutex::new(Gate {
    in_row: 0,
    by_reason: [0; MISSES],
    upscalings: 0,
    paused_until: 0,
});

/// What the gate decided for one upscaling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gated {
    Rr(RrInputs),
    /// SR runs: this miss (counted).
    Sr(Miss),
    /// SR runs: RR is paused after too many misses.
    Paused,
}

/// [`check`] with the give-up: after [`GIVE_UP_AFTER`] misses in a row one
/// line with the reasons counted, then RR is not asked for [`PAUSE`]
/// upscalings, then tried again (loads and cut-scenes change the passes).
pub fn gate(up: &Upscale, frame: u64) -> Gated {
    let mut g = GATE.lock().unwrap_or_else(|e| e.into_inner());
    g.upscalings += 1;
    if g.upscalings < g.paused_until {
        // Keep the render size current for the G-buffer match.
        notes().render = Some(up.camera.render);
        return Gated::Paused;
    }
    match check(up, frame) {
        Ok(i) => {
            g.in_row = 0;
            Gated::Rr(i)
        }
        Err(m) => {
            g.in_row += 1;
            g.by_reason[m as usize] += 1;
            MISSED[m as usize].fetch_add(1, Relaxed);
            if g.in_row >= GIVE_UP_AFTER {
                let reasons: Vec<String> = MISS_NAMES
                    .iter()
                    .zip(g.by_reason)
                    .filter(|(_, c)| *c > 0)
                    .map(|(name, c)| format!("{name}: {c}"))
                    .collect();
                tracing::warn!(
                    misses = g.in_row,
                    pause = PAUSE,
                    reasons = %reasons.join(", "),
                    "DLSS RR: no guides or camera for {GIVE_UP_AFTER} upscalings in a row; SR runs, RR is asked again after {PAUSE}"
                );
                g.in_row = 0;
                g.by_reason = [0; MISSES];
                g.paused_until = g.upscalings + PAUSE;
            }
            Gated::Sr(m)
        }
    }
}

/// The queues the three parts ran on (`QueueKind` as a number + 1; 0 not
/// seen yet): G-buffer copy, hit snapshot, evaluation. Said once when all
/// three were seen.
static QUEUES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub const Q_GBUFFER: usize = 0;
pub const Q_HIT: usize = 1;
pub const Q_EVAL: usize = 2;

/// Part `part` was recorded on a list of queue `queue` (0 graphics, 1
/// compute, 2 transfer); `apart` is whether compute has a family of its
/// own. The first time all three are known, one line says whether they share
/// a queue (the stamps assume the title orders them).
pub fn note_queue(part: usize, queue: u32, apart: bool) {
    if QUEUES[part].swap(u64::from(queue) + 1, Relaxed) != 0 {
        return;
    }
    let q: Vec<u64> = QUEUES.iter().map(|q| q.load(Relaxed)).collect();
    if q.contains(&0) {
        return;
    }
    let name = |v: u64| match v {
        1 => "graphics",
        2 if apart => "compute (its own family)",
        2 => "compute (the graphics queue)",
        _ => "transfer",
    };
    let one = q.iter().all(|&v| v == q[0]) || (!apart && q.iter().all(|&v| v <= 2));
    tracing::info!(
        gbuffer = name(q[0]),
        reflections = name(q[1]),
        upscale = name(q[2]),
        same_queue = one,
        "DLSS RR: the G-buffer copy, hit snapshot and evaluation run on these queues (images and stamps are shared over the queue families)"
    );
}

/// The RR counters of the card (fresh, held, stale guides; hit fresh,
/// none), from the state buffer, every 10 s.
/// Upscalings left to SR by the gate, by reason, since the start.
static MISSED: [AtomicU64; MISSES] = [const { AtomicU64::new(0) }; MISSES];

/// [`MISSED`] as `name: count` for the ones seen.
fn missed() -> String {
    let seen: Vec<String> = MISS_NAMES
        .iter()
        .zip(&MISSED)
        .map(|(name, c)| (name, c.load(Relaxed)))
        .filter(|(_, c)| *c > 0)
        .map(|(name, c)| format!("{name}: {c}"))
        .collect();
    if seen.is_empty() {
        "none".to_owned()
    } else {
        seen.join(", ")
    }
}

pub fn say_counters(c: [u32; 5]) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut l = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    match *l {
        Some(t) if now.duration_since(t) < std::time::Duration::from_secs(10) => {}
        _ => {
            *l = Some(now);
            tracing::info!(
                fresh = c[0],
                held = c[1],
                stale = c[2],
                hit_fresh = c[3],
                hit_none = c[4],
                evaluations = EVALS.load(Relaxed),
                copies = COPIES.load(Relaxed),
                snapshots = HITS.load(Relaxed),
                sr_fallbacks = %missed(),
                "DLSS RR: guides fresh/held/stale and hit fresh/none (card counters since the start)"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic view block: R from yaw about z, row-vector form; Rᵀ at
    /// 32; scales; position.
    fn block(yaw: f32, pos: [f32; 3]) -> Vec<u32> {
        let (s, c) = yaw.sin_cos();
        // view-to-world rows: right, up, back.
        let vtw = [[c, s, 0.0], [0.0, 0.0, 1.0], [s, -c, 0.0]];
        let mut w = vec![0f32; VIEW_WORDS];
        for i in 0..3 {
            for j in 0..3 {
                w[i * 4 + j] = vtw[j][i];
                w[32 + i * 4 + j] = vtw[i][j];
            }
        }
        w[15] = 1.0;
        w[47] = 1.0;
        w[16] = 1.3;
        w[21] = 2.3;
        w[48..51].copy_from_slice(&pos.map(|v| -v));
        w.into_iter().map(f32::to_bits).collect()
    }

    #[test]
    fn rr_view_accepts_the_block_and_rejects_bad_ones() {
        let good = block(0.6, [10.0, -4.0, 2.0]);
        let v = RrView::of_constants(&good).unwrap();
        assert_eq!(v.scale, [1.3, 2.3]);
        assert_eq!(v.pos, [10.0, -4.0, 2.0]);
        assert!((v.vtw[1][2] - 1.0).abs() < 1e-6);
        // world_to_view of the camera's own position is the origin.
        let m = v.world_to_view();
        let o: Vec<f32> = (0..3)
            .map(|c| (0..3).map(|k| v.pos[k] * m[k][c]).sum::<f32>() + m[3][c])
            .collect();
        assert!(o.iter().all(|x| x.abs() < 1e-5), "{o:?}");
        assert_eq!(v.view_to_world()[3], [10.0, -4.0, 2.0, 1.0]);

        let mut bad = good.clone();
        bad[0] = 2f32.to_bits();
        assert_eq!(
            RrView::of_constants(&bad),
            Err("the view rotation is not orthonormal")
        );
        let mut bad = good.clone();
        bad[33] = (f32::from_bits(bad[33]) + 0.1).to_bits();
        assert_eq!(
            RrView::of_constants(&bad),
            Err("the view-to-world block is not the rotation's transpose")
        );
        let mut bad = good.clone();
        bad[5] = f32::NAN.to_bits();
        assert_eq!(
            RrView::of_constants(&bad),
            Err("a word of the view block is not finite")
        );
        let mut bad = good.clone();
        bad[21] = 0f32.to_bits();
        assert_eq!(
            RrView::of_constants(&bad),
            Err("a projection scale is not above 0")
        );
        let mut bad = good.clone();
        bad[12] = 5f32.to_bits();
        assert_eq!(
            RrView::of_constants(&bad),
            Err("the view rotation has a translation")
        );
        let mut far = good.clone();
        far[48] = 2e6f32.to_bits();
        assert_eq!(RrView::of_constants(&far), Err("the camera is too far out"));
        assert!(RrView::of_constants(&good[..40]).is_err());
        // Words past 51 are not looked at.
        let mut tail = good;
        tail[100] = f32::NAN.to_bits();
        assert!(RrView::of_constants(&tail).is_ok());
    }

    fn up(render: [u32; 2], flags: u32) -> Upscale {
        Upscale {
            context: 0,
            list: 0,
            resources: [(0, 0); 7],
            camera: plan::Camera {
                jitter: [0.0; 2],
                motion_scale: [1.0; 2],
                render,
                output: [render[0] * 3 / 2, render[1] * 3 / 2],
                near: 0.1,
                far: 1000.0,
                fov_y: 1.0,
                reset: false,
                flags,
            },
            pre_exposure: 1.0,
            frame_ms: 16.0,
            view_space_to_meters: 1.0,
        }
    }

    /// The gate's windows, sizes and generations, then the give-up and
    /// its pause (one test: the notes are process-wide).
    #[test]
    fn rr_gate_windows_generations_and_give_up() {
        let hdr = plan::FFX_HIGH_DYNAMIC_RANGE;
        let render = [64, 32];
        assert_eq!(check(&up(render, 0), 10), Err(Miss::NotHdr));
        assert_eq!(check(&up(render, hdr), 10), Err(Miss::NoCopy));
        assert!(size_plausible(render) && !size_plausible([32, 16]));
        let generation = gb_gen(render, true);
        assert_eq!(
            gb_gen(render, true),
            generation,
            "same key, same generation"
        );
        note_copy(GbNote {
            k: next_copy(),
            set: 1,
            extent: render,
            srgb: true,
            frame: 7,
            generation,
        });
        assert_eq!(check(&up(render, hdr), 10), Err(Miss::OldCopy));
        assert_eq!(check(&up(render, hdr), 9), Err(Miss::NoView));
        publish_view(RrView {
            frame: 7,
            ..RrView::of_constants(&block(0.1, [0.0; 3])).unwrap()
        });
        assert_eq!(check(&up(render, hdr), 9), Err(Miss::OldView));
        let ok = check(&up(render, hdr), 8).unwrap();
        assert_eq!(ok.gb.extent, render);
        assert!(ok.hit.is_none());
        // Another render size: the copy is of the wrong size.
        assert_eq!(check(&up([66, 32], hdr), 8), Err(Miss::CopySize));
        // A new generation (sRGB changed) leaves the old copy behind.
        let g2 = gb_gen(render, false);
        assert_ne!(g2, generation);
        assert_eq!(check(&up(render, hdr), 8), Err(Miss::CopySize));
        // Hit snapshots of the current generation only.
        let hg = hit_gen(97, [32, 16], [30, 16]);
        note_hit(HitNote {
            h: next_hit(),
            slot: 0,
            active: [30, 16],
            frame: 8,
            generation: hg,
        });
        note_copy(GbNote {
            k: next_copy(),
            set: 0,
            extent: render,
            srgb: false,
            frame: 8,
            generation: g2,
        });
        assert_eq!(
            check(&up(render, hdr), 8)
                .unwrap()
                .hit
                .map(|h| h.generation),
            Some(hg)
        );
        hit_gen(97, [32, 16], [28, 16]);
        assert_eq!(check(&up(render, hdr), 8).unwrap().hit, None);
        // Give-up: 30 misses in a row, then paused for 600 upscalings.
        for i in 0..GIVE_UP_AFTER {
            assert!(
                matches!(gate(&up(render, 0), 8), Gated::Sr(Miss::NotHdr)),
                "miss {i}"
            );
        }
        assert_eq!(gate(&up(render, hdr), 8), Gated::Paused);
        for _ in 0..PAUSE - 2 {
            assert_eq!(gate(&up(render, hdr), 8), Gated::Paused);
        }
        assert!(matches!(gate(&up(render, hdr), 8), Gated::Rr(_)));
        // The counters never hand out 0.
        COPIES.store(u32::MAX, Relaxed);
        assert_eq!(next_copy(), 1);
    }
}
