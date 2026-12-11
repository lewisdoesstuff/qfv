//! Presented frames written to PNG files, to see what reaches the screen:
//! with `VICTORY_CAPTURE=<folder>`, every frame whose number is a power of
//! two (the frames the log reports) is saved as `frame-<n>.png`, at half
//! size. Creating `capture-now` in that folder captures the next frame
//! too (see [`poll_trigger`]).
//!
//! Release builds (no diagnostics) keep only that: the `capture-now`
//! frame is read back at its present and saved, nothing else (no
//! power-of-two frames, lists, ranges, world pictures, op lines or
//! target dumps), so a timed exe can still show its picture after the
//! measurement (main 11-30; runs 923/933/938 asked and got none).
#![cfg_attr(not(feature = "diagnostics"), allow(dead_code))]

use std::path::PathBuf;

/// The folder frames go to, if capturing.
pub(crate) fn folder() -> Option<&'static PathBuf> {
    static FOLDER: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    FOLDER
        .get_or_init(|| std::env::var_os("VICTORY_CAPTURE").map(PathBuf::from))
        .as_ref()
}

/// Frames listed in `VICTORY_CAPTURE_FRAMES` (comma-separated): saved
/// too, and their draws traced at debug level.
pub(crate) fn listed(n: u64) -> bool {
    static LIST: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let named = LIST
        .get_or_init(|| {
            let list = std::env::var("VICTORY_CAPTURE_FRAMES").unwrap_or_default();
            list.split(',')
                .filter_map(|f| f.trim().parse().ok())
                .collect()
        })
        .contains(&n)
        || TRIGGERED.load(std::sync::atomic::Ordering::Relaxed) == n;
    // `VICTORY_CAPTURE_WORLD`: also the 2nd and the 6th frame after the first
    // one that ran 500 draws or more (a title's first 3D frames: their
    // numbers depend on how long the menus were shown), and the 30th and
    // the 80th (the title opens with a cutscene made in the
    // engine: later shots of it, in case the first is dark by design).
    //
    // `VICTORY_CAPTURE_WORLD_ALSO` (comma-separated): more frames counted
    // from that first one (the title's blue patches show from
    // about the 118th frame on, when the window's model has arrived and
    // the reflections hold values: none of the four above has them).
    static ALSO: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let also = ALSO.get_or_init(|| {
        let list = std::env::var("VICTORY_CAPTURE_WORLD_ALSO").unwrap_or_default();
        list.split(',')
            .filter_map(|f| f.trim().parse().ok())
            .collect()
    });
    let first = WORLD.load(std::sync::atomic::Ordering::Relaxed);
    let after = n.wrapping_sub(first);
    named || first != u64::MAX && ([2, 6, 30, 80].contains(&after) || also.contains(&after))
}

/// The frame a `capture-now` file asked for (0: none).
static TRIGGERED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Inclusive-exclusive `[start, end)` burst window triggered by
/// `VICTORY_BENCH_CAPTURE_BURST` on each benchmark segment start.
static BURST_START: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BURST_END: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Arms a consecutive frame-capture burst `[from_frame, from_frame + count)`.
pub(crate) fn trigger_burst(from_frame: u64, count: u64) {
    if count == 0 || folder().is_none() {
        return;
    }
    BURST_START.store(from_frame, std::sync::atomic::Ordering::Relaxed);
    BURST_END.store(
        from_frame.saturating_add(count),
        std::sync::atomic::Ordering::Release,
    );
}

#[inline]
pub(crate) fn in_burst(n: u64) -> bool {
    let end = BURST_END.load(std::sync::atomic::Ordering::Acquire);
    end != 0 && n < end && n >= BURST_START.load(std::sync::atomic::Ordering::Relaxed)
}

/// At the present of frame `frame`: a file named `capture-now` in the
/// capture folder (which it removes) lists the next frame, as if it were in
/// `VICTORY_CAPTURE_FRAMES`, to capture a scene whose frame number is not
/// known in advance. Looked for every 30th present (one file check, not
/// one a present: release builds poll too).
pub(crate) fn poll_trigger(frame: u64) {
    if !frame.is_multiple_of(30) {
        return;
    }
    let Some(folder) = folder() else { return };
    let trigger = folder.join("capture-now");
    if trigger.exists() && std::fs::remove_file(&trigger).is_ok() {
        TRIGGERED.store(frame + 1, std::sync::atomic::Ordering::Relaxed);
        tracing::info!(frame = frame + 1, "capture-now: capturing the next frame");
    }
}

/// With a capture folder, for the frames [`listed`]: `what` is added to
/// the frame's `frame-<n>-ops.txt`, one line per draw, dispatch, copy or
/// drop in the order recorded (the title records on several threads, so
/// lines of different lists interleave; each names its list). The file
/// says which pass writes which target, to find the pass whose output
/// stays empty.
#[cfg(feature = "diagnostics")]
pub(crate) fn op(list: usize, what: impl FnOnce() -> String) {
    op_listed(list, what);
}

/// [`op`] for the frames [`listed`] and the lines before the world.
#[cfg(feature = "diagnostics")]
fn op_listed(list: usize, what: impl FnOnce() -> String) {
    use std::io::Write;
    let frame = crate::queue::presented() + 1;
    if !listed(frame) {
        // Before the world: the last lines are kept, and written out when
        // it starts (`before-world-ops.txt`): what the title drew just
        // before (the title shows a title card there, whose text
        // did not show).
        if world_on() && WORLD.load(std::sync::atomic::Ordering::Relaxed) == u64::MAX {
            // At most 300 lines of a frame: the world's first frame alone
            // (thousands of operations, recorded before it is known to be
            // the world's) pushed everything before it out.
            static IN_FRAME: std::sync::Mutex<(u64, u32)> = std::sync::Mutex::new((0, 0));
            {
                let mut in_frame = IN_FRAME.lock().unwrap_or_else(|e| e.into_inner());
                if in_frame.0 != frame {
                    *in_frame = (frame, 0);
                }
                in_frame.1 += 1;
                if in_frame.1 > 300 {
                    return;
                }
            }
            let what = what();
            let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
            if ring.len() >= RING_LINES {
                ring.pop_front();
            }
            ring.push_back(format!("frame {frame} list {list:#x} {what}"));
        }
        return;
    }
    let Some(folder) = folder() else {
        return;
    };
    static FILE: std::sync::Mutex<Option<(u64, u64, std::fs::File)>> = std::sync::Mutex::new(None);
    let what = what();
    let mut file = FILE.lock().unwrap_or_else(|e| e.into_inner());
    if file.as_ref().is_none_or(|f| f.0 != frame) {
        let Ok(made) = std::fs::File::create(folder.join(format!("frame-{frame}-ops.txt"))) else {
            return;
        };
        *file = Some((frame, 0, made));
    }
    if let Some((_, n, f)) = file.as_mut() {
        *n += 1;
        let _ = writeln!(f, "{n} list {list:#x} {what}");
    }
}

/// The last lines of [`op`] before the world.
#[cfg(feature = "diagnostics")]
static RING: std::sync::Mutex<std::collections::VecDeque<String>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
#[cfg(feature = "diagnostics")]
const RING_LINES: usize = 6000;

/// Whether `VICTORY_CAPTURE_WORLD` is set.
fn world_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CAPTURE_WORLD").is_some())
}

/// Whether a frame ran 500 draws or more (the world, as a rule).
static BIG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a frame ran 500 draws or more: menus, movies and loading
/// screens are over.
#[cfg(feature = "diagnostics")]
pub(crate) fn world_begun() -> bool {
    BIG.load(std::sync::atomic::Ordering::Relaxed)
}

/// Every how many world frames a picture is saved with
/// `VICTORY_CAPTURE_WORLD` (`VICTORY_CAPTURE_WORLD_EVERY`, 8 unless said).
///
/// A saved frame is read back at once and written as a PNG inside the
/// present: run 225's frame log has every saved frame of the cell at 371 ms
/// against a usual 136 (the present's own copy and show 137 ms instead of
/// 2, and 123 ms more waiting for the card). At every 8th frame that was
/// the regular dip of every test run, and a fifth of its time. A run that
/// measures speed asks for 64 or more.
fn world_every() -> u64 {
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("VICTORY_CAPTURE_WORLD_EVERY")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(8)
    })
}

/// The first frame that ran 500 draws or more (`VICTORY_CAPTURE_WORLD`).
static WORLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// vk's present (main 12-03, user: frame numbers of the world vary by
/// hundreds from run to run): the world's first frame for
/// `VICTORY_CAPTURE_WORLD` and `VICTORY_CAPTURE_WORLD_ALSO`, as
/// the first frame of 500 draws or more.
pub(crate) fn vk_frame_drew(frame: u64, drawn: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let before = LAST.swap(drawn, Relaxed);
    if drawn.saturating_sub(before) < 500 {
        return;
    }
    BIG.store(true, Relaxed);
    if world_on()
        && WORLD
            .compare_exchange(u64::MAX, frame, Relaxed, Relaxed)
            .is_ok()
    {
        tracing::info!(
            frame,
            "vk: the first frame of 500 draws or more (the world): captures count from it"
        );
    }
}

/// Whether frame `n` is saved: in release builds the frame `capture-now`
/// asked for, and those named in `VICTORY_CAPTURE_FRAMES` ([`named`]).
#[cfg(not(feature = "diagnostics"))]
pub(crate) fn wanted(n: u64) -> bool {
    n != 0
        && (TRIGGERED.load(std::sync::atomic::Ordering::Relaxed) == n || in_burst(n) || named(n))
        && folder().is_some()
}

/// Release builds: whether frame `n` is named in `VICTORY_CAPTURE_FRAMES`
/// (its picture is saved; nothing is traced). Unset, as in every run that
/// does not ask, nothing is: one load and an empty list a present. For
/// pictures of a scene the runner's `capture-now` comes too late for (the
/// opening cutscene runs during the settle; run 1054 asked for 116 frames
/// of a release exe and got its one end capture).
#[cfg(not(feature = "diagnostics"))]
fn named(n: u64) -> bool {
    static LIST: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_CAPTURE_FRAMES")
            .unwrap_or_default()
            .split(',')
            .filter_map(|f| f.trim().parse().ok())
            .collect()
    })
    .contains(&n)
}

/// Whether frame `n` is saved.
#[cfg(feature = "diagnostics")]
pub(crate) fn wanted(n: u64) -> bool {
    // Before the world, with `VICTORY_CAPTURE_WORLD`: every 16th frame too
    // (small pictures of menus, loading screens and title cards).
    // `VICTORY_CAPTURE_WORLD_ONLY=1` (main 12-03, vk: each capture there
    // reads back several targets): neither of these timelines, only the
    // frames counted from the world's first ([`listed`]).
    static ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let only =
        *ONLY.get_or_init(|| std::env::var("VICTORY_CAPTURE_WORLD_ONLY").is_ok_and(|v| v == "1"));
    let before_world = world_on()
        && !only
        && n.is_multiple_of(16)
        && WORLD.load(std::sync::atomic::Ordering::Relaxed) == u64::MAX;
    // In the world: every 8th frame's picture, a timeline of the opening
    // cutscene (its shots do not fall on the same frame numbers from run to
    // run, so single frames cannot be compared between runs).
    let first = WORLD.load(std::sync::atomic::Ordering::Relaxed);
    let in_world = world_on()
        && !only
        && first != u64::MAX
        && n > first
        && (n - first).is_multiple_of(world_every());
    folder().is_some()
        && (n.is_power_of_two()
            || listed(n)
            || in_burst(n)
            || before_world
            || in_world
            || in_range(n))
}

/// Whether frame `n` lies in `VICTORY_CAPTURE_RANGE` (`first-last`, both
/// saved): a run of consecutive pictures, as of a movie, without the draw
/// tracing of `VICTORY_CAPTURE_FRAMES`. With `VICTORY_CAPTURE_AFTER` (a
/// shader hash), the range counts from the frame presented when a pipeline
/// with that shader was first bound (a movie's start differs from run to
/// run by a thousand frames).
#[cfg(feature = "diagnostics")]
fn in_range(n: u64) -> bool {
    static RANGE: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    let Some((first, last)) = *RANGE.get_or_init(|| {
        let range = std::env::var("VICTORY_CAPTURE_RANGE").ok()?;
        let (first, last) = range.split_once('-')?;
        Some((first.trim().parse().ok()?, last.trim().parse().ok()?))
    }) else {
        return false;
    };
    let from = if after().is_some() {
        match ANCHOR.load(std::sync::atomic::Ordering::Relaxed) {
            u64::MAX => return false,
            at => at,
        }
    } else {
        0
    };
    (from + first..=from + last).contains(&n)
}

#[cfg(not(feature = "diagnostics"))]
fn in_range(_: u64) -> bool {
    false
}

#[cfg(feature = "diagnostics")]
fn after() -> Option<&'static str> {
    static AFTER: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    AFTER
        .get_or_init(|| std::env::var("VICTORY_CAPTURE_AFTER").ok())
        .as_deref()
}

/// The frame `VICTORY_CAPTURE_AFTER`'s shader was first bound in.
#[cfg(feature = "diagnostics")]
static ANCHOR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// A pipeline with a shader of `hash` is bound for the first time.
#[cfg(feature = "diagnostics")]
pub(crate) fn first_bound(hash: &dyn std::fmt::Display) {
    use std::sync::atomic::Ordering::Relaxed;
    if after().is_some_and(|a| a == hash.to_string())
        && ANCHOR
            .compare_exchange(u64::MAX, crate::queue::presented(), Relaxed, Relaxed)
            .is_ok()
    {
        tracing::info!(
            frame = crate::queue::presented(),
            "VICTORY_CAPTURE_AFTER: the shader is bound; VICTORY_CAPTURE_RANGE counts from here"
        );
    }
}

/// Saves 8-bit RGBA or BGRA rows (`pitch` bytes apart) as frame `n`.
pub(crate) fn save(n: u64, width: u32, height: u32, pitch: usize, bgra: bool, rows: &[u8]) {
    save_as(&format!("frame-{n}"), width, height, pitch, bgra, rows);
}

/// Saves 8-bit RGBA or BGRA rows as `<name>.png`, at half size.
pub(crate) fn save_as(name: &str, width: u32, height: u32, pitch: usize, bgra: bool, rows: &[u8]) {
    let Some(folder) = folder() else { return };
    let (w, h) = ((width / 2).max(1), (height / 2).max(1));
    // Filter byte 0 per row, then RGB of every other pixel of every other row.
    let mut raw = Vec::with_capacity((w as usize * 3 + 1) * h as usize);
    for y in 0..h as usize {
        raw.push(0);
        let row = &rows[(2 * y).min(height as usize - 1) * pitch..];
        for x in 0..w as usize {
            let p = &row[(2 * x).min(width as usize - 1) * 4..][..3];
            if bgra {
                raw.extend([p[2], p[1], p[0]]);
            } else {
                raw.extend_from_slice(p);
            }
        }
    }
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend(w.to_be_bytes());
    header.extend(h.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]); // 8-bit RGB
    chunk(&mut png, b"IHDR", &header);
    let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (idat, rc) = zlib_rs::compress_slice(&mut compressed, &raw, zlib_rs::DeflateConfig::new(3));
    debug_assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    chunk(&mut png, b"IDAT", idat);
    chunk(&mut png, b"IEND", &[]);
    let path = folder.join(format!("{name}.png"));
    match std::fs::write(&path, png) {
        Ok(()) => tracing::info!(path = %path.display(), "frame saved"),
        Err(e) => tracing::warn!(error = %e, path = %path.display(), "frame not saved"),
    }
}

/// A PNG of `w` by `h` 8-bit RGB pixels; `raw` is its rows, each after a
/// filter byte 0 (for `crate::shot`, whose pictures have names and sizes
/// of their own).
pub(crate) fn png_rgb(w: u32, h: u32, raw: &[u8]) -> Vec<u8> {
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend(w.to_be_bytes());
    header.extend(h.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]); // 8-bit RGB
    chunk(&mut png, b"IHDR", &header);
    let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (idat, rc) = zlib_rs::compress_slice(&mut compressed, raw, zlib_rs::DeflateConfig::new(3));
    debug_assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    chunk(&mut png, b"IDAT", idat);
    chunk(&mut png, b"IEND", &[]);
    png
}

fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend((data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend(kind);
    png.extend(data);
    let crc = crc32(&png[start..]);
    png.extend(crc.to_be_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    #[test]
    fn crc_matches_the_png_check_value() {
        assert_eq!(super::crc32(b"IEND"), 0xae42_6082);
    }
}
