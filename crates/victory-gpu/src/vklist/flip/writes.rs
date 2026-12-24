//! What was drawn, cleared and copied into each texture, for the picture log
//! and for whoever asks whether the card wrote a texture.

use super::*;

// ---- the present ------------------------------------------------------

// PresentX on a title queue (`graphics`: the direct queue), frame `frame`
// (1-based, `FRAMES`), showing `resource`, plane 0's first. Called by
// `queue::present_now` on a vk queue, after the frame count and before the
// after-present hooks. Never blocks without a limit: `Backend::present`
// skips a flip whose waits run out, and the capture's read-back waits 10 s
// at most (only on a captured frame).
// ---- what the presented texture was given (run 1116: a black picture) ----

/// A colour target as the diagnostics count it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Target {
    /// `VkTexture::id`.
    pub(crate) id: u64,
    /// The title's resource object.
    pub(crate) resource: usize,
    /// Its title memory.
    pub(crate) address: u64,
    pub(crate) extent: (u32, u32),
    pub(crate) dxgi: u32,
}

/// Per texture (`TextureId`): the target (`None` if only copied into),
/// draws into it, clears of it, copies into it, and the frame each kind was
/// last recorded in (the alias watch, `vk_tex/alias_watch.rs`).
pub(super) type Writes = std::collections::HashMap<u64, (Option<Target>, [u64; 3], [u64; 3])>;
static WRITES: Mutex<Option<Writes>> = Mutex::new(None);

pub(super) fn writes() -> MutexGuard<'static, Option<Writes>> {
    WRITES.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn note(id: u64, t: Option<&Target>, which: usize) {
    if !crate::vk_tex::alias_watch::on() {
        return;
    }
    let frame = crate::frame::current();
    let mut w = writes();
    let e = w
        .get_or_insert_with(Default::default)
        .entry(id)
        .or_insert((None, [0; 3], [0; 3]));
    if e.0.is_none() {
        e.0 = t.copied();
    }
    e.1[which] += 1;
    e.2[which] = frame;
}

/// The alias watch's view of texture `id`: its target (title address,
/// extent, format; `None` if only copied into), the draws, clears and copies
/// recorded, and the frame each kind was last recorded in (0: never).
pub(crate) fn writes_detail(id: u64) -> Option<(Option<Target>, [u64; 3], [u64; 3])> {
    writes().as_ref().and_then(|m| m.get(&id)).copied()
}

/// The draws into, clears of and copies into texture `id` recorded so far
/// (unordered-access writes are not counted).
pub(crate) fn writes_of(id: u64) -> [u64; 3] {
    // Only `note` fills the map, and only with the alias watch on: with it
    // off the answer is always none, with no lock (vk-tex-hook-round2: the
    // walk asks for every texture it visits, on every pool thread).
    if !crate::vk_tex::alias_watch::on() {
        return [0; 3];
    }
    writes()
        .as_ref()
        .and_then(|m| m.get(&id))
        .map_or([0; 3], |e| e.1)
}

/// The textures the last presents showed (`VkTexture::id`; 0: none yet). A
/// swap chain alternates its buffers (run 1133: ids 1 and 2), so the last
/// three are kept, not only the last (r1p: a draw into the buffer this frame
/// presents was missed when only the previous present's was kept).
static PRESENTED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(super) fn note_presented(id: u64) {
    if PRESENTED.iter().any(|p| p.load(Relaxed) == id) {
        return;
    }
    PRESENTED[2].store(PRESENTED[1].load(Relaxed), Relaxed);
    PRESENTED[1].store(PRESENTED[0].load(Relaxed), Relaxed);
    PRESENTED[0].store(id, Relaxed);
}

pub(super) fn was_presented(id: u64) -> bool {
    id != 0 && PRESENTED.iter().any(|p| p.load(Relaxed) == id)
}

/// `(frame, draws logged, dispatches logged)` of the r1l picture log.
static TABLE_LOG: Mutex<(u64, u32, u32)> = Mutex::new((0, 0, 0));

/// Whether the r1l picture log takes this one: a capture frame
/// (`crate::capture::wanted`), at most 24 draws and 24 dispatches a frame.
fn table_log_takes(dispatch: bool) -> bool {
    let frame = crate::frame::current();
    if !crate::capture::wanted(frame) {
        return false;
    }
    let mut g = TABLE_LOG.lock().unwrap_or_else(|e| e.into_inner());
    if g.0 != frame {
        *g = (frame, 0, 0);
    }
    let n = if dispatch { &mut g.2 } else { &mut g.1 };
    *n += 1;
    *n <= 24
}

/// A draw into `targets`: logged by the r1l picture log if one of them is
/// the texture the last present showed (24 a frame), or (r1n, run 1128: the
/// scene target t1703 was black) any other draw (another 24 a frame).
/// Main 12-13 (run 2242: the G-buffer t2198/t2200-t2203 is exact zero on
/// the wet shoreline): any draw into a texture named in
/// `VICTORY_VK_WRITERS_OF` (engine texture ids, comma separated) is logged
/// too, with its shaders and tables (the first 512 a capture frame).
pub(crate) fn draw_log_wanted(targets: &[Target]) -> bool {
    let watched = writers_of();
    if !watched.is_empty() && targets.iter().any(|t| watched.contains(&t.id)) {
        return writers_log_takes();
    }
    if targets.iter().any(|t| was_presented(t.id)) {
        return table_log_takes(false);
    }
    other_draw_log_takes()
}

/// The texture ids of `VICTORY_VK_WRITERS_OF` (none when unset).
fn writers_of() -> &'static [u64] {
    static W: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    W.get_or_init(|| {
        std::env::var("VICTORY_VK_WRITERS_OF")
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_default()
    })
}

/// `(frame, draws logged)` of the `VICTORY_VK_WRITERS_OF` log.
static WRITER_DRAWS: Mutex<(u64, u32)> = Mutex::new((0, 0));

fn writers_log_takes() -> bool {
    let frame = crate::frame::current();
    if !crate::capture::wanted(frame) {
        return false;
    }
    let mut g = WRITER_DRAWS.lock().unwrap_or_else(|e| e.into_inner());
    if g.0 != frame {
        *g = (frame, 0);
    }
    g.1 += 1;
    g.1 <= 512
}

/// `(frame, other draws logged)` of the r1n picture log.
static OTHER_DRAWS: Mutex<(u64, u32)> = Mutex::new((0, 0));

fn other_draw_log_takes() -> bool {
    let frame = crate::frame::current();
    if !crate::capture::wanted(frame) {
        return false;
    }
    let mut g = OTHER_DRAWS.lock().unwrap_or_else(|e| e.into_inner());
    if g.0 != frame {
        *g = (frame, 0);
    }
    g.1 += 1;
    g.1 <= 24
}

/// A dispatch: logged by the r1l picture log.
pub(crate) fn dispatch_log_wanted() -> bool {
    table_log_takes(true)
}

/// The targets the decoration bakes drew into (`draw::BAKE_PIXEL_SHADERS`;
/// main 12-03: black skin in the G-buffer, is the bake itself black?). Read
/// back with every capture as `frame-<n>-bake<id>.png`.
pub(super) static BAKE_TARGETS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

pub(crate) fn note_bake_targets(targets: &[Target]) {
    let mut g = BAKE_TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    for t in targets {
        if !g.contains(&t.id) {
            tracing::info!(
                id = t.id,
                width = t.extent.0,
                height = t.extent.1,
                dxgi = t.dxgi,
                "vk: a decoration bake drew into a target"
            );
            g.push(t.id);
        }
    }
}

/// A draw was recorded into `targets`.
pub(crate) fn note_draw(targets: &[Target]) {
    for t in targets {
        note(t.id, Some(t), 0);
    }
}

/// A clear of `t` was recorded.
pub(crate) fn note_clear(t: &Target) {
    note(t.id, Some(t), 1);
}

/// A copy into texture `id` was recorded.
pub(crate) fn note_copy(id: u64) {
    note(id, None, 2);
}

/// The present's source against what was drawn: its own draws, clears and
/// copies, the targets drawn most, and any at the source's title memory (an
/// alias). At the first present and at power-of-two frames from 64.
pub(super) fn say_writes(frame: u64, resource: This, t: &VkTexture) {
    if !(frame <= 1 || frame >= 64 && frame.is_power_of_two()) {
        return;
    }
    let address = crate::resource::texture_memory(resource).map_or(0, |(d, _)| d as usize as u64);
    let w = writes();
    let empty = Writes::new();
    let m = w.as_ref().unwrap_or(&empty);
    let me = u64::from(t.texture_id().0);
    let own = m.get(&me).map_or([0; 3], |e| e.1);
    let show = |id: &u64, e: &(Option<Target>, [u64; 3], [u64; 3])| match &e.0 {
        Some(g) => format!(
            "id {id} res {:#x} at {:#x} {}x{} fmt {} draws/clears/copies {:?}",
            g.resource, g.address, g.extent.0, g.extent.1, g.dxgi, e.1
        ),
        None => format!("id {id} (copied into only) {:?}", e.1),
    };
    let mut top: Vec<_> = m.iter().collect();
    top.sort_by_key(|(_, e)| std::cmp::Reverse(e.1[0]));
    let top: Vec<String> = top.iter().take(4).map(|(id, e)| show(id, e)).collect();
    let aliases: Vec<String> = m
        .iter()
        .filter(|(id, e)| **id != me && e.0.is_some_and(|g| g.address == address))
        .map(|(id, e)| show(id, e))
        .collect();
    let e = t.texture().desc.extent;
    tracing::info!(
        frame,
        source_id = me,
        source_res = format_args!("{:#x}", resource as usize),
        source_at = format_args!("{address:#x}"),
        size = format_args!("{}x{}", e.width, e.height),
        format = ?t.texture().format,
        draws = own[0],
        clears = own[1],
        copies = own[2],
        targets = m.len(),
        ?top,
        ?aliases,
        "vk: the presented texture and what was drawn"
    );
}
