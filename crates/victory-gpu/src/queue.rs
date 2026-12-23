//! Command queues. Submitted lists run on the host GPU and are waited for,
//! so fence signals complete at once.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
    /// The queue's side in the backend (`crate::vkq`).
    #[cfg(feature = "vk")]
    vk: Option<crate::vkq::QueueVk>,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "system" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command queue");
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
        #[cfg(feature = "vk")]
        vk: crate::vkq::new_queue(desc.kind),
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "system" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?x, "console command queue");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
pub(crate) extern "system" fn release(this: This) -> u32 {
    // The backend owns the queues: nothing is held here.
    #[cfg(feature = "vk")]
    if queue(this).vk.is_some() {
        // B1: a queue's last reference: what is parked goes first.
        if object::last_reference(this) {
            crate::vkq::coalesce_flush(victory_vk::submit::FlushReason::Release);
        }
    }
    object::release_boxed::<Queue>(this)
}

/// The time the title spent in `ExecuteCommandLists`, for the meter.
#[cfg(all(windows, feature = "vk"))]
pub(crate) fn record_vk_ecl(entry_ns: u64, sync_ns: u64, submit_ns: u64) {
    ecl_meter::add(entry_ns, sync_ns, submit_ns);
}

pub(crate) extern "system" fn execute(this: This, count: u32, lists: *const This) {
    // `VICTORY_VK_FRAME_TRACE=1`: the title's time in its submit calls.
    #[cfg(windows)]
    let _trace = {
        crate::frame_trace::add(crate::frame_trace::G::TitleEcls, 1);
        crate::frame_trace::Timer::new(crate::frame_trace::G::TitleEclNs)
    };
    // T3.6: the submitting thread and the core it runs on (placement).
    #[cfg(windows)]
    crate::placement::note_submit();
    // B1 (`VICTORY_VK_ECL_COALESCE=1`): the recordings are taken now and
    // parked; the pipeline below runs once per flush (`vkq::coalesce`,
    // which also feeds `ecl_meter`, so its calls are then flushes).
    #[cfg(all(windows, feature = "vk"))]
    if !this.is_null()
        && let Some(vk) = &queue(this).vk
        && crate::vkq::coalesce_on()
    {
        crate::vkq::coalesce_execute(vk, count, lists);
        return;
    }
    #[cfg(all(windows, feature = "vk"))]
    let t_entry = std::time::Instant::now();
    // Under vk a title-thread entry point: retire the textures that died.
    #[cfg(all(windows, feature = "vk"))]
    crate::vk_tex::title_entry();
    // And the CPU's writes to the title heap's texture memory reach the
    // engine's texture index (WP-M18).
    #[cfg(all(windows, feature = "vk"))]
    if crate::vk_tex::active() {
        crate::vk_heap::harvest_writes();
    }
    #[cfg(all(windows, feature = "vk"))]
    let entry_ns = t_entry.elapsed().as_nanos() as u64;
    // Under vk, before the relay, the deferred lists and the host: the
    // lists' recordings go to the submitter (P5).
    #[cfg(feature = "vk")]
    if !this.is_null()
        && let Some(vk) = &queue(this).vk
    {
        // The descriptor records the title wrote into its heaps as bytes,
        // before the lists that index them are submitted (H08). The D3D12
        // host does this in its submission, which vk never reaches (run 1119:
        // the CPU watch faulted 9,696 times and was never taken).
        #[cfg(windows)]
        let t_sync = std::time::Instant::now();
        #[cfg(windows)]
        crate::descriptor::sync_heaps();
        #[cfg(windows)]
        let sync_ns = t_sync.elapsed().as_nanos() as u64;
        let t_submit = std::time::Instant::now();
        crate::vkq::execute_on(vk, count, lists);
        #[cfg(windows)]
        crate::vram_home::clear_vk_ring_ww_cache();
        #[cfg(windows)]
        ecl_meter::add(entry_ns, sync_ns, t_submit.elapsed().as_nanos() as u64);
        return;
    }
    let _ = (this, count, lists);
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::warn!(count, "command lists submitted; no GPU backend runs them");
    }
}

/// The frame-rate line's part for the title's queues standing at a wait for
/// another queue. The queues are held on the card now, never in our line:
/// the counts are zero, and the line keeps its shape for the tools that
/// read it.
pub(crate) fn cross_line(_frames: f64) -> String {
    "the title's queues standing in our line at a wait for another queue, per frame: direct queue 0.0 at a memory value (0.00 ms), 0.0 at a fence (0.00 ms); compute queue 0.0 at a memory value (0.00 ms), 0.0 at a fence (0.00 ms)".to_string()
}

/// A present plane, `D3D12XBOX_PRESENT_PLANE_PARAMETERS` (GDK
/// `d3d12_xs.h`; 0x48 bytes: the title fills an array of them with a
/// stride of 0x48, at most `D3D12XBOX_PRESENT_PLANES_MAX` = 2): frame
/// token, the plane's resources, then its source rectangles, its normalized
/// destination, its colour space, scale filter, extended descriptions and
/// flags. (The title fills them; we read some.)
#[repr(C)]
#[allow(dead_code)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
    /// `D3D12_RECT` per view (`left, top, right, bottom`); null: the whole
    /// resource.
    src_rects: *const [i32; 4],
    /// `D3D12XBOX_VIEW_RECT` (`left, top, right, bottom` in 0..=1 of the
    /// display); null: all of it.
    dest: *const [f32; 4],
    /// `DXGI_COLOR_SPACE_TYPE`: 0 is sRGB (G22 P709), 12 HDR10 (G2084
    /// P2020).
    color_space: u32,
    scale_filter: u32,
    extended_count: u32,
    extended: *const u8,
    flags: u32,
}
const _: () = assert!(std::mem::size_of::<Plane>() == 0x48);

/// `DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709`: an SDR plane.
const COLOR_SPACE_SDR: u32 = 0;

/// Plane `i` (of `planes`), if the title passed one.
fn plane_at<'a>(planes: u32, plane_parameters: *const Plane, i: u32) -> Option<&'a Plane> {
    if i >= planes || plane_parameters.is_null() {
        return None;
    }
    // SAFETY: the title passes `planes` plane descriptions, 0x48 bytes each.
    unsafe { plane_parameters.add(i as usize).as_ref() }
}

/// A plane's first resource; `None` when it lists none.
#[cfg(all(windows, feature = "vk"))]
fn resource_of(plane: &Plane) -> Option<This> {
    if plane.count == 0 || plane.resources.is_null() {
        return None;
    }
    // SAFETY: the plane lists `count` resources.
    let r = unsafe { *plane.resources };
    (!r.is_null()).then_some(r)
}

/// Which plane is the scene and which the interface, `(scene, interface)`.
/// SDR compositing puts the scene in plane 0 and the interface in plane 1;
/// HDR compositing the other way round (GDK "Hardware overlays", SDR and
/// HDR): an HDR plane 1 under an SDR plane 0 is the scene.
fn plane_roles(planes: u32, plane_parameters: *const Plane) -> (u32, Option<u32>) {
    let (Some(p0), Some(p1)) = (
        plane_at(planes, plane_parameters, 0),
        plane_at(planes, plane_parameters, 1),
    ) else {
        return (0, None);
    };
    if p0.color_space == COLOR_SPACE_SDR && p1.color_space != COLOR_SPACE_SDR {
        (1, Some(0))
    } else {
        (0, Some(1))
    }
}

/// The scene plane's first resource, as the D3D12 path decodes it (P8);
/// `None` when the title lists none.
#[cfg(all(windows, feature = "vk"))]
fn first_resource(planes: u32, plane_parameters: *const Plane) -> Option<This> {
    let (scene, _) = plane_roles(planes, plane_parameters);
    plane_at(planes, plane_parameters, scene).and_then(resource_of)
}

/// Wave B: the scene plane's `DXGI_COLOR_SPACE_TYPE` (0, SDR, when the
/// title passes no plane): 12 (HDR10, PQ) puts the vk flip on an HDR10
/// swapchain.
#[cfg(all(windows, feature = "vk"))]
fn scene_color_space(planes: u32, plane_parameters: *const Plane) -> u32 {
    let (scene, _) = plane_roles(planes, plane_parameters);
    plane_at(planes, plane_parameters, scene).map_or(COLOR_SPACE_SDR, |p| p.color_space)
}

/// The interface plane of a two-plane present (`VICTORY_VK_PRESENT_PLANES`):
/// its first resource, where it is read from and where it goes. The console
/// blends it over the scene (premultiplied alpha).
#[cfg(feature = "vk")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct UiPlane {
    pub(crate) resource: This,
    /// `pSrcViewRects[0]` (`left, top, right, bottom` in texels).
    pub(crate) src: Option<[i32; 4]>,
    /// `pDestPlacementBase` (0..=1 of the display).
    pub(crate) dest: Option<[f32; 4]>,
    /// The plane's `DXGI_COLOR_SPACE_TYPE` (0: SDR, the usual interface
    /// plane; 12: HDR10).
    pub(crate) color_space: u32,
}

/// The interface plane of a present, `None` with one plane (or none listed
/// in the second, or `VICTORY_VK_PRESENT_PLANES=0`).
#[cfg(all(windows, feature = "vk"))]
fn ui_plane(planes: u32, plane_parameters: *const Plane) -> Option<UiPlane> {
    if planes < 2 || !victory_vk::device::composite::planes_on() {
        return None;
    }
    let (_, ui) = plane_roles(planes, plane_parameters);
    let plane = plane_at(planes, plane_parameters, ui?)?;
    // SAFETY (both): the title's pointers, one rectangle each (one view).
    let src = (!plane.src_rects.is_null()).then(|| unsafe { *plane.src_rects });
    let dest = (!plane.dest.is_null()).then(|| unsafe { *plane.dest });
    Some(UiPlane {
        resource: resource_of(plane)?,
        src,
        dest,
        color_space: plane.color_space,
    })
}

/// Says once for each count of planes a present carries how many there
/// are, how many resources each lists and their colour spaces: whether the
/// title lays an interface plane over the game (fxceless PR #1189 found one
/// on a Series S profile; it is laid over the scene under vk,
/// `VICTORY_VK_PRESENT_PLANES`).
fn planes_seen(planes: u32, plane_parameters: *const Plane) {
    static SEEN: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.contains(&planes) || seen.len() >= 8 {
        return;
    }
    seen.push(planes);
    drop(seen);
    let each: Vec<&Plane> = (0..planes)
        .filter_map(|i| plane_at(planes, plane_parameters, i))
        .collect();
    let counts: Vec<u32> = each.iter().map(|p| p.count).collect();
    let color_spaces: Vec<u32> = each.iter().map(|p| p.color_space).collect();
    // SAFETY: the title's pointers, one rectangle each (one view).
    let src: Vec<Option<[i32; 4]>> = each
        .iter()
        .map(|p| (!p.src_rects.is_null()).then(|| unsafe { *p.src_rects }))
        .collect();
    let dest: Vec<Option<[f32; 4]>> = each
        .iter()
        .map(|p| (!p.dest.is_null()).then(|| unsafe { *p.dest }))
        .collect();
    let (scene, ui) = plane_roles(planes, plane_parameters);
    tracing::info!(
        planes,
        resources = ?counts,
        ?color_spaces,
        ?src,
        ?dest,
        scene,
        ?ui,
        "a present with this many planes (the scene is shown, the interface plane laid over it under vk)"
    );
}

/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
pub(crate) extern "system" fn execute_x(
    this: This,
    count: u32,
    lists: *const This,
    _token: u64,
    _flags: u32,
) {
    execute(this, count, lists);
}
/// Signal with sync settings for the top and bottom of the pipe; our
/// submissions are complete when they return, so it signals at once.
pub(crate) extern "system" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "system" fn marker(_: This) {}
pub(crate) extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    // The signal is ordered behind the queue's work on the card, never set
    // at the call.
    #[cfg(feature = "vk")]
    if !this.is_null() {
        if let Some(vk) = &queue(this).vk {
            return crate::vkq::signal(vk, fence, value);
        }
    }
    let _ = this;
    crate::fence::signal(fence, value)
}

/// From here on the queue runs nothing it is given until `fence` reaches
/// `value`: how the console orders work between queues (the title's
/// compute queue waits for the depth the graphics queue draws). Our
/// submissions run when they are made, so a wait for a value already
/// reached is nothing; otherwise what the queue is given next is held
/// ([`Held`]) until a signal or a list's bottom-of-pipe write gets the
/// fence there.
pub(crate) extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    // The queue holds what it is given next on the card.
    #[cfg(feature = "vk")]
    if !this.is_null() {
        if let Some(vk) = &queue(this).vk {
            return crate::vkq::wait(vk, fence, value);
        }
    }
    let _ = (this, value);
    S_OK
}
/// Ticks per second of GPU timestamps.
extern "system" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // Under vk the timestamps are the card's raw ticks (P7): its frequency.
    #[cfg(all(windows, feature = "vk"))]
    let frequency = crate::vklist::values::timestamp_frequency().unwrap_or(TIMESTAMP_FREQUENCY);
    #[cfg(not(all(windows, feature = "vk")))]
    let frequency = TIMESTAMP_FREQUENCY;
    // SAFETY: checked non-null.
    unsafe { out.write(frequency) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// Frames presented so far (the runtime's DirectStorage summary gives its
/// rates per frame).
pub fn frames_presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

#[cfg(feature = "diagnostics")]
pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// Shows the first plane's first resource in our window.
///
/// shortcut: one plane, no scaling or placement, the source expected in
/// the common state.
pub(crate) extern "system" fn present(
    this: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    #[cfg(windows)]
    let presenting = std::time::Instant::now();
    let hr = present_now(this, planes, plane_parameters);
    #[cfg(windows)]
    {
        crate::framelog::add(
            crate::framelog::T::PresentUs,
            presenting.elapsed().as_micros() as u64,
        );
        crate::framelog::frame();
        crate::frame_trace::presented(presenting.elapsed().as_nanos() as u64);
        #[cfg(feature = "diagnostics")]
        crate::fence::pace::frame();
        // `VICTORY_AB`: the next phase may begin (switches flip here); in
        // release builds too (run 712: release A/Bs never began).
        crate::ab::presented(|_switch, _was, _will| {});
        // `VICTORY_BENCH`: the bench route's segments (one OnceLock read
        // without it).
        crate::bench::presented();
        crate::samestores::follow();
    }
    hr
}

fn present_now(this: This, planes: u32, plane_parameters: *const Plane) -> HRESULT {
    #[cfg(windows)]
    let presenting = std::time::Instant::now();
    planes_seen(planes, plane_parameters);
    // B1 (`VICTORY_VK_ECL_COALESCE=1`): nothing parked crosses a frame; the
    // frame's lists go before its present and its counters.
    #[cfg(all(windows, feature = "vk"))]
    let on_vk = !this.is_null() && queue(this).vk.is_some();
    #[cfg(all(windows, feature = "vk"))]
    if on_vk {
        crate::vkq::coalesce_flush(victory_vk::submit::FlushReason::Present);
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::profile::frame();
    #[cfg(windows)]
    crate::framelog::add(
        crate::framelog::T::PresentLineUs,
        presenting.elapsed().as_micros() as u64,
    );
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    if frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        #[cfg(windows)]
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            // The draws and dispatches recorded (P8).
            #[cfg(feature = "vk")]
            let (now_drawn, now_dispatched) = crate::vklist::flip::run_counts();
            #[cfg(not(feature = "vk"))]
            let (now_drawn, now_dispatched) = (0, 0);
            (since(&DRAWN, now_drawn), since(&DISPATCHED, now_dispatched))
        };
        #[cfg(not(windows))]
        let (drawn, dispatched) = (0, 0);
        tracing::info!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "frame presented (since the last line: draws and dispatches, and those run on the host)"
        );
        #[cfg(windows)]
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::info!(hits, misses, "shaders from the cache and translated so far");
        }
        // vk Bug 2: which pixel programs got the console's early depth test.
        #[cfg(windows)]
        crate::shader_cache::early_depth_line();
    }
    // The `capture-now` trigger (a picture after a timed run).
    #[cfg(windows)]
    crate::capture::poll_trigger(frame);
    // Plane 0's first resource is flipped into the title's window behind
    // the queue's held work, and saved if the frame is captured (P8).
    #[cfg(all(windows, feature = "vk"))]
    if on_vk {
        let graphics = queue(this).kind == 0;
        let res = first_resource(planes, plane_parameters);
        // A two-plane present's interface plane, laid over the scene
        // (`VICTORY_VK_PRESENT_PLANES`); `None` for one plane.
        let ui = ui_plane(planes, plane_parameters);
        // Wave B: the scene's colour space (HDR10: a PQ scene) goes with it.
        let scene = crate::vklist::flip::Scene {
            resource: res,
            color_space: scene_color_space(planes, plane_parameters),
        };
        if crate::vkq::pipe_present_on() {
            // T2.3 v2 phase B (`VICTORY_VK_PIPE_PRESENT=1`): the flip goes
            // behind the frame's flushes on `vk-pipe-submit` (the present's
            // flush above did not drain); one present in flight at most.
            crate::vkq::pipe_present(graphics, frame, scene, ui);
        } else {
            crate::vklist::flip::present(graphics, frame, scene, ui);
        }
    }
    #[cfg(not(all(windows, feature = "vk")))]
    let _ = (this, planes, plane_parameters);
    S_OK
}

/// A run of destination pages: how they are mapped (0 pool pages from
/// `start` on, 1 pool page `start` each, 2 unmapped, 3 left as they are)
/// and how many.
#[repr(C)]
pub(crate) struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

/// Bytes per mapped page.
const PAGE: u64 = 64 << 10;

/// `CopyPageMappingsBatchX(count, batches, pool, pool pages, flags)`: maps
/// pages of a pool (memory the title mapped physical pages into) at the
/// batches' addresses. The title streams textures into pool pages
/// and maps them into its tiled heap this way (title+0xf2c470, ranges of
/// one constant page or of unmapped pages). Done at once: every earlier
/// submission has run.
pub(crate) extern "system" fn copy_page_mappings(
    this: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    _flags: u32,
) -> HRESULT {
    let Some(map) = crate::resource::page_mapper() else {
        return E_INVALIDARG;
    };
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    // The title's streaming thread, below its job threads, changes mappings
    // the frame's threads wait for: once for the call, not a range at a time.
    let _up = victory_mem::ceiling::raise();
    let batches = (count > 0).then(|| {
        // SAFETY: the title passes `count` batches.
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
    });
    // Under vk, before the map work: does the queue hold work the map
    // would reach (Q09: the page table changes at the call, the binds at
    // the next release)? Counted, not ordered differently.
    #[cfg(feature = "vk")]
    note_vk_pages(this, batches, pool_pages);
    #[cfg(not(feature = "vk"))]
    let _ = this;
    let mut ok = true;
    for b in batches.into_iter().flatten() {
        if b.ranges.is_null() {
            continue;
        }
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        let mut at = b.destination;
        for r in ranges {
            let len = u64::from(r.count) * PAGE;
            let inside = |pages: u32| r.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool + u64::from(r.start) * PAGE;
            ok &= match r.kind {
                0 if inside(r.count) => map(at, source, len),
                1 if inside(1) => (0..u64::from(r.count)).all(|k| map(at + k * PAGE, source, PAGE)),
                2 => map(at, 0, len),
                3 => true,
                _ => false,
            };
            at += len;
        }
    }
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(pool = format_args!("{pool:#x}"), "a page mapping failed")
        });
    }
    S_OK
}

/// P2c: a page-mapping call on a vk queue, counted ([`crate::vk_pages`]).
#[cfg(feature = "vk")]
fn note_vk_pages(this: This, batches: Option<&[PageBatch]>, pool_pages: u32) {
    if this.is_null() {
        return;
    }
    let Some(vk) = &queue(this).vk else {
        return;
    };
    let mut pages = crate::vk_pages::Pages::default();
    for b in batches.into_iter().flatten() {
        if b.ranges.is_null() {
            continue;
        }
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        for r in ranges {
            pages.add(r.kind, r.start, r.count, pool_pages);
        }
    }
    crate::vkq::note_page_call(vk, pages);
}

extern "system" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 15] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (26, desc as *const ()),                 // 0xd0
    (29, copy_page_mappings as *const ()),   // 0xe8 page mapping batch
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later (taken here as
/// starting exactly at 0x70, the methods before it kept in place).
/// Inferred from the title's calls: Signal 0x80 `(fence,
/// value)`, timestamp frequency 0x90 (title+0x24841a6), suspend and resume
/// 0xb8/0xc0, PresentX 0x100, the frame-token submission 0x118 `(count,
/// lists, token, flags)` (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

const fn queue_table(newer: bool) -> [*const (); 36] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 36>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    f
}

pub(crate) static FUNCTIONS: Table<36> = Table(queue_table(false));
pub(crate) static NEWER_FUNCTIONS: Table<36> = Table(queue_table(true));

/// The title's queue calls, for other modules' tests.
#[cfg(all(test, windows))]
pub(crate) mod for_tests {
    use super::*;

    /// A queue of `kind` (0 direct, 2 compute).
    pub(crate) fn queue(kind: u32) -> This {
        let desc = QueueDesc {
            kind,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), &desc, &QUEUE_IIDS[0], &mut q),
            S_OK
        );
        q
    }

    pub(crate) fn execute_lists(q: This, lists: &[This]) {
        execute(q, lists.len() as u32, lists.as_ptr());
    }

    pub(crate) fn signal_fence(q: This, fence: This, value: u64) -> HRESULT {
        signal(q, fence, value)
    }

    /// `CopyPageMappingsBatchX` with batches of `(destination, ranges as
    /// (kind, start, count))`.
    #[cfg(feature = "vk")]
    pub(crate) fn copy_pages(
        q: This,
        batches: &[(u64, &[(u32, u32, u32)])],
        pool: u64,
        pool_pages: u32,
    ) -> HRESULT {
        let ranges: Vec<Vec<PageRange>> = batches
            .iter()
            .map(|(_, rs)| {
                rs.iter()
                    .map(|&(kind, start, count)| PageRange { kind, start, count })
                    .collect()
            })
            .collect();
        let list: Vec<PageBatch> = batches
            .iter()
            .zip(&ranges)
            .map(|((destination, _), rs)| PageBatch {
                destination: *destination,
                count: rs.len() as u32,
                ranges: rs.as_ptr(),
            })
            .collect();
        copy_page_mappings(q, list.len() as u32, list.as_ptr(), pool, pool_pages, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::object::slot;

    /// Where a queue's signal is: newer layouts have it two slots later.
    /// Another test may switch layouts while this one runs, so the queue's
    /// own table decides.
    fn signal_slot(q: This) -> usize {
        // SAFETY: one of our queues; its first field is the table.
        let table = unsafe { *q.cast::<*const *const ()>() };
        if table == NEWER_FUNCTIONS.0.as_ptr() {
            0x80
        } else {
            0x70
        }
    }

    fn plane(resources: &[This; 1], color_space: u32, dest: *const [f32; 4]) -> Plane {
        Plane {
            token: 7,
            count: 1,
            resources: resources.as_ptr(),
            src_rects: std::ptr::null(),
            dest,
            color_space,
            scale_filter: 0,
            extended_count: 0,
            extended: std::ptr::null(),
            flags: 0,
        }
    }

    /// The title's plane array has a stride of 0x48 (its run 2 log read a
    /// pointer's low half as plane 1's count with the old 24): plane 1 is
    /// found whole. SDR planes: the scene is plane 0, the interface plane
    /// 1; an HDR plane 1 under an SDR plane 0 swaps them.
    #[test]
    fn present_planes_are_0x48_bytes_and_take_their_roles() {
        assert_eq!(std::mem::size_of::<Plane>(), 0x48);
        let (r0, r1) = ([0x1000 as This], [0x2000 as This]);
        let dest = [0.0f32, 0.0, 1.0, 1.0];
        let planes = [plane(&r0, 0, std::ptr::null()), plane(&r1, 0, &dest)];
        let p = planes.as_ptr();
        assert_eq!(plane_at(2, p, 1).map(|q| q.count), Some(1));
        assert_eq!(plane_at(2, p, 1).map(|q| q.resources), Some(r1.as_ptr()));
        assert!(plane_at(2, p, 2).is_none());
        assert!(plane_at(1, p, 1).is_none());
        assert_eq!(plane_roles(2, p), (0, Some(1)));
        assert_eq!(plane_roles(1, p), (0, None));
        assert_eq!(plane_roles(0, std::ptr::null()), (0, None));
        // HDR compositing: the HDR10 scene in plane 1, the SDR interface in
        // plane 0.
        let hdr = [plane(&r0, 0, std::ptr::null()), plane(&r1, 12, &dest)];
        assert_eq!(plane_roles(2, hdr.as_ptr()), (1, Some(0)));
        planes_seen(2, p);
    }

    #[test]
    fn queue_signals_complete_at_once() {
        let null = std::ptr::null();
        let desc = QueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        // SAFETY: the title reads the type at +0x10.
        assert_eq!(unsafe { q.cast::<u8>().add(0x10).cast::<u32>().read() }, 0);
        let mut fence = null;
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(null, 0, 0, fence_iid, &mut fence),
            S_OK
        );
        let signal = slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, signal_slot(q));
        assert_eq!(signal(q, fence, 7), S_OK);
        assert_eq!(
            slot::<extern "system" fn(This) -> u64>(fence, 0x40)(fence),
            7
        );
        assert_eq!(slot::<extern "system" fn(This) -> u32>(q, 0x10)(q), 0);
    }

    /// The title's compute queue: `{COMPUTE, 0, pipe 1, queue 0}`.
    #[test]
    fn console_queues_are_created_as_on_pc() {
        let null = std::ptr::null();
        let desc = QueueDescX {
            kind: 2,
            flags: 0,
            engine_or_pipe: 1,
            queue: 0,
        };
        let mut q = null;
        assert_eq!(create_x(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(queue(q).desc.kind, 2);
        let none = std::ptr::null();
        assert_eq!(create_x(null, none, &QUEUE_IIDS[0], &mut q), E_INVALIDARG);
    }

    #[test]
    fn newer_queues_have_their_methods_two_slots_later() {
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(old[10], new[10]); // submission stays at 0x50
        assert_eq!(old[14], new[16]); // signal 0x70 → 0x80
        assert_eq!(old[30], new[32]); // present 0xf0 → 0x100
        assert_eq!(new[35], execute_x as *const ()); // 0x118
    }
}

/// Main 12-04: wall ms per frame inside `ExecuteCommandLists` under vk
/// (title entry and residency, descriptor sync, submission with
/// `MemRelease::before` and its `begin_submission`), logged every 10 s.
#[cfg(all(windows, feature = "vk"))]
mod ecl_meter {
    use std::sync::Mutex;
    use std::sync::atomic::Ordering::Relaxed;

    #[derive(Default)]
    struct M {
        calls: u64,
        entry: u64,
        sync: u64,
        submit: u64,
        since: Option<(std::time::Instant, u64, u64, u64)>,
    }

    static M_: Mutex<M> = Mutex::new(M {
        calls: 0,
        entry: 0,
        sync: 0,
        submit: 0,
        since: None,
    });

    pub(super) fn add(entry: u64, sync: u64, submit: u64) {
        // The frame line's and the stats overlay's PREP: what the title's
        // thread spent in the call (atomic adds; before the meter's lock).
        crate::frame_line::vk_submission_us(
            0,
            entry.saturating_add(sync).saturating_add(submit) / 1000,
        );
        let mut m = M_.lock().unwrap_or_else(|e| e.into_inner());
        m.calls += 1;
        m.entry += entry;
        m.sync += sync;
        m.submit += submit;
        let frame = crate::frame::current();
        let before = victory_vk::mem::release::BEFORE_NS.load(Relaxed);
        let begin = victory_vk::mem::release::BEGIN_NS.load(Relaxed);
        let Some((t0, f0, b0, g0)) = m.since else {
            m.since = Some((std::time::Instant::now(), frame, before, begin));
            return;
        };
        if t0.elapsed().as_secs() < 10 {
            return;
        }
        let frames = frame.saturating_sub(f0).max(1) as f64;
        let per = |ns: u64| ns as f64 / 1e6 / frames;
        tracing::info!(
            frames = frames as u64,
            calls_per_frame = format!("{:.1}", m.calls as f64 / frames),
            entry_ms = format!("{:.1}", per(m.entry)),
            sync_ms = format!("{:.1}", per(m.sync)),
            submit_ms = format!("{:.1}", per(m.submit)),
            release_before_ms = format!("{:.1}", per(before - b0)),
            begin_submission_ms = format!("{:.1}", per(begin - g0)),
            "vk ECL meter: wall ms per frame inside ExecuteCommandLists"
        );
        *m = M::default();
        m.since = Some((std::time::Instant::now(), frame, before, begin));
    }
}
