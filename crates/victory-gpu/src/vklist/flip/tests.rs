use std::time::{Duration, Instant};

use super::*;
use crate::fence::FENCE_IIDS;
use crate::list::{ALLOCATOR_IIDS, LIST_IIDS};
use crate::object::{HRESULT, Iid, S_OK, slot};
use crate::queue::for_tests::{execute_lists, queue};
use crate::test_card::{in_vk, in_vk_with, vvl_clean};

// --- pure helpers (CPU) ------------------------------------------------------------------

#[test]
fn vk_cpu_draws_since_counts_each_draw_once() {
    let seen = AtomicU64::new(0);
    assert_eq!(draws_since(&seen, 10), 10);
    assert_eq!(draws_since(&seen, 10), 0);
    assert_eq!(draws_since(&seen, 25), 15);
}

// vk-lead 12-02 (run 1117): a read-back's share of texels with colour and with alpha, per
// mille; black with alpha is colourless, a colour with alpha 0 has no alpha.
#[test]
fn vk_cpu_both_swap_chain_buffers_count_as_presented() {
    // Run 1133: buffers 1 and 2 alternate; a draw into the one this frame
    // presents must be taken though the last present showed the other.
    note_presented(0x7001);
    note_presented(0x7002);
    note_presented(0x7001);
    assert!(was_presented(0x7001) && was_presented(0x7002));
    assert!(!was_presented(0x7003) && !was_presented(0));
}

#[test]
fn vk_cpu_small_textures_decode_halves_and_floats_with_nan_and_inf() {
    // r1n: an exposure-like RGBA16F texel (1.0, NaN, +inf, 0) and an RGBA32F one.
    let h: Vec<u8> = [0x3c00u16, 0x7e00, 0x7c00, 0x0000]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let f = small_floats(vk::Format::R16G16B16A16_SFLOAT, &h).unwrap();
    assert_eq!(f[0], 1.0);
    assert!(f[1].is_nan() && f[2].is_infinite() && f[3] == 0.0, "{f:?}");
    let w: Vec<u8> = [2.5f32, -1.0, 0.0, f32::NAN]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let f = small_floats(vk::Format::R32G32B32A32_SFLOAT, &w).unwrap();
    assert_eq!(&f[..3], &[2.5, -1.0, 0.0]);
    assert!(f[3].is_nan());
    assert_eq!(small_texel(vk::Format::R32G32B32A32_SFLOAT), Some(16));
    assert_eq!(small_texel(vk::Format::R16G16B16A16_SFLOAT), Some(8));
    assert!(small_floats(vk::Format::R8G8B8A8_UNORM, &[0; 4]).is_none());
}

#[test]
fn vk_cpu_a_read_backs_share_of_colour_and_alpha() {
    assert_eq!(texel_share(&[]), (0, 0));
    assert_eq!(texel_share(&[0, 0, 0, 0, 0, 0, 0, 255]), (0, 500));
    assert_eq!(texel_share(&[0, 9, 0, 0, 0, 0, 0, 0]), (500, 0));
    assert_eq!(texel_share(&[1, 1, 1, 1, 1, 1, 1, 1]), (1000, 1000));
}

// P8, vk-lead 12-02: the capture converts the four families the entry names to RGBA8 and
// nothing else: 8-bit RGBA as it is, BGRA with red and blue swapped (both UNORM and sRGB, the
// stored values are kept), 10:10:10:2 with each channel scaled to 8 bits (alpha 2 bits →
// 0, 85, 170, 255), and half floats clamped to [0, 1] and rounded (NaN 0).
#[test]
fn vk_cpu_the_capture_converts_four_source_formats_to_rgba8() {
    use vk::Format as F;
    let rgba = [1u8, 2, 3, 4, 5, 6, 7, 8];
    assert_eq!(to_rgba8(F::R8G8B8A8_UNORM, &rgba), Some(rgba.to_vec()));
    assert_eq!(to_rgba8(F::R8G8B8A8_SRGB, &rgba), Some(rgba.to_vec()));
    assert_eq!(
        to_rgba8(F::B8G8R8A8_UNORM, &[10, 20, 30, 40]),
        Some(vec![30, 20, 10, 40])
    );
    assert_eq!(
        to_rgba8(F::B8G8R8A8_SRGB, &[10, 20, 30, 40]),
        Some(vec![30, 20, 10, 40])
    );
    // R 1023, G 512, B 0, A 3: red full, green just over half, alpha full.
    let packed: u32 = 1023 | 512 << 10 | 3 << 30;
    assert_eq!(
        to_rgba8(F::A2B10G10R10_UNORM_PACK32, &packed.to_le_bytes()),
        Some(vec![255, 128, 0, 255])
    );
    let low: u32 = 1 << 20 | 1 << 30; // B 1 of 1023 → 0, A 1 → 85
    assert_eq!(
        to_rgba8(F::A2B10G10R10_UNORM_PACK32, &low.to_le_bytes()),
        Some(vec![0, 0, 0, 85])
    );
    let halves = |h: [u16; 8]| -> Vec<u8> { h.iter().flat_map(|v| v.to_le_bytes()).collect() };
    // 1.0, 0.5, 0, 2.0 and -1.0, NaN, +inf, 0.3333.
    let texels = halves([
        0x3c00, 0x3800, 0x0000, 0x4000, 0xbc00, 0x7e00, 0x7c00, 0x3555,
    ]);
    assert_eq!(
        to_rgba8(F::R16G16B16A16_SFLOAT, &texels),
        Some(vec![255, 128, 0, 255, 0, 0, 255, 85])
    );
    // A format the capture does not convert is not saved.
    for f in [F::R8G8B8A8_UINT, F::R16_UINT, F::R16G16B16A16_UNORM] {
        assert_eq!(texel_bytes(f), None, "{f:?}");
        assert_eq!(to_rgba8(f, &rgba), None, "{f:?}");
    }
    assert_eq!(texel_bytes(F::R16G16B16A16_SFLOAT), Some(8));
    assert_eq!(texel_bytes(F::B8G8R8A8_UNORM), Some(4));
}

// P8, vk-lead 12-02: a reason is counted every time it is given and is new only the first
// time (so it is said once); reasons are kept apart.
#[test]
fn vk_cpu_present_skips_are_counted_by_reason_and_new_once() {
    let r = Reasons::new();
    assert!(r.add("no window"));
    assert!(!r.add("no window"));
    assert!(r.add("the source is multisampled"));
    assert!(!r.add("no window"));
    assert_eq!(
        r.list(),
        [("no window", 3), ("the source is multisampled", 1)]
    );
}

// P8, vk-lead 12-02: half floats read as the format says: signed zero, subnormals, the
// normal range, infinities and NaN.
#[test]
fn vk_cpu_half_floats_read_back_exactly() {
    assert_eq!(half_to_f32(0x3c00), 1.0);
    assert_eq!(half_to_f32(0xc000), -2.0);
    assert_eq!(half_to_f32(0x3555), 0.333_251_95);
    assert_eq!(half_to_f32(0x0001), 2f32.powi(-24));
    assert_eq!(half_to_f32(0x7bff), 65504.0);
    assert!(half_to_f32(0x7c00).is_infinite());
    assert!(half_to_f32(0x7e00).is_nan());
    assert_eq!(half_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    assert_eq!(unorm8(0.5), 128);
    assert_eq!((unorm8(-3.0), unorm8(7.0), unorm8(f32::NAN)), (0, 255, 0));
}

// --- under vk, on the card ---------------------------------------------------------------

/// What the capture saved last (the test hook of `capture`).
static LAST: Mutex<Option<(u64, u32, u32, Vec<u8>)>> = Mutex::new(None);

pub(super) fn keep(frame: u64, width: u32, height: u32, rgba: Vec<u8>) {
    *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some((frame, width, height, rgba));
}

/// A window of the STATIC class, never shown (no `WS_VISIBLE`), as the core's flip test makes.
pub(super) fn hidden_window(width: u32, height: u32) -> Option<(isize, isize)> {
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW,
    };
    use windows::core::w;
    // SAFETY: plain Win32 calls; the window is ours, never shown, and goes with the process.
    unsafe {
        let instance = GetModuleHandleW(None).ok()?;
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            w!("STATIC"),
            w!("victory P8 test (hidden)"),
            WS_OVERLAPPEDWINDOW,
            0,
            0,
            width as i32,
            height as i32,
            None,
            None,
            Some(instance.into()),
            None,
        )
        .ok()?;
        Some((hwnd.0 as isize, instance.0 as isize))
    }
}

/// In the child: the vk backend exists and the arena glue is attached; the flip's window is
/// hidden.
fn backend() -> &'static Backend {
    HIDDEN.store(true, Relaxed);
    crate::test_card::backend()
}

/// Whether the card's driver presents to this display at all, asked of a
/// window of the test's own and not of the code under test. NVIDIA's Linux
/// driver does not on an X server without DRI3, such as the Xvfb the tests
/// run on under wine: it lists the surface's formats and answers the query
/// for its present modes with `VK_ERROR_UNKNOWN`, to a native program too.
/// No swapchain can be made there, so what needs a flip is not checked. On
/// Windows the answer is always yes: a driver that refuses fails the test.
fn presents_here(b: &Backend) -> bool {
    if !crate::test_card::wine() {
        return true;
    }
    let (hwnd, hinstance) = hidden_window(64, 64).expect("a window");
    let (entry, instance) = (&b.dev.entry, &b.dev.instance);
    let surface = victory_vk::platform::create_surface(entry, instance, Window { hwnd, hinstance })
        .expect("a surface on the window");
    let surfaces = ash::khr::surface::Instance::new(entry, instance);
    // SAFETY: a query of the live surface, which nothing else has.
    let modes = unsafe {
        let modes = surfaces.get_physical_device_surface_present_modes(b.dev.pdev, surface);
        surfaces.destroy_surface(surface, None);
        modes
    };
    if modes == Err(vk::Result::ERROR_UNKNOWN) {
        crate::test_card::not_checked("flips (the driver does not present to this X server)");
        return false;
    }
    true
}

fn release(o: This) -> u32 {
    slot::<extern "system" fn(This) -> u32>(o, 0x10)(o)
}

fn dev() -> This {
    crate::device::device()
}

/// Whether `done` became true within `limit` (polled).
fn within(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    loop {
        if done() {
            return true;
        }
        if start.elapsed() >= limit {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Whether `held` stayed true for all of `span`.
fn stays(span: Duration, mut held: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    while start.elapsed() < span {
        if !held() {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

fn allocator() -> This {
    let mut a: This = std::ptr::null();
    let create =
        slot::<extern "system" fn(This, u32, *const Iid, *mut This) -> HRESULT>(dev(), 0x48);
    assert_eq!(create(dev(), 0, &ALLOCATOR_IIDS[0], &mut a), S_OK);
    a
}

fn new_list(allocator: This) -> This {
    let mut l: This = std::ptr::null();
    let create = slot::<
        extern "system" fn(This, u32, u32, This, This, *const Iid, *mut This) -> HRESULT,
    >(dev(), 0x60);
    assert_eq!(
        create(
            dev(),
            0,
            0,
            allocator,
            std::ptr::null(),
            &LIST_IIDS[0],
            &mut l
        ),
        S_OK
    );
    l
}

fn close(l: This) {
    assert_eq!(
        slot::<extern "system" fn(This) -> HRESULT>(l, 0x48)(l),
        S_OK
    );
}

fn fence(initial: u64) -> This {
    let mut f: This = std::ptr::null();
    assert_eq!(
        crate::fence::create(std::ptr::null(), initial, 0, &FENCE_IIDS[0], &mut f),
        S_OK
    );
    assert!(crate::fence::vk_of(f).is_some(), "a vk fence");
    f
}

fn cpu_signal(f: This, value: u64) -> HRESULT {
    slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50)(f, value)
}

fn queue_wait(q: This, f: This, value: u64) -> HRESULT {
    slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, 0x78)(q, f, value)
}

/// A committed render target of `format` (28: R8G8B8A8_UNORM), one level, one layer.
fn render_target(format: u32, width: u32, height: u32) -> This {
    let heap: [u32; 5] = [1, 0, 0, 0, 0];
    let mut desc = [0u32; 14];
    desc[0] = 3;
    desc[4] = width;
    desc[6] = height;
    desc[7] = 1 | 1 << 16;
    desc[8] = format;
    desc[9] = 1;
    desc[12] = 1; // render target
    let mut out: This = std::ptr::null();
    let create = slot::<
        extern "system" fn(
            This,
            *const [u32; 5],
            u32,
            *const [u32; 14],
            u32,
            *const u8,
            *const Iid,
            *mut This,
        ) -> HRESULT,
    >(dev(), 0xd8);
    assert_eq!(
        create(
            dev(),
            &heap,
            0,
            &desc,
            0,
            std::ptr::null(),
            &crate::resource::PAGEABLE_IIDS[0],
            &mut out
        ),
        S_OK
    );
    out
}

/// A render target view (device 0xa0) at a descriptor slot of ours.
fn render_target_view(resource: This, memory: &mut Vec<u8>) -> u64 {
    memory.resize(256, 0);
    let handle = memory.as_mut_ptr() as u64;
    slot::<extern "system" fn(This, This, *const [u32; 6], u64)>(dev(), 0xa0)(
        dev(),
        resource,
        std::ptr::null(),
        handle,
    );
    handle
}

fn clear_rtv(l: This, handle: u64, color: [f32; 4]) {
    slot::<extern "system" fn(This, u64, *const [f32; 4], u32, *const [i32; 4])>(l, 0x1a0)(
        l,
        handle,
        &color,
        0,
        std::ptr::null(),
    );
}

/// A closed list that clears the target of `view` to `color` (the view's memory is the
/// caller's); the list and its allocator.
fn clear_list(view: u64, color: [f32; 4]) -> (This, This) {
    let a = allocator();
    let l = new_list(a);
    clear_rtv(l, view, color);
    close(l);
    (a, l)
}

/// The title's plane, `D3D12XBOX_PRESENT_PLANE_PARAMETERS` (0x48 bytes,
/// as `queue::Plane`).
#[repr(C)]
struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
    src_rects: *const [i32; 4],
    dest: *const [f32; 4],
    color_space: u32,
    scale_filter: u32,
    extended_count: u32,
    extended: *const u8,
    flags: u32,
}

/// PresentX (queue 0xf0) of one plane listing `resource`.
fn present_x(q: This, resource: This) -> HRESULT {
    let list = [resource];
    let plane = Plane {
        token: 0,
        count: 1,
        resources: list.as_ptr(),
        src_rects: std::ptr::null(),
        dest: std::ptr::null(),
        color_space: 0,
        scale_filter: 0,
        extended_count: 0,
        extended: std::ptr::null(),
        flags: 0,
    };
    slot::<extern "system" fn(This, u32, *const Plane, *const u8) -> HRESULT>(q, 0xf0)(
        q,
        1,
        &plane,
        std::ptr::null(),
    )
}

/// PresentX (queue 0xf0) of two planes: `scene` (plane 0) and `ui`
/// (plane 1, the interface), both SDR, the whole of each, as the
/// Series S title presents them (0x48 bytes a plane).
fn present_x2(q: This, scene: This, ui: This) -> HRESULT {
    let (l0, l1) = ([scene], [ui]);
    let plane = |list: &[This; 1]| Plane {
        token: 0,
        count: 1,
        resources: list.as_ptr(),
        src_rects: std::ptr::null(),
        dest: std::ptr::null(),
        color_space: 0,
        scale_filter: 0,
        extended_count: 0,
        extended: std::ptr::null(),
        flags: 0,
    };
    let planes = [plane(&l0), plane(&l1)];
    slot::<extern "system" fn(This, u32, *const Plane, *const u8) -> HRESULT>(q, 0xf0)(
        q,
        2,
        planes.as_ptr(),
        std::ptr::null(),
    )
}

/// The clear colour of 0.2, 0.6, 0.9, 1.0 as 8-bit texels.
const CLEARED: [u8; 4] = [51, 153, 230, 255];

// P8, vk-lead 12-02: a render target cleared by a list (P6) and presented by PresentX on the
// direct queue, through the vtables: the submitter's flips go up by one per present with no
// failure, the window was made hidden, and the frame named in `VICTORY_CAPTURE_FRAMES` is
// saved: the capture's pixels are the clear colour (every texel, ±1 for rounding) and the
// file is `frame-2.png` in the capture folder at half the source's size. VVL clean.
#[test]
fn gpu_vk_present_x_flips_a_cleared_target_and_captures_its_pixels() {
    let dir = tempfile::tempdir().expect("a capture folder");
    let folder = dir.path().to_str().expect("a utf-8 path").to_owned();
    if !in_vk_with(&[
        ("VICTORY_CAPTURE", &folder),
        ("VICTORY_CAPTURE_FRAMES", "2"),
    ]) {
        return;
    }
    let b = backend();
    let (width, height) = (128, 96);
    let rt = render_target(28, width, height);
    let mut memory = Vec::new();
    let view = render_target_view(rt, &mut memory);
    let (a, l) = clear_list(view, [0.2, 0.6, 0.9, 1.0]);
    let q = queue(0);
    execute_lists(q, &[l]);
    let (flips0, errors0) = b.submit.flips();
    // Frame 1, then frame 2 (the one that is saved).
    assert_eq!(present_x(q, rt), S_OK);
    assert_eq!(present_x(q, rt), S_OK);
    let n = counts();
    if presents_here(b) {
        assert!(
            within(Duration::from_secs(10), || b.submit.flips().0 >= flips0 + 2),
            "both flips were presented: {:?}",
            b.submit.flips()
        );
        assert_eq!(b.submit.flips(), (flips0 + 2, errors0), "none failed");
        assert_eq!(n.queued, 2, "two flips queued: {n:?}");
        assert!(n.skipped.is_empty(), "nothing skipped: {n:?}");
        assert!(
            WINDOW.lock().unwrap().attached,
            "the swapchain is on the (hidden) window"
        );
    }
    // A frame is captured whether or not it could be shown.
    assert!(n.captures_saved >= 1, "the named frame was saved: {n:?}");
    assert!(n.captures_skipped.is_empty(), "{n:?}");
    // The capture's pixels: the last saved is frame 2 (diagnostics builds also save frame 1).
    let (frame, w, h, rgba) = LAST.lock().unwrap().clone().expect("a capture was kept");
    assert_eq!((frame, w, h), (2, width, height));
    assert_eq!(rgba.len(), (width * height * 4) as usize);
    for (i, t) in rgba.chunks(4).enumerate() {
        assert!(
            t.iter()
                .zip(CLEARED)
                .all(|(&g, want)| g.abs_diff(want) <= 1),
            "texel {i} is the clear colour: {t:?}"
        );
    }
    // The file the D3D12 path would save: frame-2.png at half size.
    // (In the child the folder is the one the parent named in the environment, not `dir`.)
    let saved_in = std::path::PathBuf::from(
        std::env::var_os("VICTORY_CAPTURE").expect("the child has a capture folder"),
    );
    let png = std::fs::read(saved_in.join("frame-2.png")).expect("frame-2.png was saved");
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    let dim = |at: usize| u32::from_be_bytes(png[at..at + 4].try_into().unwrap());
    assert_eq!((dim(16), dim(20)), (width / 2, height / 2), "IHDR");
    vvl_clean();
    b.detach_window().expect("detach");
    for o in [l, a, rt, q] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// Series S: a two-plane PresentX (the scene in plane 0, the interface in plane 1) flips
// the scene with the interface laid over it (`device::composite`): both flips queued, none
// skipped or failed, each laid the plane over, and the stride of the title's plane array is
// 0x48 (plane 1's resource is found). VVL clean (with sync validation when
// `VICTORY_VK_VVL_SYNC=1` is set for the run).
#[test]
fn gpu_vk_present_x_with_two_planes_lays_the_interface_over_the_scene() {
    if !in_vk() {
        return;
    }
    let b = backend();
    if !presents_here(b) {
        return;
    }
    let (width, height) = (128, 96);
    let scene = render_target(28, width, height);
    let ui = render_target(28, width, height);
    let mut memory = Vec::new();
    let scene_view = render_target_view(scene, &mut memory);
    let mut ui_memory = Vec::new();
    let ui_view = render_target_view(ui, &mut ui_memory);
    let (a0, l0) = clear_list(scene_view, [0.2, 0.6, 0.9, 1.0]);
    // Premultiplied: half-covering white.
    let (a1, l1) = clear_list(ui_view, [0.5, 0.5, 0.5, 0.5]);
    let q = queue(0);
    execute_lists(q, &[l0, l1]);
    let (flips0, errors0) = b.submit.flips();
    let laid0 = victory_vk::device::composite::laid();
    assert_eq!(present_x2(q, scene, ui), S_OK);
    assert_eq!(present_x2(q, scene, ui), S_OK);
    assert!(
        within(Duration::from_secs(10), || b.submit.flips().0 >= flips0 + 2),
        "both flips were presented: {:?}",
        b.submit.flips()
    );
    assert_eq!(b.submit.flips(), (flips0 + 2, errors0), "none failed");
    let n = counts();
    assert_eq!(n.queued, 2, "two flips queued: {n:?}");
    assert!(n.skipped.is_empty(), "nothing skipped: {n:?}");
    assert_eq!(
        victory_vk::device::composite::laid(),
        laid0 + 2,
        "the interface plane was laid over both flips"
    );
    vvl_clean();
    b.detach_window().expect("detach");
    for o in [l0, a0, l1, a1, scene, ui, q] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// P8, vk-lead 12-02: a present behind a held Wait on its queue is not shown until the fence
// is signalled. The queue waits for F ≥ 1, then runs a clear list; PresentX returns at once
// (the flip is queued, held) but the submitter's flips stay put for 300 ms; a CPU signal of
// F = 1 lets the clear and the flip through and the flip is presented. VVL clean.
#[test]
fn gpu_vk_a_present_behind_a_held_wait_is_shown_once_the_fence_is_signalled() {
    if !in_vk() {
        return;
    }
    let b = backend();
    if !presents_here(b) {
        return;
    }
    let rt = render_target(28, 64, 64);
    let mut memory = Vec::new();
    let view = render_target_view(rt, &mut memory);
    let (a, l) = clear_list(view, [0.2, 0.6, 0.9, 1.0]);
    let (q, f) = (queue(0), fence(0));
    let (flips0, errors0) = b.submit.flips();
    assert_eq!(queue_wait(q, f, 1), S_OK);
    execute_lists(q, &[l]);
    let asked = Instant::now();
    assert_eq!(present_x(q, rt), S_OK);
    assert!(
        asked.elapsed() < Duration::from_secs(5),
        "PresentX does not wait for the held queue"
    );
    assert_eq!(counts().queued, 1, "the flip is queued, held");
    assert!(
        stays(Duration::from_millis(300), || b.submit.flips().0 == flips0),
        "not shown while the queue's Wait is unmet"
    );
    assert_eq!(cpu_signal(f, 1), S_OK);
    assert!(
        within(Duration::from_secs(10), || b.submit.flips().0 == flips0 + 1),
        "shown once the fence is signalled: {:?}",
        b.submit.flips()
    );
    assert_eq!(b.submit.flips(), (flips0 + 1, errors0));
    vvl_clean();
    b.detach_window().expect("detach");
    for o in [f, l, a, rt, q] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// P8, vk-lead 12-02: a present on a compute queue is skipped and counted, with no window
// made and no flip: the counter of presents not on the direct queue goes up by one and the
// submitter's flips stay put.
#[test]
fn gpu_vk_a_present_on_a_compute_queue_is_skipped_and_counted() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let rt = render_target(28, 64, 64);
    let q = queue(2);
    let flips0 = b.submit.flips();
    let before = counts();
    assert_eq!(present_x(q, rt), S_OK);
    let after = counts();
    assert_eq!(after.not_graphics - before.not_graphics, 1);
    assert_eq!(after.queued, before.queued, "no flip queued");
    assert!(
        stays(Duration::from_millis(300), || b.submit.flips() == flips0),
        "nothing presented"
    );
    let w = WINDOW.lock().unwrap();
    assert!(
        w.window.is_none() && !w.attached,
        "no window was made for a skipped present"
    );
    drop(w);
    vvl_clean();
    for o in [rt, q] {
        assert_eq!(release(o), 0);
    }
}
