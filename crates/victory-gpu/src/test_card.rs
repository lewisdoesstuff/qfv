//! What every card test (`gpu_*`, see `gate`) starts from: a process of its
//! own with the Vulkan backend, the validation layer when there is one, and
//! title memory the card can import.
//!
//! # The validation layer
//!
//! [`vvl_clean`] asserts that it saw no error. It is found in two places:
//!
//! - in this process's own Vulkan loader (Windows with the SDK, or
//!   `VK_ADD_LAYER_PATH`): [`in_vk`] turns it on in the test's child
//!   (`VICTORY_VK_VVL=1`), as in a run;
//! - under wine, beneath winevulkan, which has no layers of its own: the
//!   Linux loader loads what `VK_INSTANCE_LAYERS` names, so
//!   `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation wine <test exe> gpu_`
//!   validates every call the card's driver gets. `VK_LAYER_VALIDATE_SYNC=1`
//!   beside it turns synchronization validation on.
//!
//! With neither, the tests still check what the card did, [`vvl_clean`] has
//! nothing to read, and each test says so ([`not_checked`]).

use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use ash::vk;
use victory_vk::backend::Backend;

use crate::object::This;

/// Whether this process's own loader has the validation layer.
fn own_layer() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        victory_vk::device::loader().is_ok_and(|entry| {
            // SAFETY: a plain query of the loader.
            unsafe { entry.enumerate_instance_layer_properties() }.is_ok_and(|have| {
                have.iter()
                    .filter_map(|l| l.layer_name_as_c_str().ok())
                    .any(|n| n == c"VK_LAYER_KHRONOS_validation")
            })
        })
    })
}

/// Runs the current test in a child of its own with the Vulkan backend: the
/// backend is one per process, its switches are read once, and what one test
/// leaves (claimed heaps, slots, counters) is not the next one's. `true` in
/// the child, where the test does its work. The child inherits
/// `VICTORY_GPU_LOCK`.
pub(crate) fn in_vk() -> bool {
    in_vk_with(&[])
}

/// [`in_vk`] with `extra` in the child's environment.
pub(crate) fn in_vk_with(extra: &[(&str, &str)]) -> bool {
    if crate::test_child::is_child() {
        return true;
    }
    // The sparse pool's pre-touch is a speed measure of a run (seconds here);
    // the pool skips it itself with the layer in this process.
    // The tests look at what a draw or a dispatch did, so it waits for its
    // pipeline; a run skips it after 50 ms.
    let mut env = vec![
        ("VICTORY_BACKEND", "vk"),
        ("VICTORY_VK_PRETOUCH", "0"),
        ("VICTORY_WAIT_PIPELINES", "1"),
    ];
    if own_layer() {
        env.push(("VICTORY_VK_VVL", "1"));
    } else if wine() {
        // Turns on VK_EXT_debug_utils, which [`listen`] needs.
        env.push(("VICTORY_VK_ADDR_REPORT", "1"));
    }
    env.extend_from_slice(extra);
    crate::test_child::run_self_in_child(&env, "a card test has a process of its own");
    false
}

/// Releases a fence that has reached the value a queue signalled it with:
/// the last reference. A signal parked behind lists holds one of its own,
/// which its thread lets go of just after the value is there.
pub(crate) fn release_signalled(fence: This) {
    let start = std::time::Instant::now();
    let last = || {
        crate::object::add_ref(fence);
        release(fence) == 1
    };
    while !last() && start.elapsed() < std::time::Duration::from_secs(5) {
        std::thread::yield_now();
    }
    assert_eq!(release(fence), 0, "nothing else holds the fence");
}

fn release(o: This) -> u32 {
    crate::object::slot::<extern "system" fn(This) -> u32>(o, 0x10)(o)
}

/// In the child: the process's backend, with the arena glue attached.
pub(crate) fn backend() -> &'static Backend {
    crate::vk_arenas::register();
    let b = crate::backend::vk().expect("the vk backend is made in the child");
    listen(b);
    b
}

/// In the child: a small backend of the test's own, with nothing of the
/// runtime attached to it ([`backend`] is the runtime's). Never dropped.
pub(crate) fn bare_backend() -> &'static Backend {
    static B: OnceLock<&'static Backend> = OnceLock::new();
    B.get_or_init(|| {
        crate::gate::card("a backend of a test's own");
        // Kept for as long as the process, as the backend is.
        let dir = tempfile::tempdir().expect("a cache folder").keep();
        let cfg = victory_vk::backend::Config {
            vvl: own_layer(),
            heap_slots: victory_vk::desc::TITLE_SLOTS,
            sampler_slots: 4096,
            compile_threads: 1,
            cache_dir: dir,
            staging_slab: 64 << 20,
            staging_slabs: 2,
            fence_slots: 64,
            device_extra: Default::default(),
            hdr: None,
        };
        let b = Box::leak(Box::new(Backend::new(&cfg).expect("a backend")));
        listen(b);
        b
    })
}

/// Whether this process runs under wine (its ntdll says so).
pub(crate) fn wine() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: a lookup in a module every process has.
    unsafe {
        GetProcAddress(
            GetModuleHandleA(c"ntdll.dll".as_ptr().cast()),
            c"wine_get_version".as_ptr().cast(),
        )
    }
    .is_some()
}

/// Says that this test did not check `what`: in its own output, which
/// `--show-output` prints for a test that passed.
pub(crate) fn not_checked(what: &str) {
    eprintln!("{}{what}", crate::test_child::NOTE);
}

static ERRORS: AtomicU32 = AtomicU32::new(0);
static FIRST: Mutex<Vec<String>> = Mutex::new(Vec::new());

unsafe extern "system" fn on_error(
    _severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    ERRORS.fetch_add(1, Relaxed);
    // SAFETY: the layer passes a valid structure, whose strings are null or
    // valid, for the call.
    let (id, text) = unsafe {
        let said = |p: *const std::ffi::c_char| {
            (!p.is_null()).then(|| CStr::from_ptr(p).to_string_lossy())
        };
        let d = &*data;
        (said(d.p_message_id_name), said(d.p_message))
    };
    let mut first = FIRST.lock().unwrap_or_else(|e| e.into_inner());
    if first.len() < 40 {
        first.push(format!(
            "{}: {}",
            id.unwrap_or_default(),
            text.unwrap_or_default()
        ));
    }
    vk::FALSE
}

/// Has the errors of a layer beneath wine counted (the device makes its own
/// messenger only for a layer of this process's loader). wine keeps the `VK_`
/// variables to itself, so whether there is a layer is found by an error made
/// on purpose: a fence with a flag that does not exist, which the driver
/// ignores.
fn listen(b: &'static Backend) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if own_layer() {
            return;
        }
        if wine() {
            let du = ash::ext::debug_utils::Instance::new(&b.dev.entry, &b.dev.instance);
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
                .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION)
                .pfn_user_callback(Some(on_error));
            let wrong =
                vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::from_raw(1 << 30));
            // SAFETY: a valid description, of a messenger that lives as long
            // as the process, as the instance does; a fence that goes unused.
            unsafe {
                du.create_debug_utils_messenger(&info, None)
                    .expect("a messenger for the layer beneath");
                let fence = b.dev.device.create_fence(&wrong, None).expect("a fence");
                b.dev.device.destroy_fence(fence, None);
            }
            if ERRORS.swap(0, Relaxed) != 0 {
                FIRST.lock().unwrap_or_else(|e| e.into_inner()).clear();
                return;
            }
        }
        not_checked("validation errors (no validation layer found)");
    });
}

/// The validation layer, if there is one ([module doc](self)), saw nothing
/// wrong since the last call.
pub(crate) fn vvl_clean() {
    let (own, _warnings, mut first) = victory_vk::device::take_messages();
    first.append(&mut FIRST.lock().unwrap_or_else(|e| e.into_inner()));
    let errors = own + ERRORS.swap(0, Relaxed);
    assert_eq!(errors, 0, "validation errors: {first:#?}");
}

/// 32 MiB of write-watched title memory, a class A reservation
/// ([`class_a`]). Never freed.
pub(crate) fn title() -> usize {
    static AT: OnceLock<usize> = OnceLock::new();
    *AT.get_or_init(|| {
        backend();
        let mem = victory_vk::platform::host_alloc(32 << 20, true).expect("title memory");
        assert!(mem.write_watch, "the title's memory is write-watched");
        class_a(mem.ptr as usize, mem.len);
        mem.ptr as usize
    })
}

/// Makes the committed, write-watched memory at `at` the title's: a class A
/// reservation (cached private memory, reserved and committed at once) that
/// the card has imported.
pub(crate) fn class_a(at: usize, len: usize) {
    touch(at, len);
    crate::vk_arenas::on_reserved(at, len, 0x2004, 0x3000);
    crate::vk_arenas::on_committed(at, len);
    // Imported while every page is still written ([`touch`]).
    let b = backend();
    b.resolve(&mut b.addr(), at as u64, Some(64))
        .expect("the card imports the title's memory");
    use windows_sys::Win32::System::Memory::ResetWriteWatch;
    // SAFETY: the write-watched region of the caller; forgets `touch`.
    assert_eq!(unsafe { ResetWriteWatch(at as *const c_void, len) }, 0);
}

/// Writes a zero to every page of `[at, at + len)`, as a title has written
/// the memory it has the card read. wine needs it: it watches writes by
/// keeping a page read-only until the first one, and the driver cannot pin a
/// read-only page (the import then fails for want of device memory).
pub(crate) fn touch(at: usize, len: usize) {
    for page in (at..at + len).step_by(4096) {
        // SAFETY: fresh committed memory of the test's, nothing else uses it.
        unsafe { (page as *mut u8).write_volatile(0) };
    }
}
