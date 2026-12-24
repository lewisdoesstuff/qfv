//! The title's life cycle. A console title is never told it is closing:
//! quitting it or launching a new game first suspends it (its suspend
//! routines run, and it has a second to save) and then ends the process.
//! Closing the title's window does the same here; a new launch then starts
//! `victory` again, which waits for this process to be gone.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use windows_sys::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
use windows_sys::Win32::UI::WindowsAndMessaging::{self as wm, HMENU};
use windows_sys::core::{PCSTR, PCWSTR, w};

use crate::{HleModule, hle_export};

type Routine = extern "system" fn(quiesced: u8, context: *mut c_void);

/// Registration id, routine and context of each suspend routine.
static ROUTINES: Mutex<Vec<(usize, Routine, usize)>> = Mutex::new(Vec::new());

fn routines() -> MutexGuard<'static, Vec<(usize, Routine, usize)>> {
    ROUTINES.lock().unwrap_or_else(|e| e.into_inner())
}

/// How long the console lets suspend routines run before it ends the title.
const SUSPEND_DEADLINE: Duration = Duration::from_secs(1);

const ERROR_INVALID_PARAMETER: u32 = 87;

pub extern "system" fn RegisterAppStateChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    let Some(routine) = routine else {
        return ERROR_INVALID_PARAMETER;
    };
    if registration.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    routines().push((id, routine, context as usize));
    // SAFETY: checked non-null; the title passes room for its registration.
    unsafe { registration.write(id) };
    0
}

pub extern "system" fn UnregisterAppStateChangeNotification(registration: usize) {
    routines().retain(|&(id, ..)| id != registration);
}

/// The window procedure a title window had before ours.
const TITLE_PROC: PCWSTR = w!("victory.wndproc");

// The window the player sees is never the title's. The title makes one
// top-level window (its project name is the text, `Americas`) for a swap
// chain it would present to, but the presenters here flip into the window
// of their own (`victory_gpu`'s `window`), so the title's would sit next to
// it as a second, blank window. A top-level title window is made
// message-only instead: never shown, no taskbar button, not in the focus
// order. It stays a real window of the title's thread, with its size
// (fitted), its procedure and its messages, so the title can still query it,
// pump it and subclass it. The title's input comes from GameInput (polled,
// not window messages), which looks at the process's foreground window, now
// ours. Set `VICTORY_TITLE_WINDOW=1` to show the title's own window as well.

/// The parent to make a window of the title's with: the message-only
/// parent for a top-level window (no parent, not a child), else `parent`.
fn parent_for(parent: HWND, style: u32) -> HWND {
    if parent.is_null() && style & wm::WS_CHILD == 0 && !title_window_shown() {
        wm::HWND_MESSAGE
    } else {
        parent
    }
}

/// `VICTORY_TITLE_WINDOW=1`: the title's own top-level window is made as it
/// asks (shown beside ours), for a look at what the title does with it.
fn title_window_shown() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TITLE_WINDOW").is_some_and(|v| v == "1"))
}

pub extern "system" fn CreateWindowExW(
    ex_style: u32,
    class: PCWSTR,
    name: PCWSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let (x, y, width, height) = fit(parent, x, y, width, height);
    // SAFETY: the title's own arguments, forwarded (the size fitted, a
    // top-level window made message-only).
    let hwnd = unsafe {
        wm::CreateWindowExW(
            ex_style,
            class,
            name,
            style,
            x,
            y,
            width,
            height,
            parent_for(parent, style),
            menu,
            instance,
            param,
        )
    };
    hook(hwnd);
    hwnd
}

/// See [`CreateWindowExW`].
pub extern "system" fn CreateWindowExA(
    ex_style: u32,
    class: PCSTR,
    name: PCSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let (x, y, width, height) = fit(parent, x, y, width, height);
    // SAFETY: the title's own arguments, forwarded (the size fitted, a
    // top-level window made message-only).
    let hwnd = unsafe {
        wm::CreateWindowExA(
            ex_style,
            class,
            name,
            style,
            x,
            y,
            width,
            height,
            parent_for(parent, style),
            menu,
            instance,
            param,
        )
    };
    hook(hwnd);
    hwnd
}

/// A console title sizes its window to its render target (
/// the title: 3840x2160 on a Series X), which can exceed the host's screen.
/// A top-level window larger than the work area is shrunk to fit, keeping
/// its proportions, and centred; what it shows is scaled to it (the swap
/// chain stretches).
fn fit(parent: HWND, x: i32, y: i32, width: i32, height: i32) -> (i32, i32, i32, i32) {
    let mut area = RECT::default();
    // SAFETY: `area` receives the primary monitor's work area.
    let known =
        unsafe { wm::SystemParametersInfoW(wm::SPI_GETWORKAREA, 0, (&raw mut area).cast(), 0) };
    let fitted = fit_into(&area, width, height);
    if !parent.is_null() || known == 0 || fitted == (width, height) {
        return (x, y, width, height);
    }
    tracing::info!(width, height, to = ?fitted, "title window fitted to the screen");
    let (w, h) = fitted;
    let left = area.left + (area.right - area.left - w) / 2;
    let top = area.top + (area.bottom - area.top - h) / 2;
    (left, top, w, h)
}

/// `width` x `height` scaled down to fit `area`, or unchanged if it fits
/// (or is `CW_USEDEFAULT`).
fn fit_into(area: &RECT, width: i32, height: i32) -> (i32, i32) {
    let (aw, ah) = (area.right - area.left, area.bottom - area.top);
    if width <= 0 || height <= 0 || aw <= 0 || ah <= 0 || (width <= aw && height <= ah) {
        return (width, height);
    }
    let scale = f64::min(
        f64::from(aw) / f64::from(width),
        f64::from(ah) / f64::from(height),
    );
    (
        (f64::from(width) * scale) as i32,
        (f64::from(height) * scale) as i32,
    )
}

/// Puts our procedure in front of the title's.
fn hook(hwnd: HWND) {
    if hwnd.is_null() {
        return;
    }
    // SAFETY: a window this thread just created. The title's procedure is
    // stored before ours can run.
    unsafe {
        let title = wm::GetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC);
        wm::SetPropW(hwnd, TITLE_PROC, title as *mut c_void);
        wm::SetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC, window_proc as *const () as isize);
    }
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // A user close (close button, Alt+F4, window or taskbar menu); a
    // console title never sees one, nor a WM_CLOSE from it.
    if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_CLOSE as usize {
        end_title("window closed", Box::new(|| {}));
        return 0;
    }
    // Alt or F10 puts a window into menu mode: the system runs a modal menu
    // loop on the thread that owns the window, which is the title's. The
    // title then stops (no frames, no input) until a key ends the loop, and
    // nothing shows it, since the window has no menu bar;
    // the title aborts itself about half a minute later. A console has no window
    // menu. The mouse still opens it from the title bar.
    if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_KEYMENU as usize {
        return 0;
    }
    // Alt+Enter toggles borderless full screen (the title never sees it;
    // D3D12's own exclusive switch is off, `DXGI_MWA_NO_ALT_ENTER`), F8 and
    // Shift+F8 show, hide and step the stats overlay (consumed here too, so
    // the system's menu key never reaches the window), and mouse look hides
    // the cursor over the client area (`victory_gpu::window_mode`, derived
    // from Project Luna, GPL-3.0).
    if let Some(r) = victory_gpu::window_mode::handle(hwnd as isize, message, wparam, lparam) {
        return r;
    }
    // SAFETY: the procedure `hook` stored, called the way the system would.
    unsafe {
        let title = wm::GetPropW(hwnd, TITLE_PROC);
        if message == wm::WM_NCDESTROY {
            wm::RemovePropW(hwnd, TITLE_PROC);
        }
        let title = std::mem::transmute::<*mut c_void, wm::WNDPROC>(title);
        wm::CallWindowProcW(title, hwnd, message, wparam, lparam)
    }
}

/// Suspends the title as the console does when it ends it, runs `then`
/// (once), then ends the process. Returns at once; later calls do nothing.
pub(crate) fn end_title(why: &'static str, then: Box<dyn FnOnce() + Send>) {
    static ENDING: AtomicBool = AtomicBool::new(false);
    if ENDING.swap(true, Ordering::SeqCst) {
        return;
    }
    let suspend = routines().clone();
    tracing::info!(routines = suspend.len(), "{why}: suspending the title");
    // Whoever comes first (the routines or the deadline) runs `then`; the
    // other waits for it, so the process never ends halfway through.
    let then = std::sync::Arc::new(Mutex::new(Some(then)));
    let finish = move |how: &str| {
        let mut then = then.lock().unwrap_or_else(|e| e.into_inner());
        tracing::info!("{how}; ending the title");
        if let Some(then) = then.take() {
            then();
        }
        end();
    };
    let late = finish.clone();
    // Not on the calling thread: titles hand the suspend to their window
    // thread and wait for it inside the routine.
    std::thread::spawn(move || {
        for (_, routine, context) in suspend {
            routine(1, context as *mut c_void);
        }
        finish("title suspended");
    });
    std::thread::spawn(move || {
        std::thread::sleep(SUSPEND_DEADLINE);
        late("title did not finish suspending in time");
    });
}

/// Set in the environment of a relaunched `victory`: an inherited handle
/// of the process it replaces.
const RELAUNCHED_FROM: &str = "VICTORY_RELAUNCHED_FROM";

/// Starts `victory` again with `args` (after the title has suspended); the
/// new process waits until this one has ended.
pub(crate) fn relaunch(args: Vec<std::ffi::OsString>) {
    use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
    let mut me: HANDLE = std::ptr::null_mut();
    // SAFETY: an inheritable duplicate of our own process handle.
    let duplicated = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            GetCurrentProcess(),
            GetCurrentProcess(),
            &mut me,
            0,
            1,
            DUPLICATE_SAME_ACCESS,
        )
    } != 0;
    let spawned = std::env::current_exe().and_then(|exe| {
        let mut command = std::process::Command::new(exe);
        command.args(&args);
        if duplicated {
            command.env(RELAUNCHED_FROM, (me as usize).to_string());
        }
        command.spawn()
    });
    match spawned {
        Ok(child) => tracing::info!(pid = child.id(), ?args, "relaunched"),
        Err(e) => tracing::warn!(%e, "relaunch failed; the title just ends"),
    }
}

/// In a relaunched `victory`: waits (30 s at most) for the process it
/// replaces to be gone, so the two never share the title's files.
pub fn wait_for_previous() {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::WaitForSingleObject;
    let Some(handle) = std::env::var(RELAUNCHED_FROM)
        .ok()
        .and_then(|h| h.parse::<usize>().ok())
    else {
        return;
    };
    // SAFETY: removing our own variable before any other thread reads it.
    unsafe { std::env::remove_var(RELAUNCHED_FROM) };
    let handle = handle as HANDLE;
    // SAFETY: the inherited process handle the previous process gave us.
    unsafe {
        WaitForSingleObject(handle, 30_000);
        CloseHandle(handle);
    }
}

/// A PGO-instrumented build (`--cfg victory_pgo`, rbuild's `RB_PGO=gen`):
/// the profiler runtime writes its counters at exit through the CRT, which
/// `TerminateProcess` skips, so [`end`] has them written first.
#[cfg(victory_pgo)]
pub(crate) fn write_pgo_profile() {
    unsafe extern "C" {
        fn __llvm_profile_write_file() -> i32;
    }
    // SAFETY: the profiler runtime's own entry point, linked into an
    // instrumented build; it writes the counters to its file.
    let written = unsafe { __llvm_profile_write_file() };
    tracing::info!(written, "PGO profile written (victory_pgo)");
}

pub(super) fn end() {
    // Mouse look's cursor clip does not outlive the title.
    super::gameinput::release_mouse();
    // A PlayStation pad read over HID would rumble on until switched off.
    super::gameinput::stop_rumble();
    // The save the title wrote when it was suspended may still be queued.
    super::xgamesave::finish_saves(super::xgamesave::FINISH_WITHIN);
    // WP-M21: under vk, the host-memory and texture-source lines once more.
    #[cfg(windows)]
    victory_gpu::log_vk_memory_at_exit();
    #[cfg(victory_pgo)]
    write_pgo_profile();
    // SAFETY: ends this process, as the console ends a suspended title.
    unsafe { TerminateProcess(GetCurrentProcess(), 0) };
}

pub(crate) fn module() -> HleModule {
    // A close of the backends' own window (the flip's) ends the title as a
    // close of its window does.
    victory_gpu::on_window_close(|| end_title("window closed", Box::new(|| {})));
    HleModule {
        name: "lifecycle",
        dlls: &[
            "api-ms-win-core-psm-appnotify-*",
            "ext-ms-win-rtcore-ntuser-window-*",
        ],
        exports: vec![
            hle_export!(RegisterAppStateChangeNotification),
            hle_export!(UnregisterAppStateChangeNotification),
            hle_export!(CreateWindowExW),
            hle_export!(CreateWindowExA),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "system" fn noop(_: u8, _: *mut c_void) {}

    #[test]
    fn registrations_come_and_go() {
        let (mut a, mut b) = (0, 0);
        assert_eq!(
            RegisterAppStateChangeNotification(Some(noop), std::ptr::null_mut(), &mut a),
            0
        );
        assert_eq!(
            RegisterAppStateChangeNotification(Some(noop), std::ptr::null_mut(), &mut b),
            0
        );
        UnregisterAppStateChangeNotification(a);
        let left: Vec<_> = routines().iter().map(|r| r.0).collect();
        assert_eq!(left, [b]);
    }

    #[test]
    fn oversized_windows_shrink_to_the_screen() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        assert_eq!(fit_into(&area, 3840, 2160), (1848, 1040));
        assert_eq!(fit_into(&area, 1280, 720), (1280, 720));
        assert_eq!(
            fit_into(&area, wm::CW_USEDEFAULT, 0),
            (wm::CW_USEDEFAULT, 0)
        );
    }

    #[test]
    fn only_top_level_windows_are_made_message_only() {
        let owner = 0x1234 as HWND;
        assert_eq!(
            parent_for(
                std::ptr::null_mut(),
                wm::WS_OVERLAPPEDWINDOW | wm::WS_VISIBLE
            ),
            wm::HWND_MESSAGE
        );
        assert_eq!(
            parent_for(std::ptr::null_mut(), wm::WS_POPUP),
            wm::HWND_MESSAGE
        );
        // A child, an owned window and a message-only one are the title's own.
        assert_eq!(parent_for(owner, wm::WS_POPUP), owner);
        assert_eq!(parent_for(owner, wm::WS_CHILD), owner);
        assert_eq!(parent_for(wm::HWND_MESSAGE, 0), wm::HWND_MESSAGE);
        assert!(parent_for(std::ptr::null_mut(), wm::WS_CHILD).is_null());
    }

    /// `EnumWindows` callback: notes in `(window, found)` that `window` came by.
    unsafe extern "system" fn lists(window: HWND, data: LPARAM) -> i32 {
        // SAFETY: `data` is the `(HWND, bool)` the caller passed.
        let (wanted, found) = unsafe { &mut *(data as *mut (HWND, bool)) };
        *found |= window == *wanted;
        1
    }

    /// The title's `Americas` window is not a top-level window (the flip's
    /// is the one the player sees, and the one `Process.MainWindowHandle`
    /// finds), yet still answers the title's queries with its size.
    #[test]
    fn the_title_window_is_not_a_top_level_window() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("victory.test.title-window"),
            wm::WS_OVERLAPPEDWINDOW | wm::WS_VISIBLE,
            0,
            0,
            320,
            200,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        // SAFETY: our window, owned by this thread.
        unsafe {
            // It is among the message-only windows, and not among the
            // top-level ones the system enumerates, even after a `ShowWindow`.
            wm::ShowWindow(hwnd, wm::SW_SHOW);
            let found = wm::FindWindowExW(
                wm::HWND_MESSAGE,
                null,
                std::ptr::null(),
                w!("victory.test.title-window"),
            );
            assert_eq!(found, hwnd);
            let mut listed = (hwnd, false);
            wm::EnumWindows(Some(lists), (&raw mut listed) as LPARAM);
            assert!(
                !listed.1,
                "the top-level windows (taskbar, MainWindowHandle) list it"
            );
            let mut rect = RECT::default();
            assert_ne!(wm::GetClientRect(hwnd, &mut rect), 0);
            assert!(rect.right > 0 && rect.bottom > 0);
            wm::DestroyWindow(hwnd);
        }
    }

    #[test]
    fn hooked_windows_still_reach_the_title_procedure() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("before"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        let mut text = [0u16; 16];
        // SAFETY: our window; the buffer holds 16 characters.
        unsafe {
            wm::SetWindowTextW(hwnd, w!("after"));
            let n = wm::GetWindowTextW(hwnd, text.as_mut_ptr(), 16);
            assert_eq!(String::from_utf16_lossy(&text[..n as usize]), "after");
            assert!(!wm::GetPropW(hwnd, TITLE_PROC).is_null());
            wm::DestroyWindow(hwnd);
        }
    }

    thread_local! {
        /// The system commands `recording` received, low four bits cleared.
        static COMMANDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Stands in for a title's procedure: notes system commands and acts
    /// on none of them (no menu loop, no minimising).
    extern "system" fn recording(
        hwnd: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if message == wm::WM_SYSCOMMAND {
            COMMANDS.with(|c| c.borrow_mut().push(wparam & 0xFFF0));
            return 0;
        }
        // SAFETY: the system's default procedure, called as the system would.
        unsafe { wm::DefWindowProcW(hwnd, message, wparam, lparam) }
    }

    #[test]
    fn the_keyboard_menu_never_reaches_the_title() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("menu"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        // SAFETY: our window, owned by this thread, so each message is
        // handled before SendMessageW returns. `recording` stands in for the
        // title's procedure and the original is put back before the window
        // is destroyed.
        unsafe {
            let title = wm::GetPropW(hwnd, TITLE_PROC);
            wm::SetPropW(hwnd, TITLE_PROC, recording as *const () as *mut c_void);
            let command = |c: u32, key: u8| {
                wm::SendMessageW(hwnd, wm::WM_SYSCOMMAND, c as usize, LPARAM::from(key))
            };
            command(wm::SC_KEYMENU, 0); // Alt or F10
            command(wm::SC_KEYMENU, b' '); // Alt+Space
            command(wm::SC_KEYMENU | 1, 0); // the low bits are the system's
            command(wm::SC_MINIMIZE, 0);
            wm::SetPropW(hwnd, TITLE_PROC, title);
            wm::DestroyWindow(hwnd);
        }
        let seen = COMMANDS.with(|c| c.borrow().clone());
        assert_eq!(seen, [wm::SC_MINIMIZE as usize]);
    }

    thread_local! {
        /// The key messages `keys_seen` received.
        static KEYS: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    extern "system" fn keys_seen(
        hwnd: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if (wm::WM_KEYFIRST..=wm::WM_KEYLAST).contains(&message) {
            KEYS.with(|k| k.borrow_mut().push(message));
            return 0;
        }
        // SAFETY: the system's default procedure, called as the system would.
        unsafe { wm::DefWindowProcW(hwnd, message, wparam, lparam) }
    }

    /// The rest of Alt+Enter (a repeat, the key up, the character) never
    /// reaches the title; other system keys still do. (The first press
    /// toggles the window, which a test does not do to the screen.)
    #[test]
    fn alt_enter_never_reaches_the_title() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("keys"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        let alt: LPARAM = 1 << 29;
        // SAFETY: our window, owned by this thread; `keys_seen` stands in
        // for the title's procedure and the original is put back before
        // the window is destroyed.
        unsafe {
            let title = wm::GetPropW(hwnd, TITLE_PROC);
            wm::SetPropW(hwnd, TITLE_PROC, keys_seen as *const () as *mut c_void);
            wm::SendMessageW(hwnd, wm::WM_SYSKEYDOWN, 0x0D, alt | 1 << 30);
            wm::SendMessageW(hwnd, wm::WM_SYSCHAR, 0x0D, alt);
            wm::SendMessageW(hwnd, wm::WM_SYSKEYUP, 0x0D, alt);
            wm::SendMessageW(hwnd, wm::WM_SYSKEYDOWN, 0x73, alt); // Alt+F4's key
            wm::SetPropW(hwnd, TITLE_PROC, title);
            wm::DestroyWindow(hwnd);
        }
        let seen = KEYS.with(|k| k.borrow().clone());
        assert_eq!(seen, [wm::WM_SYSKEYDOWN]);
    }
}

/// Instrumented builds only: the profile [`end`] writes survives the
/// `TerminateProcess` that follows (checked in a child process, which this
/// test runs again as itself).
#[cfg(all(test, victory_pgo, windows))]
mod pgo_tests {
    #[test]
    fn the_profile_is_written_before_terminate_process() {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
        if std::env::var_os("VICTORY_PGO_CHILD").is_some() {
            super::write_pgo_profile();
            // SAFETY: ends this child process, as `end` ends the game.
            unsafe { TerminateProcess(GetCurrentProcess(), 0) };
            unreachable!();
        }
        let dir = std::env::temp_dir().join(format!("victory-pgo-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("child.profraw");
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "modules::lifecycle::pgo_tests::the_profile_is_written_before_terminate_process",
            ])
            .env("VICTORY_PGO_CHILD", "1")
            .env("LLVM_PROFILE_FILE", &file)
            .status()
            .unwrap();
        assert!(status.success(), "child ended with {status}");
        let len = std::fs::metadata(&file).map(|m| m.len()).unwrap_or(0);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(len > 0, "no profile written before TerminateProcess");
    }
}
