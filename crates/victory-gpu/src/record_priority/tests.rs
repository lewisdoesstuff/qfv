//! A thread's priority as the recording threads' is raised and given back.
//! Each test runs on a thread of its own: a priority is the thread's alone.

use windows_sys::Win32::System::Threading::{
    THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_LOWEST, THREAD_PRIORITY_NORMAL,
};

use super::*;

fn own_thread(f: impl FnOnce() + Send + 'static) {
    let done = std::thread::spawn(f).join();
    if let Err(why) = done {
        std::panic::resume_unwind(why);
    }
}

fn priority() -> i32 {
    // SAFETY: the pseudo handle of the calling thread.
    unsafe { GetThreadPriority(GetCurrentThread()) }
}

fn set(priority: i32) {
    // SAFETY: the pseudo handle of the calling thread.
    assert_ne!(
        unsafe { SetThreadPriority(GetCurrentThread(), priority) },
        0
    );
}

#[test]
fn a_recording_thread_is_raised_and_given_its_priority_back() {
    for before in [
        THREAD_PRIORITY_LOWEST,
        THREAD_PRIORITY_NORMAL,
        THREAD_PRIORITY_ABOVE_NORMAL,
    ] {
        own_thread(move || {
            set(before);
            raise(THREAD_PRIORITY_HIGHEST);
            assert_eq!(priority(), THREAD_PRIORITY_HIGHEST);
            restore();
            assert_eq!(priority(), before);
        });
    }
}

/// The title's own time-critical thread stays so, and is not one to restore.
#[test]
fn a_priority_above_is_never_lowered() {
    own_thread(|| {
        set(THREAD_PRIORITY_TIME_CRITICAL);
        raise(THREAD_PRIORITY_HIGHEST);
        assert_eq!(priority(), THREAD_PRIORITY_TIME_CRITICAL);
        restore();
        assert_eq!(priority(), THREAD_PRIORITY_TIME_CRITICAL);
    });
}

/// A thread the A/B made time-critical comes back down to `HIGHEST` with the
/// switch, and then to what it had before either.
#[test]
fn a_thread_raised_twice_goes_back_to_its_first_priority() {
    own_thread(|| {
        set(THREAD_PRIORITY_ABOVE_NORMAL);
        raise(THREAD_PRIORITY_TIME_CRITICAL);
        assert_eq!(priority(), THREAD_PRIORITY_TIME_CRITICAL);
        raise(THREAD_PRIORITY_HIGHEST);
        assert_eq!(priority(), THREAD_PRIORITY_HIGHEST);
        // The title lowers it; it is raised again.
        set(THREAD_PRIORITY_NORMAL);
        raise(THREAD_PRIORITY_HIGHEST);
        restore();
        assert_eq!(priority(), THREAD_PRIORITY_ABOVE_NORMAL);
    });
}

/// A priority the title set after the raise is the title's: a restore leaves
/// it.
#[test]
fn a_restore_leaves_a_priority_the_title_set_since() {
    own_thread(|| {
        raise(THREAD_PRIORITY_HIGHEST);
        set(THREAD_PRIORITY_LOWEST);
        restore();
        assert_eq!(priority(), THREAD_PRIORITY_LOWEST);
        // It is forgotten: a second restore does nothing either.
        set(THREAD_PRIORITY_HIGHEST);
        restore();
        assert_eq!(priority(), THREAD_PRIORITY_HIGHEST);
    });
}

/// A thread is looked at in its first reset and every [`EVERY`] after it.
#[test]
fn a_thread_is_looked_at_once_in_many_resets() {
    // What the environment asks for is the run's; the count is not.
    if !on_now() || tc_now() {
        return;
    }
    own_thread(|| {
        on_reset();
        assert_eq!(priority(), THREAD_PRIORITY_HIGHEST);
        set(THREAD_PRIORITY_NORMAL);
        for _ in 1..EVERY {
            on_reset();
            assert_eq!(priority(), THREAD_PRIORITY_NORMAL);
        }
        on_reset();
        assert_eq!(priority(), THREAD_PRIORITY_HIGHEST);
    });
}
