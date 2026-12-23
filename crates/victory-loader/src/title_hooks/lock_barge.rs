//! The title's recursive lock, which a running thread may take while others
//! sleep on it.
//!
//! **The title's lock** (32 bytes): a word `owner << 32 | n`, with `n` the
//! owner and those who wait for it, free at `!0 << 32`; a semaphore at +8; the
//! owner's count at +0x10; probes before a wait at +0x1c. When a thread
//! unlocks and others wait, it frees the owner half, leaves `n`, and posts
//! the semaphore. The one that wakes then takes the lock **without looking**.
//! That is sound because nobody else may: the lock is taken only at exactly
//! `!0 << 32`.
//!
//! So from the unlock until that sleeper has a processor again, the lock is
//! free and nobody may have it. Threads that run spin on it up to a thousand
//! times and then go to sleep as well, and every hand-over from then on costs a
//! wake-up (a lock convoy). On a console each of the title's threads has its
//! own place to run. On a PC with fewer threads than that, the sleeper may
//! wait a long time.
//!
//! **The change.** Three functions are replaced together, and any one alone
//! would be wrong:
//! - [`LOCK`] takes the lock whenever the owner half is free, whatever `n` is,
//!   and adds itself to `n`. It watches with plain loads between probes, and
//!   makes far fewer of them ([`probes_asked`]).
//! - [`SLOW`], the only path that sleeps, sleeps on the word itself and not on
//!   the semaphore, and looks at it when it wakes.
//! - [`POST`], which only the two unlocks call, wakes one thread that sleeps on
//!   that address.
//!
//! **No wake-up is lost.** A thread that waits is counted in `n` from before
//! its first sleep until it owns the lock, and it counts itself in only while
//! somebody owns the lock. Every unlock that leaves somebody counted wakes one
//! sleeper. A thread goes to sleep only if the word is still the one, with an
//! owner, that it looked at last. So whenever the lock is free and a thread is
//! counted, one of them is awake and about to look.
//!
//! **Why not the title's semaphore.** Its posts would pile up: each unlock
//! while a woken thread has not run yet posts once more, and later sleepers
//! would use those posts up without sleeping. And the post writes to the lock
//! after giving it away, when a thread that is awake may already have taken
//! it, let it go and freed it. Waking an address touches no memory.
//!
//! The title's unlocks and its try-lock stay as they are. The lock is not fair,
//! as Windows' own critical section is not.
//!
//! [`crate::spin_fixes`] replaces the first function without this. With both
//! asked for, this one is placed.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, Ordering::Relaxed};

use super::{Class, Draft, Hook, Refused, title, title_block};

pub static HOOK: Hook = Hook {
    name: "lock-barge",
    switch: "VICTORY_HOOK_LOCK_BARGE",
    class: Class::Parity,
    what: "the title's lock: a running thread may take a free lock that others sleep on",
    plan,
    // The two ways of waiting cannot be mixed while threads wait.
    live: None,
    report: Some(report),
};

/// `lock(rcx)`: three pushes.
const LOCK: usize = 0x4B40;
const LOCK_CODE: [u8; 5] = [0x41, 0x57, 0x41, 0x56, 0x56];
/// `slow(rcx lock, edx thread, r8 seen) -> al`: a jump to its body. The lock
/// above and one without probes are its only callers.
const SLOW: usize = 0xA7_C330;
const SLOW_CODE: [u8; 5] = [0xE9, 0x0B, 0x00, 0x00, 0x00];
/// `post(rcx lock)`: three pushes and the frame.
const POST: usize = 0x1_9C50;
const POST_CODE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30];
/// The ends of the two unlocks, which stay: they go to the post if the word
/// they replaced counted more than the owner (`test edx, ~1 ; jne post`).
const UNLOCKS: [(usize, [u8; 12]); 2] = [
    (
        0x4D9_DAD6,
        [
            0xF7, 0xC2, 0xFE, 0xFF, 0xFF, 0xFF, 0x0F, 0x85, 0x6E, 0xC1, 0x27, 0xFB,
        ],
    ),
    (
        0x4DE_B52B,
        [
            0xF7, 0xC2, 0xFE, 0xFF, 0xFF, 0xFF, 0x0F, 0x85, 0x19, 0xE7, 0x22, 0xFB,
        ],
    ),
];
/// `GetCurrentThreadId`'s thunk, and where the title keeps the id in its TLS
/// block (`!0`: not asked yet).
const THREAD_ID: usize = 0x10D_65A0;
const TLS_THREAD_ID: usize = 0x1454;

const COUNT: usize = 0x10;
const PROBES: usize = 0x1C;
/// The owner half of a free lock.
const NOBODY: u32 = !0;

/// Probes of a held lock before a thread sleeps, at most (the lock's own
/// number, 1,000 nearly everywhere, if that is less).
static MOST_PROBES: AtomicU32 = AtomicU32::new(64);

static SLEPT: AtomicU64 = AtomicU64::new(0);
static BARGED: AtomicU64 = AtomicU64::new(0);
static WOKE_FOR_NOTHING: AtomicU64 = AtomicU64::new(0);

/// The switch's value: `1` for the default number of probes, or the number.
fn probes_asked(value: &str) -> Result<u32, Refused> {
    if super::is_on(value) {
        return Ok(64);
    }
    value
        .trim()
        .parse()
        .ok()
        .filter(|n| (2..=4096).contains(n))
        .ok_or_else(|| Refused::Value(format!("{value}: expected 1, or 2 to 4096 probes")))
}

fn plan(d: &mut Draft, value: &str) -> Result<String, Refused> {
    let probes = probes_asked(value)?;
    MOST_PROBES.store(probes, Relaxed);
    for (at, code) in &UNLOCKS {
        d.relies_on("unlock", *at, code)?;
    }
    let (lock, slow, post) = (
        lock as *const () as usize,
        slow as *const () as usize,
        post as *const () as usize,
    );
    d.replace("the lock", LOCK, &LOCK_CODE, lock)?;
    d.replace("the lock's wait", SLOW, &SLOW_CODE, slow)?;
    d.replace("the lock's wake-up", POST, &POST_CODE, post)?;
    Ok(format!("{probes} probes before a wait"))
}

fn report() -> String {
    format!(
        "{} waits, {} times taken past sleepers, {} wake-ups that found it taken",
        SLEPT.load(Relaxed),
        BARGED.load(Relaxed),
        WOKE_FOR_NOTHING.load(Relaxed),
    )
}

/// This thread's id as the title keeps it.
fn thread_id() -> u32 {
    let at = (title_block() + TLS_THREAD_ID) as *mut u32;
    // SAFETY: this thread's own block of the title's TLS.
    let known = unsafe { at.read() };
    if known != NOBODY {
        return known;
    }
    // SAFETY: the title's thunk of an import.
    let ask: extern "win64" fn() -> u32 = unsafe { std::mem::transmute(title(THREAD_ID)) };
    let id = ask();
    // SAFETY: as above.
    unsafe { at.write(id) };
    id
}

/// In place of the title's lock.
extern "win64" fn lock(at: usize) {
    // SAFETY: the title locks one of its locks.
    unsafe { acquire(at, thread_id(), MOST_PROBES.load(Relaxed)) };
}

/// In place of its slow path: always returns with the lock taken.
extern "win64" fn slow(at: usize, thread: u32, _seen: u64) -> u64 {
    // SAFETY: as above.
    unsafe { sleep_for(at, thread, MOST_PROBES.load(Relaxed)) };
    1
}

/// In place of the unlocks' post: the lock is free already, and may be gone.
extern "win64" fn post(at: usize) {
    wake(at);
}

/// Sleeps until the word at `at` is woken, unless it is not `seen` any more.
/// May return for no reason. The time is a safety net: whoever wakes looks.
///
/// # Safety
/// `at` is a live lock.
#[cfg(windows)]
unsafe fn park(at: usize, seen: u64) {
    // SAFETY: the caller's promise; `seen` lives through the call.
    unsafe {
        windows_sys::Win32::System::Threading::WaitOnAddress(
            at as *const _,
            (&raw const seen).cast(),
            size_of::<u64>(),
            1000,
        )
    };
}

/// Wakes one thread that sleeps on `at`. Reads and writes nothing there.
#[cfg(windows)]
fn wake(at: usize) {
    // SAFETY: only the address is used.
    unsafe { windows_sys::Win32::System::Threading::WakeByAddressSingle(at as *const _) };
}

/// Hosts without `WaitOnAddress` (tests): one place to sleep for all locks.
#[cfg(not(windows))]
static PLACE: (std::sync::Mutex<()>, std::sync::Condvar) =
    (std::sync::Mutex::new(()), std::sync::Condvar::new());

/// # Safety
/// `at` is a live lock.
#[cfg(not(windows))]
unsafe fn park(at: usize, seen: u64) {
    let guard = PLACE.0.lock().unwrap();
    // SAFETY: the caller's promise.
    if unsafe { &*(at as *const AtomicU64) }.load(Ordering::SeqCst) == seen {
        let _ = PLACE
            .1
            .wait_timeout(guard, std::time::Duration::from_secs(1));
    }
}

#[cfg(not(windows))]
fn wake(_at: usize) {
    drop(PLACE.0.lock().unwrap());
    PLACE.1.notify_all();
}

fn owner(word: u64) -> u32 {
    (word >> 32) as u32
}

/// Takes the lock if its owner half is free: `counted` if this thread is in
/// its count already.
///
/// # Safety
/// `at` is a live lock of this layout.
unsafe fn take(at: usize, thread: u32, counted: bool) -> bool {
    // SAFETY: the caller's promise.
    let word = unsafe { &*(at as *const AtomicU64) };
    let mut seen = word.load(Relaxed);
    while owner(seen) == NOBODY {
        let n = seen as u32 + u32::from(!counted);
        let mine = u64::from(thread) << 32 | u64::from(n);
        match word.compare_exchange_weak(seen, mine, Ordering::Acquire, Relaxed) {
            Ok(_) => {
                // SAFETY: owned now: only this thread writes the count.
                unsafe { ((at + COUNT) as *mut u32).write(1) };
                if !counted && n > 1 {
                    BARGED.fetch_add(1, Relaxed);
                }
                return true;
            }
            Err(now) => seen = now,
        }
    }
    false
}

/// Watches the lock for `probes` looks, and takes it when it is free.
///
/// # Safety
/// As [`take`].
unsafe fn watch(at: usize, thread: u32, probes: u32, counted: bool) -> bool {
    let mut pauses = 1;
    for _ in 0..probes {
        // SAFETY: the caller's promise.
        if unsafe { take(at, thread, counted) } {
            return true;
        }
        for _ in 0..pauses {
            std::hint::spin_loop();
        }
        pauses = (pauses * 2).min(8);
    }
    false
}

/// The whole lock.
///
/// # Safety
/// As [`take`].
unsafe fn acquire(at: usize, thread: u32, probes: u32) {
    // SAFETY: the caller's promise.
    unsafe {
        let word = &*(at as *const AtomicU64);
        if owner(word.load(Relaxed)) == thread {
            let count = (at + COUNT) as *mut u32;
            count.write(count.read().wrapping_add(1));
            return;
        }
        let probes = probes.min(((at + PROBES) as *const u32).read());
        if take(at, thread, false) || watch(at, thread, probes, false) {
            return;
        }
        sleep_for(at, thread, probes);
    }
}

/// Counts this thread in, and sleeps until it has the lock.
///
/// # Safety
/// As [`take`].
unsafe fn sleep_for(at: usize, thread: u32, probes: u32) {
    // SAFETY: the caller's promise.
    unsafe {
        let word = &*(at as *const AtomicU64);
        // Count in, but only behind an owner: its unlock is what wakes.
        let mut seen = word.load(Relaxed);
        loop {
            if owner(seen) == NOBODY {
                if take(at, thread, false) {
                    return;
                }
                seen = word.load(Relaxed);
                continue;
            }
            match word.compare_exchange_weak(seen, seen + 1, Ordering::AcqRel, Relaxed) {
                Ok(_) => break,
                Err(now) => seen = now,
            }
        }
        SLEPT.fetch_add(1, Relaxed);
        loop {
            let seen = word.load(Ordering::SeqCst);
            if owner(seen) != NOBODY {
                park(at, seen);
            }
            // Awake: somebody may have been quicker. Look for a while, since
            // the next chance costs another wake-up.
            if take(at, thread, true) || watch(at, thread, probes, true) {
                return;
            }
            WOKE_FOR_NOTHING.fetch_add(1, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C, align(32))]
    struct Lock {
        word: AtomicU64,
        semaphore: AtomicU64,
        count: AtomicU32,
        _pad: [u32; 2],
        probes: AtomicU32,
    }

    const FREE: u64 = (NOBODY as u64) << 32;

    impl Lock {
        fn new(word: u64) -> Lock {
            Lock {
                word: AtomicU64::new(word),
                semaphore: AtomicU64::new(0x7F),
                count: AtomicU32::new(0),
                _pad: [0; 2],
                probes: AtomicU32::new(1000),
            }
        }
        fn at(&self) -> usize {
            std::ptr::from_ref(self) as usize
        }
        /// The title's unlock, step for step. Whether it goes to the post.
        fn unlock(&self) -> bool {
            let mut seen = self.word.load(Relaxed);
            if self.count.fetch_sub(1, Relaxed) != 1 {
                return false;
            }
            loop {
                let free = u64::from((seen as u32).wrapping_sub(1)) | FREE;
                match self
                    .word
                    .compare_exchange(seen, free, Ordering::SeqCst, Relaxed)
                {
                    Ok(_) => break,
                    Err(now) => seen = now,
                }
            }
            seen as u32 & !1 != 0
        }
    }

    #[test]
    fn barge_layout_is_the_titles() {
        assert_eq!(std::mem::offset_of!(Lock, semaphore), 8);
        assert_eq!(std::mem::offset_of!(Lock, count), COUNT);
        assert_eq!(std::mem::offset_of!(Lock, probes), PROBES);
        assert_eq!(size_of::<Lock>(), 32);
    }

    #[test]
    fn barge_takes_recurses_and_passes_sleepers() {
        let l = Lock::new(FREE);
        // SAFETY: a test lock, here and below.
        unsafe { acquire(l.at(), 7, 16) };
        unsafe { acquire(l.at(), 7, 16) };
        assert_eq!(l.word.load(Relaxed), 7 << 32 | 1);
        assert_eq!(l.count.load(Relaxed), 2);
        assert!(!l.unlock() && !l.unlock());
        assert_eq!(l.word.load(Relaxed), FREE);
        // Free with two sleepers counted: taken, and they stay counted.
        l.word.store(FREE | 2, Relaxed);
        unsafe { acquire(l.at(), 9, 16) };
        assert_eq!(l.word.load(Relaxed), 9 << 32 | 3);
        assert!(l.unlock(), "a sleeper is told");
        assert_eq!(l.word.load(Relaxed), FREE | 2);
    }

    #[test]
    fn barge_a_counted_thread_does_not_count_twice() {
        let l = Lock::new(FREE | 1);
        // SAFETY: a test lock.
        assert!(unsafe { take(l.at(), 7, true) });
        assert_eq!(l.word.load(Relaxed), 7 << 32 | 1);
        assert!(!unsafe { take(l.at(), 8, true) }, "it has an owner");
        assert!(!l.unlock(), "nobody else is counted");
    }

    /// Real threads, the title's unlock: never two owners, and nobody is left
    /// asleep. The lock goes the moment its last user is done, as the title
    /// may free one, so a late wake-up must not touch it.
    #[test]
    fn serial_barge_excludes_and_never_strands_a_thread() {
        for round in 0..20 {
            let l = std::sync::Arc::new(Lock::new(FREE));
            let inside = std::sync::Arc::new(AtomicU32::new(0));
            let total = std::sync::Arc::new(AtomicU64::new(0));
            let threads: Vec<_> = (1..=8u32)
                .map(|id| {
                    let (l, inside, total) = (l.clone(), inside.clone(), total.clone());
                    std::thread::spawn(move || {
                        for k in 0..400u32 {
                            // Few probes: most waits sleep.
                            // SAFETY: a test lock.
                            unsafe { acquire(l.at(), id, (k + round) % 3) };
                            assert_eq!(inside.fetch_add(1, Relaxed), 0, "two owners");
                            total.store(total.load(Relaxed) + 1, Relaxed);
                            if k % 64 == 0 {
                                std::thread::yield_now();
                            }
                            inside.fetch_sub(1, Relaxed);
                            if l.unlock() {
                                wake(l.at());
                            }
                        }
                    })
                })
                .collect();
            for t in threads {
                t.join().unwrap();
            }
            assert_eq!(total.load(Relaxed), 8 * 400);
            assert_eq!(l.word.load(Relaxed), FREE, "nobody left");
        }
    }

    #[test]
    fn barge_switch_values() {
        assert_eq!(probes_asked("1"), Ok(64));
        assert_eq!(probes_asked("on"), Ok(64));
        assert_eq!(probes_asked("200"), Ok(200));
        assert!(probes_asked("5000").is_err() && probes_asked("fast").is_err());
    }
}
