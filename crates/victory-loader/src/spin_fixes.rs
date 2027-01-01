//! Wave D: two of the title's hottest spin sites replaced with host
//! versions that spin politely (`VICTORY_TITLE_SPINFIX`, off; `=1` / `on`
//! places both; then `VICTORY_TITLE_SPINFIX_LOCK=0` and
//! `VICTORY_TITLE_SPINFIX_POP=0` leave each one the title's).
//!
//! **Off by default (12-19).** Both install and hash-match on 1.0.2.1 (runs
//! 2422, 2427, 2433: `done=Installed { lock: Done, pop: Done }`), with no
//! errors and a clean picture, but vice-city-drive is card-bound (the card
//! 93-100 % busy), so these runs show no gain (p50 27.3 ms with it, 27.5
//! without, 27.0 with nothing of Wave D), and run 2436 (this alone of Wave
//! D) quit by itself (exit 127; a known flake class on other builds too).
//! The place to judge it is a CPU-bound scene (the house save).
//!
//! Ported from recompdev/tequila 6995186094cefdb506b7d89f825467dd90cb66b8
//! (`apps/larp/src/hooks.rs` `critical_lock_hook`, `mpmc_pop_hook`; itself
//! from larp-more-better v0.6.3), GPL-3.0-or-later. The fork's other parts
//! of that commit are not here: the frame-heap bump at +0x31e30 (our heap
//! feed's `KIND_EXIT` hook patches the same function's exit, and a
//! replacement that returns without running it would leave the ring's
//! 0x2404/0x2004 allocations unannounced; `heap_feed_hook.rs` documents the
//! function with `r9` = count where the fork reads `r9` as an alignment), and
//! the worker futex / join wake (they need the fork's render-phase tracking,
//! which this tree does not have).
//!
//! **The sites** (game_scarlett_master.exe 1.0.2.1, image offsets; checked
//! from the image, the fork's table agrees):
//!
//! - **+0x4b40, the global recursive critical section's lock** (`(rcx lock)`;
//!   32 bytes: owner word `tid << 32 | 1 + waiters` at +0, recursion count
//!   at +0x10, spin count at +0x1c; free is `0xFFFFFFFF_00000000`). Its spin
//!   is `lock cmpxchg` then `call +0x4f4b620` (`pause; ret`) per probe, up
//!   to the lock's spin count, then the title's slow waiter +0xa7c330
//!   `(lock, tid, observed) -> al` (non-zero: it took the lock). Each probe
//!   takes the line for ownership from the holder. The replacement watches
//!   a held lock with plain loads and 1, 2, 4 `pause`s (test-and-test-and-
//!   set) and only `cmpxchg`es a free word, with the same spin budget, the
//!   same slow waiter and the same owner-word format (the title's unlock,
//!   +0x4d9dab0, is unchanged and is checked too). The thread id comes as
//!   the title gets it: its TLS block's cached id at +0x1454, else its
//!   `GetCurrentThreadId` thunk (+0x10d65a0), cached.
//! - **+0x4d9da60, the 2,048-slot bounded MPMC job-queue pop** (`(rcx
//!   queue) -> rax item, 0 empty`; dequeue cursor +4, sequences +8, items
//!   +0x2008): the same pop with `pause` on its retries (the title's loops
//!   straight back to the load).
//!
//! **Checks.** Neither site's bytes are kept here: each function, and each
//! function the replacements call or whose format they share, is compared by
//! an FNV-1a hash of its bytes ([`Sig`]; the lock without its
//! `mov r64, gs:[0x58]`, which `tls::redirect` may have rewritten). Any
//! mismatch (another build) leaves that site the title's. A site is
//! replaced by `jmp [rip+0]; dq hook` over its first 14 bytes (the
//! function's body never runs again).

use crate::resolution::Patched;

/// A range of the image compared by hash: `(start, end)` offsets from `at`.
#[derive(Debug, Clone, Copy)]
pub struct Sig {
    pub at: usize,
    pub ranges: &'static [(usize, usize)],
    pub fnv: u64,
    pub what: &'static str,
}

/// The lock: prologue (18 bytes), then past the TLS array load (9 bytes)
/// to its end (+0xc9).
pub const LOCK: Sig = Sig {
    at: 0x4b40,
    ranges: &[(0, 0x12), (0x1b, 0xc9)],
    fnv: 0x5a92_d606_3a1d_6761,
    what: "the title's critical-section lock (TTAS spin fix)",
};
/// The title's unlock (its owner-word format is the lock's).
pub const UNLOCK: Sig = Sig {
    at: 0x4d9dab0,
    ranges: &[(0, 0x30)],
    fnv: 0x52dc_34d8_4dcf_4a23,
    what: "the title's critical-section unlock",
};
/// The slow waiter's thunk and its body's first 16 bytes.
pub const SLOW_WAIT: Sig = Sig {
    at: 0xa7c330,
    ranges: &[(0, 5), (0x10, 0x20)],
    fnv: 0,
    what: "the title's critical-section slow waiter",
};
/// `GetCurrentThreadId`'s thunk (`jmp qword [rip+..]`).
pub const GET_TID: Sig = Sig {
    at: 0x10d65a0,
    ranges: &[(0, 3)],
    fnv: 0x4ae4_9519_cef1_b8e7,
    what: "the title's GetCurrentThreadId thunk",
};
/// The job-queue pop, whole (65 bytes).
pub const POP: Sig = Sig {
    at: 0x4d9da60,
    ranges: &[(0, 0x41)],
    fnv: 0x217a_05fc_0941_23a8,
    what: "the title's job-queue pop (MPMC pause fix)",
};

/// The slow waiter's two hashes (thunk, body), checked apart.
const SLOW_WAIT_THUNK_FNV: u64 = 0x0a97_e4ec_9849_6a1f;
const SLOW_WAIT_BODY_FNV: u64 = 0xdd38_f2b2_87d8_e0e6;

/// Offsets in the title's TLS block and lock.
const TLS_TID_AT: usize = 0x1454;
const LOCK_RECURSION: usize = 0x10;
const LOCK_SPIN: usize = 0x1c;
/// A free lock's owner word.
const CS_FREE_OWNER: u64 = 0xFFFF_FFFF_0000_0000;
/// Default cap on probes of a held lock for large CPUs (`> 16` LPs);
/// overridable via `VICTORY_TITLE_SPIN_CAP` (0..=4096).
const SPIN_CAP: u32 = 1024;
/// Default spin cap on `<= 12` logical processors (6c/12t and smaller, #3243).
const SPIN_CAP_SMALL: u32 = 64;
/// Default spin cap on `13..=16` logical processors (8c/16t).
const SPIN_CAP_MEDIUM: u32 = 256;

/// CPU-aware default cap on probes of a held lock before entering the title's
/// slow waiter: `64` on `<= 12` LPs, `256` on `<= 16` LPs, `1024` above.
pub fn default_spin_cap_for_lps(lps: usize) -> u32 {
    if lps <= 12 {
        SPIN_CAP_SMALL
    } else if lps <= 16 {
        SPIN_CAP_MEDIUM
    } else {
        SPIN_CAP
    }
}

fn configured_spin_cap_with(lps: usize, env: Option<&str>) -> u32 {
    env.and_then(|v| v.trim().parse::<u32>().ok())
        .map_or_else(|| default_spin_cap_for_lps(lps), |n| n.min(4096))
}

fn configured_spin_cap() -> u32 {
    let lps = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(8);
    let env = std::env::var("VICTORY_TITLE_SPIN_CAP").ok();
    configured_spin_cap_with(lps, env.as_deref())
}

/// FNV-1a, 64 bits.
pub fn fnv1a(chunks: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for c in chunks {
        for &b in *c {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Whether `sig`'s ranges hash to `fnv` in the image at `base` (`size`).
///
/// # Safety
/// The image is mapped at `base` for `size` bytes.
unsafe fn sig_is(base: usize, size: usize, sig: &Sig, ranges: &[(usize, usize)], fnv: u64) -> bool {
    let mut chunks: Vec<&[u8]> = Vec::with_capacity(ranges.len());
    for &(a, b) in ranges {
        let (Some(start), Some(end)) = (sig.at.checked_add(a), sig.at.checked_add(b)) else {
            return false;
        };
        if a > b || end > size {
            return false;
        }
        // SAFETY: inside the mapped image (checked above).
        chunks.push(unsafe { std::slice::from_raw_parts((base + start) as *const u8, b - a) });
    }
    fnv1a(&chunks) == fnv
}

/// # Safety
/// As [`sig_is`].
unsafe fn matches(base: usize, size: usize, sig: &Sig) -> bool {
    // SAFETY: the caller's promise.
    unsafe { sig_is(base, size, sig, sig.ranges, sig.fnv) }
}

/// # Safety
/// As [`sig_is`].
unsafe fn slow_wait_matches(base: usize, size: usize) -> bool {
    // SAFETY: the caller's promise.
    unsafe {
        sig_is(
            base,
            size,
            &SLOW_WAIT,
            &SLOW_WAIT.ranges[..1],
            SLOW_WAIT_THUNK_FNV,
        ) && sig_is(
            base,
            size,
            &SLOW_WAIT,
            &SLOW_WAIT.ranges[1..],
            SLOW_WAIT_BODY_FNV,
        )
    }
}

/// Hook parameters published before the patch jump is written.
/// Stored as plain atomics so `lock_hook` avoids `OnceLock` state checks and
/// panic landing pads on every critical-section acquisition.
static LOCK_BASE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static LOCK_TLS_INDEX: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
static EFFECTIVE_SPIN_CAP: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(SPIN_CAP);
static LOCK_INSTALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn publish_state(base: usize, tls_index: Option<u32>) {
    use std::sync::atomic::Ordering;
    LOCK_TLS_INDEX.store(tls_index.unwrap_or(u32::MAX), Ordering::Relaxed);
    EFFECTIVE_SPIN_CAP.store(configured_spin_cap(), Ordering::Relaxed);
    LOCK_BASE.store(base, Ordering::Release);
}

/// Locks taken through the replacement's slow waiter, and pops retried
/// (counters for the log; relaxed).
pub static SLOW_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A switch: on unless `0` / `off` / `false` / `no`.
/// An off-by-default switch: on only for `1` / `on` / `true` / `yes`.
fn asked_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        let v = v.trim();
        ["1", "on", "true", "yes"]
            .iter()
            .any(|o| v.eq_ignore_ascii_case(o))
    })
}

/// An on-by-default switch: off only for `0` / `off` / `false` / `no`.
fn switch_on(name: &str) -> bool {
    !std::env::var(name).is_ok_and(|v| {
        let v = v.trim();
        ["0", "off", "false", "no"]
            .iter()
            .any(|o| v.eq_ignore_ascii_case(o))
    })
}

/// The calling thread's TLS array (`gs:[0x58]`).
#[cfg(all(windows, target_arch = "x86_64"))]
#[inline]
fn tls_array() -> usize {
    let array: usize;
    // SAFETY: reads ThreadLocalStoragePointer from the Win64 TEB.
    unsafe {
        std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags))
    };
    array
}

/// The title's id for this thread, as +0x4b40 gets it.
#[cfg(all(windows, target_arch = "x86_64"))]
#[inline]
fn title_tid(base: usize, tls_index: u32) -> u32 {
    // SAFETY: the title's `GetCurrentThreadId` thunk (checked at install).
    let get_tid: extern "system" fn() -> u32 = unsafe { std::mem::transmute(base + GET_TID.at) };
    if tls_index == u32::MAX {
        return get_tid();
    }
    let array = tls_array();
    if array == 0 {
        return get_tid();
    }
    // SAFETY: slot `tls_index` is the title's static TLS block (the loader's
    // `tls::redirect` points the title's own loads there).
    let block = unsafe { *((array as *const usize).add(tls_index as usize)) };
    if block == 0 {
        return get_tid();
    }
    let slot = (block + TLS_TID_AT) as *mut u32;
    // SAFETY: this thread's own block; the title's cached `u32` id.
    let cached = unsafe { slot.read() };
    if cached != u32::MAX {
        return cached;
    }
    let tid = get_tid();
    // SAFETY: as above.
    unsafe { slot.write(tid) };
    tid
}

/// TTAS acquisition of a title critical section (see the module notes);
/// `slow_wait(lock, tid, observed)` is the title's, non-zero when it took
/// the lock (and set the count itself).
#[inline]
pub fn acquire_ttas(
    lock: usize,
    tid: u32,
    spin_cap: u32,
    slow_wait: impl FnMut(usize, u32, u64) -> u64,
) {
    acquire_ttas_lazy(lock, tid, || spin_cap, slow_wait);
}

/// As [`acquire_ttas`], but only evaluates `spin_cap` when the lock is
/// actually contended (avoiding a read of `LOCK_SPIN` on uncontended/recursive
/// acquires).
#[inline]
fn acquire_ttas_lazy(
    lock: usize,
    tid: u32,
    spin_cap: impl FnOnce() -> u32,
    mut slow_wait: impl FnMut(usize, u32, u64) -> u64,
) {
    use std::sync::atomic::{AtomicU64, Ordering};
    // SAFETY: `lock` is a live, 8-aligned critical section of the title.
    let owner = unsafe { &*(lock as *const AtomicU64) };
    let recursion = (lock + LOCK_RECURSION) as *mut u32;
    let desired = (u64::from(tid) << 32) | 1;
    let mut observed = owner.load(Ordering::Relaxed);
    if observed == CS_FREE_OWNER {
        match owner.compare_exchange(CS_FREE_OWNER, desired, Ordering::Acquire, Ordering::Relaxed) {
            Ok(_) => {
                // SAFETY: taken just now by this thread.
                unsafe { recursion.write(1) };
                return;
            }
            Err(now) => observed = now,
        }
    }
    if (observed >> 32) as u32 == tid {
        // SAFETY: this thread holds it: only it writes the count.
        unsafe { recursion.write(recursion.read().wrapping_add(1)) };
        return;
    }
    let mut remaining = spin_cap();
    let mut backoff = 1u32;
    loop {
        if observed == CS_FREE_OWNER {
            match owner.compare_exchange(
                CS_FREE_OWNER,
                desired,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    // SAFETY: taken just now by this thread.
                    unsafe { recursion.write(1) };
                    return;
                }
                Err(now) => observed = now,
            }
            continue;
        }
        if remaining == 0 {
            break;
        }
        for _ in 0..backoff {
            std::hint::spin_loop();
        }
        if backoff < 4 {
            backoff <<= 1;
        }
        observed = owner.load(Ordering::Relaxed);
        remaining -= 1;
    }
    loop {
        while observed != CS_FREE_OWNER {
            SLOW_WAITS.fetch_add(1, Ordering::Relaxed);
            if slow_wait(lock, tid, observed) as u8 != 0 {
                return;
            }
            observed = owner.load(Ordering::Relaxed);
        }
        match owner.compare_exchange(CS_FREE_OWNER, desired, Ordering::Acquire, Ordering::Relaxed) {
            Ok(_) => {
                // SAFETY: taken just now by this thread.
                unsafe { recursion.write(1) };
                return;
            }
            Err(now) => observed = now,
        }
    }
}

/// In place of +0x4b40.
#[cfg(all(windows, target_arch = "x86_64"))]
extern "system" fn lock_hook(lock: usize) {
    use std::sync::atomic::Ordering;
    let base = LOCK_BASE.load(Ordering::Relaxed);
    let tls_index = LOCK_TLS_INDEX.load(Ordering::Relaxed);
    let tid = title_tid(base, tls_index);
    // SAFETY: the title's slow waiter (checked at install).
    let slow_wait: extern "system" fn(usize, u32, u64) -> u64 =
        unsafe { std::mem::transmute(base + SLOW_WAIT.at) };
    acquire_ttas_lazy(
        lock,
        tid,
        || {
            // SAFETY: as above, the lock's spin count (only read when contended).
            let spin = unsafe { ((lock + LOCK_SPIN) as *const u32).read() };
            spin.min(EFFECTIVE_SPIN_CAP.load(Ordering::Relaxed))
        },
        |l, t, o| slow_wait(l, t, o),
    );
}

/// The title's bounded MPMC pop with `pause` on its retries (see the module
/// notes): the item, or 0 when the queue is empty.
///
/// # Safety
/// `queue` is a live title job queue (dequeue cursor +4, 2,048 sequences at
/// +8, items at +0x2008).
pub unsafe fn mpmc_pop(queue: usize) -> u64 {
    use std::sync::atomic::{AtomicU32, Ordering};
    const MASK: u32 = 0x7ff;
    const STRIDE: u32 = 0x800;
    // SAFETY: the caller's promise.
    let dequeue = unsafe { &*((queue + 0x04) as *const AtomicU32) };
    let seqs = (queue + 0x08) as *const AtomicU32;
    let items = (queue + 0x2008) as *const u64;
    let mut pos = dequeue.load(Ordering::Relaxed);
    loop {
        let idx = (pos & MASK) as usize;
        // SAFETY: `idx < 2048`.
        let seq_cell = unsafe { &*seqs.add(idx) };
        let expected = pos.wrapping_add(1);
        let seq = seq_cell.load(Ordering::Acquire);
        let diff = seq.wrapping_sub(expected) as i32;
        if diff == 0 {
            match dequeue.compare_exchange(pos, expected, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => {
                    // SAFETY: slot `idx` is ours until the sequence store.
                    let item = unsafe { items.add(idx).read() };
                    seq_cell.store(pos.wrapping_add(STRIDE), Ordering::Release);
                    return item;
                }
                Err(now) => {
                    std::hint::spin_loop();
                    pos = now;
                }
            }
        } else if diff < 0 {
            return 0;
        } else {
            std::hint::spin_loop();
            pos = dequeue.load(Ordering::Relaxed);
        }
    }
}

/// In place of +0x4d9da60.
#[cfg(all(windows, target_arch = "x86_64"))]
extern "system" fn pop_hook(queue: usize) -> u64 {
    // SAFETY: the title calls it with one of its queues.
    unsafe { mpmc_pop(queue) }
}

/// `jmp qword [rip+0]; dq target` (14 bytes).
pub fn jump_to(target: usize) -> [u8; 14] {
    let mut c = [0u8; 14];
    c[..6].copy_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
    c[6..].copy_from_slice(&(target as u64).to_le_bytes());
    c
}

/// What [`install`] did per site: (lock, pop).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Installed {
    pub lock: Patched,
    pub pop: Patched,
}

/// Installs only the `+0x4b40` TTAS critical-section lock fix (used by
/// `uprof_spins` as well as [`install`]). Safe to call repeatedly: if
/// already installed, returns `Patched::Done` without re-reading the patched
/// entry bytes.
///
/// # Safety
/// Same contract as [`install`].
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install_lock_only(base: usize, size: usize) -> Patched {
    use std::sync::atomic::Ordering;
    if LOCK_INSTALLED.load(Ordering::Acquire) {
        return Patched::Done;
    }
    if !switch_on("VICTORY_TITLE_SPINFIX_LOCK") {
        return Patched::Failed("off (VICTORY_TITLE_SPINFIX_LOCK=0)");
    }
    publish_state(base, crate::tls::title_tls_index());
    // SAFETY: the caller's promise, for every check below.
    let ok = unsafe {
        matches(base, size, &LOCK)
            && matches(base, size, &UNLOCK)
            && matches(base, size, &GET_TID)
            && slow_wait_matches(base, size)
    };
    if !ok {
        return Patched::Differs;
    }
    if LOCK.at + 14 > size {
        return Patched::Failed("outside the image");
    }
    // SAFETY: inside the image (checked); the caller's promise.
    let done = unsafe {
        crate::resolution::poke(base + LOCK.at, &jump_to(lock_hook as *const () as usize))
    };
    if done == Patched::Done {
        LOCK_INSTALLED.store(true, Ordering::Release);
    }
    done
}

/// Places the fixes the switches ask for in the image at `base` (`size`
/// bytes), each only when every function it relies on hashes as expected.
/// `None` when `VICTORY_TITLE_SPINFIX` is off (the default).
///
/// # Safety
/// The image is mapped, relocated and TLS-redirected, and none of its code
/// runs yet; call after every other patch of these functions.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(base: usize, size: usize) -> Option<Installed> {
    if !asked_on("VICTORY_TITLE_SPINFIX") {
        tracing::info!(
            "title spin fix: off (VICTORY_TITLE_SPINFIX=1 places it), the title's job pop stays"
        );
        return None;
    }
    publish_state(base, crate::tls::title_tls_index());
    // SAFETY: the caller's promise.
    let lock = unsafe { install_lock_only(base, size) };
    // SAFETY: as above.
    let pop = unsafe {
        if !switch_on("VICTORY_TITLE_SPINFIX_POP") {
            Patched::Failed("off (VICTORY_TITLE_SPINFIX_POP=0)")
        } else if !matches(base, size, &POP) {
            Patched::Differs
        } else if POP.at + 14 > size {
            Patched::Failed("outside the image")
        } else {
            crate::resolution::poke(base + POP.at, &jump_to(pop_hook as *const () as usize))
        }
    };
    let done = Installed { lock, pop };
    tracing::info!(
        ?done,
        tls_index = ?crate::tls::title_tls_index(),
        spin_cap = EFFECTIVE_SPIN_CAP.load(std::sync::atomic::Ordering::Relaxed),
        "title spin fix (tequila 6995186): +0x4b40 TTAS lock, +0x4d9da60 MPMC pop pause"
    );
    Some(done)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spin_fix_fnv_is_the_reference() {
        // FNV-1a 64 test vectors.
        assert_eq!(fnv1a(&[b""]), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a(&[b"a"]), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a(&[b"foo", b"bar"]), fnv1a(&[b"foobar"]));
    }

    #[test]
    fn spin_fix_jump_is_absolute_indirect() {
        let c = jump_to(0x1122_3344_5566_7788);
        assert_eq!(&c[..6], &[0xff, 0x25, 0, 0, 0, 0]);
        assert_eq!(
            u64::from_le_bytes(c[6..].try_into().unwrap()),
            0x1122_3344_5566_7788
        );
    }

    #[test]
    fn spin_fix_ttas_takes_a_free_lock_and_recurses() {
        #[repr(C, align(8))]
        struct Cs([u32; 8]);
        let mut cs = Cs([0; 8]);
        let at = cs.0.as_mut_ptr() as usize;
        // SAFETY: our test lock.
        unsafe { (at as *mut u64).write(CS_FREE_OWNER) };
        acquire_ttas(at, 7, 16, |_, _, _| panic!("no wait on a free lock"));
        // SAFETY: as above.
        unsafe {
            assert_eq!((at as *const u64).read(), (7u64 << 32) | 1);
            assert_eq!(((at + LOCK_RECURSION) as *const u32).read(), 1);
        }
        acquire_ttas(at, 7, 16, |_, _, _| panic!("the owner recurses"));
        // SAFETY: as above.
        assert_eq!(unsafe { ((at + LOCK_RECURSION) as *const u32).read() }, 2);
    }

    #[test]
    fn spin_fix_ttas_hands_a_held_lock_to_the_slow_waiter() {
        #[repr(C, align(8))]
        struct Cs([u32; 8]);
        let mut cs = Cs([0; 8]);
        let at = cs.0.as_mut_ptr() as usize;
        let held = (9u64 << 32) | 1;
        // SAFETY: our test lock.
        unsafe { (at as *mut u64).write(held) };
        let mut waits = 0;
        acquire_ttas(at, 7, 4, |l, t, o| {
            waits += 1;
            assert_eq!((l, t, o), (at, 7, held));
            1 // the waiter took it
        });
        assert_eq!(waits, 1);
        // A waiter that returns 0 after the holder let go: taken by TTAS.
        // SAFETY: as above.
        unsafe { (at as *mut u64).write(held) };
        acquire_ttas(at, 7, 0, |l, _, _| {
            // SAFETY: as above (the holder unlocks).
            unsafe { (l as *mut u64).write(CS_FREE_OWNER) };
            0
        });
        // SAFETY: as above.
        assert_eq!(unsafe { (at as *const u64).read() }, (7u64 << 32) | 1);
    }

    #[test]
    fn spin_fix_pop_is_the_vyukov_pop() {
        #[repr(C, align(16))]
        struct Q {
            enq: u32,
            deq: u32,
            seqs: [u32; 2048],
            items: [u64; 2048],
        }
        let mut q = Box::new(Q {
            enq: 0,
            deq: 0,
            seqs: std::array::from_fn(|i| i as u32),
            items: [0; 2048],
        });
        let at = (&mut *q as *mut Q) as usize;
        assert_eq!(std::mem::offset_of!(Q, items), 0x2008);
        // SAFETY: our test queue, laid out as the title's.
        assert_eq!(unsafe { mpmc_pop(at) }, 0, "empty");
        // Push two (as the title's enqueue: item, then seq = pos + 1).
        for (pos, item) in [(0u32, 0xAAu64), (1, 0xBB)] {
            q.items[pos as usize] = item;
            q.seqs[pos as usize] = pos + 1;
        }
        // SAFETY: as above.
        unsafe {
            assert_eq!(mpmc_pop(at), 0xAA);
            assert_eq!(mpmc_pop(at), 0xBB);
            assert_eq!(mpmc_pop(at), 0, "empty again");
        }
        assert_eq!(q.deq, 2);
        assert_eq!(q.seqs[0], 0x800, "slot 0 free for the next lap");
    }

    #[test]
    fn default_spin_cap_scales_with_logical_processors() {
        for lps in [1usize, 4, 6, 8, 12] {
            assert_eq!(default_spin_cap_for_lps(lps), 64, "lps={lps}");
        }
        for lps in [13usize, 14, 16] {
            assert_eq!(default_spin_cap_for_lps(lps), 256, "lps={lps}");
        }
        for lps in [17usize, 24, 32, 64] {
            assert_eq!(default_spin_cap_for_lps(lps), 1024, "lps={lps}");
        }
    }

    #[test]
    fn configured_spin_cap_honors_env_override_and_falls_back_to_cpu_default() {
        assert_eq!(configured_spin_cap_with(12, None), 64);
        assert_eq!(configured_spin_cap_with(16, None), 256);
        assert_eq!(configured_spin_cap_with(24, None), 1024);
        assert_eq!(configured_spin_cap_with(12, Some("0")), 0);
        assert_eq!(configured_spin_cap_with(12, Some(" 128 ")), 128);
        assert_eq!(configured_spin_cap_with(12, Some("1024")), 1024);
        assert_eq!(configured_spin_cap_with(12, Some("9999")), 4096);
        assert_eq!(configured_spin_cap_with(12, Some("bogus")), 64);
        assert_eq!(configured_spin_cap_with(24, Some("")), 1024);
    }
}
